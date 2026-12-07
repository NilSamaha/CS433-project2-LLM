"""Read-only, training-only quality census for prepared FineMath and CodeParrot.

The fixed tokenizer and the standard prepared train parquet files are the only data
inputs. No document text, selected row IDs, or filtered dataset is written.
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import tokenize

import pyarrow.parquet as pq


SOURCES = ("finemath", "codeparrot")
MIXTURE = {"finemath": 0.3, "codeparrot": 0.7}
SLOTS_PER_STEP = 512 * 1024
WORD = re.compile(r"[a-z0-9]+")
MATH_WORKED = re.compile(r"(?i)\b(?:solution|step\s*\d+|therefore|thus|hence|we obtain|we get|answer|proof)\b")
MATH_QA = re.compile(r"(?i)(?:\?|\bproblem\s*[:.]|\bquestion\s*[:.]).{0,600}(?:\bsolution\b|\banswer\b|\btherefore\b)", re.S)
MATH_SYMBOL = re.compile(r"[=+×÷∫∑√^]|\\(?:frac|begin|sum|int|sqrt)\b")
CODE_EXERCISE = re.compile(r"(?i)\b(?:exercise|challenge|problem|task|example|solution)\b")
CODE_EXPLANATION = re.compile(r"(?i)\b(?:because|therefore|this function|returns|example usage|how to|explanation)\b")


def file_sha(path: Path) -> str:
    h = sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def quantiles(values):
    if not values:
        return None
    ordered = sorted(values)
    return {str(p): ordered[round((len(ordered) - 1) * p / 100)] for p in (0, 10, 25, 50, 75, 90, 99, 100)}


def wilson_95(hits, total):
    p, z = hits / total, 1.96
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return {"rate": p, "binomial_95_low": max(0, center - half), "binomial_95_high": min(1, center + half)}


def normalized(text):
    return " ".join(WORD.findall(text.lower()))


def sample_training_rows(source_dir: Path, manifest: dict, sample_size: int, seed: int):
    """Uniform without-replacement row sample, independent of shard/row-group size."""
    files = sorted((source_dir / "train").glob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No prepared train parquet files: {source_dir}")
    groups, schemas, total = [], set(), 0
    for path in files:
        pf = pq.ParquetFile(path)
        schemas.add(str(pf.schema_arrow))
        if "text" not in pf.schema_arrow.names:
            raise ValueError(f"Prepared train shard lacks text: {path}")
        for group in range(pf.num_row_groups):
            n = pf.metadata.row_group(group).num_rows
            groups.append((path, group, total, n))
            total += n
    if total != manifest["counts"]["train"]:
        raise ValueError(f"Manifest train count {manifest['counts']['train']} != parquet rows {total}")
    picked = sorted(random.Random(seed).sample(range(total), min(sample_size, total)))
    result, index = [], 0
    for path, group, start, n in groups:
        local = []
        while index < len(picked) and picked[index] < start + n:
            local.append(picked[index] - start)
            index += 1
        if local:
            texts = pq.ParquetFile(path).read_row_group(group, columns=["text"]).column("text").to_pylist()
            result.extend(texts[i] for i in local)
    assert len(result) == len(picked)
    return result, {"train_rows": total, "shards": len(files), "row_groups": len(groups),
                    "parquet_schemas": sorted(schemas), "sampled_rows": len(picked),
                    "sample_index_sha256": sha256(json.dumps(picked).encode()).hexdigest()}


def code_features(text):
    result = {"syntax_valid": False, "syntax_skipped_long": False, "has_function": False,
              "has_comment": False, "has_docstring": False, "has_explanation": bool(CODE_EXPLANATION.search(text)),
              "exercise_solution_cue": bool(CODE_EXERCISE.search(text) and ("def " in text or "print(" in text))}
    if len(text) > 100_000:
        result["syntax_skipped_long"] = True
        return result
    try:
        tree = ast.parse(text)
        result["syntax_valid"] = True
        result["has_function"] = any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in ast.walk(tree))
        result["has_docstring"] = any(ast.get_docstring(node) is not None for node in ast.walk(tree)
                                      if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
    except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
        pass
    try:
        result["has_comment"] = any(tok.type == tokenize.COMMENT for tok in tokenize.generate_tokens(io.StringIO(text).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        result["has_comment"] = "#" in text
    return result


def math_features(text):
    return {"worked_solution_cue": bool(MATH_WORKED.search(text)),
            "question_answer_cue": bool(MATH_QA.search(text[:100_000])),
            "math_symbols_ge_2": len(MATH_SYMBOL.findall(text)) >= 2,
            "explanation_cue": bool(re.search(r"(?i)\b(?:because|therefore|thus|hence|we can|we have)\b", text))}


def shingle_signature(text):
    words = WORD.findall(text[:4096].lower())[:1024]
    grams = {int.from_bytes(sha256(" ".join(words[i:i + 5]).encode()).digest()[:8], "big")
             for i in range(max(0, len(words) - 4))}
    if not grams:
        return 0, frozenset()
    counts = [0] * 64
    for h in grams:
        for bit in range(64):
            counts[bit] += 1 if h & (1 << bit) else -1
    signature = sum(1 << bit for bit, score in enumerate(counts) if score > 0)
    return signature, frozenset(grams)


def duplicate_summary(texts):
    exact = defaultdict(list)
    normalized_hash = defaultdict(list)
    signatures, shingles, bands = [], [], defaultdict(list)
    for i, text in enumerate(texts):
        exact[sha256(text.encode()).hexdigest()].append(i)
        normalized_hash[sha256(normalized(text).encode()).hexdigest()].append(i)
        sig, grams = shingle_signature(text)
        signatures.append(sig)
        shingles.append(grams)
        if grams:
            for band in range(9):
                start, end = 64 * band // 9, 64 * (band + 1) // 9
                bands[(band, (sig >> start) & ((1 << (end - start)) - 1))].append(i)
    near = set()
    tested = set()
    for bucket in bands.values():
        for at, i in enumerate(bucket):
            for j in bucket[at + 1:]:
                pair = (i, j)
                if pair in tested:
                    continue
                tested.add(pair)
                if texts[i] == texts[j]:
                    continue
                a, b = shingles[i], shingles[j]
                if a and b and (signatures[i] ^ signatures[j]).bit_count() <= 8 and len(a & b) / len(a | b) >= 0.85:
                    near.update((i, j))
    raw_count = sum(len(v) for v in exact.values() if len(v) > 1)
    norm_count = sum(len(v) for v in normalized_hash.values() if len(v) > 1)
    return {"raw_exact_sample_documents_with_match": raw_count,
            "raw_exact_within_sample_rate": raw_count / len(texts),
            "normalized_exact_sample_documents_with_match": norm_count,
            "normalized_exact_within_sample_rate": norm_count / len(texts),
            "near_sample_documents_with_match": len(near),
            "near_within_sample_rate": len(near) / len(texts),
            "near_candidate_pairs_tested": len(tested),
            "near_method": "first 4096 chars/1024 words; 5-word shingles, 64-bit SimHash, nine bands (candidate recall for Hamming <=8), Hamming <=8, Jaccard >=0.85; sample-only lower bound"}


def ratio_ci(rows, predicate, total_chars, seed, replicates=300):
    """Paired row bootstrap for token/char ratio scaled by exact manifest chars."""
    n = len(rows)
    if not n:
        return None
    def estimate(indices):
        chars = sum(rows[i]["chars"] for i in indices)
        tokens = sum(rows[i]["tokens"] for i in indices if predicate(rows[i]))
        return total_chars * tokens / chars if chars else 0
    point = estimate(range(n))
    rng = random.Random(seed)
    draws = sorted(estimate(rng.choices(range(n), k=n)) for _ in range(replicates))
    return {"estimate": round(point), "bootstrap_95_low": round(draws[int(.025 * replicates)]),
            "bootstrap_95_high": round(draws[int(.975 * replicates) - 1])}


def examine_source(base_dir: Path, source: str, tokenizer, sample_size: int, seed: int):
    root = base_dir / "data" / source
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("name") != source or manifest.get("kind") != "pretrain":
        raise ValueError(f"Unexpected prepared source manifest: {manifest_path}")
    texts, scan = sample_training_rows(root, manifest, sample_size, seed)
    feature_fn = code_features if source == "codeparrot" else math_features
    rows = []
    line_docs = Counter()
    for text in texts:
        if not isinstance(text, str):
            raise ValueError(f"Non-text training row in {source}")
        lines = {line.strip().lower() for line in text.splitlines() if len(line.strip()) >= 40}
        line_docs.update(lines)
        rows.append({"chars": len(text), "tokens": len(tokenizer.encode(text, prepend="<|bos|>")),
                     "features": feature_fn(text), "lines": lines})
    common_lines = {line for line, count in line_docs.items() if count >= max(3, math.ceil(.01 * len(texts)))}
    for row in rows:
        row["boilerplate_line_share"] = len(row["lines"] & common_lines) / max(1, len(row["lines"]))
        row["candidate_keep"] = candidate_keep(source, row)
        row["instruction_like"] = instruction_like(source, row)
        del row["lines"]
    total_chars = manifest["train_chars"]
    volume = {key: ratio_ci(rows, predicate, total_chars, seed + offset)
              for offset, (key, predicate) in enumerate({
                  "all": lambda row: True,
                  "conservative_keep": lambda row: row["candidate_keep"],
                  "instruction_like": lambda row: row["instruction_like"],
                  "keep_and_instruction_like": lambda row: row["candidate_keep"] and row["instruction_like"],
              }.items())}
    features = sorted(rows[0]["features"]) if rows else []
    return {"provenance": {"manifest_fingerprint": manifest["fingerprint"],
                           "manifest_sha256": file_sha(manifest_path), "train_chars": total_chars,
                           "manifest_train_rows": manifest["counts"]["train"],
                           "pipeline_counts": {k: manifest["counts"].get(k) for k in ("raw", "empty", "filtered", "duplicates", "contaminated", "train", "val")},
                           "manifest_train_outputs": [o for o in manifest.get("outputs", []) if o["file"].startswith("train/")]},
            "scan": scan, "lengths": {"characters": quantiles([r["chars"] for r in rows]),
                                  "tokens_including_bos": quantiles([r["tokens"] for r in rows])},
            "sample_feature_rates": {f: wilson_95(sum(r["features"][f] for r in rows), len(rows)) for f in features},
            "sample_boilerplate": {"common_lines": len(common_lines),
                                   "documents_over_30pct_common_lines": sum(r["boilerplate_line_share"] > .30 for r in rows)},
            "sample_duplicates": duplicate_summary(texts),
            "sample_candidate_keep_rate": wilson_95(sum(r["candidate_keep"] for r in rows), len(rows)),
            "sample_instruction_like_rate": wilson_95(sum(r["instruction_like"] for r in rows), len(rows)),
            "estimated_token_volume": volume,
            "quality_metadata": "Prepared parquet stores text only; no per-document source quality scores"}


def candidate_keep(source, row):
    if not 64 <= row["tokens"] <= 8192 or row["boilerplate_line_share"] > .30:
        return False
    f = row["features"]
    if source == "codeparrot":
        return f["syntax_valid"] and (f["has_function"] or f["has_docstring"] or f["has_comment"])
    return f["math_symbols_ge_2"] and (f["worked_solution_cue"] or f["explanation_cue"])


def instruction_like(source, row):
    f = row["features"]
    return (f["exercise_solution_cue"] and (f["has_function"] or f["has_docstring"])) if source == "codeparrot" else (f["question_answer_cue"] and f["worked_solution_cue"])


def build_report(base_dir: Path, tokenizer, sample_size=2048, seed=433):
    if sample_size < 2:
        raise ValueError("sample_size must be at least 2")
    tokenizer_file = base_dir / "tokenizer" / "tokenizer.pkl"
    if not tokenizer_file.is_file():
        raise FileNotFoundError(tokenizer_file)
    data = {source: examine_source(base_dir, source, tokenizer, sample_size, seed + i * 1009)
            for i, source in enumerate(SOURCES)}
    demand = {}
    for steps in (2520, 5040):
        demand[str(steps)] = {}
        for source in SOURCES:
            target = round(steps * SLOTS_PER_STEP * MIXTURE[source])
            estimates = data[source]["estimated_token_volume"]
            def passes(volume, desired):
                return {"point": desired / volume["estimate"] if volume["estimate"] else None,
                        "from_volume_95_interval": [desired / volume["bootstrap_95_high"] if volume["bootstrap_95_high"] else None,
                                                    desired / volume["bootstrap_95_low"] if volume["bootstrap_95_low"] else None]}
            demand[str(steps)][source] = {"target_training_slots": target,
                "unfiltered_passes": passes(estimates["all"], target),
                "filtered_passes": passes(estimates["conservative_keep"], target),
                "instruction_pool_passes_for_5pct_source_tokens": passes(estimates["keep_and_instruction_like"], .05 * target)}
    return {"status": "measured_train_sample_with_estimated_corpus_totals", "version": 1,
            "methodology": {"sources": list(SOURCES), "split": "train_only", "uniform_row_sample_without_replacement": sample_size,
                "seed": seed, "python_version": sys.version.split()[0],
                "token_lengths": "fixed tokenizer.encode(text, prepend='<|bos|>')",
                "token_volume": "exact manifest train_chars times sampled token/character ratio; 300 paired-row bootstrap resamples",
                "uncertainty": "95% bootstrap intervals reflect row-sampling variability only; not filter validity, near-duplicate recall or packing losses",
                "repetition": "target source training slots divided by estimated available source tokens; idealized before best-fit packing losses, source overshoot and actual epoch behavior",
                "duplicate_scope": "manifest counts report exact duplicates removed during standard preparation; new exact/near collision rates are within sampled train rows only and cannot estimate full-corpus prevalence",
                "validation_test_data_used": False, "raw_documents_saved": False,
                "selection_heuristics": "provisional text-only proxies; no training or filtering performed"},
            "tokenizer_sha256": file_sha(tokenizer_file), "sources": data,
            "candidate_thresholds": {"all": "64-8192 fixed-tokenizer tokens including BOS; <=30% lines shared by >=max(3,1% sample documents)",
                "codeparrot": "Python ast.parse succeeds and function or docstring or comment present; parse skipped above 100k characters",
                "finemath": ">=2 math-symbol cues and worked-solution or explanatory cue",
                "instruction_enrichment": "within-source exercise/solution or Q&A cues; no rewriting; evaluate 5% source-token pool before use"},
            "experiments": {"Exp70": "quality-filtered CodeParrot; FineMath unchanged; 30/70 token targets",
                            "Exp71": "quality-filtered FineMath; CodeParrot unchanged; 30/70 token targets",
                            "Exp72": "both sources quality-filtered; 30/70 token targets"},
            "estimated_repetition": demand,
            "decision_rule": "Defer dataset creation until retained-volume intervals and source repetitions are reviewed; flag a candidate if estimated 5040-step filtered CodeParrot passes exceed 6 or FineMath passes exceed 3, then relax thresholds. A zero-filter sampler control is needed if changing sampling/packing."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-dir", type=Path, default=Path(os.environ.get("NANOCHAT_BASE_DIR", "")))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=433)
    args = parser.parse_args()
    if not args.base_dir.is_dir():
        parser.error("Prepared NANOCHAT_BASE_DIR is missing")
    if args.output.exists():
        parser.error(f"Refusing to overwrite existing report: {args.output}")
    os.environ["NANOCHAT_BASE_DIR"] = str(args.base_dir)
    from nanochat.tokenizer import get_tokenizer
    report = build_report(args.base_dir, get_tokenizer(), args.sample_size, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}; sample sizes: " + ", ".join(f"{s}={report['sources'][s]['scan']['sampled_rows']}" for s in SOURCES))


if __name__ == "__main__":
    main()
