import json
from pathlib import Path
import subprocess
import sys

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.pretrain_quality_diagnostic import (
    build_report, candidate_keep, code_features, duplicate_summary, math_features,
    sample_training_rows,
)


class FakeTokenizer:
    def encode(self, text, prepend=None):
        return [0] + text.split() if prepend == "<|bos|>" else text.split()


def fixture(tmp_path: Path):
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tokenizer.pkl").write_bytes(b"fixed synthetic tokenizer")
    source_rows = {
        "finemath": [
            "Question: solve x + 2 = 5? Solution: therefore x = 3. " * 8,
            "Problem: find 2 + 2? Answer: 4 because 2 + 2 = 4. " * 8,
            "Welcome to this page. " * 15,
            "Question: solve x + 2 = 5? Solution: therefore x = 3. " * 8,
        ],
        "codeparrot": [
            'def add(x, y):\n    """Return the sum."""\n    # explanation\n    return x + y\n' * 8,
            "def square(x):\n    # exercise solution\n    return x*x\n" * 8,
            "def broken(:\n    pass\n" * 10,
            'def add(x, y):\n    """Return the sum."""\n    # explanation\n    return x + y\n' * 8,
        ],
    }
    for name, rows in source_rows.items():
        root = tmp_path / "data" / name
        (root / "train").mkdir(parents=True)
        (root / "val").mkdir()
        pq.write_table(pa.table({"text": rows}), root / "train" / "part_00000.parquet", row_group_size=2)
        pq.write_table(pa.table({"text": ["VALIDATION MUST NOT BE READ"]}), root / "val" / "part_00000.parquet")
        (root / "manifest.json").write_text(json.dumps({
            "name": name, "kind": "pretrain", "fingerprint": "synthetic-" + name,
            "counts": {"train": len(rows)}, "train_chars": sum(map(len, rows)), "outputs": [],
        }))
    return source_rows


def test_deterministic_train_only_census(tmp_path):
    fixture(tmp_path)
    a = build_report(tmp_path, FakeTokenizer(), sample_size=4, seed=12)
    b = build_report(tmp_path, FakeTokenizer(), sample_size=4, seed=12)
    assert a == b
    assert a["methodology"]["validation_test_data_used"] is False
    assert a["sources"]["finemath"]["scan"]["sampled_rows"] == 4
    assert a["sources"]["finemath"]["sample_duplicates"]["raw_exact_sample_documents_with_match"] == 2
    assert a["sources"]["codeparrot"]["sample_feature_rates"]["syntax_valid"]["rate"] == .75
    assert a["estimated_repetition"]["2520"]["finemath"]["target_training_slots"] == 396361728
    assert a["estimated_repetition"]["5040"]["codeparrot"]["target_training_slots"] == 1849688064
    assert a["sources"]["finemath"]["estimated_token_volume"]["all"]["estimate"] > 0
    assert "VALIDATION" not in json.dumps(a)


def test_sample_boundaries_and_manifest_check(tmp_path):
    fixture(tmp_path)
    root = tmp_path / "data" / "finemath"
    manifest = json.loads((root / "manifest.json").read_text())
    texts, info = sample_training_rows(root, manifest, 2, 1)
    assert len(texts) == info["sampled_rows"] == 2
    manifest["counts"]["train"] += 1
    try:
        sample_training_rows(root, manifest, 2, 1)
        assert False, "expected manifest count mismatch"
    except ValueError:
        pass


def test_quality_proxies_are_explicit():
    good = code_features('def f(x):\n    """Explain."""\n    # explanation\n    return x\n')
    bad = code_features("def broken(:\n")
    assert good["syntax_valid"] and good["has_function"] and good["has_docstring"] and good["has_comment"]
    assert not bad["syntax_valid"]
    row = {"tokens": 100, "boilerplate_line_share": 0, "features": good}
    assert candidate_keep("codeparrot", row)
    row["features"] = bad
    assert not candidate_keep("codeparrot", row)
    assert math_features("Question: x + 2 = 5? Solution: therefore x = 3.")["question_answer_cue"]
    assert duplicate_summary(["same content long enough", "same content long enough"])["raw_exact_sample_documents_with_match"] == 2
    base = " ".join(f"word{i}" for i in range(100))
    assert duplicate_summary([base, base.replace("word50", "otherword")])["near_sample_documents_with_match"] == 2


def test_report_overwrite_refused(tmp_path):
    fixture(tmp_path)
    output = tmp_path / "existing.json"
    output.write_text("keep existing result")
    result = subprocess.run([sys.executable, "-m", "scripts.pretrain_quality_diagnostic",
                             "--base-dir", str(tmp_path), "--output", str(output)],
                            text=True, capture_output=True)
    assert result.returncode == 2
    assert "Refusing to overwrite" in result.stderr
    assert output.read_text() == "keep existing result"
