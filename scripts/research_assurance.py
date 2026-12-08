"""Read-only checkpoint, manifest and distinct-stage accounting inventory.

This cannot recover FLOPs from runs that trained but saved no checkpoint, or Slurm
allocation hours. Reconcile those from historical logs and sacct separately.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path


DIRS = {"base": "base_checkpoints", "sft": "chatsft_checkpoints", "rl": "chatrl_checkpoints"}


def checkpoint_metadata(root, spec):
    source, tag, step = spec.split(":")
    if source not in DIRS or not step.isdigit():
        raise ValueError(f"Invalid exact checkpoint spec: {spec}")
    folder = root / DIRS[source] / tag
    model, meta_path = folder / f"model_{int(step):06d}.pt", folder / f"meta_{int(step):06d}.json"
    if not model.is_file() or not meta_path.is_file():
        raise FileNotFoundError(f"Checkpoint model/metadata pair missing: {spec}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    ledger = meta["compute_ledger"]
    if meta.get("step", int(step)) != int(step) or ledger["stages"][-1]["step"] != int(step):
        raise ValueError(f"Checkpoint step mismatch: {spec}")
    if ledger["stages"][-1]["model_tag"] != tag:
        raise ValueError(f"Checkpoint tag mismatch: {spec}")
    if not math.isclose(sum(s["flops"] for s in ledger["stages"]), ledger["train_flops"], rel_tol=1e-9):
        raise ValueError(f"Ledger does not sum to total: {spec}")
    return meta


def distinct_stages(metas):
    unique = {}
    for meta in metas:
        for stage in meta["compute_ledger"]["stages"]:
            uid = stage.get("uid")
            if not uid:
                raise ValueError("Stage lacks UID; cannot safely deduplicate")
            if uid in unique and unique[uid] != stage:
                raise ValueError(f"Stage UID collision with different contents: {uid}")
            unique[uid] = stage
    # Intermediate saves create a fresh UID for the same cumulative stage. Keep
    # only the largest saved snapshot for each output tag/parent/stage identity.
    latest = {}
    for stage in unique.values():
        key = (stage["stage"], stage.get("model_tag"), stage.get("parent"))
        if key not in latest or stage["flops"] > latest[key]["flops"]:
            latest[key] = stage
    by_kind = {}
    for stage in latest.values():
        by_kind[stage["stage"]] = by_kind.get(stage["stage"], 0.0) + stage["flops"]
    return {"distinct_stage_count": len(latest), "superseded_stage_snapshots": len(unique) - len(latest),
            "distinct_saved_stage_flops": sum(by_kind.values()),
            "by_kind": by_kind, "stages": list(latest.values())}


def manifest_path(root, kind, source):
    return root / "data" / (source if kind == "pretrain" else f"{kind}/{source}") / "manifest.json"


def inspect_manifests(root, stages, verify_content=False):
    references = {}
    for stage in stages:
        for kind, sources in stage.get("data", {}).items():
            for source, fingerprint in sources.items():
                key = (kind, source)
                if key in references and references[key] != fingerprint:
                    raise ValueError(f"Same source has conflicting ledger fingerprints: {key}")
                references[key] = fingerprint
    inspected = {}
    for (kind, source), expected in sorted(references.items()):
        path = manifest_path(root, kind, source)
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["fingerprint"] != expected:
            raise ValueError(f"Manifest differs from training ledger: {kind}/{source}")
        derived = hashlib.sha256(json.dumps({"spec": manifest["spec"], "version": manifest["pipeline_version"],
            "outputs": [(o["file"], o["content_sha256"]) for o in manifest["outputs"]]},
            sort_keys=True).encode()).hexdigest()
        if derived != expected:
            raise ValueError(f"Manifest fingerprint structure changed: {kind}/{source}")
        if verify_content:
            from nanochat.datapipe import content_sha256
            for output in manifest["outputs"]:
                file_path = path.parent / output["file"]
                if content_sha256(str(file_path)) != output["content_sha256"]:
                    raise ValueError(f"Prepared data bytes differ from manifest: {file_path}")
        inspected[f"{kind}/{source}"] = {
            "fingerprint": expected, "counts": manifest.get("counts"),
            "decontamination": manifest.get("decontamination"),
            "inputs": manifest.get("inputs"), "outputs": len(manifest["outputs"]),
            "content_verified": verify_content}
    return inspected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base-dir", type=Path, required=True)
    p.add_argument("--model", action="append", required=True, help="Exact source:tag:step; repeat")
    p.add_argument("--verify-content", action="store_true", help="Hash every prepared output; may take time")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    metas = [checkpoint_metadata(args.base_dir, spec) for spec in args.model]
    stages = distinct_stages(metas)
    result = {"models": [{"spec": spec, "train_flops": meta["compute_ledger"]["train_flops"]}
                         for spec, meta in zip(args.model, metas)],
              "distinct_saved_training": stages,
              "manifests": inspect_manifests(args.base_dir, stages["stages"], args.verify_content),
              "limitations": ["Unsaved failed or abandoned training must be recovered from logs.",
                              "GPU allocation hours require sacct, separately from FLOPs.",
                              "Manifest decontamination counts do not prove zero residual overlap.",
                              "Diagnostic inference and CPU data-selection costs are separate from training FLOPs."]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(json.dumps({"output": str(args.output), "models": len(metas),
                      "distinct_stages": stages["distinct_stage_count"],
                      "distinct_saved_training_flops": stages["distinct_saved_stage_flops"]}))


if __name__ == "__main__":
    main()
