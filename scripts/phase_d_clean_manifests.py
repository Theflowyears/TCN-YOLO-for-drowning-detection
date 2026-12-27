"""Phase D1: Build clean non-overlapping SSL manifest and SHA-256 deduplicated YOLO train lists.

Non-destructive: writes all outputs under outputs/experiments/dual_v10/phase_d/.
Never modifies source manifests or datasets.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
SUP = ROOT / "outputs/experiments/dual_v3/supervised_v4"
SSL_IN = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog/train_tcn_ssl_master.jsonl"
YOLO_R9_IN = ROOT / "outputs/experiments/dual_v9/yolo_upgrade/train_r6r7.txt"
YOLO_R10_IN = ROOT / "outputs/experiments/dual_v10/yolo11s_review_ft/train_r6r7r8.txt"
VAL_MULTI = ROOT / "outputs/experiments/dual_v9/yolo_upgrade/val_multi.txt"
OUT_DIR = ROOT / "outputs/experiments/dual_v10/phase_d"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean_ssl() -> dict:
    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sup_shas = {str(s).lower() for s in tcn_data["source_shas"]}
    kept = 0
    dropped = 0
    dropped_shas: set[str] = set()
    kept_shas: set[str] = set()
    out_path = OUT_DIR / "train_tcn_ssl_master_clean.jsonl"
    with SSL_IN.open("r", encoding="utf-8") as fin, out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            s = line.strip()
            if not s:
                continue
            row = json.loads(s)
            sha = str(row.get("source_sha256") or row.get("sha256") or "").lower()
            if sha and sha in sup_shas:
                dropped += 1
                dropped_shas.add(sha)
            else:
                kept += 1
                if sha:
                    kept_shas.add(sha)
                fout.write(s + "\n")
    overlap_after = len(sup_shas & kept_shas)
    assert overlap_after == 0, f"SSL overlap remained: {overlap_after}"
    return {
        "input_manifest": str(SSL_IN.relative_to(ROOT)).replace("\\", "/"),
        "output_manifest": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "supervised_unique_shas": len(sup_shas),
        "input_rows": kept + dropped,
        "kept_rows": kept,
        "dropped_rows": dropped,
        "dropped_unique_shas": len(dropped_shas),
        "kept_unique_shas": len(kept_shas),
        "sup_intersect_ssl_clean": overlap_after,
    }


def dedup_yolo_list(in_path: Path, out_name: str, val_shas: set[str]) -> dict:
    out_path = OUT_DIR / out_name
    seen: set[str] = set()
    kept: list[str] = []
    dups = 0
    missing = 0
    val_hits = 0
    for line in in_path.read_text(encoding="utf-8").splitlines():
        p_str = line.strip()
        if not p_str:
            continue
        p = Path(p_str)
        if not p.is_file():
            p_rel = ROOT / p_str
            p = p_rel if p_rel.is_file() else p
        if not p.is_file():
            missing += 1
            continue
        h = _sha256(p)
        if h in val_shas:
            val_hits += 1
            continue
        if h in seen:
            dups += 1
            continue
        seen.add(h)
        kept.append(p_str)
    out_path.write_text("\n".join(kept) + "\n", encoding="utf-8")
    return {
        "input_list": str(in_path.relative_to(ROOT)).replace("\\", "/"),
        "output_list": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "input_count": len(kept) + dups + missing + val_hits,
        "kept_unique_count": len(kept),
        "duplicates_removed": dups,
        "val_overlaps_removed": val_hits,
        "missing_files": missing,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ssl_rep = clean_ssl()
    (OUT_DIR / "ssl_dedup_report.json").write_text(
        json.dumps(
            {"schema_version": "phase_d_ssl_dedup_v1", "generated_at": datetime.now(timezone.utc).isoformat(), **ssl_rep},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[SSL] kept={ssl_rep['kept_rows']} dropped={ssl_rep['dropped_rows']} ({ssl_rep['dropped_unique_shas']} shas) overlap_after={ssl_rep['sup_intersect_ssl_clean']}")

    val_shas: set[str] = set()
    if VAL_MULTI.is_file():
        for line in VAL_MULTI.read_text(encoding="utf-8").splitlines():
            p_str = line.strip()
            if p_str and Path(p_str).is_file():
                val_shas.add(_sha256(Path(p_str)))
    r9_rep = dedup_yolo_list(YOLO_R9_IN, "train_r6r7_dedup.txt", val_shas)
    r10_rep = dedup_yolo_list(YOLO_R10_IN, "train_r6r7r8_dedup.txt", val_shas)
    yolo_rep = {
        "schema_version": "phase_d_yolo_dedup_v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "val_multi_unique_shas": len(val_shas),
        "v9_r6r7": r9_rep,
        "v10_r6r7r8": r10_rep,
    }
    (OUT_DIR / "yolo_dedup_report.json").write_text(json.dumps(yolo_rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[YOLO v9]  kept={r9_rep['kept_unique_count']} dups={r9_rep['duplicates_removed']} val_hits={r9_rep['val_overlaps_removed']}")
    print(f"[YOLO v10] kept={r10_rep['kept_unique_count']} dups={r10_rep['duplicates_removed']} val_hits={r10_rep['val_overlaps_removed']}")


if __name__ == "__main__":
    main()
