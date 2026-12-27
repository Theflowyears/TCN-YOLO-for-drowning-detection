"""Build aligned dual-branch supervised datasets (TCN 32-d + Video Semantic 2048-d).

Reads:
  - outputs/experiments/dual_v3/supervised_v4/screened_windows.jsonl
  - Optional --decisions <decisions.json> exported from review/index.html

Writes strictly under outputs/experiments/dual_v3/supervised_v4/:
  - tcn_motion_dataset.pt      (x: N,16,32; mask; frames; y; lengths; groups; views; ...)
  - semantic_video_2048d.pt    (X: N,2048; X_sw22; X_sw16; X_r222; aligned metadata)
  - dataset_summary.json
  - video_cache/<sha[:16]>.pt  (resumable per-video Swin3D+R2Plus1D cache)

Strictly enforces zero leakage against load_blocked_groups() and val_video_diagnostic.jsonl.
Does NOT start model training, unseal blind tests, or modify default weights.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import json
import sys

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from drone_rescue.temporal.video_clip import Swin3DMultiScaleEncoder, crop_square_rgb
from scripts.historical_holdouts import identity
from scripts.train_video_clip_head import load_blocked_groups

OUT = ROOT / "outputs/experiments/dual_v3/supervised_v4"
CAT = ROOT / "outputs/experiments/dual_v3/registry/dataset_catalog"
CACHE = OUT / "video_cache"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def load_decision_map(decisions_paths: list[Path]) -> dict[str, str]:
    merged: dict[str, str] = {}
    for dp in decisions_paths:
        if dp and dp.is_file():
            raw = json.loads(dp.read_text(encoding="utf-8"))
            merged.update(dict(raw.get("decisions") or raw))
    t2w_p = OUT / "round5/track_to_windows.json"
    if t2w_p.is_file():
        t2w = json.loads(t2w_p.read_text(encoding="utf-8"))
        for tk, dec in list(merged.items()):
            if tk in t2w:
                for wid in t2w[tk]:
                    merged.setdefault(wid, dec)
    return merged


def select_windows(rows: list[dict], decisions: dict[str, str]) -> list[dict]:
    selected: list[dict] = []
    for r in rows:
        wid = r["window_id"]
        if wid in decisions:
            dec = decisions[wid]
            if dec == "reject":
                continue
            if dec == "distress_pos":
                selected.append({**r, "label": 1, "tier": "A", "role": "human_distress_pos"})
            elif dec == "normal_swim_neg":
                selected.append({**r, "label": 0, "tier": "A", "role": "human_normal_neg"})
            elif dec == "rescuer_neg":
                selected.append({**r, "label": 0, "tier": "A", "role": "human_rescuer_neg"})
            continue
        if not r.get("passed_checks"):
            continue
        if r.get("tier") == "B":
            selected.append({**r, "label": 0, "tier": "B", "role": "verified_context_normal_neg"})
        elif not decisions and r.get("tier") == "B_candidate":
            selected.append({**r, "label": 1, "tier": "B_candidate", "role": "rescue_distress_candidate"})
    selected.sort(key=lambda x: (x["sha256"], x["frames"][0], x["track"], x["window_id"]))
    return selected


def greedy_5fold_balance(group_counts: dict[str, int]) -> dict:
    if len(group_counts) < 5:
        return {"num_groups": len(group_counts), "max_train_group_share": 1.0, "meets_15pct_rule": False}
    folds: list[list[str]] = [[] for _ in range(5)]
    fold_totals = [0] * 5
    for g, cnt in sorted(group_counts.items(), key=lambda kv: (-kv[1], kv[0])):
        i = min(range(5), key=lambda k: fold_totals[k])
        folds[i].append(g)
        fold_totals[i] += cnt
    worst = 0.0
    for i in range(5):
        held = set(folds[i])
        tr = {g: c for g, c in group_counts.items() if g not in held}
        tot = sum(tr.values())
        if tot:
            worst = max(worst, max(tr.values()) / tot)
    return {
        "num_groups": len(group_counts),
        "max_train_group_share": round(worst, 6),
        "meets_15pct_rule": worst <= 0.15,
    }


def encode_video_windows(
    video_path: str,
    sha: str,
    wins: list[dict],
    encoder: Swin3DMultiScaleEncoder | None,
    device: torch.device,
    micro_batch: int = 2,
) -> tuple[dict[str, torch.Tensor], Swin3DMultiScaleEncoder | None]:
    """Return dict window_id -> (2048,) float32 CPU tensor, using resumable per-video cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cache_p = CACHE / f"{sha[:16]}.pt"
    cached: dict[str, torch.Tensor] = {}
    if cache_p.is_file():
        cached = torch.load(cache_p, map_location="cpu", weights_only=False)
    missing = [w for w in wins if w["window_id"] not in cached]
    if not missing:
        return cached, encoder

    if encoder is None:
        encoder = Swin3DMultiScaleEncoder().to(device).eval()

    # Decode only needed frame indices sequentially
    needed = sorted({int(fi) for w in missing for fi in w["frames"]})
    cap = cv2.VideoCapture(video_path)
    decoded: dict[int, np.ndarray] = {}
    try:
        last = -1
        for fi in needed:
            if last < 0 or fi - last > 60:
                cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            else:
                for _ in range(last + 1, fi):
                    cap.grab()
            ok, frame = cap.read()
            if ok and frame is not None:
                decoded[fi] = frame
            last = fi
    finally:
        cap.release()

    # Build crops per window and encode in micro-batches of 2
    batch_sw22: list[np.ndarray] = []
    batch_sw16: list[np.ndarray] = []
    batch_r222: list[np.ndarray] = []
    batch_ids: list[str] = []

    def _flush() -> None:
        if not batch_ids:
            return
        with torch.no_grad():
            feats = encoder.encode_batch(batch_sw22, batch_sw16, batch_r222, device).detach().cpu().float()
        for wid, fvec in zip(batch_ids, feats, strict=True):
            cached[wid] = fvec
        batch_sw22.clear()
        batch_sw16.clear()
        batch_r222.clear()
        batch_ids.clear()

    for w in missing:
        if not all(int(fi) in decoded for fi in w["frames"]):
            continue
        c22, c16, cr2 = [], [], []
        for fi, box in zip(w["frames"], w["boxes"], strict=True):
            fr = decoded[int(fi)]
            c22.append(crop_square_rgb(fr, box, scale=2.2, out_size=160))
            c16.append(crop_square_rgb(fr, box, scale=1.65, out_size=112))
            cr2.append(crop_square_rgb(fr, box, scale=2.2, out_size=112))
        batch_sw22.append(np.stack(c22))
        batch_sw16.append(np.stack(c16))
        batch_r222.append(np.stack(cr2))
        batch_ids.append(w["window_id"])
        if len(batch_ids) >= micro_batch:
            _flush()
    _flush()

    torch.save(cached, cache_p)
    return cached, encoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--decisions",
        type=Path,
        nargs="*",
        default=[],
        help="Optional one or more decisions JSON files (e.g. decisions_r1.json decisions_r2.json)",
    )
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()

    screened = list(read_jsonl(OUT / "screened_windows.jsonl"))
    seen_wids = {r["window_id"] for r in screened}
    for extra_path in (
        OUT / "round2/mined_windows.jsonl",
        OUT / "round3/civilian_windows.jsonl",
        OUT / "round4/mined_candidates.jsonl",
        OUT / "round5/historical_windows.jsonl",
        OUT / "round6_user/human_keyframe_windows.jsonl",
        OUT / "round7_user/human_keyframe_windows.jsonl",
        OUT / "round8_user/human_keyframe_windows.jsonl",
    ):
        if extra_path.is_file():
            for r in read_jsonl(extra_path):
                if r["window_id"] not in seen_wids:
                    seen_wids.add(r["window_id"])
                    screened.append(r)
    decisions = load_decision_map(args.decisions or [])
    selected = select_windows(screened, decisions)
    if not selected:
        raise RuntimeError("No windows selected after screening/decisions.")

    blocked = load_blocked_groups()
    diag_shas = {r["video_sha256"] for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}

    # Hard leakage checks
    for w in selected:
        if w["sha256"] in diag_shas:
            raise ValueError(f"Diagnostic regression SHA leaked: {w['sha256']}")
        if identity(w["canonical_group"]) in blocked:
            raise ValueError(f"Blocked group leaked: {w['canonical_group']}")

    # 1. Load exact 32-d motion tensors from pretraining .pt caches
    pt_cache_mem: dict[str, dict] = {}
    motion_by_wid: dict[str, torch.Tensor] = {}
    for w in selected:
        pr = w["pt_cache"]
        if pr not in pt_cache_mem:
            pt_cache_mem[pr] = torch.load(ROOT / pr, map_location="cpu", weights_only=False)
        td = pt_cache_mem[pr]
        raw_w = td["windows"][w["win_idx_in_pt"]]
        x_t = raw_w["x"].detach().cpu().float()
        if tuple(x_t.shape) == (16, 32) and torch.isfinite(x_t).all():
            motion_by_wid[w["window_id"]] = x_t

    # 2. Group selected windows by video SHA and encode 2048-d Swin3D+R2Plus1D features
    by_vid: dict[str, list[dict]] = defaultdict(list)
    for w in selected:
        if w["window_id"] in motion_by_wid:
            by_vid[w["sha256"]].append(w)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    encoder: Swin3DMultiScaleEncoder | None = None
    sem_by_wid: dict[str, torch.Tensor] = {}
    total_vids = len(by_vid)
    for vi, (sha, wins) in enumerate(sorted(by_vid.items()), start=1):
        vp = wins[0]["video_path"]
        cached, encoder = encode_video_windows(vp, sha, wins, encoder, device, micro_batch=args.micro_batch)
        for w in wins:
            wid = w["window_id"]
            if wid in cached and torch.isfinite(cached[wid]).all():
                sem_by_wid[wid] = cached[wid]
        label_name = wins[0].get("stem") or wins[0].get("title") or sha[:8]
        print(f"[{vi}/{total_vids}] encoded {label_name}: {sum(1 for w in wins if w['window_id'] in sem_by_wid)}/{len(wins)} windows", flush=True)

    # 3. Keep strictly 1:1 aligned intersection
    aligned = [w for w in selected if w["window_id"] in motion_by_wid and w["window_id"] in sem_by_wid]
    if not aligned:
        raise RuntimeError("No aligned dual-branch windows produced.")

    x_motion = torch.stack([motion_by_wid[w["window_id"]] for w in aligned])  # (N, 16, 32)
    x_sem = torch.stack([sem_by_wid[w["window_id"]] for w in aligned])        # (N, 2048)
    n = len(aligned)
    y = torch.tensor([int(w["label"]) for w in aligned], dtype=torch.long)
    mask = torch.ones((n, 16), dtype=torch.bool)
    frames_lbl = y[:, None].expand(n, 16).clone()
    lengths = torch.full((n,), 16, dtype=torch.long)
    groups = [w["canonical_group"] for w in aligned]
    views = [w["view"] for w in aligned]
    tiers = [w["tier"] for w in aligned]
    roles = [w["role"] for w in aligned]
    source_shas = [w["sha256"] for w in aligned]
    window_ids = [w["window_id"] for w in aligned]

    tcn_payload = {
        "schema_version": "1.0",
        "x": x_motion,
        "mask": mask,
        "frames": frames_lbl,
        "y": y,
        "lengths": lengths,
        "groups": groups,
        "views": views,
        "tiers": tiers,
        "roles": roles,
        "source_shas": source_shas,
        "window_ids": window_ids,
        "blind": False,
    }
    sem_payload = {
        "schema_version": "1.0",
        "X": x_sem,
        "X_sw22": x_sem[:, :768],
        "X_sw16": x_sem[:, 768:1536],
        "X_r222": x_sem[:, 1536:],
        "y": y,
        "groups": groups,
        "views": views,
        "tiers": tiers,
        "roles": roles,
        "source_shas": source_shas,
        "window_ids": window_ids,
        "blind": False,
    }
    torch.save(tcn_payload, OUT / "tcn_motion_dataset.pt")
    torch.save(sem_payload, OUT / "semantic_video_2048d.pt")

    by_vty = Counter(f"{v}:{t}:y{int(l)}" for v, t, l in zip(views, tiers, y.tolist()))
    grp_cnt = Counter(groups)
    non_mob_grp = {g: c for g, c in grp_cnt.items() if g != "mobdrone:official_training"}
    summary = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "decisions_files": [str(p) for p in (args.decisions or [])],
        "aligned_windows": n,
        "unique_frames_upper_bound": n * 16,
        "unique_videos": len(set(source_shas)),
        "unique_groups": len(grp_cnt),
        "positive_windows": int((y == 1).sum().item()),
        "negative_windows": int((y == 0).sum().item()),
        "by_view_tier_label": dict(sorted(by_vty.items())),
        "by_role": dict(sorted(Counter(roles).items())),
        "r6_user_drowning_windows": sum(1 for g in groups if str(g).startswith("user_drowning:")),
        "r7_user_batch_windows": sum(1 for g in groups if str(g).startswith("user_batch_r7:")),
        "r8_user_normal_windows": sum(1 for g in groups if str(g).startswith("user_normal_r8:")),
        "tcn_shape": list(x_motion.shape),
        "semantic_shape": list(x_sem.shape),
        "five_fold_balance_non_mobdrone": greedy_5fold_balance(non_mob_grp),
        "blocked_overlap": 0,
        "regression_overlap": 0,
        "training_authorized": False,
        "blind": False,
    }
    (OUT / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
