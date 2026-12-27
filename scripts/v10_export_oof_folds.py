"""Export strictly out-of-fold V10 temporal checkpoints for R6-R8 real long-video evaluation.

Reuses exact r1_r8_balanced_splits.json, SEEDS, train_v8_member, save_v8_ensemble,
NormalSwimAnomalyModel.fit_normal_manifold (center_quantile=0.95), and
fit_semantic_l2norm_weighted from scripts/v10_train_and_ablate.py.

Writes:
  outputs/experiments/dual_v10/oof_folds/fold_{k}/
    - motion_tcn_surface.pth
    - motion_tcn_aerial.pth
    - normality.pth
    - semantic.pth
    - fold_meta.json

Skips any fold whose 5 output files already exist.
Does NOT modify configs/dual_v2.json, default weights, or prior dual_v2..v9 outputs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import gc
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT), str(ROOT / "scripts")]

from drone_rescue.temporal.normality import NormalSwimAnomalyModel, load_normality_checkpoint, save_normality_checkpoint
from drone_rescue.temporal.tcn import MotionEnsemble, load_tcn_checkpoint
from drone_rescue.temporal.video_clip import VIDEO_CLIP_DIM, VIDEO_CLIP_PROFILE, VIDEO_CLIP_WINDOW
from drone_rescue.training.group_balance import compute_group_weights
from scripts.historical_holdouts import protection
from scripts.train_video_clip_head import load_blocked_groups
from scripts.v4_train_and_eval_cross_verify import (
    CAT,
    SUP,
    build_purified_normal_manifold,
    read_jsonl,
)
from scripts.v5_ssl_pretrain_and_ensemble import SEEDS
from scripts.v8_multi_water_retrain import (
    fit_semantic_l2norm_weighted,
    save_v8_ensemble,
    train_v8_member,
)

OUT_ROOT = ROOT / "outputs/experiments/dual_v10/oof_folds"
FOLD_FILES = (
    "motion_tcn_surface.pth",
    "motion_tcn_aerial.pth",
    "normality.pth",
    "semantic.pth",
    "fold_meta.json",
)


def main() -> None:
    t0 = time.monotonic()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    tcn_data = torch.load(SUP / "tcn_motion_dataset.pt", map_location="cpu", weights_only=False)
    sem_data = torch.load(SUP / "semantic_video_2048d.pt", map_location="cpu", weights_only=False)
    splits = json.loads((SUP / "r1_r8_balanced_splits.json").read_text(encoding="utf-8"))

    prot = protection(ROOT / "outputs/joint", [])["blocked"]
    prot_groups = set(load_blocked_groups()) | set(prot["group"])
    diag_shas = {r["video_sha256"].lower() for r in read_jsonl(CAT / "val_video_diagnostic.jsonl") if r.get("video_sha256")}
    prot_shas = {h.lower() for h in prot["hash"]} | diag_shas
    manifold = build_purified_normal_manifold(tcn_data, prot_groups, prot_shas)

    x_all = tcn_data["x"].float()
    m_all = tcn_data["mask"].bool()
    y_all = tcn_data["y"].long()
    f_all = tcn_data["frames"].long()
    x_sem_all = sem_data["X"].float().numpy()
    groups_all = [str(g) for g in tcn_data["groups"]]
    y_np = y_all.numpy()
    n = len(y_np)

    sel_idx = np.array(sorted(int(i) for i in splits["selected_indices"]), dtype=np.int64)
    fold_of_group = splits["fold_of_group"]
    folds = np.array([int(fold_of_group[g]) for g in groups_all], dtype=np.int64)

    for k in range(5):
        fold_dir = OUT_ROOT / f"fold_{k}"
        if all((fold_dir / fname).is_file() for fname in FOLD_FILES):
            print(f"[skip] fold_{k} already exported at {fold_dir}", flush=True)
            continue

        fold_dir.mkdir(parents=True, exist_ok=True)
        fk_t0 = time.monotonic()

        va_idx = np.where(folds == k)[0]
        tr_idx = np.array([i for i in sel_idx if folds[i] != k], dtype=np.int64)
        va_groups = sorted({groups_all[i] for i in va_idx})
        tr_groups = sorted({groups_all[i] for i in tr_idx})

        # Strict OOF zero-leakage assertions
        assert set(va_groups).isdisjoint(tr_groups), f"Fold {k} va/tr group overlap!"
        assert set(tr_groups).isdisjoint(prot_groups), f"Fold {k} protected group leaked into train!"

        man_keep = [i for i, g in enumerate(manifold["groups"]) if g not in set(va_groups)]
        man_groups = sorted({manifold["groups"][i] for i in man_keep})
        assert set(va_groups).isdisjoint(man_groups), f"Fold {k} va group leaked into normality manifold!"

        tr_sw_np = np.array(
            compute_group_weights([groups_all[i] for i in tr_idx], mode="inv_sqrt", max_weight=4.0),
            dtype=np.float32,
        )
        tr_sw = torch.from_numpy(tr_sw_np)

        # 1. 3-seed Motion TCN ensemble (surface + aerial)
        members = [
            train_v8_member(
                x_all[tr_idx], m_all[tr_idx], y_all[tr_idx], f_all[tr_idx], tr_sw,
                hidden_dim=64, layers=3, dilations=(1, 2, 4), ssl_ckpt=None, seed=sd + k, device=device,
            )
            for sd in SEEDS
        ]
        surf_p = fold_dir / "motion_tcn_surface.pth"
        aer_p = fold_dir / "motion_tcn_aerial.pth"
        save_v8_ensemble(members, surf_p, branch="surface", hidden_dim=64, layers=3, dilations=(1, 2, 4), all_groups=tr_groups, ssl_sha="")
        save_v8_ensemble(members, aer_p, branch="aerial", hidden_dim=64, layers=3, dilations=(1, 2, 4), all_groups=tr_groups, ssl_sha="")

        # 2. NormalSwimAnomalyModel (center_quantile=0.95)
        norm_mod = NormalSwimAnomalyModel(feature_dim=32, hidden_dim=64, latent_dim=16, dilations=(1, 2))
        norm_stats = norm_mod.fit_normal_manifold(
            manifold["x"][man_keep], epochs=40, batch_size=64, lr=2e-3,
            seed=42 + k, device=device, center_quantile=0.95,
        )
        norm_p = fold_dir / "normality.pth"
        save_normality_checkpoint(
            norm_mod,
            norm_p,
            meta={
                "fold": k,
                "num_windows": len(man_keep),
                "center_quantile": 0.95,
                "fit_stats": norm_stats,
                "training_groups": man_groups,
                "val_groups_excluded": va_groups,
                "diagnostic_only": True,
            },
        )

        # 3. L2-norm weighted Semantic head (same dict schema as semantic_v10.pth)
        sem_mod = fit_semantic_l2norm_weighted(x_sem_all[tr_idx], y_np[tr_idx], tr_sw_np)
        sem_p = fold_dir / "semantic.pth"
        torch.save({
            "state_dict": {kk: vv.detach().cpu() for kk, vv in sem_mod.state_dict().items()},
            "feature_profile": VIDEO_CLIP_PROFILE,
            "feature_dim": VIDEO_CLIP_DIM,
            "window": VIDEO_CLIP_WINDOW,
            "min_length": 3,
            "dilations": (1,),
            "motion_transform": VIDEO_CLIP_PROFILE,
            "temperature": 1.0,
            "branch": "surface",
            "ensemble_size": 1,
            "member_sha256": [],
            "training_groups": tr_groups,
            "fold": k,
            "diagnostic_only": True,
        }, sem_p)

        meta = {
            "schema_version": "dual_v10_oof_fold_v1",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "fold": k,
            "device": str(device),
            "train_count": int(len(tr_idx)),
            "train_pos": int((y_np[tr_idx] == 1).sum()),
            "train_neg": int((y_np[tr_idx] == 0).sum()),
            "val_count": int(len(va_idx)),
            "normality_count": int(len(man_keep)),
            "seeds": [int(sd + k) for sd in SEEDS],
            "train_groups": tr_groups,
            "val_groups": va_groups,
            "normality_groups_count": len(man_groups),
            "runtime_seconds": round(time.monotonic() - fk_t0, 2),
        }
        (fold_dir / "fold_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")

        if k == 0:
            chk_tcn, _ = load_tcn_checkpoint(surf_p, device="cpu")
            assert isinstance(chk_tcn, MotionEnsemble) and len(chk_tcn.members) == 3
            chk_aer, _ = load_tcn_checkpoint(aer_p, device="cpu")
            assert isinstance(chk_aer, MotionEnsemble) and len(chk_aer.members) == 3
            chk_norm, _ = load_normality_checkpoint(norm_p, device="cpu")
            assert chk_norm is not None
            chk_sem = torch.load(sem_p, map_location="cpu", weights_only=False)
            assert chk_sem["feature_dim"] == VIDEO_CLIP_DIM and chk_sem["training_groups"] == tr_groups
            del chk_tcn, chk_aer, chk_norm, chk_sem
            print("  [verify] fold_0 CPU round-trip checkpoint loading OK", flush=True)

        del members, norm_mod, sem_mod
        gc.collect()
        if str(device).startswith("cuda"):
            torch.cuda.empty_cache()

        print(
            f"[done] fold_{k}: tr={len(tr_idx)} (pos={meta['train_pos']}, neg={meta['train_neg']}) "
            f"va_groups={len(va_groups)} norm={len(man_keep)} in {meta['runtime_seconds']}s",
            flush=True,
        )

    print(f"All 5 OOF folds ready at {OUT_ROOT} (total {time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
