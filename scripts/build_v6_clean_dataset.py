"""Build the zero-poison v6 clean detection dataset (no skpalu, no mined_frames, no underwater dilution)."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection_v6")
    p.add_argument("--v3-train", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection/train.txt")
    p.add_argument("--v5-dir", type=Path, default=ROOT / "outputs/experiments/joint_1216/detection_v5")
    p.add_argument("--max-images-train", type=int, default=450)
    args = p.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    surf_val = [Path(x.strip()).resolve().as_posix() for x in (args.v5_dir / "surface_val.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    aer_val = [Path(x.strip()).resolve().as_posix() for x in (args.v5_dir / "aerial_val.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    forb_hashes = {sha256_file(Path(x)) for x in surf_val + aer_val}
    forb_stems = {Path(x).stem for x in surf_val + aer_val}

    surface_paths: list[str] = []
    aerial_paths: list[str] = []
    images_train_pool: list[str] = []
    counts = Counter()

    for raw in args.v3_train.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        fp = Path(raw)
        if not fp.exists() or "DJI_0804" in fp.name or fp.stem in forb_stems or sha256_file(fp) in forb_hashes:
            continue
        tag = f"{fp.parent.parent.name}/{fp.parent.name}"
        if "mined_frames" in tag:
            continue
        res = fp.resolve().as_posix()
        if tag == "images/train":
            images_train_pool.append(res)
        elif "train_local" in tag or "train_ext" in tag:
            surface_paths.append(res)
            counts[tag] += 1
        else:
            aerial_paths.append(res)
            counts[tag] += 1

    if args.max_images_train and len(images_train_pool) > args.max_images_train:
        step = len(images_train_pool) / args.max_images_train
        picked = [images_train_pool[int(i * step)] for i in range(args.max_images_train)]
    else:
        picked = images_train_pool
    aerial_paths.extend(picked)
    counts["images/train_subsampled"] = len(picked)

    # Add zero-poison verified ext_td2_clean & ext_afo_train from v5
    td2_dir = args.v5_dir / "ext_td2_clean/images"
    if td2_dir.exists():
        for im in sorted(td2_dir.iterdir()):
            if im.suffix.lower() in (".jpg", ".jpeg", ".png"):
                surface_paths.append(im.resolve().as_posix())
                counts["ext_td2_clean"] += 1

    afo_dir = args.v5_dir / "ext_afo_train/images"
    if afo_dir.exists():
        for im in sorted(afo_dir.iterdir()):
            if im.suffix.lower() in (".jpg", ".jpeg", ".png"):
                aerial_paths.append(im.resolve().as_posix())
                counts["ext_afo_train"] += 1

    dual_paths = []
    i = j = 0
    while i < len(surface_paths) or j < len(aerial_paths):
        if i < len(surface_paths):
            dual_paths.append(surface_paths[i])
            i += 1
        if j < len(aerial_paths):
            dual_paths.append(aerial_paths[j])
            j += 1

    val_set = set(surf_val) | set(aer_val)
    assert not (set(dual_paths) & val_set), "Train/val overlap detected!"

    surf_train_txt = args.out / "surface_only_train.txt"
    dual_train_txt = args.out / "dual_clean_train.txt"
    surf_val_txt = args.out / "surface_val.txt"
    aer_val_txt = args.out / "aerial_val.txt"
    surf_train_txt.write_text("\n".join(surface_paths) + "\n", encoding="utf-8")
    dual_train_txt.write_text("\n".join(dual_paths) + "\n", encoding="utf-8")
    surf_val_txt.write_text("\n".join(surf_val) + "\n", encoding="utf-8")
    aer_val_txt.write_text("\n".join(aer_val) + "\n", encoding="utf-8")

    root_pos = args.out.resolve().as_posix()
    specs = {
        "v6_surface_only.yaml": (["Person"], surf_train_txt, surf_val_txt),
        "v6_dual_clean.yaml": (["Person"], dual_train_txt, surf_val_txt),
        "v6_aerial_val.yaml": (["Person"], dual_train_txt, aer_val_txt),
        "v6_reviewer.yaml": (["person"], dual_train_txt, surf_val_txt),
    }
    for name, (names, tr_f, va_f) in specs.items():
        (args.out / name).write_text(
            yaml.safe_dump({
                "path": root_pos,
                "train": tr_f.resolve().as_posix(),
                "val": va_f.resolve().as_posix(),
                "names": names,
            }),
            encoding="utf-8",
        )

    manifest = dict(
        surface_train=len(surface_paths),
        aerial_train=len(aerial_paths),
        dual_train=len(dual_paths),
        surface_val=len(surf_val),
        aerial_val=len(aer_val),
        sources=dict(counts),
        excluded=["skpalu", "mined_frames", "uddd_v2", "ai_drone_duplicate"],
    )
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
