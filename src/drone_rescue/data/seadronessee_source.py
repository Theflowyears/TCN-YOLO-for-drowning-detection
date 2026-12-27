"""SeaDronesSee HF 镜像的许可闸门与文件配对。

镜像是官方站（share.e-ucm.es，本机 TLS 握手失败）的唯一可达替代，因此许可必须
先于下载被硬校验：CC0 之外一律拒绝。
"""
from __future__ import annotations

from pathlib import Path

REPO = "dronefreak/SeaDronesSee"
API = f"https://huggingface.co/api/datasets/{REPO}"
# resolve（而非 raw）：raw 只回 git blob，LFS 跟踪的 jpg 会变成 130 字节指针文本。
RAW = f"https://huggingface.co/datasets/{REPO}/resolve/main"
PROXY = "http://127.0.0.1:7897"
ALLOWED_LICENSES = {"cc0-1.0", "cc-by-4.0", "cc-by-3.0"}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
CONFIG_PATH = "data/data.yaml"


def plan_config_paths(tree: list[dict], config_path: str = CONFIG_PATH) -> list[str]:
    """镜像类表（Ruling-7）：建端要用 read_swimmer_class 从源头解析 swimmer 类别 id。

    只在树里存在时才列入下载 —— 路径不存在却硬拉会把 404 记进 failed，
    击穿下载完整性闸门；存在与否以树为准，不做本地假设。
    """
    known = {entry["path"] for entry in tree if "path" in entry}
    return [config_path] if config_path in known else []


def check_license(dataset: dict) -> str:
    license_id = str((dataset.get("cardData") or {}).get("license", ""))
    if license_id not in ALLOWED_LICENSES:
        raise ValueError(
            f"refusing to fetch {REPO}: license={license_id!r} not in "
            f"{sorted(ALLOWED_LICENSES)}"
        )
    return license_id


def plan_file_pairs(
    tree: list[dict], shard: str, split: str = "train"
) -> list[tuple[str, str]]:
    prefix = f"data/images/{split}/{shard}/"
    label_dir = f"data/labels/{split}/{shard}"
    known = {entry["path"] for entry in tree if "path" in entry}
    pairs: list[tuple[str, str]] = []
    for path in sorted(p for p in known if p.startswith(prefix)):
        suffix = Path(path).suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            continue
        stem = Path(path).stem
        label = f"{label_dir}/{stem}.txt"
        if label in known:
            pairs.append((path, label))
    return pairs
