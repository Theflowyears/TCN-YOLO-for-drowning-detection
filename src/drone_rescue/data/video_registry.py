"""视频登记表（Task 21）：显式标签 + 路径键，禁止按文件名猜标签。

旧实现按文件名猜 drowning/normal，静默丢弃无法归类的视频（test.mp4/both2.mp4），
且以裸文件名为键导致不同目录的同名文件互相覆盖。本模块要求：
- `key` 或 `path` 至少一个，且 key 在表内唯一；默认 key = 相对路径去扩展名
  （包含父目录），因此 `caitou/drowning_001` 与 `randhana/drowning_001` 不冲突；
- 标签必须显式给出（drowning/normal 或 1/0），不从文件名推断；
- `validate_coverage` 可列出视频目录里未登记的条目（正式构建默认要求全覆盖）。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
_LABELS = {"drowning": 1, "normal": 0, 1: 1, 0: 0}


@dataclass(frozen=True)
class VideoEntry:
    key: str
    path: Path
    label: int
    split: str
    notes: str = ""


def _relative(path: Path, root: Path | None) -> Path:
    return path.resolve().relative_to(root.resolve()) if root else path


def _normalize_label(value) -> int:
    if isinstance(value, bool):
        raise ValueError("label must be 'drowning'/'normal' or 1/0, not bool")
    try:
        return _LABELS[value]
    except KeyError as exc:
        raise ValueError(f"invalid video label {value!r}; expected drowning/normal or 1/0") from exc


def build_registry(entries, videos_root: Path | None = None) -> dict:
    videos_root = Path(videos_root) if videos_root else None
    videos: list[VideoEntry] = []
    seen_keys: set[str] = set()
    seen_paths: set[Path] = set()
    for index, entry in enumerate(entries):
        raw_path = entry.get("path") or entry.get("video")
        if not raw_path:
            raise ValueError(f"entry {index} has neither 'path' nor 'video'")
        path = Path(raw_path)
        if videos_root is not None and not path.is_absolute():
            path = videos_root / path
        relative = _relative(path, videos_root)
        key = str(entry.get("key") or relative.with_suffix("")).replace("\\", "/")
        if key in seen_keys:
            raise ValueError(f"duplicate video registry key: {key!r}")
        resolved = path.resolve()
        if resolved in seen_paths:
            raise ValueError(f"duplicate video path in registry: {relative}")
        split = entry.get("split")
        if split not in {"train", "val", "test"}:
            raise ValueError(f"invalid split {split!r} for video {key}; expected train/val/test")
        videos.append(
            VideoEntry(
                key=key,
                path=path,
                label=_normalize_label(entry.get("label")),
                split=str(split),
                notes=str(entry.get("notes", "")),
            )
        )
        seen_keys.add(key)
        seen_paths.add(resolved)
    return {
        "videos": [
            {
                "key": item.key,
                "path": str(_relative(item.path, videos_root)),
                "label": item.label,
                "split": item.split,
                "notes": item.notes,
            }
            for item in videos
        ],
        "count": len(videos),
        "label_counts": {
            "drowning": sum(1 for item in videos if item.label == 1),
            "normal": sum(1 for item in videos if item.label == 0),
        },
    }


def discover_videos(videos_root: Path) -> list[Path]:
    return sorted(
        path for path in Path(videos_root).rglob("*") if path.suffix.lower() in VIDEO_SUFFIXES
    )


def validate_coverage(videos_root: Path, registry: dict | list) -> None:
    """登记表未覆盖的视频必须显式列出，不能静默丢弃。"""
    videos_root = Path(videos_root)
    registered = {
        (videos_root / item["path"]).resolve()
        if isinstance(item, dict)
        else item.path.resolve()
        for item in (registry["videos"] if isinstance(registry, dict) else registry)
    }
    missing = [
        str(path.relative_to(videos_root))
        for path in discover_videos(videos_root)
        if path.resolve() not in registered
    ]
    if missing:
        raise ValueError(
            "videos missing from registry (assign an explicit label/split): "
            + ", ".join(missing)
        )


def save_registry(registry: dict, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(
        json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_registry(path: Path, videos_root: Path | None = None) -> list[VideoEntry]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = []
    for item in payload["videos"]:
        path_value = Path(item["path"])
        if videos_root is not None and not path_value.is_absolute():
            path_value = Path(videos_root) / path_value
        entries.append(
            VideoEntry(
                key=item["key"],
                path=path_value,
                label=int(item["label"]),
                split=item["split"],
                notes=item.get("notes", ""),
            )
        )
    return entries
