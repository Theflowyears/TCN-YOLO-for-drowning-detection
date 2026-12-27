"""Bundle small, local, frame-aligned samples for the static review workspace."""
import base64
import hashlib
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from drone_rescue.evaluation.video_alerts import AlertSettings, replay_alerts, flag_overlapping_alerts

# Identify samples by source and offset rather than their position in the manifest.
CLIPS = [
    ("coast", "954300", 2661, 60, "海上救援演练", "夏威夷近岸"),
    ("bay", "880935", 3039, 138, "海湾协同救援", "旧金山湾"),
    ("pool", "741392", 1109, 195, "泳池救助训练", "室内泳池"),
    ("craft", "954300", 1031, 300, "水上摩托训练", "夏威夷近岸"),
]
MEDIA = ROOT / "web-ui" / "media"


def encode(frame, width, quality):
    thumb = cv2.resize(frame, (width, width * 9 // 16), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".webp", thumb, [cv2.IMWRITE_WEBP_QUALITY, quality])
    if not ok:
        raise ValueError("WebP encoder unavailable")
    return "data:image/webp;base64," + base64.b64encode(buf).decode("ascii")


def bundle(row, name, focus, settings, hz):
    path = Path(row["video"])
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != row["video_sha256"]:
            raise ValueError(f"Video hash mismatch: {path}")
    if row["source_license"] != "public domain":
        raise ValueError("Review distribution rights first")
    source = cv2.VideoCapture(str(path))
    if not source.isOpened() or not source.set(cv2.CAP_PROP_POS_FRAMES, row["start_frame"]):
        raise ValueError(path)
    stride = round(row["fps"] / hz)
    boxes = {(t, k): b for t, k, b in row["boxes"]}
    tracks = {}
    for t, k, score in row["scores"]:
        tracks.setdefault(t, []).append([int(k), score, boxes[t, k]])
    samples = set(range(0, row["frame_count"], stride)) | tracks.keys()
    frames = []
    try:
        for t in range(row["frame_count"]):
            if not source.grab():
                raise ValueError(f"Early EOF {path} at {t}")
            if t not in samples:
                continue
            ok, frame = source.retrieve()
            if not ok:
                raise ValueError(t)
            if t == focus:
                poster = encode(frame, 320, 78)
            frames.append([t, tracks.get(t, []), encode(frame, 1152, 81)])
    finally:
        source.release()
    data = {k: row[k] for k in ("fps", "split", "start_frame", "frame_count", "source_url",
                                "source_license", "video_sha256")}
    data["frames"] = frames
    data["reference"] = flag_overlapping_alerts(row, replay_alerts(row, settings), settings.cooldown)
    (MEDIA / f"{name}.js").write_text(
        f'window.replays["{name}"]=' + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf8")
    return poster


def main():
    MEDIA.mkdir(exist_ok=True)
    result = json.loads((ROOT / "outputs/joint/coop_verified.json").read_text(encoding="utf8"))
    settings = AlertSettings(threshold=result["threshold"], min_credit=result["min_credit"],
                             cooldown=result["cooldown"])
    catalog = []
    for name, code, offset, focus, title, location in CLIPS:
        row, = [r for rows in result["video_traces"].values() for r in rows
                if f"/video/{code}/" in r["source_url"] and r["start_frame"] == offset]
        poster = bundle(row, name, focus, settings, result["sample_hz"])
        catalog.append(dict(id=name, title=title, location=location, focus=focus, poster=poster,
                            duration=row["frame_count"] / row["fps"], code=code))
    (MEDIA / "index.js").write_text(
        "window.replays={};\nconst clips=" + json.dumps(catalog, ensure_ascii=False) + ";\n"
        + "const replaySettings=" + json.dumps(dict(alertThreshold=settings.threshold,
          minCredit=settings.min_credit, cooldown=settings.cooldown, decay=settings.decay,
          minLength=settings.min_length, resetBelow=settings.reset_below)) + ";\n", encoding="utf8")


if __name__ == "__main__":
    main()
