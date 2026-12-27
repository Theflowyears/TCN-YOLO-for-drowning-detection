"""Triage the 33 unreviewed public-domain DVIDS videos into disjoint train vs blind-test candidates."""
import argparse
import base64
from hashlib import file_digest
import html
import json
from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from scripts.historical_holdouts import protection

TRAIN_CANDIDATES = frozenset({
    "488294", "644728", "743305", "757220", "964171", "1003548", "844232",
    "951228", "323067", "919996", "935730", "675882", "951049", "285249",
    "409592", "968128", "974586",
})
BLIND_CANDIDATES = frozenset({
    "313385", "967622", "700970", "693051", "460426", "472168", "1022427",
    "1026891", "1032021", "143020", "147367", "297614", "525732", "601191",
    "760646", "909354",
})
assert not (TRAIN_CANDIDATES & BLIND_CANDIDATES), "candidate buckets must be disjoint"


def assign_bucket(video_id: str) -> str:
    if video_id in TRAIN_CANDIDATES:
        return "train_candidate"
    if video_id in BLIND_CANDIDATES:
        return "blind_test_candidate"
    raise ValueError(f"unexpected unbucketed DVIDS video id: {video_id}")


def encode_thumb(frame, width: int = 320) -> str:
    h, w = frame.shape[:2]
    scaled = cv2.resize(frame, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", scaled, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        raise ValueError("JPEG encoder unavailable")
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode("ascii")


def inspect_video(entry: dict, detector=None, *, device: str = "cuda:0", thumb_count: int = 6, max_det_samples: int = 120):
    path = Path(entry["path"])
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("rb") as f:
        digest = file_digest(f, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"sha256 mismatch for {path}")
    cap = cv2.VideoCapture(str(path))
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not cap.isOpened() or fps <= 0 or total < 1:
            raise ValueError(f"unreadable video {path}")
        thumb_ids = sorted({min(total - 1, round(i * (total - 1) / max(1, thumb_count - 1))) for i in range(thumb_count)})
        step = max(1, round(fps), total // max_det_samples)
        det_ids = list(range(0, total, step))
        wanted = set(thumb_ids) | (set(det_ids) if detector is not None else set())
        thumbs, det_frames, det_times = [], [], []
        for idx in range(max(wanted) + 1):
            if not cap.grab():
                break
            if idx not in wanted:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            if idx in thumb_ids:
                thumbs.append(dict(frame=idx, time_sec=round(idx / fps, 1), data_uri=encode_thumb(frame)))
            if detector is not None and idx in det_ids:
                det_frames.append(frame)
                det_times.append(round(idx / fps, 1))
    finally:
        cap.release()
    hit_times, max_conf = [], 0.0
    if detector is not None and det_frames:
        for i in range(0, len(det_frames), 8):
            results = detector.predict(det_frames[i:i + 8], conf=0.25, imgsz=640, device=device, verbose=False)
            for t_sec, res in zip(det_times[i:i + 8], results, strict=True):
                if res.boxes is not None and len(res.boxes):
                    c = float(res.boxes.conf.max().item())
                    max_conf = max(max_conf, c)
                    hit_times.append(t_sec)
    stem = path.stem
    return dict(
        video_id=stem,
        bucket=assign_bucket(stem),
        path=str(path),
        sha256=digest,
        group=f"dvids:{stem}",
        source=entry["source"],
        rights=entry["rights"],
        fps=round(fps, 3),
        frame_count=total,
        duration_sec=round(total / fps, 1),
        resolution=f"{width}x{height}",
        sampled_frames=len(det_times),
        hit_frames=len(hit_times),
        max_conf=round(max_conf, 3),
        hit_times_sec=hit_times[:24],
        reviewed=False,
        auto_proposal=True,
    ), thumbs


def render_html(records: list[tuple[dict, list[dict]]]) -> str:
    cards = []
    for row, thumbs in records:
        slug = row["source"].rstrip("/").split("/")[-1].replace("-", " ")
        hits = ", ".join(f"{t}s" for t in row["hit_times_sec"][:12]) or "none detected (sparse 1fps)"
        imgs = "".join(
            f'<figure><img src="{t["data_uri"]}" loading="lazy"><figcaption>{t["time_sec"]}s (#{t["frame"]})</figcaption></figure>'
            for t in thumbs
        )
        cards.append(
            f'<section class="card" data-bucket="{row["bucket"]}">'
            f'<header><span class="badge {row["bucket"]}">{row["bucket"]}</span> '
            f'<strong>DVIDS {html.escape(row["video_id"])}</strong> — {html.escape(slug)} '
            f'<a href="{html.escape(row["source"])}" target="_blank" rel="noreferrer">source</a></header>'
            f'<p class="meta">{row["resolution"]} · {row["fps"]} fps · {row["duration_sec"]}s ({row["frame_count"]}f) '
            f'· person hits: {row["hit_frames"]}/{row["sampled_frames"]} (max conf {row["max_conf"]}) · reviewed={row["reviewed"]}</p>'
            f'<p class="hits">Sampled hits: {html.escape(hits)}</p>'
            f'<div class="grid">{imgs}</div></section>'
        )
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<title>Local DVIDS 33-Video Triage</title>"
        "<style>body{font-family:system-ui,sans-serif;margin:20px;background:#0f172a;color:#e2e8f0}"
        ".bar{display:flex;gap:8px;margin-bottom:16px;align-items:center}button{padding:6px 12px;cursor:pointer}"
        ".card{background:#1e293b;border-radius:8px;padding:12px;margin-bottom:14px}"
        ".badge{padding:2px 8px;border-radius:4px;font-size:12px;font-weight:600}"
        ".train_candidate{background:#0284c7;color:#fff}.blind_test_candidate{background:#b45309;color:#fff}"
        ".meta,.hits{font-size:13px;color:#cbd5e1;margin:6px 0}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:8px}"
        "figure{margin:0}img{width:100%;border-radius:4px;display:block}figcaption{font-size:11px;color:#94a3b8;margin-top:2px}"
        "a{color:#38bdf8}</style></head><body>"
        "<h1>Local DVIDS 33-Video Triage (reviewed=false · auto proposal only)</h1>"
        "<div class='bar'><button onclick=\"f('all')\">All (33)</button>"
        "<button onclick=\"f('train_candidate')\">train_candidate (17)</button>"
        "<button onclick=\"f('blind_test_candidate')\">blind_test_candidate (16)</button></div>"
        + "".join(cards)
        + "<script>function f(b){for(const c of document.querySelectorAll('.card'))c.style.display=(b==='all'||c.dataset.bucket===b)?'':'none';}</script>"
        "</body></html>"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--history", type=Path, default=ROOT / "outputs/experiments/rescue_v2_1212/history_1214.json")
    p.add_argument("--detector", type=Path, default=ROOT / "outputs/experiments/rescue_v2_1212/balanced/detector/weights/best.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip-detector", action="store_true")
    p.add_argument("--out", type=Path, default=ROOT / "outputs/experiments/joint_1215/dvids_triage")
    args = p.parse_args()
    history = json.loads(args.history.read_text(encoding="utf-8"))
    entries = [row for row in history["inventory"] if row.get("status") == "requires_session_and_role_review"]
    hist = protection(ROOT / "outputs/joint", [dict(group=f"dvids:{Path(e['path']).stem}", path=e["path"], sha256=e["sha256"]) for e in entries])
    if hist["missing"] or hist["excluded"]:
        raise ValueError(f"historical holdout overlap or missing files: {hist}")
    detector = None
    if not args.skip_detector:
        from ultralytics import YOLO
        detector = YOLO(str(args.detector))
    args.out.mkdir(parents=True, exist_ok=True)
    rows, bundles = [], []
    for entry in entries:
        row, thumbs = inspect_video(entry, detector=detector, device=args.device)
        rows.append(row)
        bundles.append((row, thumbs))
        print(row["video_id"], row["bucket"], f"{row['duration_sec']}s", f"hits={row['hit_frames']}/{row['sampled_frames']}", flush=True)
    summary = dict(
        total=len(rows),
        train_candidate=sum(r["bucket"] == "train_candidate" for r in rows),
        blind_test_candidate=sum(r["bucket"] == "blind_test_candidate" for r in rows),
        reviewed_count=sum(1 for r in rows if r["reviewed"] is not False),
        rows=rows,
    )
    (args.out / "inventory.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (args.out / "index.html").write_text(render_html(bundles), encoding="utf-8")


if __name__ == "__main__":
    main()
