"""Record COCO joints, using actual decoded 10 Hz timestamps rather than annotations."""
import json
from pathlib import Path
import sys
import cv2
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
from scripts.review_motion_pose import detect
from scripts.cache_person_review import frames
from scripts.run_joint_video import file_sha256, read_manifest


def main():
    out = ROOT / "outputs/joint"
    model = ROOT / "weights/pretrained/yolo11n-pose.onnx"
    manifest = out / "maritime-waterborne-rescue-diagnostic.json"
    traces = json.loads((out / "coop_diagnostic_boxes.json").read_text())
    if file_sha256(model) != "93e2866b0ce678f99b4dd88af0c12e9ea2edf079a361dc2ecbc6226b77ff6408":
        raise ValueError("unexpected model digest")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    sess = ort.InferenceSession(str(model), sess_options=opts, providers=["CPUExecutionProvider"])
    data = dict(manifest=file_sha256(manifest), weights=file_sha256(model), rows=[])
    for i, entry in enumerate(read_manifest(manifest)):
        parent = next(r for r in traces["video_traces"][entry["split"]]
                      if r["video_sha256"] == entry["video_sha256"] and r["start_frame"] == entry["start_frame"])
        indices = {t for t, _, _ in parent["scores"]}
        obs = {}
        for t, image in frames(entry, indices):
            obs[t] = [([float(v) for v in box], joints.tolist()) for box, joints in detect(sess, image)]
        print(i, len(obs), sum(map(len, obs.values())), flush=True)
        data["rows"].append(obs)
    (out / "coop_joints.json").write_text(json.dumps(data))


if __name__ == "__main__":
    main()
