"""Attach grade histories to existing verified local replay bundles, without embedding media."""
import argparse
from pathlib import Path
import json
import hashlib
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from drone_rescue.evaluation.graded import Policy, transitions
from build_web_replays import CLIPS,MEDIA


def bundle(path):
    report=json.loads(path.read_text())
    data=dict(policy=report["policy"],config=report["config_sha256"],report_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),clips={})
    for name,code,offset,*_ in CLIPS:
        video=json.loads((MEDIA/f"{name}.js").read_text().split("=",1)[1].strip().removesuffix(";"))
        row,=[r for split in (report.get("traces") or report["video_traces"]).values() for r in split
              if r["start_frame"]==offset and r["video_sha256"]==video["video_sha256"]]
        if row["frame_count"]!=video["frame_count"] or row["fps"]!=video["fps"]:
            raise ValueError("different video timeline")
        g=transitions(row['evidence'],row['fps'],row['frame_count'],Policy(**report['policy']))
        # A newer exporter may annotate duplicate suggestions but cannot change raw history.
        def raw(events):
            return [{k:v for k,v in e.items() if k!='possible_duplicate_of'} for e in events]
        if raw(g['events'])!=raw(row['graded']['events']):
            raise ValueError('frozen decisions differ from current replay')
        data["clips"][name]=dict(sha256=row["video_sha256"],events=g["events"],
            rows=[[o[k] for k in ("frame","track","box","risk","action","level","reason","credit","verified")]
                  for o in g["observations"]])
    return data


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('report',type=Path)
    p.add_argument('--comparison',type=Path)
    p.add_argument('--out',type=Path,default=MEDIA/'graded.js')
    args=p.parse_args()
    data=bundle(args.report)
    if args.comparison:
        data['comparison']=bundle(args.comparison)
    args.out.write_text("window.gradedReplay="+json.dumps(data,separators=(",",":"))+";\n")


if __name__=="__main__":
    main()

