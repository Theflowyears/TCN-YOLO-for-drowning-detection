"""Count quarantined downloads separately from eligible, independently reviewed frames."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from drone_rescue.data.lineage import audit


def inventory(folder):
    result=Counter()
    for path in folder.rglob("*.json"):
        if path.name=="catalog.json":
            continue
        entry=json.loads(path.read_text(encoding="utf-8"))
        source=path.parent/entry["file"]
        if not source.is_file() or source.parent.resolve()!=path.parent.resolve():
            raise ValueError("missing or invalid file")
        with source.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=entry["sha256"]:
                raise ValueError(f"changed candidate {path}")
        result[path.relative_to(folder).parts[0]]+=1
    return dict(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frames",type=Path,help="signed-off frame manifest in JSON lines")
    p.add_argument("--baseline",type=Path,help="frozen counts in JSON")
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    if bool(args.frames)!=bool(args.baseline):
        p.error("provide frames and baseline together")
    if args.frames:
        with args.frames.open(encoding="utf-8") as f:
            report=audit((json.loads(line) for line in f if line.strip()),json.loads(args.baseline.read_text()))
        with args.frames.open('rb') as f:
            report['registry_sha256']=hashlib.file_digest(f,'sha256').hexdigest()
    else:
        report=dict(quotas_met=False,reason="reviewed manifest and frozen three-task baseline not supplied")
    report["quarantined_inventory"]=inventory(ROOT/"data/external/rescue_v2_candidates")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(report,indent=2))
    print(report)
    if not report["quotas_met"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()

