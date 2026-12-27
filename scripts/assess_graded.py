"""Paired event-level evaluation. Cached or previously seen clips are diagnostic only."""
import argparse
from pathlib import Path
import json
import sys
import math
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from drone_rescue.evaluation.bootstrap import paired_grouped_bootstrap
from drone_rescue.evaluation.graded import measure
from drone_rescue.evaluation.video_alerts import interpolate_box
from drone_rescue.tracking.geometry import iou
from drone_rescue.data.manifest import source_group_identity


def event_diagnostics(row,policy):
    """Localize lost evidence at scored observations without guessing about raw detections."""
    matched={level:measure([row],level)['matched_indices'] for level in ('yellow','red')}
    for j,((a,b),target) in enumerate(zip(row['events'],row.get('event_targets',[]),strict=True)):
        obs=[o for o in row['graded']['observations'] if a<=o['frame']<b and o.get('box')
             and iou(o['box'],interpolate_box(target,o['frame']))>=.30]
        verified=[o for o in obs if o.get('verified') is True and o['reason']=='supported']
        strong=[o for o in verified if o['risk']>=policy['confirm']]
        raised=[o for o in verified if policy.get('raised_confirm') is not None
                and o.get('raised') is True and min(o['action'],o['risk'])>=policy['raised_confirm']]
        if j in matched['red']:
            reason='hit'
        elif not obs:
            reason='no_aligned_scored_track'
        elif not any(o['reason'] not in ('unconfirmed','weak_only') for o in obs):
            reason='unstable_track'
        elif not verified:
            reason='no_person_verification'
        elif not strong and not raised:
            reason='confirmed_risk_below_threshold'
        elif not strong:
            reason='insufficient_raised_motion_or_alert_timing'
        else:
            reason='insufficient_persistence_or_alert_timing'
        yield dict(group=row['group'],video_sha256=row['video_sha256'],event_index=j,
                   source_frames=[row['start_frame']+a,row['start_frame']+b],
                   yellow_delay=matched['yellow'].get(j),red_delay=matched['red'].get(j),
                   scored_frames=len({o['frame'] for o in obs}),tracks=len({o['track'] for o in obs}),
                   verified_frames=len({o['frame'] for o in verified}),strong_frames=len({o['frame'] for o in strong}),
                   raised_motion_frames=len({o['frame'] for o in raised}),
                   max_action=max((o['action'] for o in obs),default=None),
                   max_verified_risk=max((o['risk'] for o in verified),default=None),red_outcome=reason)


def aggregate(report, split):
    rows=(report.get("traces") or report["video_traces"])[split]
    index={}
    for r in rows:
        k=(r["video_sha256"],r["start_frame"],r["frame_count"])
        if k in index:
            raise ValueError("duplicate interval")
        index[k]=r
    return index


def compare(a,b,quota,split="test"):
    base,candidate=aggregate(a,split),aggregate(b,split)
    if not base or set(base)!=set(candidate):
        raise ValueError("not the same source intervals")
    groups,delta_groups=[],[]
    hits_a,hits_b=[],[]
    common=[]
    for key,row in base.items():
        new=candidate[key]
        if any(row.get(k)!=new.get(k) for k in ("group","fps","events","event_targets")):
            raise ValueError("different labels or groups")
        group=source_group_identity(row['group'].strip().casefold())
        groups.append(group)
        if not row["events"]:
            continue
        x,y=(measure([r],"red") for r in [row,new])
        delta_groups.extend([group]*len(row["events"]))
        for j in range(len(row["events"])):
            hits_a.append(int(j in x["matched_indices"]))
            hits_b.append(int(j in y["matched_indices"]))
            if hits_a[-1] and hits_b[-1]:
                common.append(y["matched_indices"][j]-x["matched_indices"][j])
    if not hits_a:
        raise ValueError("missing positive events")
    confidence=paired_grouped_bootstrap(hits_b,hits_a,delta_groups)
    def metrics(rows):
        return {k:measure(list(rows.values()),k) for k in ("yellow","red")}
    ref,new=metrics(base),metrics(candidate)
    yellow,red=new["yellow"],new["red"]
    baseline=ref["red"]
    blockers=[]
    if (quota.get('quotas_met') is not True or not b.get('registry_sha256')
            or quota.get('registry_sha256')!=b.get('registry_sha256')
            or a.get('baseline')!=b.get('baseline') or not b.get('baseline')
            or any(quota.get('tasks',{}).get(k,{}).get('baseline')!=v for k,v in b.get('baseline',{}).items())):
        blockers.append("three_data_targets_unverified")
    if any(r.get("diagnostic_only",False) or r.get("reused_source",True) or not r.get("frozen",False)
           for r in (a,b)) or split!="test":
        blockers.append("not_an_independent_blind_test")
    if not all(r.get("lineage_verified") is True for r in (a,b)):
        blockers.append("unverified_training_lineage")
    if len(set(delta_groups))<10 or red["events"]<30 or red["background_seconds"]<18000:
        blockers.append("insufficient_independent_groups_events_or_background")
    if yellow["recall"]<.9:
        blockers.append("yellow_recall")
    if (red["recall"]-baseline["recall"]<.1-1e-9 or confidence["ci_low"]<=0):
        blockers.append("red_recall_gain_not_proven")
    if not red["background_seconds"] or red["false_per_minute"]>baseline["false_per_minute"]:
        blockers.append("false_alert_budget")
    if not common or median(common)>.5:
        blockers.append("paired_delay")
    if any(red.get(k,0)>baseline.get(k,0) for k in ("duplicate","wrong_target")):
        blockers.append("duplicate_or_wrong_target")
    return dict(eligible_for_research_review=not blockers,blockers=blockers,reference=ref,
                candidate=new,red_recall_difference=confidence,recording_groups=len(set(groups)),
                positive_groups=len(set(delta_groups)),
                event_pairs=[dict(reference=x,candidate=y) for k in base for x,y in zip(
                    event_diagnostics(base[k],a['policy']),event_diagnostics(candidate[k],b['policy']),strict=True)],
                median_paired_delay_change=median(common) if common else None,
                zero_false_upper_95_per_hour=(-math.log(.05)*3600/red["background_seconds"]
                    if red["background_seconds"] and not red["false_alerts"] else None))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("base","candidate","quota","out"):
        parser.add_argument("--"+field,required=True,type=Path)
    args=parser.parse_args()
    report=compare(*(json.loads(p.read_text()) for p in (args.base,args.candidate,args.quota)))
    args.out.write_text(json.dumps(report,indent=2))
    print(report["blockers"])
    if report["blockers"]:
        raise SystemExit(2)

