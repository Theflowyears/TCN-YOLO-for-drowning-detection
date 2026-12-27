"""Strict source-level separation and unique-frame accounting for new research runs."""
from collections import Counter
import re
from drone_rescue.data.manifest import source_group_identity

TASKS=("detector","supervised","self_supervised")


def audit(rows, baseline):
    """Rows represent source frames, not crops or temporal-window observations."""
    if set(baseline)!=set(TASKS) or any(type(n) is not int or n<1 for n in baseline.values()):
        raise ValueError("three positive integer baselines required")
    counted={k:set() for k in TASKS}
    ownership={}
    exclusions=Counter()
    seen_roles={}
    for i,row in enumerate(rows):
        digest=row["source_sha256"].lower()
        frame=row["frame"]
        group=source_group_identity(row["group"].strip().casefold())
        split=row["split"]
        task=row["task"]
        if (not re.fullmatch("[0-9a-f]{64}",digest) or not group or type(frame) is not int or frame<0
                or task not in TASKS or split not in ("train","val","test","regression")):
            raise ValueError(f"malformed source at {i}")
        identities=[("group",group),("source",digest)]
        for name in ("parent_sha256","duplicate_cluster","session_id","actor_session"):
            if row.get(name):
                identities.append(("source" if name=="parent_sha256" else name,str(row[name]).strip().casefold()))
        parent=row.get('parent_sha256')
        if parent and not re.fullmatch('[0-9a-f]{64}',parent.lower()):
            raise ValueError('malformed parent hash')
        for identity in identities:
            if not identity[1]:
                raise ValueError('empty identity')
            if ownership.setdefault(identity,split)!=split:
                raise ValueError(f"source crosses partitions at {i}: {identity}")
        if split!="train":
            exclusions[split]+=1
            continue
        if str(row.get('publisher_split','train')).strip().lower() not in ('train','training') or row.get('seen_in_evaluation'):
            raise ValueError(f"held-out data in training at {i}")
        if row.get("license_ok") is not True or not str(row.get("license") or "").strip():
            exclusions["rights"]+=1
            continue
        if row.get("reviewed") is not True or row.get("valid") is not True:
            exclusions["unreviewed"]+=1
            continue
        # Derived assets can link partitions but never supply additional original frames.
        if parent or row.get('crop') or row.get('augmented') or row.get("synthetic") or row.get("padding") or row.get("interpolated"):
            exclusions["derived"]+=1
            continue
        if task=="detector":
            if row.get('annotated') is not True and row.get('verified_empty') is not True:
                exclusions["unlabeled_image"]+=1
                continue
        else:
            if row.get("view") not in ("surface","aerial") or row.get("in_sequence") is not True:
                exclusions["invalid_sequence"]+=1
                continue
            if task=="supervised":
                if (type(row.get('label')) is not int or row['label'] not in (0,1)
                        or str(row.get('role') or '').strip().lower() in ('unknown','proxy_float','weak_swim_control','')
                        or row.get('track') is None or not str(row['track']).strip()):
                    exclusions["unknown_role"]+=1
                    continue
                target=(digest,frame,row["track"])
                if seen_roles.setdefault(target,row["label"])!=row["label"]:
                    raise ValueError("contradictory labels on one target")
        key=(digest,frame)
        if key in counted[task]:
            exclusions["repeated_frame"]+=1
        counted[task].add(key)
    shared=counted["supervised"] & counted["self_supervised"]
    # Keep the more informative assignment when both training stages used a frame.
    counted["self_supervised"]-=shared
    counts={k:dict(baseline=baseline[k],total=len(v),target=3*baseline[k],
                   missing=max(0,3*baseline[k]-len(v))) for k,v in counted.items()}
    return dict(tasks=counts,excluded=dict(exclusions),overlap=len(shared),
                quotas_met=all(t["missing"]==0 for t in counts.values()))



def verify_run(config, registry_path, evaluation, weights, manifest_sha256):
    """Check a frozen sign-off against actual artifacts, not a boolean supplied at replay time."""
    import hashlib
    import json

    with registry_path.open('rb') as source:
        registry_hash=hashlib.file_digest(source,'sha256').hexdigest()
    spec=config['lineage']
    if (spec.get('reviewed') is not True or spec.get('registry_sha256')!=registry_hash
            or config['manifest_sha256']!=manifest_sha256
            or set(spec.get('weights',{}))!=set(weights)):
        raise ValueError('unreviewed or mismatched registry, evaluation manifest or weight inventory')
    registered=set()
    with registry_path.open(encoding='utf-8-sig') as source:
        def records():
            for line in source:
                if not line.strip():
                    continue
                r=json.loads(line)
                registered.add((r['split'],source_group_identity(r['group'].strip().casefold()),r['source_sha256'].lower()))
                yield r
        result=audit(records(),spec['baseline'])
    if result['overlap'] or any(k not in ('val','test','regression','repeated_frame') for k in result['excluded']):
        raise ValueError('unresolved training rows or repeated temporal allocations')
    if not all(result['tasks'][task]['total']>=spec['baseline'][task] for task in TASKS):
        raise ValueError('training register does not cover baseline')
    for name,weight in weights.items():
        row=spec['weights'][name]
        if config[name]['sha256']!=row['sha256']:
            raise ValueError('unregistered checkpoint')
        with weight.open('rb') as f:
            if hashlib.file_digest(f,'sha256').hexdigest()!=row['sha256']:
                raise ValueError('changed checkpoint')
        if name in ('detector','secondary_detector','temporal','aerial_temporal') or row.get('trained_in_project') is True:
            if row.get('registry_sha256')!=registry_hash:
                raise ValueError('checkpoint registry mismatch')
        elif not row.get('public_source'):
            raise ValueError('missing upstream model source')
    for row in evaluation:
        key=(row['split'],source_group_identity(row['group'].strip().casefold()),row['video_sha256'].lower())
        if key not in registered:
            raise ValueError('unregistered evaluation source')
    return registry_hash
