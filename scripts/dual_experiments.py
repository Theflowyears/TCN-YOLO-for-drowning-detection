"""Rebuild the experiment ledger from immutable records. No model selection."""
import json
from pathlib import Path
from prepare_dual import V,O,read,sha
from dual_infer import digest
from drone_rescue.inference.dual import grid
from dataclasses import asdict


def build():
    r=read(O/'report.json')
    direct=read(O/'direct_parity.json') if (O/'direct_parity.json').exists() else {}
    runs={p.stem:read(p) for p in O.glob('*.run.json')}
    snapshot=read(O/'snapshot.json')
    if sha('configs/cooperative_replay.json')!=snapshot[str(Path('configs/cooperative_replay.json'))]:
        raise ValueError('default changed')
    ledger=[]
    def event(i,parent,variable,goal,value,reason=None):
        ledger.append(dict(id=f'E{i:02}',parent=f'E{parent:02}' if parent is not None else None,
            change=variable,hypothesis=goal,result=value,
            status='blocked' if value is None else 'diagnostic',promoted=False,reason=reason))
    check={}
    for folder in ['diag_calibrated','calibrated_video']:
        from scripts.calibrate_graded import grade,Policy
        x=read(V/folder/'replay.json')
        scores={s:grade(rows,Policy(**x['policy'])) for s,rows in x['traces'].items()}
        if json.loads(json.dumps(scores))!=x['metrics']:
            raise ValueError('historical replay changed')
        check[folder]=scores
    event(0,None,'frozen replay','reproduce old events',check)
    event(1,0,'behavior head only','compare with common support and policy',r['controlled'])
    event(2,1,'retrain T0 under source cap','balanced accuracy >= .75 per view',
          {b:read(O/(b+'_oof.json'))['overall'] for b in ('surface','aerial')},
          'weak labels, both views below target')
    event(3,2,'held-out YOLO trajectories','reduce detection shift',None,'no reviewed OOF detection ledger')
    event(4,0,'independent semantic tracker','detect missed people',r['overall']['semantic_result'])
    event(5,4,'one-to-one assignment','verify matching coverage',r['association'],'no independent match truth')
    event(6,2,'motion only','reach red threshold',r['overall']['motion_result'])
    event(7,6,'add B','improve paired red recall',r['overall']['graded'],'failed absolute targets')
    event(8,7,'disable B','measure B contribution',r['overall']['motion_result'],'same as E06')
    event(9,7,'disable A','internal semantic alerts only',r['overall']['semantic_result'],'same as E04')
    event(10,7,'disable vessel context','measure false alarm delta',r['without_vessel'])
    event(11,7,'hard negatives','reduce yellow errors',None,'unreviewed negatives')
    event(12,2,'32 steps','resolve short history',None,'no evidence that window length is primary')
    event(13,7,'frozen validation','verify parity across 23 clips',direct.get('passed'),
          'no clean B0, no independent development or blind set')
    result=dict(diagnostic_only=True,base='dee2fac',seed=42,registry='snapshot.json',
        snapshot_sha256=sha(O/'snapshot.json'),inference_config_sha256=r['config_sha256'],inputs=r['inputs'],
        training=runs,resources=r['runtime'],grid=[asdict(p) for p in grid()],grid_attempts=0,
        contribution=read(O/'attribution.json'),media=read(O/'media_audit.json'),
        experiments=ledger,files={p.as_posix():sha(p) for p in sorted(Path('scripts').glob('*dual*.py'))})
    (O/'experiments.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print([(row['id'],row['status']) for row in ledger])


if __name__=='__main__':
    build()
