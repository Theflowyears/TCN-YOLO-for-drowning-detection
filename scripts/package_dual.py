"""Create a local research bundle and evidence ledger without touching production."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import torch
from prepare_dual import O,sha,read
from dual_infer import verify,digest

def build(dest):
    cfg=read('configs/dual_v2.json')
    original=read('configs/cooperative_replay.json')
    if shutil.disk_usage('.').free<27*1024**3:
        raise ValueError('disk reserve')
    for branch in ('motion','semantic'):
        verify(cfg,branch)
    report=read(O/'report.json')
    if report['config_sha256']!=sha('configs/dual_v2.json'):
        raise ValueError('configuration changed')
    direct=read(O/'direct_parity.json') if (O/'direct_parity.json').exists() else None
    if direct and direct['config']!=digest(cfg):
        raise ValueError('wrong parity run')
    paths=[Path('configs/dual_v2.json'),Path('configs/cooperative_replay.json'),
           Path('requirements-rescue-cu126.txt'),Path('pyproject.toml')]
    paths.extend(p for name in ('src','scripts','tests') for p in Path(name).rglob('*.py'))
    paths.extend(Path(p) for p in ('web-ui/dual.html','web-ui/js/dual.js','tests/check_dual.cjs'))
    paths.extend(O/f for f in ['report.json','calibration.json','gaps.json','inventory.json','snapshot.json',
                 'input_parity.json','rechecked.json','media_audit.json','attribution.json',
                 'unlinked_staged.txt','originals.jsonl','tracks.jsonl','unique_train.txt',
                 'final.log','detection.log','base.log'])
    paths.extend(p for p in (O/'public').glob('*') if p.is_file())
    source_specs={k:digest(cfg[k]) for k in ('motion','semantic')}
    paths.extend(O.glob('*.run.json'))
    paths.extend(O.glob('*_oof.json'))
    if direct:
        paths.append(O/'direct_parity.json')
    for p in [Path('docs/dual-v2.md'), O/'experiments.json']:
        if p.is_file():
            paths.append(p)
    inventory={}
    def copy(p,target):
        h=sha(p)
        if target in inventory and inventory[target]!=h:
            raise ValueError('conflicting artifact')
        q=dest/target
        q.parent.mkdir(exist_ok=True,parents=True)
        if not q.exists() or sha(q)!=h:
            shutil.copyfile(p,q)
        if sha(q)!=h:
            raise ValueError('copy failed')
        inventory[target]=h
    for p in paths:
        copy(p,p.as_posix())
    for spec in [cfg['motion'],cfg['semantic'],original]:
        for k,item in spec.items():
            if k=='backbones':
                for name,h in item.items():
                    p=Path(torch.hub.get_dir())/'checkpoints'/name
                    if sha(p)!=h:
                        raise ValueError('backbone changed')
                    copy(p,'torch/hub/checkpoints/'+name)
            elif isinstance(item,dict) and 'sha256' in item:
                p=Path(item['path'])
                if sha(p)!=item['sha256']:
                    raise ValueError('weight changed')
                if not p.as_posix().startswith('../'):
                    copy(p,p.as_posix())
                else:
                    copy(p,'weights/imported/'+p.name)
    for name,settings in [('dual_v2',cfg),('cooperative_replay',original)]:
        def portable(d):
            for k,v in d.items():
                if isinstance(v,dict):
                    portable(v)
                if k=='path' and Path(v).as_posix().startswith('../'):
                    d[k]='weights/imported/'+Path(v).name
        portable(settings)
        target='configs/'+name+'_portable.json'
        (dest/target).write_text(json.dumps(settings,indent=2))
        inventory[target]=sha(dest/target)
    source_caches={}
    for branch,expected in source_specs.items():
        path=O/(branch+'.jsonl.cache')
        data=read(path)
        if data['weights']!=expected or data['checksum']!=digest(data['rows']):
            raise ValueError('source cache changed')
        source_caches[path.as_posix()]=sha(path)
        data.update(weights=digest(cfg[branch]),source_weights=expected)
        (dest/path).write_text(json.dumps(data,allow_nan=False))
        inventory[path.as_posix()]=sha(dest/path)
    manifest=dict(research_only=True,source_caches=source_caches,python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
                  base_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
                  backbone_urls=['https://download.pytorch.org/models/'+n for n in cfg['semantic']['backbones']],
                  files=inventory)
    (dest/'SHA256.json').write_text(json.dumps(manifest,indent=2))
    print('verified',len(inventory),'artifacts')


if __name__=='__main__':
    build(O/'bundle')
