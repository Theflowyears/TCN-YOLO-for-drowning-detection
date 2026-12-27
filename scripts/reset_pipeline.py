"""Local, single-writer phase-one intake. Never invokes a training command."""
from reset_batches import batch_files
import json,os,sys,subprocess,shutil,time,hashlib
from pathlib import Path
from datetime import datetime
from reset_fragments import ROOT
DIR=ROOT/'registry/reset_progress'
STEPS=('overlap','people','tracks','water','competition','progress')

def snapshot():
    paths=[p for p in batch_files((ROOT/'acquisition'),'*') if p.suffix=='.mp4' or p.name=='manifest.json']
    paths.extend(Path(__file__).with_name('reset_'+x+'.py') for x in STEPS)
    return hashlib.sha256(repr(sorted((str(p),p.stat().st_size,p.stat().st_mtime_ns) for p in paths)).encode()).hexdigest()

def run_steps():
    for step in STEPS:
        if shutil.disk_usage(ROOT).free < 25*2**30: raise RuntimeError('disk reserve')
        print(datetime.now().isoformat(),step,flush=True)
        subprocess.run([sys.executable,'-B','-u',str(Path(__file__).with_name('reset_'+step+'.py'))],check=True,cwd=ROOT.parents[2])
    state=json.loads((DIR/'history.jsonl').read_text(encoding='utf8').splitlines()[-1])
    if state['broken'] or state['pending'] or not state['video_count']:raise ValueError('unresolved intake')

def main():
    import msvcrt
    DIR.mkdir(exist_ok=True,parents=True)
    stamp=DIR/'checked.sha256'
    with (DIR/'pipeline.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        previous=stamp.read_text() if stamp.exists() else None
        attempts=0
        while True:
            current=snapshot()
            if current!=previous:
                try:
                    run_steps()
                except (subprocess.CalledProcessError,ValueError) as e:
                    if snapshot()!=current:
                        # Additional arrivals during a pass need a new inventory, not failure backoff.
                        print('inputs changed; reconcile next snapshot',flush=True)
                        attempts=0
                        continue
                    attempts+=1
                    print('intake issue',attempts,str(e),flush=True)
                    if attempts>3:raise
                    time.sleep(10*2**(attempts-1))
                    continue
                previous=current
                attempts=0
                stamp.write_text(current)
                print(datetime.now().isoformat(),'screened',current,flush=True)
                continue
            if '--watch' not in sys.argv:return
            import psutil
            live=False
            for proc in psutil.process_iter(['name','cmdline']):
                if (proc.info['name'] or '').lower()=='python.exe' and any(Path(x).name.startswith(('reset_collect','reset_behavior4')) and x.endswith('.py') for x in (proc.info['cmdline'] or [])):
                    live=True
                    break
            if not live and snapshot()==previous:return
            time.sleep(10)
if __name__=='__main__':main()
