"""Verify every resolution comparison against its cached inputs before packaging."""
import cv2
from v3_mot_resolution import FOLDER,OUT,DEST,sha,ROOT,read,dump,plan,annotations,transition,evaluate
from v3_mot_exposure import run as summarize


def run():
    cv2.setNumThreads(1)
    source=FOLDER/'progress.json'
    digest=sha(source)
    report=read(source)
    baseline=read(OUT/'report.json')
    if (report['source']!=sha(OUT/'report.json') or report['code']!=sha(ROOT/'scripts/v3_mot_resolution.py')
            or baseline['manifest']!=sha(DEST/'pilot.json')):
        raise ValueError('changed resolution inputs')
    clips={str(c['video']):c for c in plan(annotations())['clips']}
    expected={(uid,b) for uid in clips for b in ('motion','semantic')}
    for r in report['rows']:
        uid,b=r['uid'],r['branch']
        expected.remove((uid,b))
        path=FOLDER/f'{uid}_{b}.json'
        control=OUT/path.name
        data=read(path)
        old=read(control)
        if (sha(control)!=baseline['clips'][uid]['arms'][b]['digest'] or data['key']['control']!=sha(control)
            or data['key']['profile']!=old['key'] or data['key']['imgsz']!=960 or sha(path)!=r['digest']
            or any(sha(DEST/'frames'/f'{i}.jpg')!=h for i,h in old['key']['files'].items())):
            raise ValueError('mismatched cache')
        if (evaluate(clips[uid],data['rows'])!=data['counts'] or data['counts']['K5']!=r['new']
            or transition(clips[uid],old['rows'],data['rows'])!=r['changes']):
            raise ValueError('replay mismatch')
        print(uid,b,flush=True)
    if expected or sha(source)!=digest:raise ValueError('incomplete or changing report')
    summarize()
    dump(FOLDER/'verified.json',dict(code=sha(__file__),source=digest,exposure=sha(OUT/'exposure.json'),
        diagnostic_only=True,approved_frames=0,blind=0,verified=len(report['rows'])))


if __name__=='__main__':run()
