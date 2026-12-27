"""Fetch fixed public annotation metadata only, never follow embedded video links."""
import base64
from pathlib import Path
import hashlib
import time
import requests
from v3_pool_link import TREE,DIR,REV,read,sha,verified_files


def fetch(url,expected,path,blob=False):
    if path.exists():
        if sha(path)!=expected:raise ValueError('local metadata changed')
        return
    for attempt in range(4):
        try:
            r=requests.get(url,timeout=(8,20))
            r.raise_for_status()
            payload=base64.b64decode(r.json()['content']) if blob else r.content
            if hashlib.sha256(payload).hexdigest()!=expected:raise ValueError('metadata digest mismatch')
            with path.open('xb') as dest:
                dest.write(payload)
            return
        except requests.RequestException as exc:
            if attempt==3 or (exc.response is not None and exc.response.status_code<500):raise
            time.sleep(2**attempt)


def run():
    DIR.mkdir(exist_ok=True,parents=True)
    api='https://api.github.com/repos/nickpearlstone/Hydro-Knight/git/'
    tree=DIR/'tree.json'
    fetch(api+'trees/'+REV+'?recursive=1',TREE,tree)
    blobs={x['path']:x['sha'] for x in read(tree)['tree'] if x['type']=='blob'}
    for name,digest in read(Path(__file__).with_name('v3_pool_exposure.json'))['blobs'].items():
        fetch(api+'blobs/'+blobs[name],digest,DIR/Path(name).name,True)
    print('verified metadata files',len(verified_files()))


if __name__=='__main__':
    run()
