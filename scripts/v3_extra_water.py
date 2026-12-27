"""One immutable water-context cache per additional recording. No event labels."""
import argparse
from collections import Counter
from itertools import islice
import time
import torch
import cv2
import numpy as np
from run_v3 import ROOT,read,sha
from v3_sources import dump
from v3_extra_motion import DEST,SOURCE
import v3_water_context as water


def validate(rows,windows):
    if len(rows)!=len(windows):raise ValueError('partial context')
    seen=set()
    for r,w in zip(rows,windows,strict=True):
        if (r['track']!=w['track'] or r['first']!=w['frames'][0] or len(w['frames'])!=16
            or water.screen(r['scores'])!=r['context']):
            raise ValueError('wrong window or label')
        for f in w['frames']:
            if f in seen:raise ValueError('reused original frame')
            seen.add(f)


def predict(path,windows,encode):
    rows=[]
    images=iter(water.crops(path,windows))
    for i in range(0,len(windows),3):
        part=windows[i:i+3]
        batch=list(islice(images,len(part)*3))
        if len(batch)!=len(part)*3:raise ValueError('incomplete image sequence')
        scores=encode(batch)
        if scores.shape!=(len(batch),len(water.PROMPTS)):raise ValueError('teacher size')
        for j,w in enumerate(part):
            s=scores[3*j:3*j+3]
            rows.append(dict(track=w['track'],first=w['frames'][0],scores=s.tolist(),context=water.screen(s)))
    if next(images,None) is not None:raise ValueError('unused crops')
    return rows


def cache_key(item):
    return dict(item=item,revision=water.REV,prompts=water.PROMPTS,screen=sha(water.__file__),pipeline=sha(__file__))


def load_windows(item):
    uid=item['uid']
    p=DEST/(uid+'.pt')
    meta=SOURCE/(uid+'.json')
    path=SOURCE/(uid+'.mp4')
    if sha(p)!=item['digest'] or sha(meta)!=item['metadata'] or sha(path)!=item['sha256']:
        raise ValueError('input changed '+uid)
    info=read(meta)
    pack=torch.load(p,weights_only=True)
    if (info['status']!='pending_review' or info['sha256']!=item['sha256'] or ROOT/info['path']!=path
        or pack['key'][0]!=item['metadata'] or not pack['diagnostic_only'] or len(pack['windows'])!=item['windows']):
        raise ValueError('metadata mismatch')
    return path,sorted(pack['windows'],key=lambda w:w['frames'][0])


def run(follow):
    cv2.setNumThreads(1)
    cache=DEST/'water'
    cache.mkdir(parents=True,exist_ok=True)
    encode=None
    done={}
    last=time.monotonic()
    while True:
        manifest=DEST/'report.json'
        if manifest.exists():
            digest=sha(manifest)
            report=read(manifest)
            if digest!=sha(manifest):continue
            for item in report['rows']:
                uid=item['uid']
                if uid in done:
                    if done[uid]['item']!=item:raise ValueError('changed recording')
                    continue
                path,windows=load_windows(item)
                key=cache_key(item)
                p=cache/(uid+'.json')
                if p.exists():
                    saved=read(p)
                    if saved['key']!=key:raise ValueError('changed context dependencies')
                    rows=saved['rows']
                    validate(rows,windows)
                else:
                    if encode is None:encode=water.encoder()
                    rows=predict(path,windows,encode)
                    validate(rows,windows)
                    dump(p,dict(key=key,rows=rows,diagnostic_only=True))
                counts=Counter(r['context'] for r in rows)
                done[uid]=dict(item=item,counts=counts,checksum=sha(p))
                print(uid,counts,flush=True)
                last=time.monotonic()
            if set(done)!={r['uid'] for r in report['rows']} or len(done)!=len(report['rows']):
                raise ValueError('recording list changed')
            counts=sum((Counter(r['counts']) for r in done.values()),Counter())
            if sum(counts.values())*16!=report['unique_frames']:raise ValueError('frame mismatch')
            if digest!=sha(manifest):continue
            dump(DEST/'water_summary.json',dict(source=digest,diagnostic_only=True,supervised=0,blind=0,
                 counts=counts,clips=len(done),candidate_frames=16*counts['consistent_water'],rows=list(done.values())))
            if (SOURCE/'manifest.json').exists():
                expected={r['url'].split('/')[4] for r in read(SOURCE/'manifest.json') if r['status']=='pending_review'}
                if expected==set(done)|set(report['errors']):break
        if not follow or time.monotonic()-last>2100:break
        time.sleep(20)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--follow',action='store_true')
    run(parser.parse_args().follow)
