"""Trace V2 candidate windows to source frames. Never transfer proposed labels into a training split."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from v3_review_import import accept,export_ui
from v3_review_media import records,sha,metadata,P,OUT

V=P/'dual_v3'
R=V/'registry'
Q=V/'quarantine'
DB=R/'registry.sqlite'
TABLES=['Sessions','Sources','Tracks','Events','Frames','Windows','Reviews']
SCHEMA="""
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS Sessions(group_id TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS Sources(
 sha TEXT PRIMARY KEY, path TEXT NOT NULL, source TEXT, license_hint TEXT, fps REAL, nframes INTEGER,
 group_id TEXT REFERENCES Sessions);
CREATE TABLE IF NOT EXISTS Tracks(
 id TEXT PRIMARY KEY, source_sha256 TEXT REFERENCES Sources, view TEXT, origin TEXT, proposed_role TEXT,
 batch TEXT, first INTEGER, stop INTEGER, anchors TEXT, status TEXT NOT NULL CHECK(status IN
 ('publisher_verified','human_verified','verified_negative','ssl_only','pending_review','rejected')));
CREATE TABLE IF NOT EXISTS Events(
 id TEXT REFERENCES Tracks, revision INTEGER, start INTEGER, stop INTEGER, person TEXT,
 role TEXT, behavior TEXT, state TEXT, occluded INTEGER, PRIMARY KEY(id,revision,start));
CREATE TABLE IF NOT EXISTS Frames(
 track TEXT REFERENCES Tracks, frame INTEGER, seconds REAL, box TEXT, valid INTEGER,
 task TEXT DEFAULT 'quarantine', PRIMARY KEY(track,frame));
CREATE TABLE IF NOT EXISTS Windows(
 id INTEGER PRIMARY KEY,track TEXT REFERENCES Tracks, frame_ids TEXT,reason TEXT);
CREATE TABLE IF NOT EXISTS Reviews(
 id INTEGER PRIMARY KEY,track TEXT REFERENCES Tracks, revision INTEGER, reviewer TEXT,
 payload TEXT, digest TEXT UNIQUE, created TEXT, UNIQUE(track,revision,reviewer));
CREATE TABLE IF NOT EXISTS Snapshot(key TEXT PRIMARY KEY,value TEXT);
CREATE VIEW IF NOT EXISTS CurrentEvents AS
 SELECT e.*,t.source_sha256,t.status,t.view FROM Events e JOIN Tracks t ON t.id=e.id
 WHERE t.status IN ('human_verified','verified_negative')
 AND e.revision=(SELECT MAX(r.revision) FROM Reviews r WHERE r.track=e.id);
"""
BATCH={'auto_drill_active':'R01','control_rescuer':'R02','control_swim':'R03','control':'R04'}


def digest(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False).encode()).hexdigest()


def dumps(data):
    return json.dumps(data,ensure_ascii=False,allow_nan=False)


def write(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(data,encoding='utf-8')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def audit(db):
    old=P/'joint_1216/drills_v6_32d'
    auto=P/'joint_1216/drills_v6_clean_32d/auto_tracks_v6_clean.json'
    lookup=P/'dual_v2/tracks.jsonl'
    signature=digest({p.name:sha(p) for p in [old/'sources.json',auto,lookup,old/'frames.jsonl']})
    prev=db.execute('select value from Snapshot where key="inputs"').fetchone()
    if prev and prev[0]!=signature:
        raise ValueError('candidate ledger changed, allocate a new registry')
    rows=records()
    automatic={digest(r) for r in read(auto)}
    if {digest(r) for r in rows.values() if r.get('auto_proposal')}!=automatic:
        raise ValueError('candidate ledger mismatch')
    windows=list(map(json.loads,lookup.read_text().splitlines()))
    frames={(str(r['track']),r['frame']):r for r in map(json.loads,(old/'frames.jsonl').read_text().splitlines())}
    groups={}
    for w in windows:
        r=rows[w['track_id']]
        if ((r['sha256'],r['group'],r['view'],r['label'])!=(w['source_sha256'],w['group'],w['view'],w['label'])
                or w['split']!='train' or w.get('reviewed') or
                groups.setdefault(r['sha256'],w['canonical_group'])!=w['canonical_group']):
            raise ValueError('cannot reconstruct source')
    checked=set()
    for i,r in rows.items():
        h=r['sha256']
        group=groups[h]
        if h not in checked:
            if sha(r['path'])!=h:
                raise ValueError('source changed '+h)
            fps,n=metadata(r['path'])
            checked.add(h)
            db.execute('INSERT OR IGNORE INTO Sessions VALUES (?)',(group,))
            db.execute('INSERT OR IGNORE INTO Sources VALUES(?,?,?,?,?,?,?)',
                       (h,r['path'],str(r.get('source','')),r.get('license'),fps,n,group))
        fps,n=db.execute('SELECT fps,nframes FROM Sources WHERE sha=?',(h,)).fetchone()
        a,b=round(r['anchors'][0][0]*fps),min(n,round(r['anchors'][-1][0]*fps)+1)
        origin='auto' if r.get('auto_proposal') else 'historical'
        batch=BATCH[r['role']] if origin=='auto' else 'R05'
        db.execute('INSERT OR IGNORE INTO Tracks VALUES (?,?,?,?,?,?,?,?,?,?)',
                   (i,h,r['view'],origin,r['role'],batch,a,b,dumps(r['anchors']),'pending_review'))
    lines=[]
    for j,w in enumerate(windows):
        i=w['track_id']
        r=rows[i]
        reason=('auto_unreviewed' if r.get('auto_proposal') else
                'proxy' if r['role']=='proxy_float' else 'historical_unreviewed')
        ids=w['frame_ids']
        if not ids or ids!=sorted(set(ids)):
            raise ValueError('frame order')
        for f in ids:
            t=frames[i,f]
            if (t['source_sha256'],t['role'],t['label'])!=(r['sha256'],r['role'],r['label']):
                raise ValueError('frame mismatch')
            db.execute('INSERT OR IGNORE INTO Frames(track,frame,seconds,box,valid) VALUES(?,?,?,?,?)',
                       (i,f,t['time'],dumps(t['box']),0))
        db.execute('INSERT OR IGNORE INTO Windows VALUES(?,?,?,?)',(j,i,dumps(ids),reason))
        lines.append(dumps(dict(window=j,source_sha256=r['sha256'],canonical_group=groups[r['sha256']],
                               track=i,frame_ids=ids,view=r['view'],reason=reason,split='quarantine')))
    db.execute('INSERT OR IGNORE INTO Snapshot VALUES("inputs",?)',(signature,))
    write(Q/'windows.jsonl','\n'.join(lines)+'\n')


def summary(db):
    def n(sql):
        return db.execute('SELECT COUNT(*) FROM '+sql).fetchone()[0]
    def unique(where):
        return n('(SELECT DISTINCT source_sha256,frame FROM Frames JOIN Tracks ON track=id WHERE '+where+')')
    stats=dict(sources=n('Sources'),auto_tracks=n("Tracks WHERE origin='auto'"),tracks=n('Tracks'),
               windows=n('Windows'),quarantined_windows=n("Windows WHERE reason='auto_unreviewed'"),
               historical_windows=n("Windows WHERE reason!='auto_unreviewed'"),proxy_windows=n("Windows WHERE reason='proxy'"),
               unique_frames=unique('1'),historical_unique_frames=unique("origin='historical'"),
               historical_groups=n("(SELECT DISTINCT group_id FROM Tracks JOIN Sources ON source_sha256=sha WHERE origin='historical')"),
               pending_review=n("Tracks WHERE status='pending_review'"),reviews=n('Reviews'),
               batches=dict(db.execute('SELECT batch,count(*) FROM Tracks GROUP BY batch')),
               reasons=dict(db.execute('SELECT reason,count(*) FROM Windows GROUP BY reason')),
               states=dict(db.execute('SELECT status,count(*) FROM Tracks GROUP BY status')),
               approved_for_quota=0,training_ready=False,
               note='All old windows quarantined. Rebuild from signed segments after independent rights and split checks.')
    return stats


def export_tables(db):
    write(R/'current_events.jsonl',''.join(dumps(dict(r))+'\n' for r in db.execute(
        'SELECT * FROM CurrentEvents ORDER BY id,start')))
    for table in TABLES:
        cur=db.execute('SELECT * FROM '+table+' ORDER BY rowid')
        with (R/(table.lower()+'.jsonl')).open('w',encoding='utf-8') as f, (R/(table.lower()+'.csv')).open('w',encoding='utf-8-sig',newline='') as g:
            writer=csv.writer(g)
            writer.writerow([v[0] for v in cur.description])
            for row in cur:
                f.write(dumps(dict(row))+'\n')
                writer.writerow(list(row))
    stats=summary(db)
    write(R/'status.json',json.dumps(stats,indent=2))
    print(stats)


def main(argv=None):
    p=argparse.ArgumentParser()
    p.add_argument('command',choices=['audit','review-export','review-import','status'])
    p.add_argument('--input',type=Path)
    args=p.parse_args(argv)
    if (args.command=='review-import')!=bool(args.input):
        p.error('--input required exclusively for review-import')
    for d in [R,Q,OUT]:
        d.mkdir(exist_ok=True,parents=True)
    if args.command!='audit' and not DB.exists():
        p.error('run audit first')
    db=sqlite3.connect(DB)
    db.row_factory=sqlite3.Row
    try:
        db.executescript(SCHEMA)
        with db:
            if args.command=='audit':
                audit(db)
            elif args.command=='review-export':
                export_ui(db)
            elif args.command=='review-import':
                submissions=read(args.input)
                if not isinstance(submissions,list) or not submissions:
                    raise ValueError('expected nonempty review array')
                verified={}
                for item in submissions:
                    accept(db,item,verified=verified)
        if args.command=='status':
            print(dumps(summary(db)))
        else:
            export_tables(db)
            if args.command=='review-import':
                export_ui(db)
    finally:
        db.close()


if __name__=='__main__':
    main()

