"""Validate training clock and pixel reports against their original sampling registry."""
import json
from pathlib import Path

from v3_pair_pixels import REG,ROOT,differences,digest,inputs


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def evidence():
    directory=ROOT/'reports/pair_pixels'
    summary=directory/'summary.json'
    if not summary.exists():
        return []
    clocks=ROOT/'reports/pair_clocks.json'
    files=[summary,clocks]
    registry=digest(REG/'registry.sqlite')
    clock=read(clocks)
    report=read(summary)
    if (report.get('diagnostic_only') is not True or clock.get('diagnostic_only') is not True
        or report['registry_sha256']!=registry or clock['registry_sha256']!=registry
        or clock['guard_sha256']!=digest(Path('scripts/v3_pair_guard.py'))):
        raise ValueError('stale pair audit')
    records={r['source']:r for r in report['records']}
    expected={h:(s,p) for _,h,s,p in inputs()}
    if set(records)!=set(expected) or len(records)!=len(report['records']):
        raise ValueError('incomplete source inventory')
    code=digest(Path('scripts/v3_pair_pixels.py'))
    for h,(slots,probes) in expected.items():
        path=directory/(h+'.json')
        r=records[h]
        data=read(path)
        key=data['key']
        frames=data['frames']
        if (digest(path)!=r['report_sha256'] or key['source']!=h or key['code']!=code
            or key['slots']!=sorted(slots) or key['probes']!=sorted(probes)
            or {int(i) for i in frames}!=slots or r['unique_frames']!=len(slots)
            or {int(i) for i,v in frames.items() if 'seek' in v or 'seek_error' in v}!=probes
            or r['probes']!=len(probes) or r['warnings']!=data['warnings']
            or r['differences']!=differences(frames)):
            raise ValueError('inconsistent pixel audit '+h)
        files.append(path)
    for path in sorted(directory.glob('crops_*.json')):
        data=read(path)
        if (data['source_sha256'] not in records or data['registry_sha256']!=registry
            or data['diagnostic_only'] is not True or data['role_labels_used'] is not False
            or data['code']!={n:digest(Path('scripts')/n)
                              for n in ('v3_pair_stream.py','v3_pair.py','v3_pair_compare.py')}):
            raise ValueError('stale crop comparison')
        files.append(path)
    return files
