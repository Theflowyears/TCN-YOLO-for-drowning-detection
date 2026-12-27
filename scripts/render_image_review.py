"""Render a local, read-only media queue. Decisions leave the browser only on export."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def image_uri(value):
    path = Path(value).resolve(strict=True)
    if not path.is_relative_to(ROOT) or path.suffix.lower() != '.jpg':
        raise ValueError(f'expected a project JPEG: {path}')
    return path.as_uri()


def render(queue, out):
    entries = []
    for line in queue.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        entry = {k: row[k] for k in ('path', 'source_sha256', 'source', 'license', 'boxes', 'source_url')}
        entry['image'] = image_uri(row['path'])
        entry['near'] = [[image_uri(p), d] for p, d in sorted(row['matches'], key=lambda pair: pair[1])]
        entries.append(entry)
    if not entries or len(set(r['path'] for r in entries)) != len(entries):
        raise ValueError('empty or repeated queue')
    template = (ROOT / 'scripts/review_images.html').read_text(encoding='utf-8')
    payload = json.dumps(entries, allow_nan=False).replace('<', r'\u003c')
    out.write_text(template.replace('/*QUEUE*/[]', payload), encoding='utf-8')
    print(out, len(entries))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--queue', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    render(args.queue, args.out)
