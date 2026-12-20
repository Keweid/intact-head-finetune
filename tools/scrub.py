"""Replace machine-specific strings in the evidence tree, then prove none are left.

Usage:
  python tools/scrub.py ROOT --map /abs/path='$PLACEHOLDER' [--map ...] --user NAME --host NAME [--check-only]

Text files are rewritten in place. Binary files (traces, arrays, videos, PDFs) are only scanned;
the script exits with status 1 if any forbidden string survives anywhere under ROOT.
"""
import argparse
import re
import sys
from pathlib import Path

TEXT = {'.json', '.txt', '.log', '.out', '.yaml', '.yml', '.raw', '.md', '.py', '.sh', '.tex', '.bib', '.cff', ''}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('root', type=Path)
    p.add_argument('--map', action='append', default=[], help="ABSOLUTE_PATH=PLACEHOLDER, applied in the order given")
    p.add_argument('--user', required=True)
    p.add_argument('--host', required=True, help='short host name of the machine that produced the files')
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    rules = [tuple(m.split('=', 1)) for m in args.map]
    host_field = re.compile(r'("hostname"\s*:\s*)"[^"]*"')
    host_bare = re.compile(re.escape(args.host) + r'[A-Za-z0-9.-]*')
    forbidden = [args.user.encode(), args.host.encode()]

    changed = 0
    if not args.check_only:
        for f in sorted(q for q in args.root.rglob('*') if q.is_file() and q.suffix.lower() in TEXT):
            try:
                old = f.read_text(encoding='utf-8')
            except UnicodeDecodeError:
                continue
            new = old
            for src, dst in rules:
                new = new.replace(src, dst)
            new = host_field.sub(lambda m: m.group(1) + '"<redacted>"', new)
            new = host_bare.sub('<host>', new)
            new = new.replace(args.user, '<user>')
            if new != old:
                f.write_text(new, encoding='utf-8')
                changed += 1
        print(f'rewrote {changed} text file(s)')

    left = []
    files = 0
    for f in sorted(q for q in args.root.rglob('*') if q.is_file()):
        files += 1
        blob = f.read_bytes()
        if any(x in blob for x in forbidden):
            left.append(f)
    print(f'scanned {files} file(s); {len(left)} still contain a forbidden string')
    for f in left[:20]:
        print('  ', f.relative_to(args.root))
    sys.exit(1 if left else 0)


if __name__ == '__main__':
    main()
