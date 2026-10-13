#!/usr/bin/env python3
import sys
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: reformat_braces.py <file> [<file> ...]")
    sys.exit(1)

for p in sys.argv[1:]:
    path = Path(p)
    if not path.exists():
        print(p, "not found")
        continue
    out_lines = []
    indent = 0
    for raw in path.read_text().splitlines():
        line = raw.rstrip()
        stripped = line.lstrip()
        # detect closing brace only lines possibly with trailing text
        if stripped.startswith('}'): 
            indent = max(indent - 1, 0)
        out_lines.append(' ' * (4 * indent) + stripped)
        # if line ends with opening brace, increase indent
        # consider lines that end with "{" after optional spaces
        if stripped.endswith('{'):
            indent += 1
    path.write_text('\n'.join(out_lines) + '\n')
    print('Reformatted', p)