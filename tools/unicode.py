"""Generate compact Unicode category boundaries, only needed to refresh the table."""
from pathlib import Path
import unicodedata as ud

previous = None
out = ['// Generated with tools/unicode.py, Unicode ' + ud.unidata_version]
for i in range(0x110000):
    c = chr(i)
    category = ud.category(c)[0]
    kind = (1 if category == 'L' else 2 if category == 'M' else 3 if category == 'N'
            else 5 if i in (10, 13) else 4 if c.isspace() and not 28 <= i <= 31 else 0)
    if kind != previous:
        out.append('{%d,%d},' % (i, kind))
        previous = kind
Path(__file__).resolve().parents[1].joinpath('src/unicode.inc').write_text('\n'.join(out)+'\n')
