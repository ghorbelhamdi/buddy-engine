"""Extract only fixed GGUF encoding constants from ggml at a4e5552."""
import re
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
out = ['// SPDX-License-Identifier: MIT', '// GGML format constants, see licenses/ggml-MIT.txt']
for name,n in [('iq2xxs_grid',256),('iq2xs_grid',512),('iq1s_grid',2048),('kvalues_iq4nl',16)]:
    start=source.index('GGML_TABLE_BEGIN(',source.index(', '+name+',')-40)
    body=source[source.index(')',start)+1:source.index('GGML_TABLE_END',start)]
    vals=re.findall('0x[0-9a-fA-F]+|-?[0-9]+',body)
    assert len(vals)==n,(name,len(vals))
    dtype='int8_t' if n==16 else 'uint64_t'
    out.append('static constexpr '+dtype+' '+name+'[] = {')
    for i in range(0,n,4):
        out.append('    '+', '.join(vals[i:i+4])+',')
    out.append('};')
Path(__file__).resolve().parents[1].joinpath('src/grids.inc').write_text('\n'.join(out)+'\n')
