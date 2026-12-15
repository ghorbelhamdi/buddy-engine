"""Cross-process prefix tests. All model state files live in a temporary directory."""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

parser=argparse.ArgumentParser()
parser.add_argument('first')
parser.add_argument('second')
parser.add_argument('--gguf-dot',action='store_true')
parser.add_argument('--parallel-experts',action='store_true')
parser.add_argument('--mtp',action='store_true')
args=parser.parse_args()
exe=Path(__file__).resolve().parents[1]/'build/buddy-engine'
flags=['--timings']
if args.gguf_dot: flags.append('--gguf-dot')
if args.parallel_experts: flags.append('--parallel-experts')
if args.mtp: flags.append('--mtp')

def run(*cmd,prefix=None,expect=None,mode=None):
    options=flags if mode is None else mode
    if prefix: options=[*options,'--prefix-state',prefix]
    job=subprocess.run([exe,*options,args.first,args.second,*cmd],capture_output=True)
    stats=job.stderr.decode()
    if expect is not None:
        if job.returncode!=1 or expect not in stats or job.stdout:
            raise ValueError(f'expected {expect}, got {job.returncode}, {stats}')
    elif job.returncode:
        raise ValueError(stats)
    return job.stdout,stats

with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'snapshot'
    prefix='The capital of'
    full=prefix+' France is'
    _,stats=run('save-prefix',path,prefix)
    print(stats.strip(),flush=True)
    if 'saved_tokens=3 ' not in stats or path.stat().st_mode&0o077:
        raise ValueError('prefix length or permissions')
    run('save-prefix',path,prefix,expect='path exists')
    run('generate','4','A capital of France is',prefix=path,expect='token mismatch')
    run('generate','4',prefix,prefix=path,expect='nonempty suffix')
    other=[f for f in flags if f!='--mtp'] if args.mtp else [*flags,'--mtp']
    run('generate','4',full,prefix=path,expect='execution mode',mode=other)
    expected,cold=run('generate','4',full)
    actual,warm=run('generate','4',full,prefix=path)
    print('fresh',cold.strip(),flush=True)
    print('restored',warm.strip(),flush=True)
    if not expected or actual!=expected:
        raise ValueError('completion mismatch')
    if not re.search(r'reused_tokens=3 .*\nprompt_tokens=2 ',warm):
        raise ValueError('inaccurate reuse counters')
    if args.mtp and 'mtp_proposed=' not in warm:
        raise ValueError('draft not exercised')
    # Damage a recurrent buffer, preserving the total file size.
    with path.open('r+b') as f:
        f.seek(1<<20)
        byte=f.read(1)
        f.seek(-1,1)
        f.write(bytes([byte[0]^128]))
    run('generate','4',full,prefix=path,expect='damaged')
    with path.open('r+b') as f: f.truncate(2048)
    run('generate','4',full,prefix=path,expect='truncated')
    if list(Path(tmp).iterdir())!=[path]:
        raise ValueError('unpublished cache file left behind')
    print(f'{len(actual)} bytes matched. Mismatch, mode, permissions, damage, truncation and no-replace checks passed.')
