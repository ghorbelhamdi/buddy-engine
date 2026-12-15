"""Compare complete greedy output and MTP verification counters locally."""
import argparse
from pathlib import Path
import re
import subprocess

parser=argparse.ArgumentParser()
parser.add_argument('first')
parser.add_argument('second')
parser.add_argument('--gguf-dot',action='store_true')
parser.add_argument('--parallel-experts',action='store_true')
parser.add_argument('--cache-mib',type=int,default=0)
parser.add_argument('--limit',type=int,default=24)
parser.add_argument('--prompt',default='The capital of France is Paris. The capital of Germany is')
args=parser.parse_args()
if args.limit<3:
    parser.error('need at least three tokens to exercise verification')
exe=Path(__file__).resolve().parents[1]/'build/buddy-engine'
flags=['--timings']
if args.gguf_dot: flags.append('--gguf-dot')
if args.parallel_experts: flags.append('--parallel-experts')
if args.cache_mib: flags.extend(['--cache-mib',str(args.cache_mib)])

def run(mtp):
    result=subprocess.run([exe,*flags,*(['--mtp'] if mtp else []),args.first,args.second,
                           'generate',str(args.limit),args.prompt],capture_output=True)
    stats=result.stderr.decode()
    print('MTP' if mtp else 'Greedy',stats,flush=True)
    result.check_returncode()
    if mtp:
        match=re.search(r'mtp_proposed=(\d+) accepted=(\d+)',stats)
        if not match or int(match[1])<1 or int(match[2])>int(match[1]):
            raise ValueError('verification not exercised')
    return result.stdout

expected=run(False)
actual=run(True)
if actual!=expected:
    raise ValueError('greedy completion differs with MTP')
print(f'Matched {len(actual)} bytes')
