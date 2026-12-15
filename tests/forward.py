"""Run numerical smoke checks with an independent, same-file logit oracle."""
import argparse
from array import array
import json
from pathlib import Path
import subprocess
from compare import compare, read

parser = argparse.ArgumentParser()
parser.add_argument('--gguf-dot',action='store_true')
parser.add_argument('--parallel-experts',action='store_true')
parser.add_argument('first')
parser.add_argument('second')
parser.add_argument('fixtures', type=Path)
parser.add_argument('--path',choices=['single','seq','batched','all'],default='all')
args = parser.parse_args()
exe=Path(__file__).resolve().parents[1]/'build/buddy-engine'
folder=args.fixtures/'p0-iq1s-plain'
meta=json.loads((folder/'meta.json').read_text())
width=meta['n_vocab']
outputs={}
for mode in ('single','seq','batched'):
    if args.path not in ('all',mode):
        continue
    ids=meta['tokens'][:1] if mode=='single' else meta['tokens']
    command='batch' if mode=='batched' else 'forward'
    flags=[]
    if args.gguf_dot: flags.append('--gguf-dot')
    if args.parallel_experts: flags.append('--parallel-experts')
    raw=subprocess.check_output([exe,*flags,args.first,args.second,command,*map(str,ids)])
    got=array('f')
    got.frombytes(raw)
    expected=read(folder/f'logits_{mode}.f32')
    if len(got)!=len(expected) or len(got)!=width*len(ids):
        raise ValueError('incomplete logit output')
    results=[compare(got[i:i+width],expected[i:i+width]) for i in range(0,len(got),width)]
    correct=sum(a==b for a,b,*_ in results)
    print(mode, 'top1',correct,'/',len(ids),'top5',sum(r[2] for r in results),'/',5*len(ids),
          'MAE',sum(r[3] for r in results)/len(ids),'max',max(r[4] for r in results),flush=True)
    # Provisional regression bounds, not a guarantee of wider language quality.
    for i,(a,b,common,mean,peak) in enumerate(results):
        if (a!=b and i!=9) or common<4 or mean>0.25 or peak>1.6:
            raise ValueError((mode,i,a,b,common,mean,peak))
    outputs[mode]=raw
if args.path=='all':
    if outputs['single']!=outputs['seq'][:4*width] or outputs['seq']!=outputs['batched']:
        raise ValueError('reference path depends on batch boundaries')
