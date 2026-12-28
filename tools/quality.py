#!/usr/bin/env python3
"""Compare held-out next-token probabilities over identical text and token IDs."""
import argparse
from array import array
import hashlib
import json
import math
import shlex
from pathlib import Path
import subprocess
import sys
import time

def score(logits, ids):
    if sys.byteorder!='little' or len(ids)<2 or len(logits)%(len(ids)-1):
        raise ValueError('incompatible logits')
    width=len(logits)//(len(ids)-1)
    if not width or min(ids)<0 or max(ids)>=width:
        raise ValueError('invalid vocabulary or token IDs')
    losses=[]
    greedy=[]
    for i,correct in enumerate(ids[1:]):
        row=logits[i*width:(i+1)*width]
        peak=max(row)
        loss=math.log(math.fsum(math.exp(v-peak) for v in row))+(peak-row[correct])
        if not math.isfinite(loss):
            raise ValueError('nonfinite loss')
        losses.append(loss)
        greedy.append(row.index(peak))
    mean=math.fsum(losses)/len(losses)
    return dict(n_vocab=width, n_scored=len(losses), mean_nll=mean, perplexity=math.exp(mean),
                correct=sum(a==b for a,b in zip(ids[1:],greedy)),greedy=greedy,losses=losses)

def evaluate(engine,extra,model,text,expected,mode):
    # (the tokenizer needs neither the options nor the overlay)
    ids=list(map(int,subprocess.check_output([*engine,*model,'encode','0'+text]).split()))
    if expected is not None and ids!=expected:
        raise ValueError('tokenizers produced different IDs')
    if not 2<=len(ids)<=513:
        raise ValueError('supply text containing 2 to 513 tokens')
    start=time.monotonic()
    raw=subprocess.check_output([*engine,*extra,*model,mode,*map(str,ids[:-1])])
    elapsed=time.monotonic()-start
    logits=array('f')
    logits.frombytes(raw)
    result=score(logits,ids)
    result['forward_wall_seconds']=elapsed
    return ids,result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text',type=Path)
    parser.add_argument('--reference',nargs='+',required=True)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--candidate',nargs='+')
    choice.add_argument('--overlay')
    parser.add_argument('--reference-overlay',help='compare two overlays over the same shards')
    parser.add_argument('--options',default='',help='engine options for both, such as "--gpu-layers --cache-mib 2560"')
    parser.add_argument('--engine',type=Path,default=Path(__file__).resolve().parents[1]/'build/buddy-engine')
    parser.add_argument('--mode',choices=['batch','forward'],default='batch')
    args=parser.parse_args()
    text=args.text.read_bytes().decode('utf-8')
    engine=[args.engine]
    options=shlex.split(args.options)
    shards=lambda files: ['--shards',str(len(files)),*files]
    over=lambda file: [*options,'--overlay',file] if file else options
    ids,reference=evaluate(engine,over(args.reference_overlay),shards(args.reference),text,None,args.mode)
    _,candidate=evaluate(engine,over(args.overlay),shards(args.candidate or args.reference),text,ids,args.mode)
    if reference['n_vocab']!=candidate['n_vocab']:
        raise ValueError('vocabulary size mismatch')
    agree=sum(a==b for a,b in zip(reference['greedy'],candidate['greedy']))
    print(json.dumps(dict(text_sha256=hashlib.sha256(text.encode()).hexdigest(),
                     path=args.mode,ids=ids,reference=reference,candidate=candidate,
                     top1_agreement=agree/(len(ids)-1),
                     perplexity_ratio=candidate['perplexity']/reference['perplexity']),indent=2))

if __name__=='__main__':
    main()
