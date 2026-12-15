"""Compare complete f32 rows from the CLI with the corresponding oracle path."""
import argparse
from array import array
import heapq
import math
from pathlib import Path

def read(path):
    data = array('f')
    data.frombytes(path.read_bytes())
    return data

def compare(a,b):
    if not all(map(math.isfinite,a)) or not all(map(math.isfinite,b)):
        raise ValueError('nonfinite logit')
    top_a = heapq.nlargest(5,range(len(a)),key=a.__getitem__)
    top_b = heapq.nlargest(5,range(len(b)),key=b.__getitem__)
    errors=[abs(x-y) for x,y in zip(a,b)]
    mean=sum(errors)/len(errors)
    return top_a[0],top_b[0],len(set(top_a)&set(top_b)),mean,max(errors)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('actual',type=Path)
    ap.add_argument('oracle',type=Path)
    ap.add_argument('--width',type=int,default=248320)
    args=ap.parse_args()
    got,ref=read(args.actual),read(args.oracle)
    if not got or len(got)!=len(ref) or len(got)%args.width:
        raise ValueError('incomplete or incompatible logits')
    agreement=0
    print('pos top1 oracle top5_overlap mean_abs max_abs')
    for i in range(0,len(got),args.width):
        a,b,overlap,mean,peak=compare(got[i:i+args.width],ref[i:i+args.width])
        print(i//args.width,a,b,overlap,round(mean,5),round(peak,5))
        agreement+=int(a==b)
    print(f'Top-1 agreement {agreement}/{len(got)//args.width}')
