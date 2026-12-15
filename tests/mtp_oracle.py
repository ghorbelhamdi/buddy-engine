"""Feed independent target residuals to the draft head and check scores."""
import argparse
from array import array
import json
from pathlib import Path
import subprocess
from compare import compare, read

parser=argparse.ArgumentParser()
parser.add_argument('first')
parser.add_argument('second')
parser.add_argument('fixtures',type=Path)
args=parser.parse_args()
folder=args.fixtures/'mtp'
exe=Path(__file__).resolve().parents[1]/'build/mtp'
meta=json.loads((folder/'meta.json').read_text())
if (meta['tokens']!=[760,6511,314,9338,369,11751,13,561,6511,314,9564,369]
        or meta['n_state']!=8192 or meta['n_vocab']!=248320):
    raise ValueError('unexpected MTP fixture geometry or tokens')
raw=subprocess.check_output([exe,args.first,args.second,folder/'h_nextn.f32'])
got=array('f')
got.frombytes(raw)
expected=read(folder/'mtp_logits.f32')
width=248320
if len(got)!=len(expected) or len(got)!=12*width:
    raise ValueError('incomplete MTP scores')
for i in range(12):
    sl=slice(i*width,(i+1)*width)
    a,b,overlap,mean,peak=compare(got[sl],expected[sl])
    print(i,a,b,overlap,mean,peak,flush=True)
    if a!=b or overlap<4 or mean>0.25 or peak>1.6:
        raise ValueError('draft regression at position '+str(i))
