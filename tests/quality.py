"""Numerical checks with exact analytical losses, plus a real oracle file."""
from array import array
import json
import math
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from quality import score

uniform=score([0.,0.,0.]*4,[0,1,2,1,0])
assert math.isclose(uniform['perplexity'],3)
result=score([10000.,10000.+math.log(3),-10000.+math.log(3),-10000.],[0,1,0])
assert math.isclose(result['perplexity'],4/3)
assert result['correct']==2
for logits,ids in (([],[1,2]),([0.,1.],[0,2]),([float('nan'),1],[0,1]),([0.],[0])):
    try:
        score(logits,ids)
    except ValueError:
        pass
    else:
        raise AssertionError('accepted invalid input')
if len(sys.argv)>1:
    path=Path(sys.argv[1])/'p0-iq1s-plain'
    meta=json.loads((path/'meta.json').read_text())
    logits=array('f')
    logits.frombytes((path/'logits_batched.f32').read_bytes())
    summary=score(logits[:-meta['n_vocab']],meta['tokens'])
    assert summary['n_scored']==11 and summary['n_vocab']==meta['n_vocab']
    print('Oracle fixture perplexity (short smoke test):',summary['perplexity'])
print('Quality metric checks passed')
