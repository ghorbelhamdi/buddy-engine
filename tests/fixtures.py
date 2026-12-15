"""Integration checks with the two IQ1_S shards and independent reference dumps."""
import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('first')
parser.add_argument('second')
parser.add_argument('fixtures', type=Path)
args = parser.parse_args()
exe = Path(__file__).resolve().parents[1] / 'build/buddy-engine'
cmd = [exe, args.first, args.second]
data = args.fixtures / 'p0-iq1s-plain'

names=set()
actual = defaultdict(Counter)
for line in subprocess.check_output([*cmd,'inspect'], text=True).splitlines():
    name, dtype, size, *dims = line.split()
    names.add(name)
    key = re.sub(r'^blk\.\d+\.', 'blk.N.', name)
    actual[key][int(dtype)] += 1
    if name == 'per_layer_token_embd.weight':
        assert dims == ['128','160003584'] and int(size)==11520258048
expected = {}
for line in (args.fixtures/'iq1s-tensor-types.txt').read_text().splitlines():
    if 'ggml_types' in line:
        expected[line.split()[0]] = Counter(ast.literal_eval(line.split('ggml_types')[1]))
# The grouped inventory omits several small tensors. Cross-check all names
# and type totals against the independent loader log as well.
log=(data/'run-norepack-lines.log').read_text()
assert names <= set(re.findall(r'create_tensor: loading tensor (\S+)',log))
types={0:'f32',1:'f16',8:'q8_0',12:'q4_K',13:'q5_K',16:'iq2_xxs',17:'iq2_xs',
       19:'iq1_s',20:'iq4_nl',29:'iq1_m',30:'bf16'}
totals=sum(actual.values(),Counter())
assert {types[k]:n for k,n in totals.items()}=={k:int(n) for k,n in re.findall(
    r'- type +(\w+): +(\d+) tensors',log)}
assert all(actual[k]==v for k,v in expected.items())
assert sum(sum(v.values()) for v in actual.values()) == 912
print('Tensor inventory verified:', sum(sum(v.values()) for v in actual.values()))
with tempfile.TemporaryDirectory() as tmp:
    path=Path(tmp)/'short.gguf'
    with open(args.second,'rb') as f:
        path.write_bytes(f.read(256))
    for a,b in [(args.second,args.first),(args.first,path),(path,args.second)]:
        r=subprocess.run([exe,a,b,'inspect'],capture_output=True)
        assert r.returncode==1 and b'buddy-engine:' in r.stderr

cases = []
for r in json.loads((data/'tokenize.json').read_text()):
    cases.append((r['text'],r['parse_special'],[x['id'] if isinstance(x,dict) else x for x in r['tokens']]))
for r in json.loads((data/'templates.json').read_text()).values():
    cases.append((r['rendered'], True, r['tokens']))
outs = subprocess.check_output([*cmd,'encode',*(str(int(flag))+s for s,flag,_ in cases)],text=True)
for (s,flag,expected),line in zip(cases,outs.splitlines(),strict=True):
    ids=list(map(int,line.split()))
    if ids!=expected:
        i=next((i for i,(a,b) in enumerate(zip(ids,expected)) if a!=b),min(len(ids),len(expected)))
        raise ValueError((s[:60],flag,i,ids[i:i+10],expected[i:i+10]))
print('Tokenization and round trips verified:',len(cases))
for name,r in json.loads((data/'templates.json').read_text()).items():
    request=r['request']
    render=[*cmd,'render','high']
    for schema in request.get('tools', []):
        render+=['schema',json.dumps(schema, ensure_ascii=False)]
    for msg in request['messages']:
        render+=['message',msg['role'],msg['content'],'',msg.get('tool_call_id','')]
        for call in msg.get('tool_calls',[]):
            render+=['call',call['id'],call['function']['name']]
            for key,val in json.loads(call['function']['arguments']).items():
                render+=['arg',key,val if isinstance(val,str) else json.dumps(val)]
    got=subprocess.check_output(render,text=True)
    assert got==r['rendered'],(got,r['rendered'])
    print('Rendered template verified:',name)

import csv
rows=args.fixtures/'rows'
seen=set()
with (rows/'manifest.tsv').open() as manifest:
    for r in csv.DictReader(manifest,delimiter='\t'):
        got=subprocess.check_output([*cmd,'row',r['tensor'],r['row']])
        expected=(rows/r['filename']).read_bytes()
        assert len(got)==int(r['ne0'])*4 and got==expected, r
        seen.add(r['type'])
assert len(seen)==11
print('All reference rows match bit for bit across',len(seen),'types')
