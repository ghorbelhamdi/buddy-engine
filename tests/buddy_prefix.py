"""Check which token positions can be reused across Buddy Lite requests."""
import argparse
import json
from pathlib import Path
import subprocess

parser=argparse.ArgumentParser()
parser.add_argument('first')
parser.add_argument('second')
parser.add_argument('requests', type=Path)
args=parser.parse_args()
cmd=[Path(__file__).resolve().parents[1]/'build/buddy-engine',args.first,args.second]

def render(body,mode):
    argv=[*cmd,mode,'off']
    for schema in body['tools']:
        argv+=['schema',json.dumps(schema,ensure_ascii=False)]
    for msg in body['messages']:
        argv+=['message',msg['role'],msg.get('content') or '',msg.get('reasoning_content') or '',msg.get('tool_call_id','')]
        for call in msg.get('tool_calls',[]):
            fn=call['function']
            argv+=['call',call['id'],fn['name']]
            for key,val in json.loads(fn['arguments']).items():
                argv+=['arg',key,val if isinstance(val,str) else json.dumps(val,ensure_ascii=False)]
    return subprocess.check_output(argv,text=True)

bodies=[json.loads((args.requests/f'req{i}.json').read_text()) for i in (1,2,3)]
prefixes=[render(body,'render-prefix') for body in bodies]
if len(set(prefixes))!=1:
    raise ValueError('common prefix differs between requests')
prefix=prefixes[0]
if not prefix.endswith(bodies[0]['messages'][0]['content']+'<|im_end|>\n'):
    raise ValueError('unexpected end of system prompt')
full=[render(body,'render') for body in bodies]
for prompt in full:
    if not prompt.startswith(prefix+'<|im_start|>user\n'):
        raise ValueError('prompt boundary did not exclude user messages')
# No conversations or prompt contents are printed or persisted.
rows=subprocess.check_output([*cmd,'encode',*['1'+s for s in [prefix,*full]]],text=True).splitlines()
ids=[list(map(int,r.split())) for r in rows]
if len(ids)!=4 or not ids[0]:
    raise ValueError('missing tokens')
for i,r in enumerate(ids[1:],1):
    if r[:len(ids[0])]!=ids[0] or len(r)<=len(ids[0]):
        raise ValueError('incompatible tokenization')
    print(f'req{i} reused={len(ids[0])} new={len(r)-len(ids[0])} total={len(r)}')
