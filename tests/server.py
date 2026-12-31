"""Loopback HTTP contract. Use --real with two shards for real generation."""
import argparse
import contextlib
import http.client
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
import tempfile
import threading
import time

root=Path(__file__).resolve().parents[1]
test=root/'build/api'
engine=root/'build/buddy-engine'
key=secrets.token_hex(32)
port=None

@contextlib.contextmanager
def server(cmd,think=False,cache=None):
    global port
    with tempfile.TemporaryFile() as logs:
        env={**os.environ,'BUDDY_ENGINE_KEY':key,'BUDDY_THINK':str(int(think))}
        env.pop('BUDDY_SYSTEM_CACHE_DIR',None)
        if cache is not None: env['BUDDY_SYSTEM_CACHE_DIR']=str(cache)
        p=subprocess.Popen(cmd,env=env,stderr=logs,stdout=subprocess.DEVNULL)
        try:
            end=time.monotonic()+60
            while time.monotonic()<end:
                data=os.pread(logs.fileno(),100000,0)
                ready=re.search(rb'listening 127\.0\.0\.1:(\d+)',data)
                if ready:
                    port=int(ready[1])
                    break
                if p.poll() is not None: raise RuntimeError(data[-500:])
                time.sleep(.02)
            else: raise RuntimeError('server startup deadline')
            try: yield logs
            except BaseException:
                # the engine's own log tail (it never contains the prompt or the key)
                print(os.pread(logs.fileno(),200000,0)[-3000:].decode(errors='replace'))
                raise
        finally:
            p.terminate()
            try: p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            assert key.encode() not in os.pread(logs.fileno(),100000,0)

def open_request(body=None,path='/v1/chat/completions',auth=key):
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=90)
    headers={'Content-Type':'application/json'}
    if auth is not None: headers['Authorization']='Bearer '+auth
    data=json.dumps(body).encode() if isinstance(body,dict) else body
    conn.request('GET' if body is None else 'POST',path,data,headers)
    return conn,conn.getresponse()

def request(body=None,status=200,**kwargs):
    conn,r=open_request(body,**kwargs)
    try:
        data=r.read()
        assert r.status==status,(r.status,data[:160])
        if r.getheader('Content-Type','').startswith('text/event-stream'):
            lines=[line[6:] for line in data.splitlines() if line.startswith(b'data: ')]
            assert lines[-1]==b'[DONE]' and lines.count(b'[DONE]')==1
            return [json.loads(line) for line in lines[:-1]]
        return json.loads(data)
    finally:
        conn.close()

def chat(text,**extra):
    return {'model':'fixture','messages':[{'role':'user','content':text}],**extra}

def choice(data):
    return data['choices'][0]

def streamed(events):
    deltas=[choice(e)['delta'] for e in events if e.get('choices')]
    assert deltas[0]=={'role':'assistant'}
    return ''.join(d.get('content','') for d in deltas)

def basic():
    assert request(path='/health',auth=None)['status']=='ok'
    for auth in (None,'wrong'):
        assert 'error' in request(chat('hi'),401,auth=auth)
    assert 'data' in request(path='/v1/models')
    for b in (b'{',{},chat('bad',max_tokens=-5),chat('bad',max_tokens=0),
              chat('bad',n=2),chat('bad',stop=['']),chat('bad',tool_choice='required'),
              chat([{'type':'image_url','image_url':{'url':'unused'}}]),
              b'['*200+b']'*200):
        assert request(b,400)['error']
    assert request(chat('bad',max_tokens=16385),400)['error']
    # numbers past a type's range, too deep arguments and too large bodies are refused, not wrapped or read
    for n in (2**63+5,2**64-1,2**64,-2**63,1.5,'5'):
        assert request(chat('bad',max_tokens=n),400)['error']
    for name in ('temperature','top_p','top_k','presence_penalty'):
        assert request(json.dumps(chat('bad',**{name:7})).replace('7','1e999').encode(),400)['error']
        assert request(chat('bad',**{name:-3}),400)['error']
    deep={'role':'assistant','tool_calls':[{'function':{'name':'f','arguments':'{"a":'+'['*70+']'*70+'}'}}]}
    assert request({'messages':[deep]},400)['error']
    assert request(b'{"messages":[{"role":"user","content":"\xff"}]}',400)['error']
    conn,r=open_request(b' '*((2<<20)+1))
    assert r.status==413
    conn.close()

def tool_turn():
    # A byte vocabulary with one merge, two small placeholder tensors and no inference.
    from struct import pack
    def string(s):
        b=s.encode()
        return pack('<Q',len(b))+b
    def numbers(ns):
        return pack('<IIQ',9,4,len(ns))+pack('<'+'I'*len(ns),*ns)
    def strings(ss):
        return pack('<IIQ',9,8,len(ss))+b''.join(map(string,ss))
    indirect=iter(range(256,512))
    vocab=[chr(i if 33<=i<=126 or 161<=i<=172 or i>=174 else next(indirect)) for i in range(256)]
    markers=['<|im_end|>','<|im_start|>','<think>','</think>','<tool_call>','</tool_call>']
    newline=vocab[10]
    vocab+=['ab',newline*2,*markers]
    template=r"# Tools\n' </tools>\n' <tool_call>\n<function={function-name}>'"
    meta={'general.architecture':pack('<I',8)+string('qwen4exp'),
          'tokenizer.chat_template':pack('<I',8)+string(template),
          'tokenizer.ggml.pre':pack('<I',8)+string('qwen4'),
          'tokenizer.ggml.tokens':strings(vocab),'tokenizer.ggml.merges':strings(['a b',f'{newline} {newline}']),
          'tokenizer.ggml.token_type':numbers([1]*258+[3,3]+[4]*4),
          'qwen4exp.attention.compress_ratios':numbers([4]*41)}
    for k,v in {'block_count':41,'embedding_length':2048,'expert_count':256,'expert_used_count':8,
                'hyper_connection.count':4,'ssm.state_size':128,'attention.head_count':16,
                'attention.head_count_kv':2,'attention.key_length':256,'full_attention_interval':4,
                'attention.indexer.key_length':128,'attention.indexer.head_count':4,
                'attention.indexer.top_k':2048,'context_length':32768,'nextn_predict_layers':1}.items():
        meta['qwen4exp.'+k]=pack('<II',4,v)
    h=pack('<4sIQQ',b'GGUF',3,2,len(meta))+b''.join(string(k)+v for k,v in meta.items())
    h+=string('per_layer_token_embd.weight')+pack('<IQQIQ',2,1,1,0,0)
    h+=string('token_embd.weight')+pack('<IQQIQ',2,1,len(vocab),0,32)
    with tempfile.TemporaryDirectory() as d:
        path=Path(d)/'fixture'
        path.write_bytes(h+bytes(-len(h)%32+32+4*len(vocab)))
        log=Path(d)/'timing'
        subprocess.run([test,path],env={**os.environ,'BUDDY_TIMINGS_LOG':str(log)},check=True)
        rows=[dict(x.split('=') for x in line.split()[1:]) for line in log.read_text().splitlines()
              if line.startswith('writing ')]
        assert [(r['tokens'],r['proposed'],r['accepted'],r['final']) for r in rows]==[
            ('33','20','12','0'),('7','4','3','1')]
        assert float(rows[1]['seconds'])==.8 and rows[0]['gpu_output']=='0'

def contract():
    tool_turn()
    no_key=subprocess.run([test],env={**os.environ,'BUDDY_ENGINE_KEY':''},capture_output=True,timeout=10)
    assert no_key.returncode and b'BUDDY_ENGINE_KEY' in no_key.stderr
    with server([test]):
        basic()
        text='A🌙 — 你好، عالم'
        assert choice(request(chat(text)))['message']['content']==text
        parts=request(chat(text,stream=True,stream_options={'include_usage':True}))
        assert streamed(parts)==text and choice(parts[-2])['finish_reason']=='stop'
        assert parts[-1]['usage']['completion_tokens']==len(text.encode())+1
        assert streamed(request(chat('helloXYZmore',stream=True,stop='XYZ')))=='hello'
        assert streamed(request(chat('abcXY',stream=True,stop=['XYZ','<end>'])))=='abcXY'
        assert choice(request(chat('A</think>B',reasoning_effort='low')))['message']=={
            'role':'assistant','reasoning_content':'A','content':'B'}
        assert streamed(request(chat('A</think>B',reasoning_effort='low',stream=True)))=='B'
        schema={'type':'function','function':{'name':'tap','parameters':{'type':'object',
            'properties':{'element':{'type':'integer'},'label':{'type':'string'}},'required':['element']}}}
        tool='<tool_call>\n<function=tap>\n<parameter=element>\n64\n</parameter>\n<parameter=label>\n007\n</parameter>\n</function>\n</tool_call>'
        opts={'tools':[schema]}
        reply=choice(request(chat(tool,**opts)))
        assert reply['finish_reason']=='tool_calls' and reply['message']['content'] is None
        call=reply['message']['tool_calls'][0]
        assert call['function']['name']=='tap'
        assert json.loads(call['function']['arguments'])=={'element':64,'label':'007'}
        parts=request(chat('Opening. '+tool+tool,stream=True,**opts))
        assert streamed(parts)=='Opening. ' and choice(parts[-1])['finish_reason']=='tool_calls'
        calls=choice(parts[-2])['delta']['tool_calls']
        assert [c['index'] for c in calls]==[0,1] and calls[0]['id']!=calls[1]['id']
        # what it writes of a call, in comment lines while it writes it: the same text, before the calls themselves
        written='Opening. '+tool.replace('007','grün 😀 <b>\n')
        conn,r=open_request(chat(written,stream=True,**opts))
        lines=r.read().decode().split('\n')
        conn.close()
        notes=[line[7:].split(' ',1) for line in lines if line.startswith(': call ')]
        at=[i for i,line in enumerate(lines) if line.startswith('data: ') and 'tool_calls' in line][0]
        assert ''.join(json.loads(text) for _,text in notes)==written[9:] and len(notes)>50
        ids={i for i,_ in notes}
        sent=choice(json.loads(lines[at][6:]))['delta']['tool_calls'][0]['id']
        assert len(ids)==1 and sent=='call_'+ids.pop()+'_0'
        assert max(i for i,line in enumerate(lines) if line.startswith(': call '))<at
        conn,r=open_request(chat('no call',stream=True,**opts))
        assert b': call ' not in r.read()
        conn.close()
        for bad in (tool[:-2],tool.replace('tap','unknown'),tool.replace('64','false'),
                    tool.replace('element','other'),tool+'junk',tool.replace('element','label')):
            assert choice(request(chat(bad,**opts)))['message']=={'role':'assistant','content':bad}
        # values as Python writes them, and properties of more than one type
        kinds={'type':'function','function':{'name':'set','parameters':{'type':'object','properties':{
            'on':{'type':'boolean'},'tags':{'type':'array'},'more':{'type':'object'},'note':{'type':['string','null']},'n':{'type':'integer'}}}}}
        one=lambda key,value: f'<tool_call>\n<function=set>\n<parameter={key}>\n{value}\n</parameter>\n</function>\n</tool_call>'
        for key,value,want in (
            ('on','True',True),('on','False',False),('on','true',True),('n','-3',-3),
            ('tags',"['home', 'food']",['home','food']),('tags','["a", \'b\']',['a','b']),('tags','[]',[]),
            ('tags',r"""["it's", 'say "hi"', 'don\'t', 'True, None', 'a\\b\n\xe9\u00fc', None, 1e5, -2]""",
             ["it's",'say "hi"',"don't",'True, None','a\\b\néü',None,1e5,-2]),
            ('more',"{'a': {'b': [True, 1.5]}, 'ü 😀': None}",{'a':{'b':[True,1.5]},'ü 😀':None}),
            ('note','None',None),('note','null',None),('note','True',"True"),('note',"it's None","it's None")):
            m=choice(request(chat(one(key,value),tools=[kinds])))['message']
            assert 'tool_calls' in m,(key,value)
            got=json.loads(m['tool_calls'][0]['function']['arguments'])
            assert got=={key:want} and type(got[key]) is type(want),(key,value,got)
        for key,value in (('on','Yes'),('on','TrueFalse'),('on','None'),('on',"'True'"),('tags',"['a"),('tags',"['a' 'b']"),
                          ('tags','[Truest]'),('tags','(1, 2)'),('more',"{'a'}"),('n','True'),('n',"'3'")):
            assert choice(request(chat(one(key,value),tools=[kinds])))['message']=={'role':'assistant','content':one(key,value)},(key,value)
        truncated=choice(request(chat(tool,max_completion_tokens=len(tool),**opts)))
        assert truncated['finish_reason']=='length' and 'tool_calls' not in truncated['message']
        assert 'tool_calls' not in choice(request(chat(tool,tool_choice='none',**opts)))['message']
        assert request(chat('error'),500)['error']['message']=='Generation interrupted'
        assert 'error' in request(chat('error',stream=True))[-1]
        # Issue a tool follow-up as soon as the terminal event arrives,
        # before consuming usage or closing the first HTTP response.
        for _ in range(20):
            previous,stream=open_request(chat(tool,stream=True,stream_options={'include_usage':True},**opts))
            assert stream.status==200
            while True:
                line=stream.readline()
                assert line,'missing terminal event'
                if line.startswith(b'data: ') and choice(json.loads(line[6:]))['finish_reason']=='tool_calls':
                    break
            assert choice(request(chat('follow-up')))['message']['content']=='follow-up'
            stream.read()
            previous.close()
        conn,r=open_request(chat('wait',stream=True))
        assert r.status==200 and b'assistant' in r.readline()
        assert request(path='/health',auth=None)['status']=='ok'
        # one request waits for its turn, another is refused at once
        queued=[]
        waiter=threading.Thread(target=lambda: queued.append(request(chat('queued'))))
        waiter.start()
        time.sleep(.5)
        assert request(chat('busy'),503)['error']
        r.close()
        conn.close()
        waiter.join(10)
        assert queued and choice(queued[0])['message']['content']=='queued'
        end=time.monotonic()+3
        while True:
            c,resp=open_request(chat('free'))
            status=resp.status
            resp.read()
            c.close()
            if status==200: break
            assert status==503 and time.monotonic()<end,'cancellation failed to release session'
            time.sleep(.03)
    with server([test],think=True):
        assert choice(request(chat('hidden</think>ok')))['message']['reasoning_content']=='hidden'
        assert choice(request(chat('ok',reasoning_effort='off')))['message']['content']=='ok'
    print('HTTP auth, errors, SSE, UTF-8, tool calls, cancellation, health and busy handling passed.')

def fixtures(shards,folder):
    rows=[(Path(folder)/f'req{i}.json').read_bytes() for i in (1,2,3)]
    payload=b''.join(json.dumps(json.loads(row)).encode()+b'\n' for row in rows)
    rendered=subprocess.check_output([test,*shards],input=payload)
    pairs=[json.loads(line) for line in rendered.splitlines()]
    assert len(pairs)==3 and len(set(p[0] for p in pairs))==1
    all_text=[pairs[0][0]]+[p[1] for p in pairs]
    encoded=subprocess.check_output([engine,*shards,'encode',*['1'+s for s in all_text]])
    ids=[row.split() for row in encoded.splitlines()]
    assert [len(row) for row in ids]==[2929,2959,4723,4786]
    for row in ids[1:]: assert row[:2929]==ids[0]
    print('Buddy request token counts and common 2929-token prefix matched.')

def real(shards):
    flags=['--gguf-dot','--parallel-experts','--mtp','--thermal']
    # BUDDY_TEST_FLAGS: extra engine options before the shards, e.g. the GPU path:
    # '--cache-mib 5120 --readers 8 --gpu-layers --overlay experts-q8-2bit.bme'
    flags+=os.environ.get('BUDDY_TEST_FLAGS','').split()
    with server([engine,*flags,*shards,'serve','0','fixture']) as logs:
        basic()
        assert request(chat('hi',max_tokens=32768),400)['error']
        prompt='What is 2+2? Answer with a digit.'
        first=request(chat(prompt,max_tokens=4))
        text=choice(first)['message']['content']
        assert text and '4' in text,text
        events=request(chat(prompt,stream=True,max_tokens=4,stream_options={'include_usage':True}))
        assert streamed(events)==text and events[-1]['usage']==first['usage']
        more=chat('And 3+3?',max_tokens=3)
        more['messages']=[{'role':'user','content':prompt},{'role':'assistant','content':text},*more['messages']]
        follow=choice(request(more))['message']['content']
        assert '6' in follow,follow
        data=os.pread(logs.fileno(),100000,0)
        assert b'source=system' in data and b'source=conversation' in data,data[-800:]
        assert prompt.encode() not in data
        print('Live Qwen answers',repr(text),repr(follow),'usage',first['usage'])
        print(*[s.decode() for s in data.splitlines() if b'reused_tokens' in s],sep='\n')

if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('--real',nargs=2)
    args.add_argument('--fixtures',nargs=3)
    a=args.parse_args()
    if a.fixtures: fixtures(a.fixtures[:2],a.fixtures[2])
    if a.real: real(a.real)
    if not a.real and not a.fixtures: contract()
