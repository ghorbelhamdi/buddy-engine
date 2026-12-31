"""MiniCPM5: a tiny made-up file for formats, tokenizer, chat, calls, the slow pass of the CPU and, on a phone, the experts on the GPU.
With --real FILE...: the tokens of tests/mcpm_cases.json (made with the reference tokenizer) in real files."""
import argparse
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import secrets
from struct import pack, unpack
import subprocess as sp
import tempfile

build=Path(__file__).resolve().parents[1]/'build'
probe,engine=build/'mcpm',build/'buddy-engine'
rng=random.Random(3)

def string(s):
    b=s.encode()
    return pack('<Q',len(b))+b
def numbers(v): return pack('<IIQ',9,4,len(v))+pack(f'<{len(v)}I',*v)
def strings(v): return pack('<IIQ',9,8,len(v))+b''.join(map(string,v))

def ask(path,jobs,ok=True):
    r=sp.run([probe,path],input=''.join(json.dumps(j)+'\n' for j in jobs).encode(),capture_output=True)
    if not ok:
        assert r.returncode==1 and r.stderr.startswith(b'mcpm: '),(r.returncode,r.stderr)
        return r.stderr.decode()
    assert r.returncode==0,r.stderr
    return [json.loads(line) for line in r.stdout.splitlines()]

def nibbles(codes): return bytes(codes[i]|codes[i+16]<<4 for i in range(16))
calm=False   # weights a model can calculate with: about 1/16 each, so that no sigmoid ends at 0 or 1
def block(kind):
    """One block of random codes: its bytes, and the weights they stand for."""
    d=rng.choice([.5,-.0625,.001953125,3.])
    if calm: d={'Q4_0':2**-6,'Q4_1':2**-6,'Q5_0':2**-7,'Q3_K':3*2**-11,'Q6_K':3*2**-16}[kind]
    pick=lambda n,k: [rng.randrange(k) for _ in range(n)]
    if kind=='Q4_0':
        c=pick(32,16)
        return pack('<e',d)+nibbles(c),[d*(x-8) for x in c]
    if kind=='Q4_1':
        c,m=pick(32,16),-7.5*d if calm else rng.choice([-.75,.125])
        return pack('<ee',d,m)+nibbles(c),[d*x+m for x in c]
    if kind=='Q5_0':
        c=pick(32,32)
        return pack('<eI',d,sum((x>>4)<<i for i,x in enumerate(c)))+nibbles([x&15 for x in c]),[d*(x-16) for x in c]
    if kind=='Q3_K':
        c,s=pick(256,8),pick(16,64)
        out=bytearray(110)
        for i,x in enumerate(c):
            out[i%32]|=(x>>2)<<(i//32)
            out[32+i//128*32+i%32]|=(x&3)<<(2*(i%128//32))
        for g,x in enumerate(s):
            out[96+g%8]|=(x&15)<<(4 if g>=8 else 0)
            out[104+g%4]|=(x>>4)<<(2*(g//4))
        out[108:]=pack('<e',d)
        return bytes(out),[d*(s[i//16]-32)*(x-4) for i,x in enumerate(c)]
    c,s=pick(256,64),[rng.randrange(-128,128) for _ in range(16)]
    out=bytearray(210)
    for i,x in enumerate(c):
        half,part,byte=i//128,i%128//32,i%32
        out[64*half+32*(part%2)+byte]|=(x&15)<<(4 if part>=2 else 0)
        out[128+32*half+byte]|=(x>>4)<<(2*part)
    out[192:208]=pack('<16b',*s)
    out[208:]=pack('<e',d)
    return bytes(out),[d*s[i//16]*(x-32) for i,x in enumerate(c)]
TYPES={'F32':(0,1),'Q4_K':(12,256),'Q4_0':(2,32),'Q4_1':(3,32),'Q5_0':(6,32),'Q3_K':(11,256),'Q6_K':(14,256)}
def quick(kind,count):
    """As matrix(), for large ones: random codes with one scale, and not the weights."""
    if kind=='F32': return b''.join(pack('<f',rng.gauss(0,1/64)) for _ in range(count)),None
    size,at,d={'Q4_0':(18,[0],2**-6),'Q4_1':(20,[0],2**-6),'Q5_0':(22,[0],2**-7),'Q3_K':(110,[108],2**-11),'Q6_K':(210,[208],2**-16),'Q4_K':(144,[0],2**-13)}[kind]
    blocks=count//TYPES[kind][1]
    data=bytearray(rng.randbytes(size*blocks))
    changes={at[0]:pack('<e',d)}
    if kind=='Q4_1': changes[2]=pack('<e',-7.5*d)
    if kind=='Q4_K': changes[2]=pack('<e',7.5*d)
    for start,value in changes.items():
        for i,b in enumerate(value): data[start+i::size]=bytes([b])*blocks
    return bytes(data),None
def matrix(kind,count):
    if kind=='F32':
        w=[rng.gauss(0,1) for _ in range(count)]
        return pack(f'<{count}f',*w),list(unpack(f'<{count}f',pack(f'<{count}f',*w)))
    parts=[block(kind) for _ in range(count//TYPES[kind][1])]
    return b''.join(p[0] for p in parts),sum((p[1] for p in parts),[])

W,HID,E,USED,HEADS,HEAD,LAYERS=256,256,3,2,4,8,2
KEYS,DENSE,MAKERS=1,512,False   # key heads; the first layer's width; matrices of the types in the makers' file
TEMPLATE=r'''{{- bos_token }}{%- if tools %}{{- "# Tools\n\nYou are provided with some:\n<tools>" }}x{{- '\n</tools>\n\nTool usage guidelines:\n- <function name="f"><param name="p">v</param></function>' }}'''
TOOLS='# Tools\n\nYou are provided with some:\n<tools>\n%s\n</tools>\n\nTool usage guidelines:\n- <function name="f"><param name="p">v</param></function>'
indirect=iter(range(256,512))
byte=[chr(i if 33<=i<=126 or 161<=i<=172 or i>=174 else next(indirect)) for i in range(256)]
spell=lambda s: ''.join(byte[b] for b in s.encode())
MERGES=['1 1','11 1','111 1','a b',byte[32]+' '+byte[32],byte[32]+' a','a '+byte[0xcc],byte[10]+' '+byte[10],"' s"]
FIRST=['<s>','</s>','<think>','</think>','<function','</function>','<param','</param>','<tools>','</tools>','<tool_response>','</tool_response>']
VOCAB=FIRST+byte+[m.replace(' ','') for m in MERGES]+['<|im_start|>','<|im_end|>','/think','/no_think']
KINDS=[3 if t in FIRST or i>=len(VOCAB)-4 else 1 for i,t in enumerate(VOCAB)]
KINDS[2]=KINDS[3]=4

def file(path,packed=False,meta={},tensors={},layout=None):
    """A model whose first layer is dense. The changes replace entries, None takes one out. Returns the weights of every tensor and expert."""
    inner,weights=HEADS*HEAD,{}
    t={}
    def add(name,kind,*dims):
        if MAKERS and kind!='F32' and '_exps' not in name: kind='Q6_K' if name in ('output.weight','blk.0.ffn_down.weight','blk.0.attn_v.weight','blk.1.ffn_down_shexp.weight') else 'Q4_K'
        n=1
        for d in dims: n*=d
        data,weights[name]=matrix(kind,n)
        t[name]=(dims,TYPES[kind][0],data)
    add('token_embd.weight','Q4_0',W,len(VOCAB)); add('output_norm.weight','F32',W); add('output.weight','Q6_K',W,len(VOCAB))
    for l in range(LAYERS):
        b=f'blk.{l}.'
        for n in ('attn_norm','ffn_norm'): add(b+n+'.weight','F32',W)
        add(b+'attn_q.weight','Q6_K',W,inner); add(b+'attn_gate.weight','Q4_0',W,inner)
        add(b+'attn_k.weight','Q5_0',W,KEYS*HEAD); add(b+'attn_v.weight','Q3_K',W,KEYS*HEAD); add(b+'attn_output.weight','Q4_1',inner,W)
        end,hid=('_shexp.weight',HID) if l else ('.weight',DENSE)
        add(b+'ffn_gate'+end,'Q5_0',W,hid); add(b+'ffn_up'+end,'Q4_0',W,hid); add(b+'ffn_down'+end,'Q4_1',hid,W)
    for l in range(1,LAYERS): add(f'blk.{l}.ffn_gate_inp.weight','F32',W,E); add(f'blk.{l}.exp_probs_b.bias','F32',E)
    m={'general.architecture':(8,string('minicpm5_moe')),'tokenizer.chat_template':(8,string(TEMPLATE)),
       'tokenizer.ggml.pre':(8,string('minicpm5')),'tokenizer.ggml.tokens':(9,strings(VOCAB)[4:]),
       'tokenizer.ggml.merges':(9,strings(MERGES)[4:]),'tokenizer.ggml.token_type':(9,numbers(KINDS)[4:]),
       'tokenizer.ggml.eos_token_id':(4,pack('<I',1))}
    for k,v in {'block_count':LAYERS,'embedding_length':W,'attention.head_count':HEADS,'attention.head_count_kv':KEYS,'attention.key_length':HEAD,
                'attention.value_length':HEAD,'rope.dimension_count':HEAD,'feed_forward_length':DENSE,'leading_dense_block_count':1,
                'expert_count':E,'expert_used_count':USED,'expert_feed_forward_length':HID,'expert_shared_count':1,'context_length':4096}.items():
        m['minicpm5_moe.'+k]=(4,pack('<I',v))
    for k,v in {'attention.layer_norm_rms_epsilon':1e-6,'rope.freq_base':5e6,'expert_weights_scale':3.66}.items():
        m['minicpm5_moe.'+k]=(6,pack('<f',v))
    m['minicpm5_moe.expert_weights_norm']=(7,b'\1')
    if packed:
        size=HID*W//256*110
        stride=-(-3*size//4096)*4096
        for l in range(1,LAYERS):
            data=bytearray(stride*E)
            for e in range(E):
                for p,at in enumerate((0,size,2*size)):
                    data[e*stride+at:e*stride+at+size],weights[e,p]=matrix('Q3_K',W*HID)
            t[f'blk.{l}.moe_exps_packed.weight']=((stride,1,1,E),24,bytes(data))
        lay={'layout':'expert_major_packed','alignment':4096,'layers':[{'layer':l,'n_expert':E,'n_expert_used':USED,'n_ff_exp':HID,'groups':[
            {'expert_begin':0,'expert_count':E,'expert_stride':stride,'tensor_name':f'blk.{l}.moe_exps_packed.weight','tensors':[
             {'tensor_family':f'ffn_{p}_exps','offset_in_expert':i*size,'bytes_per_expert':size,'type':'Q3_K','ne':[W,HID]}
             for i,p in enumerate(('gate','up','down'))]}]} for l in range(1,LAYERS)]}
        if layout: layout(lay['layers'][0]['groups'][0])
        m['les.moe.layout']=(8,string(json.dumps(lay)))
        m['les.moe.requires']=(9,strings(['moe.expert_major_packed_v1'])[4:])
    else:
        for p,(n,kind) in enumerate((('gate','Q4_0'),('up','Q4_0'),('down','Q4_1'))):
            add(f'blk.1.ffn_{n}_exps.weight',kind,W,HID,E)
            w=weights[f'blk.1.ffn_{n}_exps.weight']
            for e in range(E): weights[e,p]=w[e*W*HID:(e+1)*W*HID]
    for d,changes in ((m,meta),(t,tensors)):
        for k,v in changes.items():
            if v is None: del d[k]
            else: d[k]=v
    head=pack('<4sIQQ',b'GGUF',3,len(t),len(m))+b''.join(string(k)+pack('<I',ty)+v for k,(ty,v) in m.items())
    data=b''
    for n,(dims,ty,content) in t.items():
        head+=string(n)+pack('<I',len(dims))+pack(f'<{len(dims)}Q',*dims)+pack('<IQ',ty,len(data))
        data+=content+bytes(-len(content)%32)
    path.write_bytes(head+bytes(-len(head)%32)+data)
    return weights

def files(root):
    good,bad=root/'good',root/'bad'
    for packed in (False,True):
        weights=file(good,packed)
        jobs,want=[],[]
        for name,w in weights.items():
            if isinstance(name,str):
                columns=32 if 'attn_output' in name else 3 if name.endswith('bias') else 512 if name=='blk.0.ffn_down.weight' else W
                for r in {0,len(w)//columns-1}: jobs.append({'row':[name,r]}); want.append(w[r*columns:(r+1)*columns])
            else:
                for r in (0,77,HID-1): jobs.append({'expert':[1,*name,r]}); want.append(w[r*W:(r+1)*W])
        got=ask(good,jobs)
        for j,w,g in zip(jobs,want,got,strict=True):
            assert list(unpack(f'>{len(w)}f',bytes.fromhex(g['row'])))==list(unpack(f'<{len(w)}f',pack(f'<{len(w)}f',*w))),j
        assert ('blk.1.moe_exps_packed.weight' in sp.check_output([engine,'--shards','1',good,'inspect'],text=True))==packed
        ask(good,[{'expert':[1,E,0,0]}],ok=False)
        ask(good,[{'expert':[0,0,0,0]}],ok=False)
    u32=lambda v: (4,pack('<I',v))
    key='minicpm5_moe.'
    for change in (dict(tensors={'blk.1.exp_probs_b.bias':None}),dict(tensors={'blk.0.attn_q_norm.weight':((W,),0,bytes(4*W))}),
                   dict(tensors={'output_norm.weight':((W//2,),0,bytes(2*W))}),dict(tensors={'blk.1.ffn_up_exps.weight':None}),
                   dict(meta={key+'expert_gating_func':u32(1)}),dict(meta={key+'rope.scaling.type':(8,string('yarn'))}),
                   dict(meta={key+'expert_used_count':u32(E+1)}),dict(meta={key+'attention.value_length':u32(4)}),
                   dict(meta={key+'block_count':u32(3)}),dict(meta={key+'block_count':None}),dict(meta={key+'expert_weights_norm':(7,b'\0')}),
                   dict(meta={'tokenizer.ggml.pre':(8,string('qwen4'))}),dict(meta={'general.architecture':(8,string('minicpm5'))}),
                   dict(packed=True,meta={'les.moe.requires':(9,strings(['other'])[4:])}),dict(packed=True,meta={'les.moe.layout':None}),
                   dict(packed=True,layout=lambda g: g['tensors'].pop()),dict(packed=True,layout=lambda g: g.update(expert_stride=4096)),
                   dict(packed=True,layout=lambda g: g['tensors'][1].update(offset_in_expert=0)),
                   dict(packed=True,layout=lambda g: g['tensors'][2].update(offset_in_expert=1<<40)),
                   dict(packed=True,layout=lambda g: g['tensors'][0].update(type='Q4_0')),
                   dict(packed=True,layout=lambda g: g.update(expert_count=E-1))):
        file(bad,**change)
        ask(bad,[],ok=False)
    file(good,meta={key+'expert_gating_func':u32(2)},tensors={'blk.1.ffn_gate_inp_pred.weight':((W,E),0,bytes(4*W*E))})
    ask(good,[])
    file(good)
    r=sp.run([engine,'--cache-mib','64','--shards','1',good,'serve','0'],capture_output=True)
    assert r.returncode==1 and b'unknown command for MiniCPM5' in r.stderr
    r=sp.run([engine,'--overlay',good,'--shards','1',good,'inspect'],capture_output=True)
    assert r.returncode==1 and b'overlays are for Qwen4' in r.stderr
    return good

def by_hand(weights,ids):
    """The model written out in Python's doubles, a token at a time. Returns the scores after every token, and the experts taken."""
    f32=lambda v: unpack('<f',pack('<f',v))[0]
    eps,theta,scale=f32(1e-6),5e6,f32(3.66)
    sig=lambda v: 1/(1+math.exp(-v))
    rows=lambda w,c: [w[i:i+c] for i in range(0,len(w),c)]
    named={k:rows(v,HEADS*HEAD if 'attn_output' in k else 512 if k=='blk.0.ffn_down.weight' else W) for k,v in weights.items()
           if isinstance(k,str) and '_exps' not in k}
    experts={e:[rows(weights[e,p],W) for p in range(3)] for e in range(E)}
    times=lambda m,x: [math.fsum(a*b for a,b in zip(r,x,strict=True)) for r in m]
    def norm(x,name):
        n=math.sqrt(math.fsum(v*v for v in x)/len(x)+eps)
        return [v/n*w for v,w in zip(x,named[name][0],strict=True)]
    def turn(v,pos):
        out=list(v)
        for i in range(HEAD//2):
            a,b,angle=v[i],v[i+HEAD//2],pos*theta**(-i/(HEAD//2))
            out[i]=a*math.cos(angle)-b*math.sin(angle); out[i+HEAD//2]=b*math.cos(angle)+a*math.sin(angle)
        return out
    def block(gate,up,down,x): return times(down,[g*sig(g)*u for g,u in zip(times(gate,x),times(up,x))])
    kept,scores,taken=[[],[]],[],[]
    for pos,token in enumerate(ids):
        x=named['token_embd.weight'][token]
        for l in range(2):
            m=lambda name: named[f'blk.{l}.{name}.weight']
            h=norm(x,f'blk.{l}.attn_norm.weight')
            q,gate=times(m('attn_q'),h),times(m('attn_gate'),h)
            kept[l].append((turn(times(m('attn_k'),h),pos),times(m('attn_v'),h)))
            out=[]
            for a in range(HEADS):
                query=turn(q[a*HEAD:(a+1)*HEAD],pos)
                s=[math.exp(sum(x*y for x,y in zip(query,k))/math.sqrt(HEAD)) for k,_ in kept[l]]
                out+=[sum(w*v[i] for w,(_,v) in zip(s,kept[l]))/sum(s)*sig(gate[a*HEAD+i]) for i in range(HEAD)]
            x=[a+b for a,b in zip(x,times(m('attn_output'),out))]
            h=norm(x,f'blk.{l}.ffn_norm.weight')
            end='_shexp' if l else ''
            y=block(m('ffn_gate'+end),m('ffn_up'+end),m('ffn_down'+end),h)
            if l:
                s=[sig(v) for v in times(m('ffn_gate_inp'),h)]
                bias=weights['blk.1.exp_probs_b.bias']
                chosen=sorted(range(E),key=lambda e: -(s[e]+bias[e]))[:2]
                taken.append(chosen)
                for e in chosen: y=[a+scale*s[e]/sum(s[c] for c in chosen)*b for a,b in zip(y,block(*experts[e],h))]
            x=[a+b for a,b in zip(x,y)]
        scores.append(times(named['output.weight'],norm(x,'output_norm.weight')))
    return scores,taken

def layers(root):
    """The slow pass against by_hand, both layouts of the experts, together and one by one, then generate."""
    global calm
    calm=True
    path=root/'calm'
    ids=[0,270,33,80,80,41,268,VOCAB.index('</think>'),99]
    run=lambda *a,ok=True: sp.run([engine,*a[0],'--shards','1',path,*map(str,a[1:])],check=ok,capture_output=True)
    for packed in (False,True):
        weights=file(path,packed,tensors={'blk.1.exp_probs_b.bias':((E,),0,pack('<3f',250.0625,250.03125,250))})
        weights['blk.1.exp_probs_b.bias']=[.0625,.03125,0]   # (in doubles their size does not matter)
        want,taken=by_hand(weights,ids)
        assert len(set(map(frozenset,taken)))>1,'the tokens should not all take the same experts'
        together=run([],'batch',*ids).stdout
        got=unpack(f'<{len(ids)*len(VOCAB)}f',together)
        worst=max(math.dist(got[i*len(VOCAB):(i+1)*len(VOCAB)],w)/math.hypot(*w) for i,w in enumerate(want))
        assert worst<3e-6,worst
        assert run([],'forward',*ids).stdout==together,'the result depends on how many tokens are read at once'
        rounded=run(['--round-inputs'],'batch',*ids).stdout
        close=unpack(f'<{len(ids)*len(VOCAB)}f',rounded)
        assert rounded!=together and max(math.dist(close[i*len(VOCAB):(i+1)*len(VOCAB)],w)/math.hypot(*w) for i,w in enumerate(want))<.1
    # greedy writing: every token is the best one after the text so far
    word=lambda i: b''.join(bytes([byte.index(c)]) for c in VOCAB[i]) if KINDS[i]==1 else VOCAB[i].encode()
    start,out=[0,VOCAB.index('a')],b''
    for _ in range(6):
        s=by_hand(weights,start)[0][-1]
        best=max(range(len(s)),key=s.__getitem__)
        if VOCAB[best] in ('</s>','<|im_end|>'): break
        start.append(best); out+=word(best)
    assert run(['--timings'],'generate',6,'<s>a').stdout==out
    for bad in (([],'batch',len(VOCAB)),([],'batch'),(['--gpu-layers'],'batch',1),(['--thermal'],'generate',1,'a')):
        assert run(*bad,ok=False).returncode==1,bad
    calm=False

def gpu(root):
    """The GPU's kernels, on a phone (tests/gpu_mcpm.cpp): everything of the real size, but only 24 experts, and few layers and words."""
    global W,HID,E,USED,LAYERS,matrix,HEADS,HEAD,KEYS,DENSE,MAKERS
    driver=Path('/system/lib64/libvulkan.so')   # (the phone's own; a Linux beside it may bring a software one)
    if not (build/'gpu_mcpm').exists(): return
    if not driver.exists(): return print('No phone GPU here: the kernels of MiniCPM5\'s experts were not run.')
    before=W,HID,E,USED,LAYERS,matrix
    W,HID,E,USED,LAYERS,matrix=2048,512,24,16,3,quick
    try: file(root/'gpu',packed=True)
    finally: W,HID,E,USED,LAYERS,matrix=before
    env={**os.environ,'LD_PRELOAD':str(driver)}
    sp.run([build/'gpu_mcpm',root/'gpu','check'],check=True,env=env)
    run=lambda *a: sp.run([engine,*a,'--shards','1',root/'gpu','generate','8','ab'],capture_output=True,env=env)
    for r in (run('--gpu-experts','--cache-mib','64'),run('--round-inputs')): assert r.returncode==0,r.stderr
    assert run('--gpu-experts','--cache-mib','8').returncode==1 and run('--gpu-layers','--cache-mib','64').returncode==1
    (root/'gpu').unlink()

    before=W,HID,E,USED,LAYERS,matrix,HEADS,HEAD,KEYS,DENSE,MAKERS
    words,kinds=list(VOCAB),list(KINDS)
    W,HID,E,USED,LAYERS,matrix,HEADS,HEAD,KEYS,DENSE,MAKERS=2048,512,24,16,3,quick,32,128,2,8192,True
    VOCAB[-4:-4]=[f'<unused{i}>' for i in range(-len(VOCAB)%256)]; KINDS[-4:-4]=[3]*(len(VOCAB)-len(KINDS))
    try: file(root/'whole',packed=True)
    finally: W,HID,E,USED,LAYERS,matrix,HEADS,HEAD,KEYS,DENSE,MAKERS=before; VOCAB[:],KINDS[:]=words,kinds
    ids=' '.join(str(rng.randrange(12,262)) for _ in range(140))
    sp.run([build/'gpu_mcpm',root/'whole','layers'],input=ids+'\n',text=True,check=True,env=env)
    sp.run([build/'gpu_mcpm',root/'whole','whole'],check=True,env=env)
    run=lambda *a: sp.run([engine,*a,'--shards','1',root/'whole','generate','40','ab'*40],capture_output=True,env={**env,'BUDDY_LOOKUP':'1'})
    r=run('--timings','--gpu-layers','--cache-mib','100')
    assert r.returncode==0 and b'decode_steps=40' in r.stderr,r.stderr
    assert run('--gpu-layers').returncode==1
    (root/'whole').unlink()

def tokens(path):
    ids={t:i for i,t in enumerate(VOCAB)}
    S=lambda *parts: [ids[p] if p in FIRST+VOCAB[-4:] else ids[spell(p)] for p in parts]
    for text,markers,want in (
        ('1111111 11',False,S('111','111','1',' ','11')),          # threes from the left, though 1111 is a word
        ('  1  a  ',False,S('  ','1',' ',' a','  ')),               # a space joins the word after it, not a number
        ('a1111b',False,S('a','111','1','b')),
        ("'s 'S",False,S("'s",' ',"'",'S')),
        ('\n\n1\n',False,S('\n\n','1','\n')),
        ('</think>/think/thinking/no_think',True,S('</think>','/think','/think','i','n','g','/no_think')),
        ('/think<s>',False,S(*'/think<s>')),('',True,[])):
        assert ask(path,[{'encode':text,'markers':markers}])==[want],text
    # a mark is no part of the word before it: a and the mark's first byte do not merge
    assert ask(path,[{'encode':'a\u0301','markers':False}])==[[ids['a'],ids[byte[0xcc]],ids[byte[0x81]]]]
    assert sp.check_output([engine,'--shards','1',path,'encode','1<s>11'],text=True).split()==[str(ids['<s>']),str(ids['11'])]

def chats(path):
    tool={'type':'function','function':{'name':'f','parameters':{'type':'object','properties':{'p':{'type':'string'}}}}}
    line='{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}}}'
    user={'role':'user','content':'Hi\n'}
    said='<s><|im_start|>user\nHi\n<|im_end|>\n<|im_start|>assistant\n<think>\n'
    call=lambda i,**a: {'id':i,'type':'function','function':{'name':'f','arguments':json.dumps(a,ensure_ascii=False)}}
    system=lambda s: {'role':'system','content':s}
    turn=lambda s: '<s><|im_start|>system\n'+s+'<|im_end|>\n'
    tools=TOOLS%line
    for body,want,prefix in (
        ({'messages':[user],'reasoning_effort':'off'},said+'\n</think>\n\n','<s>'),
        ({'messages':[user],'reasoning_effort':'high'},said,'<s>'),
        ({'messages':[{'role':'developer','content':'Be brief.'},user],'reasoning_effort':'low'},turn('Be brief.')+said[3:],turn('Be brief.')),
        ({'messages':[user],'tools':[tool],'reasoning_effort':'high'},turn(tools)+said[3:],turn(tools)),
        ({'messages':[system('A'),user],'tools':[tool],'reasoning_effort':'high'},turn('A\n\n'+tools)+said[3:],turn('A\n\n'+tools)),
        ({'messages':[system('A<tool_def_sep>B'),user],'tools':[tool],'reasoning_effort':'high'},turn('A'+tools+'B')+said[3:],turn('A'+tools+'B')),
        ({'messages':[user,{'role':'assistant','content':'\nx<think>why\n</think>\n\nSo.','tool_calls':[call('1',p='a & b',n=1.5),call('2',o={'ü':[True,None]})]},
                      {'role':'tool','tool_call_id':'2','content':'two'},{'role':'tool','tool_call_id':'1','content':'one'},
                      {'role':'assistant','content':'','reasoning_content':'\nhm\n','tool_calls':[call('3',p='x ]]> y\n')]},
                      {'role':'tool','tool_call_id':'3','content':''},{'role':'assistant','content':'Done.'},user],'reasoning_effort':'high'},
         said[:-len('<think>\n')]+'<think>\nwhy\n</think>\n\nSo.\n<function name="f"><param name="p"><![CDATA[a & b]]></param><param name="n">1.5</param></function>\n'
         '<function name="f"><param name="o">{"ü": [true, null]}</param></function><|im_end|>\n'
         '<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>\n'
         '<|im_start|>assistant\n<think>\nhm\n</think>\n\n<function name="f"><param name="p"><![CDATA[x ]]> y\n]]></param></function><|im_end|>\n'
         '<|im_start|>user\n<tool_response>\n\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nDone.<|im_end|>\n'+said[3:],'<s>')):
        got,=ask(path,[{'request':body}])
        assert got['text']==want,(got['text'],want)
        assert got['prefix']==prefix,(got['prefix'],prefix)
    # values as Python writes them (the model does)
    functions={'f':{'properties':{'b':{'type':'boolean'},'l':{'type':'array'},'s':{'type':'string'}}}}
    text='<function name="f"><param name="b">True</param><param name="l">[\'a\', "b\'s", None]</param><param name="s">True</param></function>'
    got,=ask(path,[{'calls':text,'functions':functions}])
    assert json.loads(got[0]['function']['arguments'])=={'b':True,'l':['a',"b's",None],'s':'True'},got
    # the tools in front of a chat's own details, so that other chats share them; without such details, last
    os.environ['BUDDY_SYSTEM_CACHE_CUT']="\nToday's date: \n/chats/"
    try:
        for text,want in (("A\nB\n  in /w/chats/7 now\nToday's date: x\nC","A\nB\n\n"+tools+"\n\n  in /w/chats/7 now\nToday's date: x\nC"),
                          ('A\n\nB','A\n\nB\n\n'+tools),('/chats/ first','/chats/ first\n\n'+tools),
                          ('A<tool_def_sep>\nin /chats/7','A'+tools+'\nin /chats/7')):
            got,=ask(path,[{'request':{'messages':[system(text),user],'tools':[tool],'reasoning_effort':'high'}}])
            assert got['prefix']==turn(want),(got['prefix'],turn(want))
    finally:
        del os.environ['BUDDY_SYSTEM_CACHE_CUT']
    print(sp.run([probe,path,'check'],check=True,capture_output=True,text=True).stdout,end='')

def server():
    """The HTTP path with MiniCPM5's format, one byte at a time."""
    if not (build/'api').exists(): return
    key=secrets.token_hex(8)
    p=sp.Popen([build/'api','--minicpm5'],env={**os.environ,'BUDDY_ENGINE_KEY':key,'BUDDY_THINK':'0'},stderr=sp.PIPE,stdout=sp.DEVNULL)
    try:
        port=int(re.search(rb':(\d+)$',p.stderr.readline().strip())[1])
        text='I look.\n<function name="f"><param name="p"><![CDATA[a<b\n]]></param></function>'
        body={'messages':[{'role':'user','content':text}],'stream':True,'tools':[{'type':'function','function':{'name':'f','parameters':{'properties':{'p':{'type':'string'}}}}}]}
        c=http.client.HTTPConnection('127.0.0.1',port,timeout=30)
        c.request('POST','/v1/chat/completions',json.dumps(body),{'Authorization':'Bearer '+key,'Content-Type':'application/json'})
        lines=c.getresponse().read().decode().split('\n')
        c.close()
        events=[json.loads(l[6:])['choices'][0] for l in lines if l.startswith('data: {')]
        assert ''.join(e['delta'].get('content','') for e in events)=='I look.'
        calls=[e['delta']['tool_calls'] for e in events if 'tool_calls' in e['delta']]
        assert len(calls)==1 and json.loads(calls[0][0]['function']['arguments'])=={'p':'a<b\n'} and events[-1]['finish_reason']=='tool_calls'
        assert ''.join(json.loads(l[7:].split(' ',1)[1]) for l in lines if l.startswith(': call '))==text[8:]
    finally:
        p.terminate()
        p.wait(10)
        p.stderr.close()

def real(paths):
    cases=json.loads((Path(__file__).parent/'mcpm_cases.json').read_text())
    for path in paths:
        got=ask(path,[{'encode':c['text'],'markers':True} for c in cases['texts']]+[{'request':c['request']} for c in cases['chats']])
        n=len(cases['texts'])
        for c,g in zip(cases['texts'],got): assert g==c['ids'],(c['name'],g,c['ids'])
        for c,g in zip(cases['chats'],got[n:],strict=True): assert g['text']==c['text'] and g['ids']==c['ids'],(g,c)
        sp.run([probe,path,'check'],check=True,stdout=sp.DEVNULL)
        print(f'{Path(path).name}: {n} texts and {len(got)-n} chats have the reference\'s tokens')

args=argparse.ArgumentParser()
args.add_argument('--real',nargs='+')
a=args.parse_args()
if a.real: real(a.real)
else:
    with tempfile.TemporaryDirectory() as tmp:
        path=files(Path(tmp))
        layers(Path(tmp))
        gpu(Path(tmp))
        tokens(path)
        chats(path)
    server()
    print('MiniCPM5 files, tokenizer, chat format, calls and slow pass passed.')
