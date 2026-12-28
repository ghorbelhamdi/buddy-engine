"""Small deterministic GGUF -> BME conversion, including selected overlay and corruption tests."""
from pathlib import Path
from struct import pack, unpack, pack_into
import subprocess as sp
import tempfile
import hashlib
import sys

build=Path(__file__).resolve().parents[1]/'build'
convert=build/'buddy-convert'
engine=build/'buddy-engine'

def string(s):
    b=s.encode()
    return pack('<Q',len(b))+b

def shard(path,number,tensors,gap=0,total=4):
    meta={'split.no':(2,pack('<H',number)), 'split.count':(2,pack('<H',2)),
          'split.tensors.count':(5,pack('<i',total))}
    if not number:
        meta['general.architecture']=(8,string('qwen4exp'))
        meta['tokenizer.ggml.tokens']=(9,pack('<IQ',8,2)+string('a')+string('b'))
    hdr=pack('<4sIQQ',b'GGUF',3,len(tensors),len(meta))
    for k,(t,v) in meta.items():
        hdr+=string(k)+pack('<I',t)+v
    data=bytes(gap)
    for name,dims,ty,content in tensors:
        hdr+=string(name)+pack('<I',len(dims))+pack('<'+'Q'*len(dims),*dims)+pack('<IQ',ty,len(data))
        data+=content
        data+=bytes(-len(data)%32)
    path.write_bytes(hdr+bytes(-len(hdr)%32)+data)

def run(*argv,ok=True):
    proc=sp.run(argv,capture_output=True)
    if proc.returncode!=int(not ok):
        raise RuntimeError((argv,proc.returncode,proc.stderr))
    return proc.stdout

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    s1,s2,b1,b2,overlay,copy,bad=[root/k for k in ('s1','s2','b1','b2','overlay','copy','bad')]
    bf16=lambda n: pack('<HH',0x3f80,0xbf80)*(n//2)
    q8=pack('<e',0.5)+bytes([2,250])*16
    expert='blk.0.ffn_gate_exps.weight'
    shard(s1,0,[('token_embd.weight',[128,2],30,bf16(256)),
                (expert,[128,3,2],8,q8*24),
                ('blk.0.ffn_gate_inp.weight',[128,2],0,pack('<f',1)*256)])
    shard(s2,1,[('per_layer_token_embd.weight',[128,3],30,bf16(384))])
    run(convert,s1,b1,'plan')
    assert not b1.exists()
    run(convert,s1,b1,'pack')
    run(convert,s2,b2,'pack')
    run(convert,s1,copy,'copy')
    run(convert,s1,overlay,'overlay',expert,'token_embd.weight')
    # Force reads past the bounded header, including a large gap.
    distant=root/'distant'
    shard(distant,1,[('per_layer_token_embd.weight',[128,3],30,bf16(384))],33<<20)
    digest=hashlib.sha256(distant.read_bytes()).hexdigest()
    streamed=root/'streamed'
    tool=build.parent/'tools/stream_pack.py'
    for source,sha in ((s2,'0'*64),(distant,digest)):
        with source.open('rb') as f:
            p=sp.run([sys.executable,tool,sha,streamed],stdin=f,capture_output=True)
        if source==s2:
            assert p.returncode and b'SHA-256 mismatch' in p.stderr and not streamed.exists()
        else:
            assert p.returncode==0 and streamed.read_bytes()==b2.read_bytes(),p.stderr
    short=sp.run([convert,'-',bad,'pack'],input=s2.read_bytes()[:-32],capture_output=True)
    assert short.returncode==1 and not bad.exists()
    assert run(engine,'--shards','2',b1,b2,'inspect')==run(engine,b1,b2,'inspect')
    run(engine,'--shards','1',b1,'inspect',ok=False)
    run(engine,'--shards','3',b1,b2,b2,'inspect',ok=False)
    for args in ((b1,b2),(s1,s2,overlay)):
        assert run(build/'projections',*args).split()[-2:]==[b'0x10002',b'0x10004']
    run(convert,s1,overlay,'overlay',expert,ok=False)
    run(convert,s1,bad,'overlay','unknown',ok=False)
    assert not bad.exists()
    for name,r in [('token_embd.weight',1),(expert,5),('per_layer_token_embd.weight',2),
                   ('blk.0.ffn_gate_inp.weight',1)]:
        expected=run(engine,s1,s2,'row',name,str(r))
        assert run(engine,copy,s2,'row',name,str(r))==expected
        packed=run(engine,b1,b2,'row',name,str(r))
        assert packed==run(engine,'--overlay',overlay,s1,s2,'row',name,str(r))
        assert max(abs(x-y) for x,y in zip(unpack('<128f',packed),unpack('<128f',expected)))<1e-5
    run(engine,overlay,s2,'inspect',ok=False)
    run(engine,'--overlay',b1,s1,s2,'inspect',ok=False)
    content=bytearray(b1.read_bytes())
    header=32+int.from_bytes(content[24:32],'little')
    for pos,val in [(0,0),(4,2),(24,17),(header,0xffffffff),(header+8,1),(header+16,2)]:
        damaged=content.copy()
        pack_into('<I',damaged,pos,val)
        bad.write_bytes(damaged)
        run(engine,bad,b2,'inspect',ok=False)
    bad.write_bytes(content[:4097])
    run(engine,bad,b2,'inspect',ok=False)

# Smaller experts: three experts of one layer, against a made-up input file with ternary and five-level stacks.
import random
rng=random.Random(5)
GATE,UP,DOWN=[f'blk.0.ffn_{p}_exps.weight' for p in ('gate','up','down')]
E,HID=3,4
signs={w:[rng.choice((1,-1)) for _ in range(w)] for w in (256,512,2048)}
floats=lambda n,s: pack(f'<{n}f',*(rng.gauss(0,s) for _ in range(n)))
noise=lambda n: bytes(rng.randrange(256) for _ in range(n))
ternary=lambda rows: noise(rows*432)
five=lambda blocks: b''.join(noise(38)+pack('<e',rng.uniform(.01,.1)) for _ in range(blocks))

def foreign(path,low=(2,0),sizes=0,sign=None,**changed):
    """The input: experts `low` ternary in that order, the others five-level."""
    high=[e for e in range(E) if e not in low]
    place=lambda ids: pack(f'<{E}f',*(ids.index(e) if e in ids else -1 for e in range(E)))
    t={GATE:([2048,HID,len(low)],67,ternary(HID*len(low))),
       UP:([2048,HID,len(low)],67,ternary(HID*len(low))),
       'blk.0.ffn_gate_exps_hi.weight':([2048,HID,len(high)],64,five(16*HID*len(high))),
       'blk.0.ffn_up_exps_hi.weight':([2048,HID,len(high)],64,five(16*HID*len(high))),
       DOWN:([512,16,E],64,five(4*16*E)),
       'blk.0.ffn_gu_map_lo.weight':([1,E],0,place(list(low))),
       'blk.0.ffn_gu_map_hi.weight':([1,E],0,place(high)),
       'something.else':([32],66,bytes(32))}
    t.update(changed.get('tensors',{}))
    names=[n for n in t if '_exps' in n]
    ints=lambda ty,c,v: (9,pack('<IQ',ty,len(v))+pack(f'<{len(v)}{c}',*v))
    flat=sum((signs[w] for w in signs),[])
    if sign is not None: flat[300]=sign
    meta={'general.architecture':(8,string('qwen4exp')),
          'any.hadamard.block_size':(4,pack('<I',512)),
          'any.hadamard.transform':(8,string(changed.get('transform','normalized-sylvester-walsh-hadamard'))),
          'any.hadamard.axis':(8,string('input-last-dimension')),
          'any.hadamard.sign_mode':(8,string('explicit')),
          'any.hadamard.sign_widths':ints(5,'i',list(signs)),
          'any.hadamard.sign_values':ints(5,'i',flat),
          'any.hadamard.weight_names':(9,pack('<IQ',8,len(names))+b''.join(map(string,names))),
          'any.hadamard.block_sizes':ints(4,'I',[sizes]*len(names))}
    hdr=pack('<4sIQQ',b'GGUF',3,len(t),len(meta))
    for k,(ty,v) in meta.items(): hdr+=string(k)+pack('<I',ty)+v
    data=b''
    for n,(dims,ty,content) in t.items():
        hdr+=string(n)+pack('<I',len(dims))+pack(f'<{len(dims)}Q',*dims)+pack('<IQ',ty,len(data))
        data+=content+bytes(-len(content)%32)
    path.write_bytes(hdr+bytes(-len(hdr)%32)+data)
    return t

def directory(b):
    """name -> (position of its record, encoding, dims, content)"""
    count,_,size=unpack('<QQQ',b[8:32])
    at=32+size
    out={}
    for _ in range(count):
        ty,_,offset,n,*dims=unpack('<IIQQ4Q',b[at:at+56])
        length,=unpack('<Q',b[at+56:at+64])
        out[b[at+64:at+64+length].decode()]=(at,ty,dims,offset,n)
        at+=64+length
    base=-(-at//4096)*4096
    return {k:(at,ty,dims,base+o,b[base+o:base+o+n]) for k,(at,ty,dims,o,n) in out.items()}
def records(content): return [unpack('<QII',content[16*i:16*i+16]) for i in range(E)]

def small_scale(k): return (32+k%32)*2.**(k//32-14) if k else 0.
def small_rows(rows,blocks):
    """The 2-bit rows of block2 as rows of plane2, scales as close as a byte allows."""
    out=b''
    for r in range(0,len(rows),20*blocks):
        part=[rows[r+20*i:r+20*i+20] for i in range(blocks)]
        s=[unpack('<f',p[:4])[0] for p in part]
        out+=bytes(min(range(256),key=lambda k:abs(small_scale(k)-v)) if v else 0 for v in s)+b''.join(p[4:] for p in part)
    return out

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    s1,s2,old,t,out,bad=[root/k for k in ('s1','s2','old','t','out','bad')]
    one=pack('<HH',0x3f80,0xbf80)
    shard(s1,0,[('token_embd.weight',[128,2],30,one*128)]+
          [(n,d,0,floats(d[0]*d[1]*d[2],.03)) for n,d in ((GATE,[2048,HID,E]),(UP,[2048,HID,E]),(DOWN,[512,16,E]))],total=5)
    shard(s2,1,[('per_layer_token_embd.weight',[128,3],30,one*192)],total=5)
    run(convert,s1,old,'overlay',GATE,UP,DOWN)
    before=directory(old.read_bytes())
    source=foreign(t)
    def made(*argv):
        out.unlink(missing_ok=True)
        run(convert,*argv)
        run(engine,'--overlay',out,s1,s2,'inspect')
        return directory(out.read_bytes()),run(build/'projections',s1,s2,out).split()[7:]
    small={n:small_rows(before[n][4],before[n][2][0]//64) for n in (GATE,UP,DOWN)}
    # the overlay's own weights
    d,seen=made(old,out,'shrink')
    assert list(d)==[GATE,UP,DOWN] and seen==[b'0x10012']
    for n in d: assert d[n][1]==0x10012 and d[n][2]==before[n][2] and d[n][4]==small[n]
    run(convert,old,out,'shrink',ok=False)
    # mixed and complete
    def stacked(name,e,rows,low=(2,0)):
        """An expert's bytes and encoding as the input has them."""
        hi=e not in low
        ids=[i for i in range(E) if i not in low] if hi else list(low)
        content=source[name.replace('_exps','_exps_hi') if hi else name][2]
        size=rows*(640 if hi else 432)
        return (0x10115 if hi else 0x10113),content[ids.index(e)*size:][:size]
    for mode in ('mix','ternary'):
        d,seen=made('--with',old,t,out,mode)
        assert list(d)==[GATE,UP,DOWN,'rotation.signs.512.weight','rotation.signs.2048.weight']
        assert seen==([b'0x10012',b'0x10113'] if mode=='mix' else [b'0x10113',b'0x10115'])
        for w in (512,2048):
            _,ty,dims,_,content=d[f'rotation.signs.{w}.weight']
            assert ty==24 and dims==[w,1,1,1] and list(unpack(f'{w}b',content))==signs[w]
        for n in (GATE,UP):
            _,ty,dims,at,content=d[n]
            assert ty==0x10020 and dims==[2048,HID,E,1] and at%4096==0 and content[16*E:4096]==bytes(4096-16*E)
            end=4096
            for e,(offset,kind,size) in enumerate(records(content)):
                want,expected=stacked(n,e,HID)
                if want==0x10115 and mode=='mix':
                    want,step=0x10012,len(small[n])//E
                    expected=small[n][e*step:(e+1)*step]
                assert offset%4096==0 and offset>=end and kind==want and content[offset:offset+size]==expected
                end=offset+size
        assert (d[DOWN][1],d[DOWN][4])==((0x10012,small[DOWN]) if mode=='mix' else (0x10115,source[DOWN][2]))
        good=out.read_bytes()
        # rows come out alike whether an expert is read in a bank or alone; a row is 2048 numbers
        assert len(run(engine,'--overlay',out,s1,s2,'row',GATE,str(E*HID-1)))==8192
        run(engine,'--overlay',out,s1,s2,'row',GATE,str(E*HID),ok=False)
        def damaged(position,value):
            b=bytearray(good); b[position:position+len(value)]=value
            bad.write_bytes(b)
            run(engine,'--overlay',bad,s1,s2,'inspect',ok=False)
        _,_,_,at,content=d[GATE]
        first,kind,size=records(content)[0]
        damaged(at,pack('<Q',first+1))              # not on a page
        damaged(at,pack('<Q',0))                    # inside the index
        damaged(at+16,pack('<Q',first))             # over the matrix before it
        damaged(at+32,pack('<Q',1<<40))             # outside the tensor
        damaged(at+8,pack('<I',0x10112))            # rotated weights of a kind that cannot be
        damaged(at+8,pack('<I',0x10020))            # a bank in a bank
        damaged(at+8,pack('<I',8))
        damaged(at+12,pack('<I',size-4))
        damaged(d['rotation.signs.2048.weight'][3]+5,b'\0')
        name=good.index(b'rotation.signs.2048.weight')
        damaged(name,b'rotation.signs.2049.weight') # missing signs
        damaged(name,b'something.unknown..weight.')
        damaged(good.index(GATE.encode()),b'blk.0.ffn_gate_expz.weight')
        run(engine,out,s2,'inspect',ok=False)
    # an ordering of the maps that is not ascending was used above; a different split works too
    source=foreign(t,low=(1,),sizes=512)
    d,_=made('--with',old,t,out,'mix',GATE,UP)
    assert [r[1] for r in records(d[GATE][4])]==[0x10012,0x10113,0x10012] and DOWN not in d
    # inputs that are not what they should be
    out.unlink()
    lo,hi='blk.0.ffn_gu_map_lo.weight','blk.0.ffn_gu_map_hi.weight'
    m=lambda *v: ([1,E],0,pack(f'<{E}f',*v))
    for wrong in (dict(sizes=256),dict(sign=0),dict(sign=3),dict(transform='another'),
                  dict(tensors={lo:m(1,-1,1)}),dict(tensors={lo:m(1,0,-1)}),dict(tensors={lo:m(1,-1,.5)}),
                  dict(tensors={lo:m(1,-1,2)}),dict(tensors={hi:m(-1,-1,-1)}),dict(tensors={hi:m(0,0,-1)}),
                  dict(tensors={DOWN:([512,16,E],64,b''.join(noise(38)+pack('<e',float('nan')) for _ in range(4*16*E)))}),
                  dict(tensors={DOWN:([512,16,E],0,bytes(512*16*E*4))}),
                  dict(tensors={UP:([2048,HID,1],67,ternary(HID))})):
        foreign(t,**wrong)
        run(convert,'--with',old,t,out,'ternary',ok=False)
        assert not out.exists(),wrong
    foreign(t)
    run(convert,'--with',old,t,out,'mix',GATE,ok=False)
    run(convert,'--with',old,t,out,'shrink',ok=False)
    run(convert,'--with',t,old,out,'mix',ok=False)
    run(convert,t,out,'shrink',ok=False)
    run(convert,t,out,'copy',ok=False)              # its encodings are the converter's alone
    # a scale a byte cannot hold stops the conversion
    b=bytearray(old.read_bytes())
    pack_into('<f',b,before[UP][3]+20*7,.6)
    bad.write_bytes(b)
    run(convert,bad,out,'shrink',ok=False)
    assert not out.exists() and sorted(p.name for p in root.iterdir() if '.' in p.name)==[]
print('Smaller experts: contents, banks, maps, signs and refusals passed')
print('BME1 conversion, packed inference, bounds, overlay and no-overwrite checks passed')
