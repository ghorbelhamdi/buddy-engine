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

def shard(path,number,tensors,gap=0):
    meta={'split.no':(2,pack('<H',number)), 'split.count':(2,pack('<H',2)),
          'split.tensors.count':(5,pack('<i',4))}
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
    run(build/'projections',b1,b2)
    run(build/'projections',s1,s2,overlay)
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
print('BME1 conversion, packed inference, bounds, overlay and no-overwrite checks passed')
