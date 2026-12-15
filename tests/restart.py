"""Cross-process test of the managed server cache, using real local Qwen shards."""
import argparse
import os
from pathlib import Path
import struct
import subprocess
import tempfile
from server import chat,choice,engine,request,server


def check_prefix(path,shards,system):
    rendered=subprocess.check_output([engine,*shards,'render-prefix','off','message','system',system,'','','message','user','never saved','',''])
    encoded=subprocess.check_output([engine,*shards,'encode','1'+rendered.decode()])
    expected=list(map(int,encoded.split()))
    with path.open('rb') as stream:
        magic,version,dot,draft,gpu,npu,parts,overlay=struct.unpack('<8Q',stream.read(64))
        assert (magic,version,dot,draft,gpu,npu,parts,overlay)==(0x3158465059445542,3,1,1,0,0,2,0)
        stream.seek(7*8*(1+parts+overlay),1)
        n=struct.unpack('<Q',stream.read(8))[0]
        assert n==len(expected)
        assert list(struct.unpack(f'<{n}I',stream.read(4*n)))==expected
    assert path.stat().st_mode & 0o077==0
    return n


def main(shards):
    flags=['--gguf-dot','--parallel-experts','--mtp','--thermal']
    cmd=[engine,*flags,*shards,'serve','0','fixture']
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp)/'private'
        path=folder/'buddy-system.bps'
        system='Answer with a single digit.'
        def run(question,expected,system):
            body=chat(question,max_tokens=3)
            body['messages'].insert(0,{'role':'system','content':system})
            with server(cmd,cache=folder) as logs:
                answer=choice(request(body))['message']['content']
                assert expected in answer,answer
                log=os.pread(logs.fileno(),100000,0)
                assert question.encode() not in log and system.encode() not in log
                return log
        first=run('What is 2+2?','4',system)
        assert b'source=none' in first and b'system_cache saved_tokens=' in first,first
        n=check_prefix(path,shards,system)
        old=path.stat()
        assert old.st_size>64000000
        assert folder.stat().st_mode & 0o077==0
        second=run('What is 3+3?','6',system)
        assert f'reused_tokens={n} source=disk'.encode() in second,second
        assert path.stat().st_ino==old.st_ino and path.stat().st_mtime_ns==old.st_mtime_ns
        print(f'After process restart, a new question reused exactly {n} system tokens and answered 6.',flush=True)
        changed='Answer with one digit.'
        third=run('What is 4+4?','8',changed)
        assert b'source=none' in third and b'system_cache saved_tokens=' in third,third
        assert path.stat().st_ino!=old.st_ino
        check_prefix(path,shards,changed)
        assert list(folder.iterdir())==[path]
        print('Changed system prompt forced replacement. File contains only the leading system tokens.')


if __name__=='__main__':
    args=argparse.ArgumentParser()
    args.add_argument('shards',nargs=2)
    main(args.parse_args().shards)
