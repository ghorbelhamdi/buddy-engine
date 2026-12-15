#!/usr/bin/env python3
"""Read one GGUF from stdin. Publish its converted shard only after SHA-256 verification."""
import argparse
import hashlib
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sha256',help='trusted SHA-256 of the entire input shard')
    parser.add_argument('output',type=Path)
    parser.add_argument('--converter',type=Path,default=Path(__file__).resolve().parents[1]/'build/buddy-convert')
    args=parser.parse_args()
    digest=hashlib.sha256()
    if len(args.sha256)!=64 or any(c not in '0123456789abcdef' for c in args.sha256.lower()):
        parser.error('expected 64 hex digits')
    if args.output.exists():
        parser.error('already exists')
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged=Path(tmp)/'model.bme'
        with subprocess.Popen([args.converter,'-',staged,'pack'],stdin=subprocess.PIPE) as process:
            with process.stdin as sink:
                while data:=sys.stdin.buffer.read(1<<20):
                    digest.update(data)
                    sink.write(data)
            if process.wait():
                raise SystemExit('conversion failed')
        if digest.hexdigest()!=args.sha256.lower():
            raise SystemExit('source SHA-256 mismatch')
        # No overwrite, even with concurrent publishers. PRoot emulates hard
        # links with symlinks, so linking from a temporary directory is unsafe.
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.renameat2(-100,os.fsencode(staged),-100,os.fsencode(args.output),1):
            err=ctypes.get_errno()
            raise OSError(err,os.strerror(err),str(args.output))

if __name__=='__main__':
    main()
