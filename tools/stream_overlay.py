#!/usr/bin/env python3
"""Read one GGUF shard from stdin and convert the named tensors into an overlay for another quantization of the
same revision (buddy-convert --base). Publish it only after the whole input matched its trusted SHA-256.

Example (Q8_0 experts over the UD-IQ1_S shard 1, its first 32 MiB saved as iq1s-head.bin):
  curl -fsSL "$Q8_SHARD1_URL" | BUDDY_THREADS=16 python3 tools/stream_overlay.py "$SHA256" iq1s-head.bin \\
      experts.bme $(for i in $(seq 0 39); do echo blk.$i.ffn_gate_exps.weight blk.$i.ffn_up_exps.weight \\
      blk.$i.ffn_down_exps.weight; done)
Write the output on a native Linux filesystem (renameat2 RENAME_NOREPLACE; not /mnt/c on WSL)."""
import argparse
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('sha256', help='trusted SHA-256 of the entire input shard')
    parser.add_argument('base', type=Path, help='head (>= GGUF header) of the shard the overlay is for')
    parser.add_argument('output', type=Path)
    parser.add_argument('tensors', nargs='+')
    parser.add_argument('--converter', type=Path, default=Path(__file__).resolve().parents[1] / 'build/buddy-convert')
    args = parser.parse_args()
    if len(args.sha256) != 64 or any(c not in '0123456789abcdef' for c in args.sha256.lower()):
        parser.error('expected 64 hex digits')
    if args.output.exists():
        parser.error('already exists')
    digest = hashlib.sha256()
    total = 0
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        staged = Path(tmp) / 'overlay.bme'
        cmd = [args.converter, '--base', args.base, '-', staged, 'overlay', *args.tensors]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            with process.stdin as sink:
                while data := sys.stdin.buffer.read(1 << 20):
                    digest.update(data)
                    total += len(data)
                    sink.write(data)
                    if total % (1 << 30) < len(data):
                        print(f'{total >> 30} GiB read', file=sys.stderr, flush=True)
            if process.wait():
                raise SystemExit('conversion failed')
        if digest.hexdigest() != args.sha256.lower():
            raise SystemExit(f'source SHA-256 mismatch ({total} bytes read)')
        libc = ctypes.CDLL(None, use_errno=True)
        if libc.renameat2(-100, os.fsencode(staged), -100, os.fsencode(args.output), 1):
            err = ctypes.get_errno()
            raise OSError(err, os.strerror(err), str(args.output))
    print(f'published {args.output} from {total} verified bytes', file=sys.stderr)


if __name__ == '__main__':
    main()
