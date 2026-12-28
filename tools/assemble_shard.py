#!/usr/bin/env python3
"""Make a first shard for a finetune from a local shard 1 and the few tensors the finetune changed.

  python3 -I tools/assemble_shard.py BASE.gguf PLAN.json OUTPUT.gguf

The output has BASE's metadata byte for byte, so overlays made for BASE fit it. PLAN names, for every tensor but the
routed experts of layers 0 to 39, where its bytes come from:

  {"files": {"q8": {"url": "https://.../resolve/<commit>/x.gguf", "size": 123}},
   "tensors": {"blk.0.ssm_out.weight": {"file": "q8", "type": 8, "offset": 456}, "output.weight": null}}

null copies the tensor from BASE; offset is absolute in the remote file and is checked by the caller. The routed experts
stay holes in a sparse file under type 24, which the engine can neither decode nor multiply: without an overlay that
replaces them, the first use of one stops with "row format unsupported" instead of computing with zeros.

Only the named ranges are downloaded. A broken connection goes on at the exact byte. The download waits while the phone
is not on Wi-Fi (Termux) and stops when less than --keep GB of storage would stay free. Nothing is overwritten."""
import argparse
import ctypes
import hashlib
import http.client
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

LAYOUT = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144), 13: (256, 176), 20: (32, 18), 24: (1, 1), 30: (1, 2)}
WIDTH = [1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8]
HOLE = 24
ROUTED = re.compile(r'blk\.([0-9]|[123][0-9])\.ffn_(gate|up|down)_exps\.weight')


def string(b, p):
    n, = struct.unpack_from('<Q', b, p)
    return b[p + 8:p + 8 + n], p + 8 + n


def header(b):
    """End of the metadata, tensors as [name, dims, type, offset] and the payload's start, of a GGUF v3 file."""
    magic, version, tensors, pairs = struct.unpack_from('<4sIQQ', b, 0)
    if magic != b'GGUF' or version != 3:
        raise SystemExit('expected GGUF v3')
    p, align = 24, 32
    for _ in range(pairs):
        key, p = string(b, p)
        kind, = struct.unpack_from('<I', b, p)
        p += 4
        if key == b'general.alignment':
            align, = struct.unpack_from('<I', b, p)
        count = 1
        if kind == 9:
            kind, count = struct.unpack_from('<IQ', b, p)
            p += 12
        if kind == 8:
            for _ in range(count):
                _, p = string(b, p)
        else:
            p += WIDTH[kind] * count
    meta, out = p, []
    for _ in range(tensors):
        name, p = string(b, p)
        rank, = struct.unpack_from('<I', b, p)
        dims = struct.unpack_from(f'<{rank}Q', b, p + 4)
        kind, offset = struct.unpack_from('<IQ', b, p + 4 + 8 * rank)
        p += 16 + 8 * rank
        out.append([name.decode(), dims, kind, offset])
    return meta, out, -(-p // align) * align, align


def size(dims, kind):
    block, width = LAYOUT[kind]
    n = 1
    for d in dims:
        n *= d
    if dims[0] % block:
        raise SystemExit('bad row width')
    return n // block * width


def on_wifi():
    try:
        out = subprocess.run(['termux-wifi-connectioninfo'], capture_output=True, timeout=20).stdout
        return json.loads(out).get('supplicant_state') == 'COMPLETED'
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return False


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class Remote:
    def __init__(self, url, total):
        self.url, self.total, self.connection, self.checked = url, total, None, 0

    def connect(self):
        while not on_wifi():
            print('not on Wi-Fi, waiting', flush=True)
            time.sleep(20)
        self.checked = time.monotonic()
        url = self.url
        for _ in range(5):      # follow to the storage host once, then keep that connection
            try:
                request = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
                urllib.request.build_opener(NoRedirect).open(request, timeout=30).close()
                break
            except urllib.error.HTTPError as e:
                if e.code not in (301, 302, 303, 307, 308):
                    raise
                url = urllib.parse.urljoin(url, e.headers['Location'])
        self.target = urllib.parse.urlsplit(url)
        self.connection = http.client.HTTPSConnection(self.target.netloc, timeout=60)

    def read(self, start, count, sink):
        done = failures = 0
        while done < count:
            try:
                if self.connection is None or time.monotonic() - self.checked > 20:
                    if self.connection is None or not on_wifi():
                        self.connect()
                    self.checked = time.monotonic()
                path = self.target.path + ('?' + self.target.query if self.target.query else '')
                self.connection.request('GET', path, headers={'Range': f'bytes={start + done}-{start + count - 1}'})
                reply = self.connection.getresponse()
                if reply.status != 206 or reply.headers['Content-Range'] != f'bytes {start + done}-{start + count - 1}/{self.total}':
                    raise OSError(f'unexpected reply {reply.status} {reply.headers["Content-Range"]}')
                while done < count:
                    data = reply.read(min(1 << 20, count - done))
                    if not data:
                        raise OSError('connection ended early')
                    try:
                        sink(data)
                    except OSError as e:     # a full disk or a closed pipe is not a network fault
                        raise RuntimeError(f'cannot write: {e}') from e
                    done += len(data)
                    failures = 0
                reply.read()
            except (OSError, http.client.HTTPException) as e:
                failures += 1
                if failures > 200:
                    raise
                print(f'{type(e).__name__}: {str(e)[:120]}; going on at byte {start + done}', flush=True)
                if self.connection:
                    self.connection.close()
                self.connection = None
                time.sleep(min(30, 1.5 ** min(failures, 9)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('base')
    parser.add_argument('plan')
    parser.add_argument('output')
    parser.add_argument('--keep', type=float, default=3, help='GB of storage to leave free')
    args = parser.parse_args()
    if os.path.lexists(args.output):
        raise SystemExit('already exists')
    base = open(args.base, 'rb')
    head = base.read(32 << 20)
    meta, tensors, payload, align = header(head)
    with open(args.plan) as f:
        plan = json.load(f)
    remote = {k: Remote(v['url'], v['size']) for k, v in plan['files'].items()}
    records, jobs, at, need = b'', [], 0, 0
    names = {t[0] for t in tensors}
    dense = {n for n in names if not ROUTED.fullmatch(n)}
    if set(plan['tensors']) != dense or len(names) - len(dense) != 120:
        raise SystemExit('the plan must name every tensor but the 120 of the routed experts')
    for name, dims, kind, offset in tensors:
        source = plan['tensors'].get(name)
        new = HOLE if name not in dense else source['type'] if source else kind
        count = size(dims, new)
        records += struct.pack('<Q', len(name)) + name.encode() + struct.pack(f'<I{len(dims)}QIQ', len(dims), *dims, new, at)
        if name in dense:
            jobs.append((name, at, count, source, payload + offset))
            need += count
        at += -(-count // align) * align
    start = -(-(meta + len(records)) // align) * align
    stat = os.statvfs(os.path.dirname(os.path.abspath(args.output)))
    if stat.f_bavail * stat.f_frsize < need + args.keep * 1e9:
        raise SystemExit('not enough free storage')
    print(f'{len(jobs)} tensors, {need} bytes, {sum(j[2] for j in jobs if j[3])} of them to download', flush=True)
    part = args.output + '.part'
    digests = {}
    fd = os.open(part, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
    with open(fd, 'r+b') as out:
        out.write(head[:meta] + records)
        out.truncate(start + at)
        for name, offset, count, source, local in jobs:
            digest = hashlib.sha256()
            out.seek(start + offset)

            def sink(data):
                digest.update(data)
                out.write(data)
            if source:
                remote[source['file']].read(source['offset'], count, sink)
            else:
                base.seek(local)
                left = count
                while left:
                    data = base.read(min(left, 1 << 20))
                    if not data:
                        raise SystemExit('truncated base shard')
                    sink(data)
                    left -= len(data)
            digests[name] = digest.hexdigest()
        out.flush()
        os.fsync(out.fileno())
        # read back
        for name, offset, count, _, _ in jobs:
            out.seek(start + offset)
            digest = hashlib.sha256()
            left = count
            while left:
                data = out.read(min(left, 1 << 20))
                digest.update(data)
                left -= len(data)
            if digest.hexdigest() != digests[name]:
                raise SystemExit(f'{name} reads back differently')
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(part), -100, os.fsencode(args.output), 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error), args.output)
    print(f'published {args.output}, {start + at} bytes long, {need} of them tensors', flush=True)


if __name__ == '__main__':
    main()
