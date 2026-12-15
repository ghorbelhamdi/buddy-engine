"""Regenerate the embedded Vulkan 1.0 compute shader with glslc."""
from pathlib import Path
import struct
import subprocess

root = Path(__file__).resolve().parents[1]
shader = root / 'shaders/output.comp'
raw = subprocess.check_output(['glslc', '--target-env=vulkan1.0', '-O', shader, '-o', '-'])
words = [f'0x{x:08x},' for x, in struct.iter_unpack('<I', raw)]
with (root / 'src/output_spv.inc').open('w') as f:
    print('// SPDX-License-Identifier: Apache-2.0', file=f)
    print('// Generated from shaders/output.comp by tools/shader.py', file=f)
    for i in range(0,len(words),8):
        print(' '.join(words[i:i+8]),file=f)
