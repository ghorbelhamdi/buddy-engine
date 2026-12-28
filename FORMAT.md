# BME1 model format

BME1 is a little-endian, memory-mappable container. Each input GGUF shard
produces one output file. Models can mix original and converted shards.
Use one consistent source revision across all shards.

## Layout

* 32-byte header. Magic bytes `BME1`, uint32 flags (0 complete, 1 overlay),
  uint64 tensor count, uint64 metadata count, uint64 metadata byte count.
* A verbatim GGUF v3 key/value region. This preserves vocabulary and template
  strings, including key order. The source quantization metadata describes
  the input. The output directory determines weight encoding.
* Tensor directory. Each record contains uint32 encoding, uint32 rank,
  uint64 payload offset, uint64 byte length, four uint64 axis lengths (unused
  axes are 1), then a uint64 name byte count and the name bytes.
* Pad the directory to a 4 KiB boundary. Offsets are relative to that boundary.
  Every tensor begins on another 4 KiB boundary. Rows run along dimension
  zero, with higher dimensions in ascending stride order. Routed experts are
  contiguous groups of dimension-one rows.

The encoding field uses GGML type numbers for preserved data. Values 65538
and 65540 select 2-bit and 4-bit symmetric blocks. A block stores one little
endian float32 scale followed by 16 or 32 code bytes. For channel i from 0
through 63 and b bits per value, compute vector v = floor(i/16), group
g = floor(v*b/8), byte j = 16*g + (i mod 16), shift s = (v*b mod 8).
Extract b bits starting at bit s in byte j. The decoded value is
scale times (2*code - (2^b-1)). Storage is 2.5 or 4.5 bits/weight including
the scale. No activation data is persisted.

Routed experts have more encodings: see "Smaller routed experts" below.

The initial pack policy uses two bits for routed expert projections, four
for other eligible matrices, original precision for routing and norms and
rows that cannot be divided into complete blocks. Input weights must be
supported by the row decoder. The converter handles GGUF Q8_0 and BF16.
It does not accept Hugging Face safetensors directly.

An overlay is a subset of packed replacements for the tensors of a model.
It needs the source model, checks the first shard's metadata and matched
tensor shapes, and does not verify the full base weight hash. Use a known
matching first shard. Do not mix untrusted files.

## Smaller routed experts

Overlays can hold the routed experts of layers 0 to 39 in shorter encodings.
Reading experts from storage limits the speed, so bytes matter here.

| Name | Encoding | a, b | Weights in bytes | gate/up matrix | down matrix |
|---|---|---|---|---|---|
| block2 | 0x10002 | 2, 3 | 64 in 20 | 327,680 | 327,680 |
| plane2 | 0x10012 | 2, 3 | 256 in 68 | 278,528 | 278,528 |
| trit | 0x10013 | 1, 1 | 512 in 108 | 221,184 | 221,184 |
| five | 0x10015 | 1, 2 | 128 in 40 | 327,680 | 327,680 |
| bank | 0x10020 | | one encoding an expert | | |

A weight is scale * (a * code - b). Codes are unsigned, 0 to 3 in the 2-bit
encodings, 0 to 2 in trit and 0 to 4 in five. Every row is whole 32-bit words.
Integers are little endian. An encoding with bit 0x100 set (0x10113, 0x10115)
holds weights for rotated inputs, see below. Only trit and five may have it.

**plane2.** A row of n blocks of 64 weights starts with n scale bytes, one a
block, then n times 16 code bytes, laid out as in block2. The width is a
multiple of 256. Scale byte 0 is zero. Any other k is
(32 + k mod 32) * 2^(floor(k/32) - 14), a float with 3 exponent and 5 mantissa
bits: its float32 bits are (k << 18) + (118 << 23). It reaches from 0.00201 to
0.4922 and is at most 1.6% off. The converter refuses scales outside of it.

**trit.** 512 weights in 108 bytes. Bytes 0 to 3 are the scales of its four
parts of 128 weights: 0 is zero, any other k is 2^((k - 328) / 32). Bytes 4 + 2s
and 5 + 2s hold four digits each and belong to part s, bytes 12 + 24s to
35 + 24s hold five each. A byte is a fraction of 256: multiply it by 3, and the
digit is what passes 256, the most significant first. The number q of n digits
is stored as ceil(256 q / 3^n). For weight r of the 32 in group c (0 to 3) of
part s, with Q the bytes from 12 + 24s:

| r | byte | digit |
|---|---|---|
| 0 to 19 | Q[4c + r mod 4] | floor(r / 4) |
| 20 to 23 | Q[16 + 2c] | r - 20 |
| 24 to 27 | Q[17 + 2c] | r - 24 |
| 28, 29 | Q[16 + 2c], Q[17 + 2c] | 4 |
| 30, 31 | byte 4 + 2s + floor(c / 2) | 2 (c mod 2) + r - 30 |

**five.** 128 weights in 40 bytes. Group c (0 to 3) of 32 weights has bytes
A[j] = 8c + j and B[j] = 8c + 4 + j, j from 0 to 3. Bytes 32 to 37 are one 48-bit
integer H, bytes 38 and 39 the scale as float16. Digits come out of a fraction as
in trit, with 5 for 3. Weights 4i + j (i = 0 to 2) are the digits of
A[j] & 254, weights 12 + 4i + j those of B[j] & 254, and weights 24 + 4i + j
(i = 0, 1) those of 8P, where P has bit 0 of A[j], bit 0 of B[j], and then the
three bits of H from bit 12c + 3j on.

**bank.** A tensor of rank 3 whose matrices differ in encoding. Its first 4 KiB
page is an index of 16-byte records in expert order: uint64 offset from the
start of the tensor, uint32 encoding, uint32 byte count. The rest of the page is
zero. The matrices follow in the same order, each on a 4 KiB boundary. The
directory record holds the whole byte count.

**Rotated inputs.** A matrix with bit 0x100 is multiplied with R(x) instead of
x. Its outputs are the usual ones. R multiplies each value by its sign, then
transforms every 512 values v on their own:

    R(x)[i] = 1/sqrt(512) * sum over j of (-1)^popcount(i & j) * sign[j] * x[j]

The signs are the int8 (encoding 24) tensors `rotation.signs.2048.weight` for
gate and up, `rotation.signs.512.weight` for down, +1 or -1, the same in every
layer. They must be in the overlay when a matrix needs them. The transform is
its own inverse, so undoing R is the transform first, then the signs. R twice is
not the identity. A row in the plain basis is that inverse of the stored row.
The `row` command prints rows as stored. The shared expert and the draft block
always take plain inputs.

Three modes of the converter make such an overlay from one of block2 experts:

```sh
build/buddy-convert experts.bme smaller.bme shrink
build/buddy-convert --with experts.bme "$TERNARY" smaller.bme mix
build/buddy-convert --with experts.bme "$TERNARY" smaller.bme ternary
```

`shrink` copies the codes and rounds the scales (plane2). `ternary` takes all
routed experts from a GGUF file with ternary and five-level stacks, byte for
byte. `mix` takes from it only the ternary gate and up matrices, the rest as
`shrink` does. Tensor names after the mode limit the output to those tensors.
Before the file gets its name, it is read back and compared with its sources.
The model for which this was written is TernaryNet's T-Qwen4-35B-A3B (weights
under Apache-2.0). An overlay made from it contains their weights.

Engines that do not know these encodings refuse the file.

## Conversion

```sh
build/buddy-convert "$FIRST" - plan
build/buddy-convert "$FIRST" first.bme pack
build/buddy-convert "$SECOND" second.bme pack
build/buddy-engine first.bme second.bme inspect
build/buddy-engine --shards 2 first.bme second.bme inspect
```

The optional `--shards N` form accepts N paths in split order. The default
is two. Conversion refuses to overwrite an existing destination. Mode
`copy` changes the directory format but retains all input encodings.
Use the following for a selective test of one layer.

```sh
build/buddy-convert "$FIRST" subset.bme overlay blk.0.ffn_gate_exps.weight blk.0.hc_attn_up.weight
build/buddy-engine --overlay subset.bme "$FIRST" "$SECOND" forward 760 >one.f32
```

## Low-disk conversion

On Linux or WSL with renameat2 support and a case-sensitive filesystem,
feed a trusted GGUF stream to the wrapper. It hashes the source while
the converter processes it. Only a matching input produces a published file.

```sh
python3 tools/stream_pack.py "$SOURCE_SHA256" shard.bme < "$SOURCE_GGUF"
```

The producer can also be a pipe instead of a local file. The stream header
including padding must fit in 32 MiB. The input is consumed in offset order
with small tiles. Only the output file needs to fit on local disk. A failure
requires restarting that shard. Validate source provenance independently.
This procedure has been tested on small generated data including a gap
larger than the header buffer. Full Q8_0/BF16 conversion is pending.

## A finetune that changed few tensors

Many finetunes leave most tensors as they were. Compare first: when the routed experts are the same, the overlay stays,
and only the changed tensors have to be downloaded.

```sh
python3 -I tools/assemble_shard.py "$FIRST" plan.json tuned-00001-of-00002.gguf
build/buddy-engine --overlay experts.bme tuned-00001-of-00002.gguf "$SECOND" inspect
```

The plan (format at the top of the script) names the remote file, type and offset of each changed tensor. The rest is
copied from `$FIRST`, and so is the metadata, because an overlay is checked against it. The routed experts stay holes of
a sparse file, under a type the engine cannot multiply: without an overlay it stops with "row format unsupported".
Copy such a file with a tool that keeps holes. With `--gpu-layers` the changed matrices must be Q8_0, Q4_K or Q5_K.

## Paired quality runs

```sh
python3 tests/quality.py "$FIXTURES"
python3 tools/quality.py sample.txt --reference "$FIRST" "$SECOND" --candidate first.bme second.bme
python3 tools/quality.py sample.txt --reference "$FIRST" "$SECOND" --overlay subset.bme
python3 tools/quality.py sample.txt --reference "$FIRST" "$SECOND" --reference-overlay experts.bme --overlay smaller.bme \
    --options "--gpu-layers --gguf-dot --cache-mib 2560 --readers 8"
```

Use a fixed non-sensitive UTF-8 sample (2–513 tokens). The first token is
context. For the remaining tokens the tool calculates the mean negative log
likelihood and its exponential, perplexity. It checks matching token IDs and
vocabulary sizes before comparing scores. Record model revisions and hashes
with the JSON. The output contains token IDs, so avoid private input.
For deployment decisions, repeat across representative text and agent
prompts. A single short example is only an arithmetic smoke test.
