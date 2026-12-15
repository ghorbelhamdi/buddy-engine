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

The initial pack policy uses two bits for routed expert projections, four
for other eligible matrices, original precision for routing and norms and
rows that cannot be divided into complete blocks. Input weights must be
supported by the row decoder. The converter handles GGUF Q8_0 and BF16.
It does not accept Hugging Face safetensors directly.

An overlay is a subset of packed replacements for engineering comparisons.
It needs the source model, checks the first shard's metadata and matched
tensor shapes, and does not verify the full base weight hash. Use a known
matching first shard. Do not mix untrusted files.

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

## Paired quality runs

```sh
python3 tests/quality.py "$FIXTURES"
python3 tools/quality.py sample.txt --reference "$FIRST" "$SECOND" --candidate first.bme second.bme
python3 tools/quality.py sample.txt --reference "$FIRST" "$SECOND" --overlay subset.bme
```

Use a fixed non-sensitive UTF-8 sample (2–513 tokens). The first token is
context. For the remaining tokens the tool calculates the mean negative log
likelihood and its exponential, perplexity. It checks matching token IDs and
vocabulary sizes before comparing scores. Record model revisions and hashes
with the JSON. The output contains token IDs, so avoid private input.
For deployment decisions, repeat across representative text and agent
prompts. A single short example is only an arithmetic smoke test.
