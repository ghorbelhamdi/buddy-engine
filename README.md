# Buddy Engine

Runs **Qwen4-35B-A3B on an Android phone**, offline, and also [MiniCPM5-15B-A2.5B](#minicpm5-15b-a25b). It is the engine behind Qwen4 in
[Buddy](https://github.com/ghorbelhamdi/buddy-android), an open-source app whose AI agents use your phone for you.

The model's files are 31 GB. The engine keeps 6 to 7 GB of it in memory and reads the rest from storage when a token
needs it:

- **The dense layers run on the GPU** (Vulkan compute): attention, the recurrent layers, the output head.
- **The experts come from storage.** Each layer has 256 and a token uses 8. The ones used most stay in a cache that the
  GPU reads directly; the others are read when the router picks them.
- **Prompts are read a layer at a time**, up to 1,024 tokens together, so an expert is read once for all of them.
- **Up to four tokens a step.** The model's own draft head guesses one to three tokens ahead and the model checks them
  in the same pass. Only tokens the model would have written itself are kept.
- **It watches the phone's temperature**, slows down and pauses to cool, then carries on.

Written from scratch in C++20, with no runtime dependency beyond the system's. Apache-2.0.

## Speed

On a Snapdragon 8 Gen 3 phone with 16 GB of memory, starting cool, the way Buddy 3.1.0 runs it (a 3 to 4 GB
expert cache and the prompt switches [below](#options)):

| | |
|---|---|
| Reading | about 55 tokens/s over a whole prompt, up to 83 at its peak |
| Writing | about 9 to 13 tokens/s, depending on the text |
| Memory | 6 to 7 GB |

A warm phone is slower. **This is the only phone it has been tested on.** If you try another, please open an issue with
the phone, its chip and memory, and what the engine printed.

## Use it

The easy way is Buddy: [run Qwen4 on your phone](https://github.com/ghorbelhamdi/buddy-android/blob/main/docs/QWEN4.md).
What follows is for running the engine by itself, in [Termux](https://termux.dev).

### 1. What you need

- A 64-bit ARM phone with a GPU that has Vulkan 1.3, integer dot products, subgroup arithmetic, workgroups of 512 and
  11 storage buffers a shader. The engine checks this when it starts and names what is missing.
- 16 GB of memory. With less it may not start.
- 32 GB of free storage.

### 2. Build

```sh
pkg install clang git
git clone https://github.com/ghorbelhamdi/buddy-engine
cd buddy-engine
CXX=clang++ VULKAN=1 DOTPROD=1 SERVER=1 ./build.sh
```

`VULKAN=1` needs the Vulkan headers (`pkg install vulkan-headers`), `DOTPROD=1` a CPU with the dot product instructions
(ARMv8.2, most phones since 2018). The shaders are in the source already compiled; after changing one in `shaders/`, run
`tools/embed_shaders.sh`, which needs `glslangValidator`.

### 3. Get the model

Two files of [Unsloth's GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (`UD-IQ1_S`), and the experts again in
a 2-bit form the GPU reads, [made from the 8-bit weights](https://huggingface.co/ghorbelhamdi/Qwen4-35B-A3B-buddy-experts):

```sh
H=https://huggingface.co
curl -LO $H/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf
curl -LO $H/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ1_S/Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf
curl -LO $H/ghorbelhamdi/Qwen4-35B-A3B-buddy-experts/resolve/main/experts-q8-2bit.bme
```

The engine runs this model in this form only.

### 4. Run

```sh
export LD_PRELOAD=/system/lib64/libvulkan.so   # Termux: the phone's own Vulkan driver, not Termux's software one
OPTS="--gguf-dot --mtp --thermal --cache-mib 3072 --cache-max-mib 4096 --readers 8 --gpu-layers --overlay experts-q8-2bit.bme"
MODEL="Qwen4-35B-A3B-UD-IQ1_S-00001-of-00002.gguf Qwen4-35B-A3B-UD-IQ1_S-00002-of-00002.gguf"

build/buddy-engine $OPTS $MODEL generate 64 'The capital of France is'

BUDDY_ENGINE_KEY=choose-a-key build/buddy-engine $OPTS $MODEL serve 8080 qwen4-35b-a3b
```

`serve` is a chat server on this phone only (127.0.0.1), with the usual `/v1/chat/completions`, streaming and tool calls.
Every request needs the key:

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Authorization: Bearer choose-a-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

It answers one request at a time, text only. `temperature`, `top_k`, `top_p`, `seed` and the like work as usual.
A streamed tool call comes whole, once it is complete. What the model writes of it comes before that in comment lines, which
clients skip: `: call ID "text"`, for a call that will be `call_ID_0`.
The window is 32,768 tokens.

## MiniCPM5-15B-A2.5B

The engine also runs [MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B), from the 3-bit file its makers
[publish for phones](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-Q3_gud-LCO-GGUF) (6.8 GB, experts in Q3_K, everything else in Q4_K and Q6_K). No second file and no conversion:

```sh
OPTS="--gpu-layers --thermal --cache-mib 1800 --cache-max-mib 5568"
build/buddy-engine $OPTS --shards 1 MODEL.gguf generate 64 '<s><|im_start|>user
Hello<|im_end|>
<|im_start|>assistant
<think>

</think>

'
BUDDY_ENGINE_KEY=choose-a-key build/buddy-engine $OPTS --shards 1 MODEL.gguf serve 8080 minicpm5
```

All of it runs on the GPU, the choice of the experts included. With 5,568 MiB for them, all 4,320 experts are in memory; with
less, the missing ones are read when they are needed. About 1,300 MiB come on top. On the phone above, all in short runs
that started cool, with a prompt of 1,069 tokens:

| Memory for experts | Reading | Writing |
|---|---|---|
| 5,568 MiB (all) | 195 tokens/s | 34 to 36 tokens/s |
| 4,000 MiB | 166 | 25 |
| 3,350 MiB | 150 | 22 |

While writing, an expert that is in memory is taken in place of a missing one that is only a little better, and the missing one
is read in the background for the next tokens. 60 test questions were answered as well as without it (57 and 56 right);
`--exact-experts` turns it off.

Text that repeats what is already there (a file with small changes, for example) is written faster with `BUDDY_LOOKUP=1`: 75
instead of 33 tokens/s in one test. In a long answer the phone gets warm, and `--thermal` pauses the engine now and then.
`--mtp` and `--gguf-dot` change nothing for this model.

## Options

| | |
|---|---|
| `--gpu-layers` | Everything but the per-layer embeddings on the GPU. Needs `--overlay` and `--cache-mib` |
| `--overlay FILE` | The 2-bit experts. Comes last before the model's files |
| `--cache-mib N` | Memory for experts. More means fewer reads and faster writing; `--gpu-layers` needs at least 256 |
| `--cache-max-mib N` | Let that cache grow to N when enough memory is free at the start |
| `--readers N` | Threads reading experts from storage (4 by default) |
| `--gguf-dot` | Integer dot products on the CPU |
| `--mtp` | Guess one to three tokens ahead at each step, as many as look likely enough |
| `--thermal` | Slow down and pause by the phone's temperature |
| `--timings` | Print the speed and the cache's use |

Without `--gpu-layers` the model runs mostly on the CPU, which reads about 3.5 tokens/s on the phone above. There,
`--gpu-output` puts the output head on the GPU, and `--npu` part of the prompt on the Hexagon NPU (Snapdragon 8 Gen 3
only, needs the module from `dsp/build.sh`).

| Environment variable | |
|---|---|
| `BUDDY_ENGINE_KEY` | The server's key (required by `serve`) |
| `BUDDY_PROMPT_TILE=32` | Experimental 32-token GPU prompt projections. Uses grouped experts and the default K-quant lane counts. |
| `BUDDY_DELTA_BLOCK=8` | Experimental GPU recurrence for eight prompt tokens at a time. Works with or without prompt tiling. |
| `BUDDY_ATTN_VEC=1` | Read four query floats together in GPU prompt attention. Works with 8 and 32 columns. |
| `BUDDY_PROMPT_CPU=1` | Reuse the chunk's rotary tables and expert inputs. |
| `BUDDY_DRAFT_GROUP=8` | With GPU layers and MTP, submit eight prompt observations together in order. |
| `BUDDY_LOOKUP=1` | With `--mtp`: when the last tokens already stand earlier in the prompt or the answer, propose what followed them there instead of asking the draft block. Same text, for copied code, tool calls and quotes. |
| `BUDDY_Q5_PAIRS=1` | With `BUDDY_PROMPT_TILE=32`, store even and odd Q5_K groups separately in shared memory. |
| `BUDDY_TIMINGS_LOG=FILE` | Append prompt timings, prefix comparisons and writing intervals of about 3 s. Prompt CPU fields sum to prompt wall time less GPU fence waits. Writing times can overlap. |
| `BUDDY_WRITE_WINDOW=8` | Show writing speed over about 8 s instead of 2 s in the status file. Only affects the display. |
| `BUDDY_KEEP_TOOLS=1` | Keep the exact tokens of a completed tool call when the next request returns the same structured turn with a linked tool result. This can change the next answer compared with encoding the rendered text again. |
| `BUDDY_CACHE_SPLIT=N` | With an overlay whose experts have two sizes, give the larger ones N percent of the cache (0: one slot size for all). By default both are cached in the same proportion. |
| `BUDDY_SKIN_LIMIT` | The temperature to pause at, 45 to 55 °C (53 by default) |
| `BUDDY_THINK=1` | Let the model think before it answers, when a request doesn't say |
| `BUDDY_SYSTEM_CACHE_DIR` | Keep what was read of system prompts in this folder, so the next start doesn't read them again. A folder for each model. The files hold those prompts unencrypted |
| `BUDDY_STATUS_FILE` | A file with the live progress, speed and temperature |
| `BUDDY_ERROR_LOG` | A file for what went wrong |

## Where things are

| | |
|---|---|
| `src/gpu_layers.hpp`, `src/gpu_experts.hpp` | The GPU path; its kernels are in `shaders/` |
| `src/cache.hpp` | The expert cache and its readers |
| `src/forward.hpp` | The model, and its CPU path |
| `src/mtp.hpp` | The draft head |
| `src/session.hpp`, `src/prefix.hpp` | Conversations, and system prompts kept on disk |
| `src/http.cpp` | The server |
| `src/thermal.hpp` | Temperature |
| `FORMAT.md`, `src/convert.cpp` | The 2-bit format and its converter |

`tests/check.sh` runs the tests that need no model (with the same `DOTPROD`, `VULKAN` and `SERVER` as the build).

Load model files you trust only: the reader checks their layout, not where they come from.

The experimental prompt switches are off by default. To check them on made-up data and time the kernels on the phone,
use the system Vulkan driver as above. Each test compares the outputs byte for byte with the original shaders.

```sh
nice clang++ -std=c++20 -O3 -march=armv8.2-a+dotprod tests/gpu_prompt_tile.cpp -lvulkan -o build/gpu_prompt_tile
nice clang++ -std=c++20 -O3 -march=armv8.2-a+dotprod tests/gpu_delta_block.cpp -lvulkan -o build/gpu_delta_block
nice clang++ -std=c++20 -O3 -march=armv8.2-a+dotprod tests/gpu_attn_prompt.cpp -lvulkan -o build/gpu_attn_prompt
build/gpu_prompt_tile
build/gpu_delta_block
build/gpu_attn_prompt
```

`build/gpu_overlay_test "$FIRST" "$SECOND" experts.bme`, built by `tests/check.sh`, compares the routed experts' GPU
paths with the CPU path on an overlay's own weights. It needs less than 700 MB of memory.

Check the CPU expert inputs and prompt time accounting separately.

```sh
nice clang++ -std=c++20 -O3 -march=armv8.2-a+dotprod tests/prompt_cpu.cpp -o build/prompt_cpu
build/prompt_cpu
```

## Licence

[Apache-2.0](LICENSE). Parts under other licences, whose texts are in `licenses/`:

- the codebooks of GGUF's IQ formats in `src/grids.inc`, from ggml (MIT)
- the FastRPC interface and linker script in `dsp/`, from hexagon-qwen4 (MIT)
- cpp-httplib and JSON for Modern C++ in `vendor/` (MIT)

Qwen4 is by Alibaba's Qwen team (Apache-2.0).
