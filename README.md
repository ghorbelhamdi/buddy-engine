# Buddy Engine

Runs **Qwen4-35B-A3B on an Android phone**, offline. It is the engine behind Qwen4 in
[Buddy](https://github.com/ghorbelhamdi/buddy-android), an open-source app whose AI agents use your phone for you.

The model's files are 31 GB. The engine keeps about 6 GB of it in memory and reads the rest from storage when a token
needs it:

- **The dense layers run on the GPU** (Vulkan compute): attention, the recurrent layers, the output head.
- **The experts come from storage.** Each layer has 256 and a token uses 8. The ones used most stay in a cache that the
  GPU reads directly; the others are read when the router picks them.
- **Prompts are read a layer at a time**, up to 1,024 tokens together, so an expert is read once for all of them.
- **Two tokens a step.** The model's own draft head guesses the next token and the model checks it in the same pass.
  Only tokens the model would have written itself are kept.
- **It watches the phone's temperature**, slows down and pauses to cool, then carries on.

Written from scratch in C++20, with no runtime dependency beyond the system's. Apache-2.0.

## Speed

On a Snapdragon 8 Gen 3 phone with 16 GB of memory and a 3 GB expert cache, starting cool:

| | |
|---|---|
| Reading a 1,900-token prompt | about 46 s, some 41 tokens/s |
| Writing | 7 to 10 tokens/s |
| Memory | about 6 GB |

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
OPTS="--gguf-dot --mtp --thermal --cache-mib 3072 --readers 8 --gpu-layers --overlay experts-q8-2bit.bme"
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

It answers one request at a time, text only, and always picks the likeliest token (temperature and the like are ignored).
The window is 32,768 tokens.

## Options

| | |
|---|---|
| `--gpu-layers` | Everything but the per-layer embeddings on the GPU. Needs `--overlay` and `--cache-mib` |
| `--overlay FILE` | The 2-bit experts. Comes last before the model's files |
| `--cache-mib N` | Memory for experts. More means fewer reads and faster writing; `--gpu-layers` needs at least 256 |
| `--readers N` | Threads reading experts from storage (4 by default) |
| `--gguf-dot` | Integer dot products on the CPU |
| `--mtp` | Guess a second token at each step |
| `--thermal` | Slow down and pause by the phone's temperature |
| `--timings` | Print the speed and the cache's use |

Without `--gpu-layers` the model runs mostly on the CPU, which reads about 3.5 tokens/s on the phone above. There,
`--gpu-output` puts the output head on the GPU, and `--npu` part of the prompt on the Hexagon NPU (Snapdragon 8 Gen 3
only, needs the module from `dsp/build.sh`).

| Environment variable | |
|---|---|
| `BUDDY_ENGINE_KEY` | The server's key (required by `serve`) |
| `BUDDY_SKIN_LIMIT` | The temperature to pause at, 45 to 55 °C (53 by default) |
| `BUDDY_THINK=1` | Let the model think before it answers, when a request doesn't say |
| `BUDDY_SYSTEM_CACHE_DIR` | Keep what was read of system prompts in this folder, so the next start doesn't read them again. The files hold those prompts unencrypted |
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

## Licence

[Apache-2.0](LICENSE). Parts under other licences, whose texts are in `licenses/`:

- the codebooks of GGUF's IQ formats in `src/grids.inc`, from ggml (MIT)
- the FastRPC interface and linker script in `dsp/`, from hexagon-qwen4 (MIT)
- cpp-httplib and JSON for Modern C++ in `vendor/` (MIT)

Qwen4 is by Alibaba's Qwen team (Apache-2.0).
