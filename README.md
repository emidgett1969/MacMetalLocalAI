# M4MacLocalAI24GB

Local llama.cpp model servers for an Apple Silicon Mac with Metal, driven by
one script (`llmserve.sh`).

## Quick start

**Requirements:** Apple Silicon Mac (M-series), macOS 15 or later, Metal.
`qwen4` expects about 24 GB of unified memory; `bonsai` and `dory2` run in
much less. Disk: ~7.5 GB (bonsai), ~8.2 GB (dory2), ~32 GB (qwen4).

```bash
git clone https://github.com/emidgett1969/M4MacLocalAI24GB.git
cd M4MacLocalAI24GB
./llmserve.sh qwen4        # or: ./llmserve.sh bonsai / dory2
```

The prebuilt Metal engines are included in the repo under `engine/`. The first
time a profile starts, `llmserve.sh` downloads its checkpoint from Hugging Face
into `models/` (progress shown, resumable, size-checked), then starts the
server. Later runs start straight away. The server listens on
`http://127.0.0.1:8080/v1` (OpenAI-compatible); open `http://127.0.0.1:8080`
for the built-in web UI, or point any client at it.

```bash
./llmserve.sh models       # profiles, installed sizes, and what will be downloaded
./llmserve.sh status       # pid, endpoint, /health
./llmserve.sh stop         # stop the server
```

## Layout

| Path | Contents |
| --- | --- |
| `llmserve.sh` | Single entry point: start a profile, stop, status, list models |
| `models/` | GGUF checkpoints, downloaded on first start (not tracked in git) |
| `engine/<name>/bin/` | Prebuilt llama.cpp engines (Apple Silicon, Metal, macOS 15+), included in this repo |
| `logs/` | Server logs (not tracked in git) |
| `.run/` | pid and current-profile state (not tracked in git) |

## Profiles

| MODEL | Engine | Checkpoint | Notes |
| --- | --- | --- | --- |
| `bonsai` | `llama-prism` | `models/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` | Ternary Bonsai 2.5 27B, PQ2_0 GGUF with built-in MTP draft head (spec decoding), port 8080 |
| `dory2` | `llama-dory` | `models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` | NVIDIA-Nemotron-Labs-Dory2.0-4B, 2 loops, reasoning on, port 8080 |
| `qwen4` | `llama-qwen4` | `models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` | Qwen4-35B-A3B 4-bit MoE, 20B Engram table lazy-read from NVMe, MTP drafting (see below) |

## Usage

```bash
./llmserve.sh models                      # list profiles and check engine/model files
./llmserve.sh bonsai                      # start Bonsai on 127.0.0.1:8080
./llmserve.sh dory2                       # start Dory2 on 127.0.0.1:8080
./llmserve.sh dory2 CTX=16384 LOOPS=4 KV_MODE=last_loop
./llmserve.sh dory2 PORT=8081 FOREGROUND=1
./llmserve.sh status                      # pid, endpoint, /health
./llmserve.sh stop                        # stops the server started from this folder
```

Starting a profile stops any llama-server already running from this folder.
The server is detached into its own session, so it keeps running after the
terminal or shell returns. API: `http://127.0.0.1:8080/v1` (OpenAI-compatible).

Every setting can be passed as `KEY=VALUE` or as an environment variable. An
unknown setting is rejected. Run `./llmserve.sh --help` for the full list:

```
HOST PORT ALIAS ENGINE MODEL_FILE CTX NGL PARALLEL PREDICT FLASH THREADS
BATCH UBATCH CTK CTV TEMP TOP_P TOP_K MIN_P REPEAT_PENALTY PRESENCE_PENALTY
JINJA REASONING NO_CONTEXT_SHIFT LOAD_MODE LAZY_MODE OVERRIDE_TENSOR
CPU_MOE N_CPU_MOE MOE_CACHE_FIT MOE_CACHE_MIB MOE_CACHE_HOST_MIB
MOE_CACHE_CPU_SHARE PLE SPEC_TYPE SPEC_DRAFT_N_MAX SPEC_DRAFT_P_MIN DRAFT
LOOPS KV_MODE OVERRIDE_KV EXTRA LOG FOREGROUND READY_TIMEOUT NO_DOWNLOAD
```

`NO_DOWNLOAD=1 ./llmserve.sh qwen4` skips the first-run download and reports
what is missing instead. `MODEL_FILE=/path/to/model.gguf` uses your own file.

## Engines

The prebuilt binaries are committed under `engine/<name>/bin/` (Apple Silicon
arm64, macOS 15+, Metal; `@loader_path` rpath so the folder can move). All are
MIT-licensed llama.cpp builds; see `engine/llama-dory/LICENSE` and
`engine/llama-qwen4/LICENSE` (the PrismML build includes its `bin/LICENSE`).
You only need the build recipes below to rebuild them yourself.

- `engine/llama-prism` — `PrismML-Eng/llama.cpp`, branch `prism`, commit
  `2a9effa088d9a7e42be223a108c3a9e1e2314eb9` (build 12335, 2026-12-07).
  Needed for Ternary Bonsai PQ2_0 and its MTP draft head. Also carries
  `qwen4exp` support.
- `engine/llama-qwen4` — `ggml-org/llama.cpp` master at commit `4a14631`
  (2026-12-30). Needed for Qwen4-35B-A3B: it has the `qwen4`
  pre-tokenizer (the other two engines fail with `unknown pre-tokenizer type:
  'qwen4'`), lazy PLE/Engram rows, MTP and the MoE cache/offload options.
  Built with `-DGGML_CPU_REPACK=OFF` (same cmake recipe as `llama-dory` plus
  that flag): the ARM CPU repack extra buffer cannot be read back, and with it
  enabled `llama_moe_cache` skips every layer (`no layer has all of its experts
  in CPU memory, MoE cache is disabled`). Without repack the CPU experts are a
  plain host buffer and the cache works.
- `engine/llama-dory` — `shan18/llama.cpp`, branch `nemotron-academia`, pinned
  at `c7a2009584dce855eb7dece379010e89f1ceb521`. Adds `dory2` (Dory2.0) and
  `qwen4exp` (Qwen4-35B-A3B). Dory2 support is not in upstream llama.cpp yet
  (ggml-org/llama.cpp PR #32766 is still open). Built for Apple Silicon
  (arm64) with Metal, BLAS and OpenSSL:

  ```bash
  git clone --branch nemotron-academia --single-branch https://github.com/shan18/llama.cpp.git
  cd llama.cpp
  git checkout --detach c7a2009584dce855eb7dece379010e89f1ceb521
  HF_UI_VERSION=b12110 cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_OSX_ARCHITECTURES=arm64 \
      -DCMAKE_OSX_SYSROOT="$(xcrun --show-sdk-path)" \
      -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
      -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
      -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
      -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=ON \
      -DLLAMA_OPENSSL=ON -DOPENSSL_ROOT_DIR="$(brew --prefix openssl@3)"
  cmake --build build --target llama-server --parallel
  # copy build/bin to engine/llama-dory/bin, then point the binaries' @rpath
  # at their own directory instead of the build tree:
  install_name_tool -delete_rpath "$PWD/build/bin" engine/llama-dory/bin/llama-server
  # (repeat -add_rpath @loader_path on every Mach-O file in engine/llama-dory/bin)
  ```

## Models

`llmserve.sh` downloads this profile's files from these Hugging Face repos on
first start (URLs and exact byte sizes live in the profile blocks):

- `Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf` (7.49 GB) — PQ2_0 ternary quant
  with MTP head, from `prism-ml/Ternary-Bonsai-2.5-27B-GGUF`; needs the
  PrismML engine.
- `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` (8.24 GB) — from
  `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`. Community quants exist for
  the same model if a smaller/faster file is wanted (e.g.
  `maternion/Nemotron-Labs-Dory2.0-4B-GGUF` Q4_K_M is 2.76 GB).
- `Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-0000{1,2}-of-00002.gguf`
  (20.5 GB + 11.5 GB) — from `unsloth/Qwen4-35B-A3B-GGUF`.

### Qwen4-35B-A3B (4-bit, Engram on NVMe)

Qwen4-35B-A3B is a 35B MoE (3B active) plus a 20B n-gram "Engram" table.
`./llmserve.sh qwen4` runs it on a 24 GB Apple Silicon Mac (Metal) with
`engine/llama-qwen4` and the unsloth 4-bit quant:

- `models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf`
  (20.5 GB core, includes the built-in MTP head)
- `models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf`
  (11.5 GB Engram table, IQ4_NL)

Total download 32.0 GB from `unsloth/Qwen4-35B-A3B-GGUF` (UD-IQ4_XS, the quant
unsloth recommends for 24 GB Apple Silicon Macs).

What the profile does:

- `--load-mode mmap --lazy-mode on` — the Engram table is the single tensor
  `per_layer_token_embd.weight` (10,986 MiB). It is lazy-read from the mapped
  file on demand; the usual log line is `tensor per_layer_token_embd.weight
  (size = 10986 MiB) lazy read enabled` (visible at `EXTRA="-lv 4"`), and the
  table is never resident in RAM.
- `--cpu-moe` — keeps the 18 GB of routed MoE expert tensors in the
  file-backed CPU buffer, so macOS pages them from NVMe; only the ~3 GB of
  dense weights go to Metal. Without `--cpu-moe` Metal allocates the whole
  20.5 GB core, warns "greater than the recommended max working set size" and
  stalls during load. To put only some layers' experts on the CPU try
  `N_CPU_MOE=N` instead of `CPU_MOE=1`.
- `--moe-cache-fit` — sizes the GPU expert cache from free memory (here
  `--moe-cache-mib 11706`: 11.7 GB of the 17.2 GB host experts stay on Metal,
  ~67%), sets `--ubatch-size 2048`, and reads cache misses with direct I/O
  (`moe_cache_reader: reading the uploaded experts with direct I/O, 8 threads,
  32 pinned slots of 2 MiB per device`, macOS `F_NOCACHE`). This is the NVMe
  MoE offload path. It only works because `engine/llama-qwen4` is built with
  `-DGGML_CPU_REPACK=OFF`.
- `--spec-type draft-mtp --spec-draft-n-max 2` — MTP drafting, built into the
  quant (no `-md` file).
- Thinking-mode sampling per Qwen: temp 1.0, top_p 0.95, top_k 20, min_p 0.
  Non-thinking: `REASONING=off TEMP=0.7 TOP_P=0.8 PRESENCE_PENALTY=1.5`.

Measured on a 24 GB Apple Silicon Mac with the MoE cache: ~33 tok/s decode (MTP accept ~66%),
~28 tok/s prompt, ~12 GB RSS, 64K context, ~35 s startup (the cache warms by
reading 11.7 GB from NVMe). With `MOE_CACHE_FIT=0`: ~12 tok/s decode, ~11
tok/s prompt, ~8 GB RSS.

```bash
./llmserve.sh qwen4
./llmserve.sh qwen4 CTX=65536
./llmserve.sh qwen4 REASONING=off TEMP=0.7 TOP_P=0.8 PRESENCE_PENALTY=1.5   # non-thinking
./llmserve.sh qwen4 MOE_CACHE_FIT=0   # no GPU expert cache (~12 tok/s)
./llmserve.sh qwen4 MOE_CACHE_MIB=6144
```


## Measured speed

Numbers from a brief start-up sample on an M4 Mac Pro, 24 GB: one short request
per profile right after the server reports ready (so the first request also
pays cold reads from disk).

| Profile | Decode |
| --- | --- |
| `bonsai` | ~22 tok/s |
| `dory2` | ~21 tok/s |
| `qwen4` | ~26 tok/s |


## Context size

All three profiles load **65,536 tokens by default** (`CTX=65536`, set in the
profile blocks of `llmserve.sh`). Select another size with `CTX=`; for a
smaller-memory Mac (e.g. 16 GB) use `CTX=32768`:

```bash
./llmserve.sh qwen4 CTX=32768
./llmserve.sh bonsai CTX=131072
./llmserve.sh dory2 CTX=131072
```

If you change `CTX`, also set the matching `contextWindow` on that model in
your client config (e.g. `~/.prime/agent/models.json`); `maxTokens` must stay
below it. Measured KV allocation and RSS on 24 GB (KV at f16, the profile
default):

| Profile | KV per token | 32K | 64K (default) | 128K | 256K |
|---|---|---|---|---|---|
| `bonsai` | ~68 KiB (16 attn layers + MTP layer) | 2.2 GiB KV · 9.8 GB RSS | 4.4 GiB · 11.6 GB measured | ~8.7 GiB · ~16 GB | ~17 GiB — won't fit |
| `dory2` | 36 KiB (9 attn layers) | 1.1 GiB · 8.9 GB | 2.3 GiB · ~10.5 GB | 4.5 GiB · 12.5 GB measured | ~9 GiB · ~16.5 GB, tight |
| `qwen4` | ~25 KiB (10 attn layers + indexer) | 0.8 GiB · 12 GB (11.7 GB MoE cache) | 1.7 GiB · 12.7 GB (cache 10.7 GB) | ~3.5 GiB · ~14.5 GB (cache ~9 GB) | ~7 GiB · ~16–17 GB (cache ~5.5 GB) |

- **All three:** **65536** is the default; 32768 is the safe fallback for
  smaller-memory Macs.
- **`bonsai`:** 65536 default. 131072 technically fits memory-wise (~16 GB RSS
  + macOS) but is tight; 262144 does not fit.
- **`dory2`:** 65536 default; 131072 is comfortable. 262144 is the only profile
  where the full native window still fits memory, but is close to the limit.
- **`qwen4`:** 65536 default; 131072 is fine (the auto MoE cache shrinks from
  10.7 to ~9 GB). 262144 is memory-possible but the GPU cache drops to ~5.5 GB,
  so decode gets noticeably slower. Above that, the KV + model exceeds the
  Metal working-set budget.
