#!/usr/bin/env bash
set -uo pipefail
#
# llmserve.sh - single entry point for local llama.cpp servers on an Apple Silicon Mac (Metal).
#
# Models live in ./models, engines in ./engine/<name>/bin/llama-server.
# Start:  ./llmserve.sh MODEL [KEY=VALUE ...]
# Stop:   ./llmserve.sh stop
# Status: ./llmserve.sh status
# List:   ./llmserve.sh models
#
# MODEL picks both the engine and the checkpoint. The engine binaries are in
# this repo; a missing checkpoint is downloaded from Hugging Face on first start
# (resumable, size-verified) and later starts run straight from models/.
# Every setting below can be given as a trailing KEY=VALUE argument or as an
# environment variable; an unknown KEY= is rejected so a typo does not silently
# start at defaults.

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR" || exit 1

ENGINE_ROOT="$SCRIPT_DIR/engine"
MODEL_ROOT="$SCRIPT_DIR/models"
RUN_DIR="$SCRIPT_DIR/.run"
LOG_DIR="$SCRIPT_DIR/logs"
PID_FILE="$RUN_DIR/llama-server.pid"
CURRENT_FILE="$RUN_DIR/current"

usage() {
  cat <<EOF
usage: $(basename "$0") MODEL [KEY=VALUE ...]
       $(basename "$0") stop
       $(basename "$0") status
       $(basename "$0") models

  MODEL   bonsai    Ternary-Bonsai-2.5-27B PQ2_0 (GGUF + MTP)   engine/llama-prism
          dory2     NVIDIA-Nemotron-Labs-Dory2.0-4B BF16        engine/llama-dory
          qwen4     Qwen4-35B-A3B 4-bit (UD-IQ4_XS), SSD engram  engine/llama-qwen4

  e.g.  $(basename "$0") bonsai CTX=65536
        $(basename "$0") dory2 LOOPS=4 KV_MODE=last_loop
        $(basename "$0") dory2 PORT=8080 TEMP=0.7

settings, as arguments or environment variables, all optional:
  HOST=127.0.0.1         listen address
  PORT=8080              listen port (OpenAI-compatible API at /v1)
  ALIAS=                 served model name (per profile)
  ENGINE=                engine directory under engine/ (overrides the profile)
  MODEL_FILE=            checkpoint path (overrides the profile; relative to this dir)
  CTX=65536              context length (all profiles default to 65536; use 32768 on smaller Macs)
  NGL=                   GPU layers to offload (-ngl)
  PARALLEL=1             server slots (-np)
  PREDICT=               default max tokens per response (-n)
  FLASH=on               flash attention (-fa)
  THREADS=               CPU threads (-t); engine default when unset
  BATCH= UBATCH=         prompt batch sizes; engine default when unset
  CTK= CTV=              KV cache types; engine default when unset
  TEMP= TOP_P= TOP_K= MIN_P= REPEAT_PENALTY=
                         sampling defaults (per profile)
  JINJA=1                enable the Jinja chat template (--jinja)
  REASONING=             reasoning mode (--reasoning VALUE); unset = engine default
  NO_CONTEXT_SHIFT=      1 adds --no-context-shift
  LOAD_MODE=             --load-mode (auto|mmap|mlock|mmap+mlock|none); mmap pages weights from disk
  LAZY_MODE=             --lazy-mode (on|auto|off); on/auto reads PLE engram rows from disk
  OVERRIDE_TENSOR=       -ot pattern=BUFFER, e.g. per_layer_token_embd=CPU
  CPU_MOE=1              keep all MoE expert tensors on the CPU (--cpu-moe)
  N_CPU_MOE=             keep the first N layers' MoE experts on the CPU (--n-cpu-moe)
  MOE_CACHE_FIT=1        pick MoE cache / host offload args from free memory (--moe-cache-fit)
  MOE_CACHE_MIB=         GPU cache size for CPU MoE experts in MiB (--moe-cache-mib)
  MOE_CACHE_HOST_MIB=    host RAM tier in MiB between cache and model files
  MOE_CACHE_CPU_SHARE=   share 0..1 of cache misses computed on the CPU
  PLE=                   extra GGUF shard(s) for the PLE/engram table (--ple)
  PRESENCE_PENALTY=      --presence-penalty
  SPEC_TYPE=             speculative decoding type (--spec-type)
  SPEC_DRAFT_N_MAX=      --spec-draft-n-max
  SPEC_DRAFT_P_MIN=      --spec-draft-p-min
  DRAFT=                 separate draft model path (-md / --spec-draft-model)
  NO_DOWNLOAD=1          fail instead of downloading a missing checkpoint
  LOOPS=                 dory2: dory2.num_loops override (--override-kv)
  KV_MODE=               dory2: dory2.recurrent_kv_cache_mode (per_loop|last_loop)
  OVERRIDE_KV=           extra --override-kv entries, comma-separated KEY=TYPE:VALUE
  EXTRA=                 raw extra flags appended verbatim (whitespace-split)
  LOG=                   log file (default logs/MODEL.log)
  FOREGROUND=0           1 = exec in this terminal instead of background
  READY_TIMEOUT=180      seconds to wait for /health

  stop    stops the llama-server started from this folder (TERM, then KILL after 30s)
  status  shows the running server, its endpoint and /health result
  models  lists the profiles and whether their engine and checkpoint are present

qwen4: Qwen4-35B-A3B is a 35B MoE (3B active) plus a 20B n-gram "Engram"
table. The engram is the last GGUF split (11.5 GB) and is lazy-read from the
file under --lazy-mode on, so it is never resident. The qwen4 profile uses
unsloth UD-IQ4_XS (20.5 GB core + 11.5 GB engram, 32 GB download) with:
  --load-mode mmap --lazy-mode on --cpu-moe
--cpu-moe keeps the 18 GB of routed experts in the mmap'd file so macOS can
page them from NVMe; Metal holds only the ~3 GB of dense weights. Without it
Metal allocates the whole 20.5 GB core and stalls past its working set.
MTP speculative decoding is built into the quant and on by default.
--moe-cache-fit keeps the hottest 11.7 GB of the 17 GB expert set in a GPU
cache and reads misses with direct I/O from NVMe. The engine is built with
-DGGML_CPU_REPACK=OFF: the ARM CPU repack buffer cannot be read back, which
would disable the cache. Measured here with the cache: ~33 tok/s decode,
~28 tok/s prompt, ~12 GB resident; startup takes ~35 s to warm the cache.
MOE_CACHE_FIT=0 disables the cache (~12 tok/s decode).
EOF
}

fail() { echo "ERROR: $*" >&2; exit 1; }

# True only while the pid is a live, running process (not a zombie or one stuck
# in kernel exit, where kill -0 still succeeds).
pid_alive() {
  local st
  st=$(ps -o stat= -p "$1" 2>/dev/null | tr -d ' ')
  [ -n "$st" ] || return 1
  case "$st" in
    Z*|*Z*|E*|*E*) return 1 ;;
  esac
  return 0
}

# Every llama-server started from this folder: pid file plus any process whose
# command line points at engine/.../bin/llama-server (covers FOREGROUND runs).
server_pids() {
  local p out="" others
  if [ -f "$PID_FILE" ]; then
    p=$(cat "$PID_FILE" 2>/dev/null || true)
    if [ -n "$p" ] && pid_alive "$p"; then out="$p"; fi
  fi
  others=$(pgrep -f "$ENGINE_ROOT/.*/bin/llama-server" 2>/dev/null || true)
  if [ -n "$others" ]; then out="$out
$others"; fi
  printf '%s\n' "$out" | grep -v '^$' | sort -u
}

stop_server() {
  local pids i
  pids=$(server_pids)
  if [ -z "$pids" ]; then
    echo "No llama-server running from $SCRIPT_DIR."
    rm -f "$PID_FILE"
    return 0
  fi
  echo "Stopping llama-server (pids: $(echo $pids | tr '\n' ' '))..."
  kill $pids 2>/dev/null || true
  for i in $(seq 1 60); do
    pids=$(server_pids)
    if [ -z "$pids" ]; then
      rm -f "$PID_FILE" "$CURRENT_FILE"
      echo "Stopped."
      return 0
    fi
    sleep 0.5
  done
  echo "Still running after 30s; forcing kill."
  kill -9 $(server_pids) 2>/dev/null || true
  sleep 0.5
  rm -f "$PID_FILE" "$CURRENT_FILE"
  pids=$(server_pids)
  if [ -n "$pids" ]; then echo "ERROR: still alive: $(echo $pids | tr '\n' ' ')" >&2; return 1; fi
  echo "Stopped (forcibly)."
}

probe_host() {
  case "$1" in
    0.0.0.0|::|'[::]'|'') echo 127.0.0.1 ;;
    *) echo "$1" ;;
  esac
}

status_server() {
  local pids h p
  pids=$(server_pids)
  CURRENT_MODEL=""; CURRENT_ALIAS=""; CURRENT_HOST="127.0.0.1"; CURRENT_PORT="8080"; CURRENT_LOG=""
  [ -f "$CURRENT_FILE" ] && . "$CURRENT_FILE"
  h=$(probe_host "$CURRENT_HOST"); p="$CURRENT_PORT"
  if [ -z "$pids" ]; then
    echo "llama-server: not running"
    [ -n "$CURRENT_MODEL" ] && echo "last profile: $CURRENT_MODEL (alias $CURRENT_ALIAS) at http://$h:$p/v1"
    return 1
  fi
  echo "llama-server: running (pids: $(echo $pids | tr '\n' ' '))"
  echo "model:    $CURRENT_MODEL (alias $CURRENT_ALIAS)"
  echo "endpoint: http://$h:$p/v1"
  echo "log:      $CURRENT_LOG"
  if curl -fsS -m 2 "http://$h:$p/health" >/dev/null 2>&1; then
    echo "health:   ok"
  else
    echo "health:   not ready or unreachable"
  fi
}

list_models() {
  printf '%-7s %-12s %-64s %s\n' MODEL ENGINE MODEL_FILE STATUS
  list_one bonsai llama-prism models/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf 7492338944
  list_one dory2 llama-dory models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf 8243634912
  list_one qwen4 llama-qwen4 "models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" 32036540704
}

list_one() {
  local m="$1" e="$2" f="$3" want="${4:-0}" bin="$ENGINE_ROOT/$2/bin/llama-server" path="$SCRIPT_DIR/$3" st=""
  [ -x "$bin" ] || st="no engine"
  if [ -f "$path" ]; then
    case "$f" in
      *-00001-of-*) st="${st:+$st; }model $(du -sh "$(dirname "$path")" | cut -f1) (shards)" ;;
      *) st="${st:+$st; }model $(du -h "$path" | cut -f1)" ;;
    esac
  elif [ "$want" -gt 0 ] 2>/dev/null; then
    st="${st:+$st; }no model (will download $(human_bytes "$want"))"
  else
    st="${st:+$st; }no model"
  fi
  [ -z "$st" ] && st="ready"
  printf '%-7s %-12s %-64s %s\n' "$m" "$e" "$f" "$st"
}

human_bytes() {
  awk -v b="$1" 'BEGIN { printf "%.1f GB", b/1000000000 }'
}

# Fetch one checkpoint if it is absent or incomplete. Downloads go to a .part
# file (resumable) and only move into place at the exact expected byte size.
ensure_file() {
  local rel="$1" url="$2" want="$3" path="$SCRIPT_DIR/$1" part="$SCRIPT_DIR/$1.part" have=0 got=0
  [ -f "$path" ] && have=$(stat -f %z "$path" 2>/dev/null || echo 0)
  if [ "$have" = "$want" ]; then return 0; fi
  if [ "${NO_DOWNLOAD:-0}" = 1 ]; then
    fail "model file missing or incomplete: $rel (NO_DOWNLOAD=1). Nothing was stopped."
  fi
  mkdir -p "$(dirname "$path")"
  if [ -f "$path" ] && [ "$have" != "$want" ]; then mv -f "$path" "$part"; fi
  echo "downloading $rel ($(human_bytes "$want")) from Hugging Face..."
  echo "  $url"
  echo "  (resumable: re-run this command if it is interrupted)"
  if [ -s "$part" ]; then
    curl -fL --retry 5 --retry-delay 3 -C - -o "$part" "$url" || fail "download failed: $rel. Re-run to resume. Nothing was stopped."
  else
    rm -f "$part"
    curl -fL --retry 5 --retry-delay 3 -o "$part" "$url" || fail "download failed: $rel. Re-run to resume. Nothing was stopped."
  fi
  got=$(stat -f %z "$part" 2>/dev/null || echo 0)
  if [ "$got" != "$want" ]; then
    fail "$rel is $got bytes, expected $want. Re-run to resume. Nothing was stopped."
  fi
  mv -f "$part" "$path"
  echo "downloaded $rel"
}

# ---- dispatch ---------------------------------------------------------------
[ $# -ge 1 ] || { usage; exit 1; }
case "$1" in
  -h|--help|help) usage; exit 0 ;;
  stop|stoplocalserve) shift; stop_server; exit $? ;;
  status) shift; status_server; exit $? ;;
  models|list) shift; list_models; exit 0 ;;
esac

MODEL="$1"; shift

# Settings from trailing KEY=VALUE or environment. Unknown keys are rejected.
for a in "$@"; do
  case "$a" in
    [A-Za-z_][A-Za-z0-9_]*=*) export "$a" ;;
    *) echo "ERROR: unrecognized argument: $a" >&2; echo; usage; exit 1 ;;
  esac
done
for a in "$@"; do
  k=${a%%=*}
  case "$k" in
    HOST|PORT|CTX|NGL|PARALLEL|PREDICT|FLASH|ALIAS|THREADS|BATCH|UBATCH|CTK|CTV|\
    TEMP|TOP_P|TOP_K|MIN_P|REPEAT_PENALTY|PRESENCE_PENALTY|JINJA|REASONING|NO_CONTEXT_SHIFT|\
    LOAD_MODE|LAZY_MODE|OVERRIDE_TENSOR|CPU_MOE|N_CPU_MOE|PLE|\
    MOE_CACHE_FIT|MOE_CACHE_MIB|MOE_CACHE_HOST_MIB|MOE_CACHE_CPU_SHARE|\
    SPEC_TYPE|SPEC_DRAFT_N_MAX|SPEC_DRAFT_P_MIN|DRAFT|\
    LOOPS|KV_MODE|OVERRIDE_KV|EXTRA|ENGINE|MODEL_FILE|LOG|FOREGROUND|READY_TIMEOUT|NO_DOWNLOAD) ;;
    *) echo "ERROR: unknown setting: $k" >&2; echo; usage; exit 1 ;;
  esac
done

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
JINJA="${JINJA:-1}"
READY_TIMEOUT="${READY_TIMEOUT:-180}"
FOREGROUND="${FOREGROUND:-0}"
MODEL_FILE_USER="${MODEL_FILE:-}"

# Per-profile defaults. An explicitly supplied env var or KEY=VALUE wins.
case "$MODEL" in
  bonsai)
    ENGINE_NAME="${ENGINE:-llama-prism}"
    MODEL_FILE="${MODEL_FILE:-models/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf}"
    ALIAS="${ALIAS:-ternary-bonsai-2.5-27b}"
    CTX="${CTX:-65536}"
    NGL="${NGL:-99}"
    PARALLEL="${PARALLEL:-1}"
    PREDICT="${PREDICT:-8192}"
    FLASH="${FLASH:-on}"
    TEMP="${TEMP:-1.0}"
    TOP_P="${TOP_P:-0.95}"
    TOP_K="${TOP_K:-20}"
    MIN_P="${MIN_P:-0}"
    SPEC_TYPE="${SPEC_TYPE:-draft-mtp}"
    SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-1}"
    SPEC_DRAFT_P_MIN="${SPEC_DRAFT_P_MIN:-0.6}"
    DOWNLOAD_LIST="models/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf|https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/resolve/main/Ternary-Bonsai-2.5-27B-PQ2_0-mtp.gguf|7492338944"
    ;;
  dory2)
    ENGINE_NAME="${ENGINE:-llama-dory}"
    MODEL_FILE="${MODEL_FILE:-models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf}"
    ALIAS="${ALIAS:-dory2}"
    CTX="${CTX:-65536}"
    NGL="${NGL:-99}"
    PARALLEL="${PARALLEL:-1}"
    PREDICT="${PREDICT:-8192}"
    FLASH="${FLASH:-on}"
    BATCH="${BATCH:-512}"
    UBATCH="${UBATCH:-512}"
    CTK="${CTK:-f16}"
    CTV="${CTV:-f16}"
    TEMP="${TEMP:-1.0}"
    TOP_P="${TOP_P:-0.95}"
    TOP_K="${TOP_K:-0}"
    MIN_P="${MIN_P:-0}"
    REPEAT_PENALTY="${REPEAT_PENALTY:-1}"
    REASONING="${REASONING:-on}"
    NO_CONTEXT_SHIFT="${NO_CONTEXT_SHIFT:-1}"
    LOOPS="${LOOPS:-2}"
    KV_MODE="${KV_MODE:-per_loop}"
    DOWNLOAD_LIST="models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf|https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf|8243634912"
    ;;
  qwen4)
    ENGINE_NAME="${ENGINE:-llama-qwen4}"
    MODEL_FILE="${MODEL_FILE:-models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
    ALIAS="${ALIAS:-qwen4}"
    CTX="${CTX:-65536}"
    NGL="${NGL:-99}"
    PARALLEL="${PARALLEL:-1}"
    PREDICT="${PREDICT:-8192}"
    FLASH="${FLASH:-on}"
    TEMP="${TEMP:-1.0}"
    TOP_P="${TOP_P:-0.95}"
    TOP_K="${TOP_K:-20}"
    MIN_P="${MIN_P:-0}"
    REPEAT_PENALTY="${REPEAT_PENALTY:-1}"
    LOAD_MODE="${LOAD_MODE:-mmap}"
    LAZY_MODE="${LAZY_MODE:-on}"
    CPU_MOE="${CPU_MOE:-1}"
    MOE_CACHE_FIT="${MOE_CACHE_FIT:-1}"
    SPEC_TYPE="${SPEC_TYPE:-draft-mtp}"
    SPEC_DRAFT_N_MAX="${SPEC_DRAFT_N_MAX:-2}"
    DOWNLOAD_LIST="models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf|20516282464
models/Qwen4-35B-A3B/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf|https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf|11520258240"
    ;;
  *) echo "ERROR: unknown MODEL: $MODEL" >&2; echo; usage; exit 1 ;;
esac

# ---- preflight: check before stopping a working server ----------------------
case "$ENGINE_NAME" in
  /*) ENGINE_DIR="$ENGINE_NAME" ;;
  *)  ENGINE_DIR="$ENGINE_ROOT/$ENGINE_NAME" ;;
esac
BIN="$ENGINE_DIR/bin/llama-server"
case "$MODEL_FILE" in
  /*) MODEL_PATH="$MODEL_FILE" ;;
  *)  MODEL_PATH="$SCRIPT_DIR/$MODEL_FILE" ;;
esac
LOG="${LOG:-$LOG_DIR/$MODEL.log}"

[ -x "$BIN" ] || fail "engine binary not found or not executable: $BIN"
if [ -n "$MODEL_FILE_USER" ]; then
  [ -f "$MODEL_PATH" ] || fail "model file not found: $MODEL_PATH. Nothing was stopped."
else
  while IFS='|' read -r rel url want; do
    [ -n "$rel" ] || continue
    ensure_file "$rel" "$url" "$want"
  done <<< "${DOWNLOAD_LIST:-}"
  [ -f "$MODEL_PATH" ] || fail "model file not found: $MODEL_PATH. Nothing was stopped."
fi

# A checkpoint larger than RAM is fine when it is memory-mapped and pageable
# from NVMe (mmap + lazy engram). Warn about the tight fit instead of refusing.
MEM_BYTES=$(sysctl -n hw.memsize 2>/dev/null || echo 0)
if [ "$MEM_BYTES" -gt 0 ]; then
  MODEL_BYTES=$(stat -f %z "$MODEL_PATH" 2>/dev/null || echo 0)
  if [ "$MODEL_BYTES" -gt $((MEM_BYTES * 80 / 100)) ]; then
    echo "note: $MODEL_FILE is $(human_bytes "$MODEL_BYTES") of $(human_bytes "$MEM_BYTES") RAM; will page from disk."
  fi
fi

# ---- build the engine command line ------------------------------------------
ARGS=(
  -m "$MODEL_PATH"
  --host "$HOST"
  --port "$PORT"
  --alias "$ALIAS"
  -ngl "$NGL"
  -fa "$FLASH"
  -c "$CTX"
  -np "$PARALLEL"
  -n "$PREDICT"
)
[ -n "${THREADS:-}" ] && ARGS+=( -t "$THREADS" )
[ -n "${BATCH:-}" ] && ARGS+=( -b "$BATCH" )
[ -n "${UBATCH:-}" ] && ARGS+=( -ub "$UBATCH" )
[ -n "${CTK:-}" ] && ARGS+=( -ctk "$CTK" )
[ -n "${CTV:-}" ] && ARGS+=( -ctv "$CTV" )
[ "${JINJA:-1}" = 1 ] && ARGS+=( --jinja )
[ -n "${REASONING:-}" ] && ARGS+=( --reasoning "$REASONING" )
[ "${NO_CONTEXT_SHIFT:-0}" = 1 ] && ARGS+=( --no-context-shift )
[ -n "${LOAD_MODE:-}" ] && ARGS+=( --load-mode "$LOAD_MODE" )
[ -n "${LAZY_MODE:-}" ] && ARGS+=( --lazy-mode "$LAZY_MODE" )
[ -n "${OVERRIDE_TENSOR:-}" ] && ARGS+=( -ot "$OVERRIDE_TENSOR" )
[ "${CPU_MOE:-0}" = 1 ] && ARGS+=( --cpu-moe )
[ -n "${N_CPU_MOE:-}" ] && ARGS+=( --n-cpu-moe "$N_CPU_MOE" )
[ "${MOE_CACHE_FIT:-0}" = 1 ] && ARGS+=( --moe-cache-fit )
[ -n "${MOE_CACHE_MIB:-}" ] && ARGS+=( --moe-cache-mib "$MOE_CACHE_MIB" )
[ -n "${MOE_CACHE_HOST_MIB:-}" ] && ARGS+=( --moe-cache-host-mib "$MOE_CACHE_HOST_MIB" )
[ -n "${MOE_CACHE_CPU_SHARE:-}" ] && ARGS+=( --moe-cache-cpu-share "$MOE_CACHE_CPU_SHARE" )
if [ -n "${PLE:-}" ]; then
  case "$PLE" in /*) ;; *) PLE="$SCRIPT_DIR/$PLE" ;; esac
  [ -f "$PLE" ] || fail "PLE/engram shard not found: $PLE. Nothing was stopped."
  ARGS+=( --ple "$PLE" )
fi

[ -n "${TEMP:-}" ] && ARGS+=( --temp "$TEMP" )
[ -n "${TOP_P:-}" ] && ARGS+=( --top-p "$TOP_P" )
[ -n "${TOP_K:-}" ] && ARGS+=( --top-k "$TOP_K" )
[ -n "${MIN_P:-}" ] && ARGS+=( --min-p "$MIN_P" )
[ -n "${REPEAT_PENALTY:-}" ] && ARGS+=( --repeat-penalty "$REPEAT_PENALTY" )
[ -n "${PRESENCE_PENALTY:-}" ] && ARGS+=( --presence-penalty "$PRESENCE_PENALTY" )

if [ -n "${SPEC_TYPE:-}" ] && [ "$SPEC_TYPE" != none ]; then
  ARGS+=( --spec-type "$SPEC_TYPE" )
  [ -n "${SPEC_DRAFT_N_MAX:-}" ] && ARGS+=( --spec-draft-n-max "$SPEC_DRAFT_N_MAX" )
  [ -n "${SPEC_DRAFT_P_MIN:-}" ] && ARGS+=( --spec-draft-p-min "$SPEC_DRAFT_P_MIN" )
fi
if [ -n "${DRAFT:-}" ]; then
  case "$DRAFT" in /*) ;; *) DRAFT="$SCRIPT_DIR/$DRAFT" ;; esac
  [ -f "$DRAFT" ] || fail "draft model not found: $DRAFT. Nothing was stopped."
  ARGS+=( -md "$DRAFT" )
fi

# Dory2 overrides: run length and KV cache mode are metadata keys.
OVK=""
if [ "$MODEL" = dory2 ]; then
  [ -n "${LOOPS:-}" ] && OVK="dory2.num_loops=int:$LOOPS"
  [ -n "${KV_MODE:-}" ] && OVK="${OVK:+$OVK,}dory2.recurrent_kv_cache_mode=str:$KV_MODE"
fi
[ -n "${OVERRIDE_KV:-}" ] && OVK="${OVK:+$OVK,}$OVERRIDE_KV"
[ -n "$OVK" ] && ARGS+=( --override-kv "$OVK" )

if [ -n "${EXTRA:-}" ]; then
  read -r -a EXTRA_ARR <<< "$EXTRA"
  ARGS+=( "${EXTRA_ARR[@]}" )
fi

mkdir -p "$RUN_DIR" "$LOG_DIR"

# One model at a time: stop what this folder was serving before loading another.
stop_server >/dev/null

H_URL=$(probe_host "$HOST")
echo "starting $MODEL: $ALIAS via $ENGINE_DIR ($(human_bytes "$(stat -f %z "$MODEL_PATH")"))"
echo "  cmd: $BIN ${ARGS[*]}"
echo "  log: $LOG"

if [ "$FOREGROUND" = 1 ]; then
  cat > "$CURRENT_FILE" <<EOF
CURRENT_MODEL=$MODEL
CURRENT_ALIAS=$ALIAS
CURRENT_HOST=$HOST
CURRENT_PORT=$PORT
CURRENT_LOG=$LOG
EOF
  exec "$BIN" "${ARGS[@]}"
fi

# Detach into its own session so the server outlives this shell (and the
# caller's process group). nohup alone keeps the server in the caller's group.
DETACH_PY='
import os, sys
bin_path, log_path, pid_path = sys.argv[1], sys.argv[2], sys.argv[3]
args = sys.argv[4:]
pid = os.fork()
if pid > 0:
    with open(pid_path, "w") as f:
        f.write(str(pid) + "\n")
    os._exit(0)
os.setsid()
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(bin_path))))
logfd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
devnull = os.open(os.devnull, os.O_RDONLY)
os.dup2(devnull, 0)
os.dup2(logfd, 1)
os.dup2(logfd, 2)
os.close(devnull)
os.close(logfd)
os.execv(bin_path, [bin_path] + args)
'
python3 -c "$DETACH_PY" "$BIN" "$LOG" "$PID_FILE" "${ARGS[@]}"
PID=$(cat "$PID_FILE" 2>/dev/null || true)
[ -n "$PID" ] || fail "failed to start $BIN"
cat > "$CURRENT_FILE" <<EOF
CURRENT_MODEL=$MODEL
CURRENT_ALIAS=$ALIAS
CURRENT_HOST=$HOST
CURRENT_PORT=$PORT
CURRENT_LOG=$LOG
EOF

READY=0
STEPS=$((READY_TIMEOUT * 2))
i=0
while [ "$i" -lt "$STEPS" ]; do
  if ! kill -0 "$PID" 2>/dev/null; then
    echo "ERROR: llama-server exited during startup. Last lines of $LOG:" >&2
    tail -30 "$LOG" >&2
    rm -f "$PID_FILE" "$CURRENT_FILE"
    exit 1
  fi
  if curl -fsS -m 2 "http://$H_URL:$PORT/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 0.5
  i=$((i + 1))
done

if [ "$READY" = 1 ]; then
  echo "serving $ALIAS at http://$H_URL:$PORT/v1 (pid $PID)"
  echo "stop with: $(basename "$0") stop"
else
  echo "ERROR: not healthy after ${READY_TIMEOUT}s (pid $PID). Last lines of $LOG:" >&2
  tail -30 "$LOG" >&2
  exit 1
fi
