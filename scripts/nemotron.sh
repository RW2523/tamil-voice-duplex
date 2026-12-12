#!/usr/bin/env bash
# NVIDIA Nemotron 3.5 Transcribe (NVFP4) behind vLLM, as the ASR upgrade.
#   scripts/nemotron.sh start|stop|status        -> http://127.0.0.1:8210/v1
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NEMO="$ROOT/vendor/nemo-speech"
MODEL="$ROOT/models/nemotron-3.5-transcribe-nvfp4"
PORT=8210
# vLLM sizes its pool as a fraction of ALL memory; on the Spark's unified 119 GB,
# 0.25 is ~30 GB (the card's 0.85 is for a dedicated 96 GB GPU).
MEM="${NEMOTRON_MEM_FRACTION:-0.25}"
case "${1:-status}" in
  start)
    if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then echo "nemotron already up"; exit 0; fi
    export PATH="/usr/local/cuda-13.0/bin:$NEMO/.venv/bin:$PATH"
    export VLLM_PLUGINS=nemo_speechlm VLLM_MAX_AUDIO_DECODE_DURATION_S=120 VLLM_MAX_AUDIO_CLIP_FILESIZE_MB=20
    export VLLM_USE_V2_MODEL_RUNNER=0 VLLM_DISABLED_KERNELS=FlashInferFP8ScaledMMLinearKernel
    cd "$NEMO"
    nohup vllm serve "$MODEL" \
      --served-model-name nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-NVFP4 \
      --host 127.0.0.1 --port "$PORT" \
      --trust-remote-code --dtype bfloat16 --kv-cache-dtype fp8 --gpu-memory-utilization "$MEM" \
      --max-model-len 8192 --max-num-batched-tokens 4096 --max-num-seqs 4 \
      --enable-chunked-prefill --no-enable-prefix-caching \
      --use-replayssm --mamba-backend flashinfer --mamba-cache-mode none \
      --mm-processor-cache-gb 0 --no-async-scheduling \
      --limit-mm-per-prompt '{"audio":{"count":1,"length":960000}}' \
      --speculative-config '{"method":"mtp","num_speculative_tokens":8}' \
      --reasoning-parser nemotron_v3 --trust-request-mm-kwargs \
      > "$ROOT/logs/nemotron.log" 2>&1 &
    echo $! > "$ROOT/logs/nemotron.pid"
    echo 1000 > "/proc/$!/oom_score_adj" 2>/dev/null || true
    echo -n "loading nemotron (first start compiles kernels, several minutes) "
    for _ in $(seq 1 240); do
      if curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null; then echo " up on :$PORT"; exit 0; fi
      kill -0 "$(cat "$ROOT/logs/nemotron.pid")" 2>/dev/null || { echo " FAILED, see logs/nemotron.log"; exit 1; }
      echo -n "."; sleep 5
    done
    echo " timed out"; exit 1 ;;
  stop) [[ -f "$ROOT/logs/nemotron.pid" ]] && pkill -P "$(cat "$ROOT/logs/nemotron.pid")" 2>/dev/null; kill "$(cat "$ROOT/logs/nemotron.pid")" 2>/dev/null && echo stopped || true; rm -f "$ROOT/logs/nemotron.pid" ;;
  status) curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null && echo "nemotron up :$PORT" || echo "nemotron down" ;;
esac
