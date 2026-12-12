#!/usr/bin/env bash
# Start/stop the llama.cpp servers that back the voice agent.
#   scripts/llm.sh start sarvam-30b|agaram-2.5b|sarvam-105b
#   scripts/llm.sh stop  <name>|all
#   scripts/llm.sh status
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/vendor/llama.cpp/build/bin/llama-server"
M="$ROOT/models"
declare -A PORT=( [sarvam-30b]=8201 [agaram-2.5b]=8202 [sarvam-105b]=8203 )
declare -A FILE=(
  [sarvam-30b]="$M/sarvam-30b-gguf/sarvam-30b-Q4_K_M.gguf-00001-of-00006.gguf"
  [agaram-2.5b]="$M/agaram-2.5b-gguf/agaram-2.5b-instruct-Q8_0.gguf"
  [sarvam-105b]="$M/sarvam-105b-gguf/sarvam-105b-Q4_K_M.gguf-00001-of-00009.gguf"
)
declare -A CTX=( [sarvam-30b]=8192 [agaram-2.5b]=4096 [sarvam-105b]=8192 )
# Host memory (MiB) for llama-server's prompt cache (default 8192). The translator's prompts are a
# few hundred tokens and gain nothing from it: left at the default it had grown to 8.7 GB of RAM,
# now 0.2 GB. The answering model keeps the default. With a full cache it started a Tamil answer
# about 30 ms after the search; in the minutes after a restart about 160 ms, at 2048, 4096 and 8192
# alike, so what size it actually needs was not established (2026-12-05).
declare -A CACHE=( [sarvam-30b]="${LLM_CACHE_RAM:-8192}" [agaram-2.5b]=256 [sarvam-105b]=2048 )
# Sarvam's stock template cannot switch thinking off; this copy can (see config/).
declare -A TEMPLATE=( [sarvam-30b]="$ROOT/config/sarvam-voice.jinja" [sarvam-105b]="$ROOT/config/sarvam-voice.jinja" )

start() {
  local n="$1"; [[ -n "${PORT[$n]:-}" ]] || { echo "unknown model: $n"; exit 1; }
  if curl -sf -m 2 "http://127.0.0.1:${PORT[$n]}/health" >/dev/null; then echo "$n already up on :${PORT[$n]}"; return; fi
  local tpl=(); [[ -n "${TEMPLATE[$n]:-}" && -z "${LLM_STOCK_TEMPLATE:-}" ]] && tpl=(--chat-template-file "${TEMPLATE[$n]}")
  nohup "$BIN" -m "${FILE[$n]}" --alias "$n" --host 127.0.0.1 --port "${PORT[$n]}" \
    -c "${CTX[$n]}" -ngl 999 --parallel 1 --cache-ram "${CACHE[$n]}" --jinja --no-webui "${tpl[@]}" \
    > "$ROOT/logs/llm-$n.log" 2>&1 &
  echo $! > "$ROOT/logs/llm-$n.pid"
  # If memory runs out, the kernel should take this server first, never a neighbour's service.
  echo 1000 > "/proc/$!/oom_score_adj" 2>/dev/null || true
  echo -n "loading $n "
  for _ in $(seq 1 600); do
    if curl -sf -m 2 "http://127.0.0.1:${PORT[$n]}/health" >/dev/null; then echo " up on :${PORT[$n]}"; return; fi
    kill -0 "$(cat "$ROOT/logs/llm-$n.pid")" 2>/dev/null || { echo " FAILED, see logs/llm-$n.log"; exit 1; }
    echo -n "."; sleep 1
  done
  echo " timed out"; exit 1
}
stop() {
  local n="$1"; local f="$ROOT/logs/llm-$n.pid"
  [[ -f "$f" ]] && kill "$(cat "$f")" 2>/dev/null && echo "stopped $n" || true; rm -f "$f"
}
run() {   # foreground, for systemd
  local n="$1"; [[ -n "${PORT[$n]:-}" ]] || { echo "unknown model: $n"; exit 1; }
  local tpl=(); [[ -n "${TEMPLATE[$n]:-}" && -z "${LLM_STOCK_TEMPLATE:-}" ]] && tpl=(--chat-template-file "${TEMPLATE[$n]}")
  exec "$BIN" -m "${FILE[$n]}" --alias "$n" --host 127.0.0.1 --port "${PORT[$n]}" \
    -c "${CTX[$n]}" -ngl 999 --parallel 1 --cache-ram "${CACHE[$n]}" --jinja --no-webui "${tpl[@]}"
}
case "${1:-status}" in
  start) start "$2" ;;
  run) run "$2" ;;
  stop) if [[ "${2:-all}" == all ]]; then for n in "${!PORT[@]}"; do stop "$n"; done; else stop "$2"; fi ;;
  status) for n in "${!PORT[@]}"; do
            if curl -sf -m 2 "http://127.0.0.1:${PORT[$n]}/health" >/dev/null; then echo "$n  up   :${PORT[$n]}"; else echo "$n  down :${PORT[$n]}"; fi
          done ;;
esac
