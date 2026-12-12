#!/usr/bin/env bash
# Switch the agent to the Indic Parler-TTS voices. Needs a Hugging Face login that has
# accepted the terms at https://huggingface.co/ai4bharat/indic-parler-tts
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; cd "$ROOT"
echo "1/4 checking Hugging Face access…"
if hf auth whoami 2>&1 | grep -qi "not logged in"; then echo "Not logged in on this machine. Run:  hf auth login"; exit 1; fi
hf download ai4bharat/indic-parler-tts config.json >/dev/null 2>&1 || {
  echo "Logged in, but access is not granted yet. Open https://huggingface.co/ai4bharat/indic-parler-tts and accept the terms."; exit 1; }
echo "2/4 downloading the model (~3.8 GB)…"
hf download ai4bharat/indic-parler-tts >/dev/null
echo "3/4 starting the voice server…"
systemctl --user daemon-reload
systemctl --user enable --now tamil-duplex-tts
for _ in $(seq 1 120); do curl -sf -m 2 http://127.0.0.1:8220/health >/dev/null && break; sleep 2; done
curl -sf -m 2 http://127.0.0.1:8220/health || { echo "voice server did not come up: journalctl --user -u tamil-duplex-tts"; exit 1; }
echo
echo "4/4 done. The agent picks the new voices up on its own (default: Jaya). Compare them at /voices"
