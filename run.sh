#!/usr/bin/env bash
# Tamil duplex voice agent — runs as systemd user services (start at boot, auto-restart).
#   ./run.sh start | stop | status
#   ./run.sh url      current public https URL (changes whenever the tunnel restarts)
#   ./run.sh test     simulated caller: plain turn, barge-in, echo, mid-sentence pause
#   ./run.sh logs     follow the voice server log
#   ./run.sh health   what is up: answering model, translator, voice, answer check (exit 1 if callers cannot be answered)
#   ./run.sh restart  restart the voice server only (about a minute; the public URL does not change)
#   ./run.sh check    run the checks: six without models, then the live fault check (about two minutes)
#   ./run.sh lock     set an admin key: changing the documents then needs it (./run.sh unlock removes it)
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"; cd "$ROOT"
UNITS=(tamil-duplex-llm@agaram-2.5b tamil-duplex-llm@sarvam-30b tamil-duplex-tts tamil-duplex tamil-duplex-tunnel)
case "${1:-status}" in
  start)  systemctl --user enable --now "${UNITS[@]}" ;;
  stop)   systemctl --user disable --now "${UNITS[@]}" ;;
  status) systemctl --user --no-pager --lines=0 status "${UNITS[@]}" | grep -E "●|Active:" || true; ops/url.sh || true ;;
  url)    ops/url.sh ;;
  logs)   journalctl --user -u tamil-duplex -f ;;
  health) curl -s -m 5 -w '\n' http://127.0.0.1:8200/api/health; curl -sf -m 5 -o /dev/null http://127.0.0.1:8200/api/health ;;
  restart) systemctl --user restart tamil-duplex ;;
  test)   .venv/bin/python scripts/sim_client.py "${@:2}" ;;
  check)  # everything that can be checked without disturbing callers: six checks that need no model, then the live fault check
          fail=0
          for t in names_check upload_check copy_check ocr_check pdf_tamil_check book_check; do
            if out=$(.venv/bin/python "scripts/$t.py" 2>&1); then echo "ok    $t: $(tail -n 1 <<<"$out")"; else fail=1; echo "FAIL  $t"; tail -n 15 <<<"$out"; fi
          done
          .venv/bin/python scripts/fault_check.py || fail=1
          exit $fail ;;
  lock)   # from now on adding and removing files, and editing names, need this key; asking stays open
          d="${DUPLEX_ADMIN_KEY_FILE:-$HOME/.config/tamil-duplex/admin_key}"; mkdir -p "$(dirname "$d")"
          read -rsp "New admin key (8 characters or more): " k; echo; read -rsp "Once more: " k2; echo
          [[ "$k" == "$k2" && ${#k} -ge 8 ]] || { echo "The two differ, or are shorter than 8 characters. Nothing changed."; exit 1; }
          (umask 077; printf '%s\n' "$k" > "$d")
          echo "Locked. The page asks for this key when someone adds, removes or edits; no restart needed." ;;
  unlock) rm -f "${DUPLEX_ADMIN_KEY_FILE:-$HOME/.config/tamil-duplex/admin_key}"; echo "Unlocked: anyone with the link can change the documents again." ;;
esac
