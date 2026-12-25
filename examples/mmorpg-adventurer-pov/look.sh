#!/usr/bin/env bash
# look.sh FRAMES COLS NAME   — Render selected frames through full Cycles + post_fx into a labeled contact sheet.
# Example: SPP=24 SCALE=0.5 ./look.sh "0,15,30,45" 2 round1
set -e
source "$(dirname "$0")/env.sh"

FRAMES="${1:?Usage: look.sh FRAMES COLS NAME}"
COLS="${2:-2}"
NAME="${3:-look1}"
SPP="${SPP:-24}"
SCALE="${SCALE:-0.5}"
MULTIPASS="${MULTIPASS:-0}"

prepare || { echo "prepare failed"; exit 1; }

O="$BD/$NAME"
mkdir -p "$O/exr" "$O/png"

for attempt in $(seq 1 30); do
  rc=0
  bl render_engine.py -- "$BD" "$O/exr" "$FRAMES" "$SPP" "$SCALE" "$MULTIPASS" >> "$O/render.log" 2>&1 || rc=$?
  [ "$rc" -eq 3 ] || break
done
if [ "$rc" -ne 0 ]; then
  echo "Render failed (exit $rc). Last 25 log lines:"
  tail -25 "$O/render.log"
  exit 1
fi
grep "^@@ frame" "$O/render.log" | tail -n 10 || true

(cd "$ROOT/src" && "$PY" post_fx.py "$BD" "$O/exr" "$O/png" "$FRAMES" 4)

PNGS=()
IFS=',' read -ra F_ARR <<< "$FRAMES"
for i in "${F_ARR[@]}"; do
  p="$O/png/p$(printf '%04d' "$i").png"
  [ -f "$p" ] && PNGS+=("$p")
done

"$PY" "$ROOT/sheet.py" "$BD/${NAME}_sheet.png" 640 "$COLS" "$BD/track.npz" "${PNGS[@]}"
echo "READY: $BD/${NAME}_sheet.png"
