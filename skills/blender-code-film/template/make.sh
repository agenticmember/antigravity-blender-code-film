#!/usr/bin/env bash
# make.sh NAME [SCALE] [SPP] [MULTIPASS]
# Motion check: ./make.sh motion 0.25 12 0
# Final render: ./make.sh final 1.0 0 1   (SPP=0 uses adaptive per-frame SPP plan)
set -e
source "$(dirname "$0")/env.sh"

NAME="${1:-final}"
SCALE="${2:-1.0}"
SPP="${3:-0}"
MULTIPASS="${4:-0}"
O="$BD/$NAME"
mkdir -p "$O/exr" "$O/png"
T0=$SECONDS

prepare || exit 1

for attempt in $(seq 1 120); do
  rc=0
  bl render_engine.py -- "$BD" "$O/exr" all "$SPP" "$SCALE" "$MULTIPASS" >> "$O/render.log" 2>&1 || rc=$?
  [ "$rc" -eq 3 ] || break
done
if [ "$rc" -ne 0 ]; then
  echo "Render failed (exit $rc). Last 30 log lines:"
  tail -30 "$O/render.log"
  exit 1
fi
echo "Render done at $((SECONDS - T0))s"

(cd "$ROOT/src" && "$PY" post_fx.py "$BD" "$O/exr" "$O/png" all 4)
(cd "$ROOT/src" && "$PY" sound.py "$BD" "$O/audio.wav" "$O/audio_qa.png")

VF="scale=trunc(iw/2)*2:trunc(ih/2)*2:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"
OUT_MP4="$ROOT/film_${NAME}.mp4"
MOBILE_MP4="$ROOT/film_${NAME}_mobile.mp4"

ffmpeg -v error -y -framerate "$FPS" -i "$O/png/p%04d.png" -i "$O/audio.wav" \
  -vf "$VF" -c:v libx264 -preset slow -crf 17 -profile:v high -level 4.2 \
  -c:a aac -b:a 320k -movflags +faststart -shortest "$OUT_MP4"

# Phone-friendly deliverable (<25 MB target)
ffmpeg -v error -y -framerate "$FPS" -i "$O/png/p%04d.png" -i "$O/audio.wav" \
  -vf "scale='min(1280,iw)':-2:out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1" \
  -c:v libx264 -preset medium -crf 22 -profile:v high -c:a aac -b:a 192k \
  -movflags +faststart -shortest "$MOBILE_MP4"

"$PY" "$ROOT/scan.py" "$O"
ls -lh "$OUT_MP4" "$MOBILE_MP4" "$O/audio_qa.png"
echo "TOTAL $((SECONDS - T0))s"
