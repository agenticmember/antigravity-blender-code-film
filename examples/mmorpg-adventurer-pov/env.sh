# Antigravity Procedural Code-Film Kit — Environment Loader
# Override with: PY=/path/to/python BLENDER=/path/to/blender FPS=30

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && (pwd -W 2>/dev/null || pwd))"
export PYTHONUTF8=1
export CYCLES_METAL_GROW_PERCENT=0

if [ -z "$PY" ]; then
  for p in \
    "$ROOT/.venv/bin/python" \
    "$ROOT/.venv/Scripts/python.exe" \
    "$(command -v python3 2>/dev/null)" \
    "$(command -v python 2>/dev/null)"; do
    [ -n "$p" ] && [ -x "$p" ] && PY="$p" && break
  done
fi

if [ -z "$BLENDER" ]; then
  for b in \
    "$(command -v blender 2>/dev/null)" \
    "/Applications/Blender.app/Contents/MacOS/Blender" \
    "C:/Program Files/Blender Foundation/Blender 5.1/blender.exe" \
    "C:/Program Files/Blender Foundation/Blender 5.0/blender.exe" \
    "C:/Program Files/Blender Foundation/Blender 4.2/blender.exe"; do
    [ -n "$b" ] && [ -x "$b" ] && BLENDER="$b" && break
  done
fi

[ -n "$BLENDER" ] && [ -x "$BLENDER" ] || { echo "ERROR: Blender not found. Install Blender 4.0+ or set BLENDER=/path/to/blender"; exit 1; }
[ -n "$PY" ] && [ -x "$PY" ] || { echo "ERROR: Python not found. Set PY=/path/to/python"; exit 1; }

"$PY" -c "import numpy, scipy, cv2, OpenEXR, numba, PIL" 2>/dev/null || {
  echo "ERROR: Python packages missing in $PY. Run: $PY -m pip install -r $ROOT/requirements.txt"
  exit 1
}

export PY BLENDER
export FPS="${FPS:-30}"
export DUR="${DUR:-30}"
export BD="${BD:-$ROOT/build}"
mkdir -p "$BD/geo" "$BD/tex"

VENV_SITE="$("$PY" -c "import site; p = site.getsitepackages(); print(p[0] if p else '')" 2>/dev/null || true)"

bl() {
  (
    cd "$ROOT/src" || exit 1
    if [ -n "$VENV_SITE" ]; then
      PYTHONPATH="$VENV_SITE${PYTHONPATH:+:$PYTHONPATH}" "$BLENDER" -b --factory-startup --python-exit-code 1 -P "$@"
    else
      "$BLENDER" -b --factory-startup --python-exit-code 1 -P "$@"
    fi
  )
}

prepare() {
  if [ ! -f "$BD/agx.npz" ]; then
    bl lut.py -- "$BD/agx.npz" || return 1
  fi
  if [ -f "$ROOT/src/assets.py" ] && [ ! -f "$BD/.assets_ok" ]; then
    (cd "$ROOT/src" && "$PY" assets.py "$BD") || return 1
    touch "$BD/.assets_ok"
  fi
  (cd "$ROOT/src" && "$PY" track.py "$BD") || return 1
}
