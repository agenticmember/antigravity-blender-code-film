# Antigravity Procedural Cinema Kit (`blender-code-film`)

Pure-code photorealistic 3D short film pipeline engineered for **Antigravity** — inspired by Daniel Zambrini's *Squirrel View* (`squirrel-view-opus-5-6`) and Yuval Avidani's `blender-code-film`, upgraded for universal hardware (GPU + CPU fallback), Blender 4.0–5.1+ portability, combined multi-pass + temporal reprojection denoising, and visual audio spectrogram QA.

## Quick Start

```bash
# 1. Iterative look-dev contact sheet (inspect build/round1_sheet.png with view_file)
SPP=24 SCALE=0.5 MULTIPASS=1 ./look.sh "0,120,240,360,480,600,720,899" 4 round1

# 2. Fast quarter-res full motion + spatial audio check
./make.sh motion 0.25 12 1

# 3. Full-resolution resumable final film (+ phone-ready <25 MB MP4 + QA report)
./make.sh final 1.0 0 1
```

## Architecture

| File | Role |
|---|---|
| `env.sh` | Portable Blender/venv/PYTHONPATH bridge & AgX/track preparation |
| `src/bl_core.py` | Blender 4.0–5.1+ core: GPU/CPU auto-picker, `Build` mesh kit, Geometry Nodes `scatter()`, `NT` shaders, `drive()` animation, `sky()`, `camera()` |
| `src/lut.py` | True Blender OCIO AgX 3D LUT exporter with automatic analytical AgX fallback |
| `src/track.py` | Single-source-of-truth 3-shutter-moment performance baker + automated physics/clearance checks |
| `src/world_scene.py` | Procedural 3D world, hero rig, lighting, and multi-pass layer controller |
| `src/render_engine.py` | Chunked (`LOT=50`), resumable, step-0 interleaved Cycles renderer with black-hole/NaN validation |
| `src/post_fx.py` | Numba temporal reprojection denoiser, analytical haze, god-ray shafts, bokeh dust, FFT glare, eyelids, AgX LUT, grain |
| `src/audio_kit.py` & `src/sound.py` | 48 kHz NumPy 3D spatial audio synthesis + `audio_qa.png` visual spectrogram & event-sync validator |
| `sheet.py` & `scan.py` | Annotated contact sheets + automated missing-frame, jump, and exposure-flicker QA |
