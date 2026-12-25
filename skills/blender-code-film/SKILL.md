---
name: blender-code-film
description: "Create photorealistic cinematic 3D short films (or procedural 3D games) from pure code alone in Antigravity: Python/NumPy builds every procedural mesh, texture, motion track, and 3D spatial sound; Blender Cycles path-traces it with universal GPU/CPU fallback; Numba/OpenEXR optical post-processing grades it with true AgX LUT, temporal reprojection denoising, god rays, haze, glare, and bokeh dust. No downloaded 3D models, no stock sounds, no AI video credits. Use whenever the user asks to make a code-only 3D film, procedural Blender animation, first-person animal/nature POV film (like Daniel Zambrini's Squirrel View or Logan View), or procedural 3D cinema pipeline."
---

# Antigravity Procedural Cinema (`blender-code-film`)

> **Core Principle:** A language model cannot sculpt by hand or "see" a scene while coding, **but it can write exact mathematical rules that build a physical world, let Cycles path-trace real light, visually inspect the rendered contact sheets via `view_file`, and iteratively refine the rules until the picture passes as a real film still.**
>
> Cycles supplies the physical realism. **The visual inspection loop supplies the quality.** Never skip the look-dev loop.

This skill synthesizes and upgrades **Daniel Zambrini's Squirrel View** (`squirrel-view-opus-5-6`, MIT) and **hoodini's `blender-code-film` / Logan View** specifically for **Antigravity**, adding:
- **Universal Hardware & Blender 4.0–5.1+ Compatibility** (`OPTIX → CUDA → METAL → HIP → ONEAPI → CPU` with safe OIDN fallback and Blender 4.x/5.x API shims).
- **Combined Multi-Pass + Camera-Known Temporal Denoising**: Hero/world alpha separation (eliminating depth-haze edge halos) PLUS Numba depth-aware temporal reprojection denoising (eliminating Cycles flicker at lower SPP).
- **Bulletproof Resumable Rendering**: Chunked `LOT=50` process restarts (exit code 3), atomic `.part.exr` writes, progressive step-0 interleaving, and automatic black-hole/NaN/Inf frame corruption discard & retry.
- **Visual Audio QA (`audio_qa.png`)**: Solves the "AI cannot hear audio" blind spot by plotting stereo waveform, log-frequency spectrogram, peak/RMS/crest/clip metrics, and vertical event-sync markers for visual inspection via `view_file`.
- **Antigravity-Native Orchestration**: Parallel subagent authoring (`invoke_subagent`), reactive background rendering (`run_command` + `NotificationTimeoutSeconds`), live progress checklists (`update_steps`), and interactive `.html` review artifacts.

---

## Starter Engine Location

Use the bundled `template/` engine (also installed at `/home/antigravity/blender-code-film-kit/` if present):
- `env.sh` — Cross-platform bootstrap (`BLENDER`, `.venv`, `agx.npz`, `track.npz`)
- `src/bl_core.py` — Blender 4.0–5.1+ core: GPU/CPU auto-picker, `Build` mesh kit, Geometry Nodes `scatter()`, fluent `NT` shader builder, `curves_obj()` hair/fur, `drive()` animation, physical `sky()`, equisolid/rectilinear `camera()`
- `src/lut.py` — True Blender AgX 3D LUT exporter (`PyOpenColorIO` with analytical AgX fallback)
- `src/render_engine.py` — Chunked resumable multi-pass/single-pass Cycles renderer with black-hole/NaN health check
- `src/post_fx.py` — Numba temporal reprojection denoiser, analytical haze, screen-space radial god rays, bokeh airborne dust, FFT radial-ray glare, blinking eyelids, AgX LUT, chromatic fringe, split-tone grade, organic grain
- `src/audio_kit.py` — 48 kHz NumPy procedural 3D spatial audio (ITD + pan + distance + synthetic IR reverb + foley + limiter + `render_audio_qa()`)
- `look.sh` / `make.sh` / `sheet.py` / `scan.py` — Look-dev contact sheets, full production build, phone `< 25 MB` export, automated jump/flicker QA

---

## The 9-Step Antigravity Production Workflow

Commit to these steps with `update_steps`. **Each step has a hard verification gate — never advance on a failed gate.**

### 1. Story & Lighting Lock (Beat Sheet)
- Write a 30-second (or user-specified duration) beat sheet: one line per beat with exact timestamps.
- Default to **one continuous take** (no abrupt cuts, no fade-to-black crutches). Make frame 0 and the final frame iconic compositions (they become thumbnails).
- Every film needs **one signature "tell-a-friend" moment** (e.g., slow-motion leap, hawk shadow freeze, mirror reflection, flying through a sunlit canopy gap).
- **Decide sun azimuth & elevation FIRST**: low sun (8°–22°) + backlight through foliage/haze/rim-lit edges does 70% of the cinematic realism. Front light looks like CGI plastic.

### 2. Hero First (Isolated Look-Dev)
- Build the object/creature closest to the camera first (paws, wings, beak, dragonfly, vehicle, hands).
- Render it alone from an external turnaround angle AND from the film's exact POV camera, then inspect with `view_file`.
- **Gate:** *A stranger would recognize what it is immediately without a caption.*

### 3. Procedural Worlds (True Scale in Metres)
- One deterministic builder per environment/biome, seeded cleanly (`np.random.default_rng(seed)`), at true real-world scale in metres.
- Use `bl_core.Build` for hero geometry + `bl_core.scatter()` (Geometry Nodes) for thousands of leaves, trees, rocks, grass, or city props at O(1) memory.
- For large projects, parallelize independent asset/texture/world/audio builders using `invoke_subagent` (`TypeName="self"`).
- **Gate:** Render 3–4 camera views, inspect via `view_file`. The place must be immediately recognizable with clear foreground/midground/background depth.

### 4. Performance Track (`src/track.py` -> `build/track.npz`)
- Bake the entire performance at **3 shutter moments** `[-0.25, 0, +0.25]` per frame into a single `build/track.npz`:
  - `eye`, `R`, `quat` (hemisphere-continuous via `qcont`), `foc`, `fst`, `ev` (per-shot exposure in stops), `lid`, `slow`/`tau` (world-time warp for slow-motion), hero pose arrays, and `events` timestamps.
- **Single Source of Truth:** Picture (`world_scene.py`), finishing (`post_fx.py`), and spatial audio (`sound.py`) ALL read `build/track.npz`. Every footstep, wingbeat, and glance stays frame-locked.
- **Gate:** Read the printed physics & framing report (`max_speed`, `max_turn`, `min_clearance_cm`, `hero_in_frame`). Zero clipping into ground/bark, zero 360° head-spin spikes.

### 5. Iterative Visual Look-Dev Loop (`look.sh` + `view_file`) — **WHERE QUALITY LIVES**
- Run `SPP=24 SCALE=0.5 MULTIPASS=1 ./look.sh "0,120,240,360,480,600,720,899" 4 round1` (ALWAYS use a fresh folder name `round1`, `round2`, ... — never overwrite previous rounds!).
- Open `build/roundN_sheet.png` with **`view_file`**.
- **Grade EVERY round brutally against the 8-Point Director's Bar** (see `references/cinematography-and-qa.md`), write down the top 3 weakest flaws, fix the code, and re-run `look.sh`.
- Expect **4 to 8 look-dev rounds**. Stop only when every tile passes the bar.

### 6. Full-Resolution Hero Still Verification
- Render 3–4 key frames at `SCALE=1.0` with final SPP (`look.sh ... full_check`).
- Inspect full-res PNGs with `view_file` (crop into text, signs, fur/feathers, horizon edges). Texture tiling, denoiser blotches, and DOF softness only reveal themselves at 1080p.
- **Measure real seconds/frame here** and compute an honest ETA before launching the full render. Never guess render time.

### 7. Motion Check + Procedural Spatial Audio (`make.sh motion`)
- Run a fast quarter-resolution full-length render with complete audio:
  ```bash
  ./make.sh motion 0.25 12 1
  ```
- Inspect:
  1. `build/motion/qa_report.json` — verify `missing == []`, `jumps == []`, `flicker == []`.
  2. `build/motion/qa_sheet_1.png` and `qa_sheet_2.png` via `view_file`.
  3. **`build/motion/audio_qa.png` via `view_file`** — verify stereo balance, no clipping (`clips=0`), dynamic crest factor, rich frequency spread (sub-bass wind, mid foley/reverb, high-freq birds/leaves), and green event markers aligned with waveform transients!

### 8. Final Production Render (`make.sh final`)
- Launch `./make.sh final 1.0 0 1` using `run_command` with `NotificationTimeoutSeconds` (do NOT poll in a loop — let reactive wakeup notify you).
- Tell the user the **measured ETA** from Step 6 and confirm that the run is chunked & resumable.
- **Hard Rule:** NEVER edit files inside `src/` while `make.sh` is running (every 50-frame Blender chunk reloads `src/`!).

### 9. Final QA & Delivery
- Verify `build/final/qa_report.json`, final duration/frame count via `ffprobe`, `qa_sheet_1.png`/`qa_sheet_2.png`, and `audio_qa.png` via `view_file`.
- Deliver both `film_final.mp4` (full quality CRF 17, BT.709, faststart) and `film_final_mobile.mp4` (< 25 MB phone-ready copy).
- Be completely honest about what was verified visually/statistically and explicitly invite the user to listen to the audio with headphones (since spectrogram QA verifies levels, frequency balance, and sync, not musical/artistic ear feel).

---

## Reference Guides

Read these before writing complex scenes:
- `references/architecture.md` — Deep breakdown of the 6-stage pipeline, multi-pass compositing, temporal reprojection, and procedural asset recipes.
- `references/lessons-and-pitfalls.md` — Every hard-won Cycles, Blender 4.x/5.x, motion-blur, lighting, fur/feather, and hardware lesson paid for in Squirrel View & Logan View.
- `references/cinematography-and-qa.md` — The 8-Point Director's Bar, lens/exposure/haze rules, and Antigravity visual + spectrogram QA protocol.
- `references/film-to-game.md` — Translating the same procedural NumPy builders into a 60 fps Three.js / Godot / Unity interactive 3D game.
