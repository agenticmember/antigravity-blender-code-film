# Procedural Cinema Architecture (6-Stage Pipeline)

This architecture combines the single-source-of-truth performance baker and optical/temporal post-processing of **Squirrel View** (Daniel Zambrini) with the multi-pass hero/world compositing and visual look-dev workflow of **Logan View / `blender-code-film`** (hoodini), engineered for **Antigravity**.

```mermaid
flowchart LR
    A["1. Procedural Assets\n(NumPy meshes, textures, hair)"] --> B["2. Performance Track\ntrack.py -> track.npz\n(3 shutter moments/frame)"]
    B --> C["3. Multi-Pass Cycles\nrender_engine.py\nw_xxxx.exr + b_xxxx.exr\n(16-bit DWAA + Mist)"]
    B --> E["5. Spatial Audio\nsound.py -> audio.wav\n+ audio_qa.png"]
    C --> D["4. Optical & Temporal Finish\npost_fx.py -> pxxxx.png\n(Temporal + Haze + Shafts + Dust + Glare + AgX)"]
    D --> F["6. Master & QA\nffmpeg BT.709 + Mobile MP4\nscan.py + view_file"]
    E --> F
```

## Stage 1 — Procedural Assets (Zero Downloads)
- **Hero Geometry (`bl_core.Build` & NumPy):** Organic bodies via lathes, parallel-transport tubes (always capped before voxel remeshing), or signed-distance iso-surfaces. Articulated limbs/paws/wings posed in NumPy per frame with per-vertex `velocity` attributes for deformation motion blur.
- **Fur & Hair (`curves_obj`):** Cycles `RIBBONS` curves updated in place. Cut fur at anatomical joints (wrist, elbow, upper arm) and blur each piece rigidly around its own bone pivot—per-hair deformation blur is 10–50× slower.
- **Instanced Nature & Cities (`scatter`):** Geometry Nodes `InstanceOnPoints` driven by point attributes (`rot`, `scl`, `idx`). 40,000 trees or 50,000 leaves cost memory only for 3–5 unique template meshes.
- **Procedural Textures:** Synthesize high-res bark, veined leaf atlases (multiple aging states in one UV grid), humus, and bump maps with `fbm` + `voronoi` + OpenCV anti-aliased splines.

## Stage 2 — Single-Source-of-Truth Performance (`track.npz`)
Bake every dynamic channel at **3 shutter moments** `[-0.25, 0, +0.25]` (or `[-0.15, 0, +0.15]`) per frame:
- `eye (NF, 3, 3)`: Camera position in world metres.
- `R (NF, 3, 3, 3)` & `quat (NF, 3, 4)`: Camera orientation (`qcont`-wrapped so consecutive quaternions never flip hemispheres).
- `foc`, `fst`, `ev`, `lid`: Focus distance (m), aperture f-stop, per-frame exposure (stops), eyelid closure (0..1).
- `slow`, `tau`: World-time warp so slow-motion automatically slows falling leaves, wind sway, AND birdsong pitch/timing simultaneously!
- `events` / `steps`: Exact timestamps + surface IDs so procedural foley lands on the exact frame of contact.

## Stage 3 — Bulletproof Multi-Pass Cycles Rendering (`render_engine.py`)
- **Multi-Pass Separation (`MULTIPASS=1`):**
  - `w_xxxx.exr` — World without hero (`RGB` + linear `Mist` distance).
  - `b_xxxx.exr` — Hero alone over transparent alpha (`RGBA`), composited AFTER atmospheric haze so close moving wings/paws never get bright depth-haze halos.
  - `d_xxxx.exr` (optional) — Cheap 12-spp distance pass with volumetric smoke/steam hidden (volumes scatter `Mist` into noisy speckles).
- **Resilience:**
  - Progressive step-0 interleaving (every 4th frame first, then fill-in) so you can preview full-film pacing early.
  - Chunked `LOT=50` frames per Blender process (exits with status `3` while work remains) to defeat long-run GPU/VRAM leaks.
  - Atomic `.part.exr` writes + automated `check_exr_health()` rejecting NaN/Inf and black-hole GPU dropouts.

## Stage 4 — Optical & Temporal Finishing (`post_fx.py`)
Applied in linear scene-referred light BEFORE tone mapping:
1. **Camera-Known Temporal Reprojection Denoising (Numba JIT):** Warps neighboring frames using exact camera matrices (`R`, `eye`) and `Mist` depth, gated by depth discontinuity and exposure-normalized color difference. Eliminates Cycles flicker and makes 24–32 SPP look like 100+ SPP.
2. **Analytical Atmospheric Haze:** Height-exponential optical depth computed directly from linear `Mist` + Henyey-Greenstein forward scattering + crisp solar disc.
3. **Light Shafts:** Screen-space multi-pass radial blur from sky pixels near the sun (`screen_shafts`), or true 3D orthographic shadow-depth raymarching (`sunmap.py`) for enclosed interiors like tree hollows/caves.
4. **Hero Over-Composite:** Premultiplied/alpha composite of `b_xxxx.exr` on top of hazed world.
5. **Post-Denoise Fine Details:** Water wave-slope micro-glitter, pinpoint stars/trails, and 9-subframe bokeh airborne dust motes (drawn AFTER denoising so Cycles OIDN never smears them into worms!).
6. **Optics & Print:** FFT radial-ray eye glare + multi-scale bloom, out-of-focus blinking eyelids, vignette, subtle chromatic aberration fringe, **true 3D Blender AgX LUT** (trilinear in log2 space), neutral split-tone grade, and luminance-weighted organic film grain.

## Stage 5 — Procedural 3D Spatial Audio (`audio_kit.py`)
- Zero downloaded audio files; pure 48 kHz NumPy/SciPy synthesis driven by `track.npz`:
  - `place_3d()`: Head-tracked ITD (~0.3 ms ear delay), stereo power pan, inverse-distance rolloff, front/back pinna filter.
  - Synthetic stereo impulse responses (`make_forest_ir`, modal wooden room IR) via `fftconvolve`.
  - Smooth lookahead peak limiter + soft saturation + TPDF dither to 16-bit WAV.
  - **`audio_qa.png`**: Waveform + log-frequency spectrogram + vertical event-sync lines inspected with `view_file`.

## Stage 6 — Mastering & Automated QA (`make.sh` + `scan.py`)
- Strict BT.709 color tagging (`out_color_matrix=bt709:out_range=tv`, `yuv420p`, `+faststart`) for accurate playback across macOS, iOS, Windows, and web browsers.
- Dual deliverables: master CRF 17 + phone-ready `< 25 MB` copy.
- Automated `scan.py` checks missing frames, near-black frames, temporal diff jumps (`> 2.6 * median + 4.5`), and exposure flicker (`> 5 luma`), generating `qa_report.json` + dual contact sheets.
