# Antigravity Procedural Cinema (`blender-code-film`)

> **Pure-code photorealistic 3D short films for Antigravity** — zero downloaded 3D models, zero stock textures, zero stock audio, zero AI video credits.
> Python/NumPy builds every mesh, material, motion track, and 3D spatial sound; Blender Cycles path-traces real light; Numba/OpenEXR optical finishing grades it with AgX, temporal reprojection denoising, atmospheric haze, god rays, bokeh dust, and glare.

Inspired by **Daniel Zambrini's *Squirrel View*** ([`Zambrini/squirrel-view-opus-5-6`](https://github.com/Zambrini/squirrel-view-opus-5-6), MIT) and **Yuval Avidani's `blender-code-film`** ([`hoodini/ai-agents-skills`](https://github.com/hoodini/ai-agents-skills), MIT), upgraded specifically for **Antigravity**.

---

## Featured Showcase: *Chronicle of Ashenvale* (First-Person MMORPG Adventurer POV)

Built 100% in code (`examples/mmorpg-adventurer-pov/`): emerge from a mossy Gothic dungeon archway gripping a **forged runic broadsword** (right hand) and swinging **wrought-iron lantern** (left hand) onto an alpine castle bridge with blazing multi-tongue braziers, fluttering guild banners, a glowing **Ancient Mana Waystone**, a **soaring Wyvern** silhouetted against the golden Citadel spires, and a heroic sprint toward the raised iron portcullis gate.

### Iterative Visual Look-Dev (Before → After)

| Round 1 (Initial Render Critique) | Round 2 (Director's Bar Polished) |
|---|---|
| ![Round 1](docs/mmorpg_round1_sheet.png) | ![Round 2](docs/mmorpg_round2_sheet.png) |

### Visual Audio Spectrogram QA (100% NumPy Synthesized 3D Spatial Audio)

![MMORPG Audio Spectrogram QA](docs/mmorpg_audio_qa.png)

*Armored boot footsteps (dungeon vault reverb → open bridge stone), chainmail clinks, 3D spatialized crackling braziers, crystalline Mana Waystone chord, overhead Wyvern wingbeats & roar, alpine valley wind, and low string/horn drone — all frame-locked to `track.npz`.*

---

## What Makes the Antigravity Edition Better

| Capability | Squirrel View | `blender-code-film` | **Antigravity Edition** |
|---|---|---|---|
| **Hardware & OS** | macOS `METAL` + `zsh` only | GPU-only (`OPTIX/CUDA/METAL/HIP/ONEAPI`) | **Universal `OPTIX → CUDA → METAL → HIP → ONEAPI → CPU`** with safe OIDN fallback (Linux, macOS, Windows) |
| **Blender Compatibility** | Blender 5.1+ only | Blender 5.1+ only | **Blender 4.0–5.1+ Shims** (`action.slots` vs `fcurves`, `motion_blur_position`, `MULTIPLE_SCATTERING` vs `NISHITA`, `PyOpenColorIO` + analytical AgX LUT fallback) |
| **Denoising & Edge Quality** | Temporal reprojection only | Multi-pass hero/world split only | **BOTH Combined:** Multi-pass hero/world alpha split (zero haze halo) **+** Numba depth-aware temporal reprojection + 2-stage linear bilateral fallback |
| **Crash & ABI Resilience** | Chunked `LOT=50` + OIIO check | Resumable sentinel only | **Chunked `LOT=50` + atomic `.part.exr` + isolated out-of-process `$PY` multilayer EXR health check** (prevents `libOpenEXR` C++ `SIGSEGV`) |
| **Audio Verification** | Blind (no visual check) | Blind ("model cannot hear") | **Visual Audio Spectrogram QA (`audio_qa.png`)** — waveform + log-spectrogram + Peak/RMS/Crest/Clip + vertical event markers inspected via `view_file` |
| **Agent Workflow** | Single sequential run | Single sequential run | **Antigravity-native `view_file` look-dev loop**, parallel `invoke_subagent`, reactive `run_command`, `update_steps`, and auto `< 25 MB` phone MP4 |

---

## Install Skill for Antigravity

```bash
git clone https://github.com/agenticmember/antigravity-blender-code-film.git
cd antigravity-blender-code-film
./install.sh
```

## Run the MMORPG Adventurer POV Film Locally

Requirements: Blender 4.0+ (5.1 recommended with GPU), `ffmpeg`, Python 3.11+.

```bash
cd examples/mmorpg-adventurer-pov
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 1. Iterative Look-Dev contact sheet (6 key beats)
DUR=6 FPS=16 SPP=24 SCALE=0.5 MULTIPASS=1 ./look.sh "8,26,48,60,74,88" 3 round1

# 2. Fast quarter-res motion + spatial audio check
DUR=6 FPS=16 ./make.sh motion 0.25 12 1

# 3. Full 30-second 1080p 30fps production master (GPU recommended; chunked & resumable)
DUR=30 FPS=30 ./make.sh final 1.0 0 1
```

---

## Repository Layout

```text
├── install.sh                         # Installs skill into ~/.gemini/antigravity/skills & ~/.agents/skills
├── skills/blender-code-film/          # Complete Antigravity Skill (SKILL.md + references/ + template/)
├── examples/mmorpg-adventurer-pov/    # "Chronicle of Ashenvale" First-Person MMORPG POV showcase
└── docs/                              # Look-dev contact sheets, Audio Spectrogram QA, preview video
```

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
