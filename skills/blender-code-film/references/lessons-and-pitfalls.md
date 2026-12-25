# Hard-Won Lessons & Pitfalls

Every rule below was paid for with real failed renders in Squirrel View (Mac M3 Pro), Logan View (Windows RTX 4090), and Antigravity Linux devbox testing. Read before writing scene code.

## 1. Picture & Compositing
- **Render close moving heroes on their own layer (`MULTIPASS=1`).** Atmospheric haze uses `Mist` depth. Where a near motion-blurred paw/wing overlaps distant sky, Cycles averages the depth values and creates a bright halo around the silhouette. Render world (`w`) without hero, apply haze to `w`, then composite hero (`b`, alpha) on top.
- **Volumes ruin the `Mist` pass.** Smoke, steam, or volumetric fog scatter `Mist` into speckled noise. Take distance from a cheap 12-spp pass (`d`) with volumes hidden.
- **Never render fine glints or stars inside Cycles before OIDN.** Anything smaller than ~2 pixels (stars, water sparkle, pollen motes) gets turned into blurry worms by OpenImageDenoise. Always draw stars, water glitter, and bokeh dust AFTER denoising in `post_fx.py`.
- **An unseen camera-hidden body still casts shadows.** If a first-person character's head is hidden from camera (`visible_camera = False`), it can still cast a black shadow onto its own beak/paws/chest in the hero pass. Set `hide_render = True` on hidden self-body blockers during the hero pass.
- **Light linking needs BOTH receiver AND blocker collections** (`receiver_collection` and `blocker_collection`), otherwise invisible world walls still block your hero bounce lamp.
- **Small creature eyes need narrow apertures.** At 30–40 cm focus distance, even `f/7` blurs wings/paws aggressively. Use `f/10` to `f/26` in flight or rapid movement, opening wider only for deliberate macro close-ups.
- **Backlight & low sun beat front light every time.** Keep sun elevation between 6° and 24° and put foliage, haze, or silhouette edges between the sun and the lens. Keep color grading neutral—all-orange grades immediately scream "CGI".
- **Wide fisheye limit (~100°–116°).** `lens=21mm` (~100°, Squirrel View) feels intimate and natural; `lens=18.5mm` (~116°, Logan View) feels dramatic. Going wider than ~116° bends vertical lines into action-cam distortion.
- **Film grain lies on small previews.** Whatever grain strength looks good at 640px contact-sheet size will look twice too noisy at 1080p—cut it in half for final.

## 2. Motion, Rigging & Hair
- **Quaternion hemisphere continuity (`qcont`) is mandatory.** Without flipping sign when `dot(q[i], q[i-1]) < 0`, Blender interpolates the long way around and spins the camera 360° in one frame.
- **Heading from velocity breaks on crouches/pauses.** Hold the forward aim vector whenever speed drops near zero, and wrap yaw differences to `[-pi, +pi]` before smoothing.
- **Level the horizon in first-person flight.** Give the head only ~1/3 of the body's bank angle and let foreground wings/limbs convey the tilt; full camera roll causes motion sickness.
- **Physical speeds look real.** Excessive speeds turn the world into smeared mush; pair realistic velocities with `motion_blur_shutter` in `0.28–0.42`.
- **Per-hair deformation blur is catastrophically slow.** Split fur into rigid bone segments (hand, forearm, upper arm) posed at mid-shutter and swept by object transform around each segment's own pivot center.
- **Close tube/lathe ends before voxel remesh** (`cap=True`), otherwise open tubes vanish during remeshing.
- **Zoom into every sign/logo at 100% resolution.** Lettering mapped onto procedural geometry is frequently mirrored along U or V—always render, crop, and verify readability.

## 3. Blender 4.0–5.1+, Hardware & Environment
- **Always pass `--factory-startup --python-exit-code 1`.** Guarantees zero dependence on user preferences and fails loudly on Python exceptions.
- **Never hardcode one GPU backend.** Probe `OPTIX → CUDA → METAL → HIP → ONEAPI → CPU` and set `denoising_use_gpu = (device == 'GPU')` so headless CPU VMs never crash.
- **Never assume system Blender shares `.venv` packages.** On Linux (`apt install blender`), Blender's Python is isolated from `.venv`. Pass compatible `.venv` `site-packages` via `PYTHONPATH` or keep Blender-side scripts dependent only on `bpy` + `numpy`.
- **Blender 5.x vs 4.x API differences:**
  - Actions: 5.x uses `act.slots` + `anim_utils.action_ensure_channelbag_for_slot`; 4.x uses `act.fcurves`. Always use `bl_core.animate()`.
  - Motion blur position: 4.1+/5.x uses `sc.render.motion_blur_position`; 4.0 uses `sc.cycles.motion_blur_position`. Always use `bl_core.reset()`.
  - Sky texture: 5.1 adds `MULTIPLE_SCATTERING`; 4.x uses `NISHITA`. Always use `bl_core.sky()`.
  - Multilayer EXR: 5.x exposes `image_settings.media_type = 'MULTI_LAYER_IMAGE'`; check `hasattr()` before setting.
  - Distro Blender builds (e.g., Ubuntu `apt install blender`) may omit OpenImageDenoise (`c.denoiser` enum is empty) and `PyOpenColorIO`. Always guard `c.denoiser` and use `lut.py`'s analytical AgX fallback + `post_fx.py` temporal reprojection.
- **Never import pip `OpenEXR` or `cv2` inside Blender's Python process.** Wheel-bundled `libOpenEXR` collides with Blender's linked `libOpenEXR` and causes `SIGSEGV` (exit 139), while `bpy.data.images.load()` returns `(0, 0)` on `OPEN_EXR_MULTILAYER` files. Always validate multilayer EXRs out-of-process via `$PY` (`render_engine.py`), and run `OpenEXR` / `cv2` strictly in external `$PY` processes (`post_fx.py`, `scan.py`).
- **Wrap NumPy booleans in `bool()`.** Blender RNA properties reject `np.bool_`.
- **Chunk long renders (`LOT=50`) and check for black holes.** Long uninterrupted Cycles GPU runs can silently corrupt VRAM buffers and render black silhouettes. Restart Blender every 50 frames and validate every EXR before marking `ok_xxxx`.
- **Never edit `src/` while `make.sh` is running.** Each 50-frame chunk spawns a fresh Blender process that re-imports `src/`.
- **Never delete old look-dev rounds.** Name them `round1`, `round2`, `round3` so you can compare progress objectively.
