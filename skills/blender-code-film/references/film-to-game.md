# From Procedural Film to Interactive 3D Game

Blender has no built-in game engine since 2.80—it authors procedural assets and skies, while a real-time engine runs at 60 fps (`16.7 ms` frame budget).

## What Carries Over vs. What Changes

| Film Component | Game Translation |
|---|---|
| NumPy procedural geometry builders | Reduce polycount + generate 2–3 LOD levels; export hero as `.glb` (< 30k tris, <= 2K textures) |
| Procedural Cycles shaders | Bake albedo/roughness/normal maps in Blender (or port lightweight procedural GLSL/WGSL) |
| Gait / wingbeat / swim math (`track.py`) | Port exact formulas into vertex shaders or skeletal bone controllers |
| Geometry Nodes `scatter()` | `THREE.InstancedMesh` (or Godot `MultiMeshInstance3D`) in streaming tiles around the player |
| Physical Blender sky | Render 1 equirectangular HDRI sky from your Blender scene for instant matching IBL + AgX tone mapping |
| Procedural audio (`audio_kit.py`) | Export short looping stems + one-shot WAVs from `audio_kit.py`, or run real-time WebAudio graphs |

## Recommended Engine & Order of Work
- **Default: Three.js (single-page web app or Antigravity `.html` artifact)** — zero install, instant playable preview in browser/mobile. Use **Godot** for desktop/mobile games needing menus, saves, and full physics.
- **Step 1 (Grey-box first):** Box moving over a simple plane with real controls (pitch/bank/boost/spring camera). *Gate: fun with zero art.*
- **Step 2 (30–60s core loop):** Collectibles (e.g., acorns/rings), hazards (e.g., hawk shadow dive), timer/score.
- **Step 3 (Art drop-in):** Swap in procedural glTF hero, instanced environment tiles, distance fog matching film haze, and WebAudio stems.
- **Performance Budget:** 60 fps desktop / 30+ fps mobile, `< 200` draw calls, `< 20 MB` total load.
