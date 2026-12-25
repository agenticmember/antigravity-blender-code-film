# Cinematography Bar & Antigravity Visual/Audio QA

"It runs without errors" is **never** a pass. Quality is created in the iterative visual critique loop (`look.sh` → `view_file` → critique → code fix → repeat).

## The 8-Point Director's Bar

After **every** `look.sh` round, open `build/roundN_sheet.png` with `view_file` and answer all 8 questions honestly in writing before touching code:

1. **Film Still Test:** *Would a stranger mistake this frame for a real cinema still?* If not, name the single biggest giveaway (flat shader, stiff silhouette, plastic lighting, empty midground, wrong scale).
2. **Heroic Light & Rim:** *Is there a clear primary light source (low sun/backlight), and does it rim-light or glow through the hero and foliage?*
3. **Three-Plane Depth:** *Is there unmistakable separation between foreground (near hero/branch), midground (subject/environment), and background (atmospheric haze)?*
4. **Hero Readability:** *Does the hero occupy enough of the frame, read cleanly against its background, and sit at sharp focus?*
5. **Organic Imperfection:** *Is any surface flat, any grid/noise pattern visibly regular, or any silhouette boxy?*
6. **Living World Motion:** *Does something move continuously besides the camera (swaying leaves, drifting dust, water glitter, clouds, wingbeats, ambient traffic)?*
7. **Optical Sparkle & Air:** *Is there real optical life—sun filtering through leaves, subtle glare rays, depth haze, bokeh motes, specular catchlights?*
8. **Zero Technical Artifacts:** *No clipping into geometry, no depth-haze edge halos, no mirrored text/signs, no black-hole dropouts, no denoiser worms?*

## Antigravity Audio Spectrogram QA (`audio_qa.png`)

Because an AI agent cannot listen with ears, **every** audio build generates `audio_qa.png` alongside `audio.wav`. Inspect `audio_qa.png` with `view_file` and verify:

- **Dynamic Headroom:** Peak between `-3.0 dBFS` and `-0.3 dBFS`, `clips == 0`, limiter min gain `>= 0.55` (not crushed).
- **Rich Loudness & Crest:** RMS typically between `-22 dBFS` and `-14 dBFS`; crest factor `10–18 dB` (natural dynamic punch, not brick-walled).
- **Full-Spectrum Balance (Log Spectrogram):**
  - Low end (`40–250 Hz`): warm wind rumble, wood thumps, heartbeat/sub-weight (not dead empty, not muddy overload).
  - Midrange (`250–2500 Hz`): body, wood creaks, reverb room tone, rustles.
  - High end (`2500–12000 Hz`): crisp claws, leaf crunches, bird harmonics, air shimmer—no harsh constant brick above 10 kHz.
- **Event Alignment:** Green vertical lines (from `track.npz['events']`) must coincide with visible transients in both the waveform and spectrogram!
- **Stereo Life:** Left (cyan) and right (magenta) waveform envelopes should show clear panning motion as spatialized sources move past the turning head.

Always remind the user to do a final ear check on headphones, stating clearly what was measured statistically and visually.
