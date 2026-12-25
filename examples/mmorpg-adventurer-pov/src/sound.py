"""Chronicle of Ashenvale — 100% NumPy Procedural 3D Spatial Fantasy MMORPG Soundscape.

Zero audio samples. Synthesizes:
- Armored leather/iron boot footsteps on echoing dungeon stone -> open bridge cobblestones
- Subtle chainmail jingle & sword leather grip creak synced to stride
- 3D spatialized crackling iron braziers + swinging lantern flame
- 3D spatialized Ancient Mana Waystone crystalline hum + rune surge
- Overhead Wyvern wingbeats & resonant distant dragon roar
- Alpine valley wind + subtle heroic low cello/horn drone
Outputs audio.wav + audio_qa.png spectrogram for visual QA.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_kit import (  # noqa: E402
    SR, add_stereo, band, burst, conv_stereo, drift, flut, hump,
    make_forest_ir, master_and_save, noise, place_3d, put,
    render_audio_qa, ring, rng, ss, thump, tone,
)


def make_dungeon_ir(seed=71, rt=1.8, dur=1.6):
    """Stone cathedral vault reverb for the opening dungeon tunnel."""
    m = int(dur * SR)
    q = np.arange(m) / SR
    o = np.empty((m, 2), dtype=np.float64)
    for k in range(2):
        g = rng(seed + k)
        tail = (noise(m, seed + 10 + k, band(140, 3400, 1)) * np.exp(-6.9 * q / rt) * 0.70
                + noise(m, seed + 20 + k, band(80, 700, 1)) * np.exp(-6.9 * q / (rt * 1.4)) * 0.55)
        early = np.zeros(m)
        for _ in range(18):
            early[int(g.uniform(0.008, 0.095) * SR)] += g.choice([-1, 1]) * g.uniform(0.4, 1.0) * 10.0
        o[:, k] = tail * ss(0.005, 0.04, q) + early * np.exp(-q / 0.05) * 0.08
    return o / (np.sqrt((o ** 2).sum(0).mean()) + 1e-9)


def armored_step(g, on_bridge=False):
    """Heavy leather boot heel impact on stone + crisp metallic greave/chainmail clink."""
    dur = 0.24
    o = np.zeros(int(dur * SR))
    put(o, 0.0, thump(g, g.uniform(95, 135), 0.022, 0.95), 0.55)
    put(o, 0.004, burst(0.07, 450, 3200 if on_bridge else 2400, g, 0.001, 0.018), 0.28)
    # Chainmail / steel plate micro-clinks
    for _ in range(g.integers(3, 6)):
        f = g.uniform(3400, 8200)
        put(o, g.uniform(0.008, 0.045), ring([f, f * 1.43, f * 2.11], [0.008, 0.005, 0.003], [1.0, 0.55, 0.3], 0.04, g), g.uniform(0.04, 0.11))
    return o


def build_audio(build_dir, out_wav, qa_png=None):
    tr = dict(np.load(os.path.join(build_dir, 'track.npz')))
    fps = int(tr['fps'])
    eye = tr['eye'][:, 1]
    rot = tr['R'][:, 1]
    dur = len(eye) / float(fps)
    n = int(round(dur * SR))
    t = np.arange(n) / float(SR)
    u = t / max(dur, 1e-3)
    fr = np.arange(len(eye)) / float(fps)

    x_t = np.interp(t, fr, eye[:, 0])
    outside = ss(-1.0, 1.8, x_t)
    inside = 1.0 - outside

    ir_dun = make_dungeon_ir()
    ir_val = make_forest_ir(44, rt=1.1, dur=1.3)

    # 1. Footsteps & gear foley (dungeon stone reverb -> open bridge stone)
    g = rng(10)
    dry_steps = np.zeros((n, 2), dtype=np.float64)
    steps = tr['steps'] if 'steps' in tr else np.zeros((0, 3))
    for at, surf, side in steps:
        pan = -0.22 if side == 0 else 0.22
        add_stereo(dry_steps, float(at), armored_step(g, on_bridge=(surf > 0)), gain=0.62 * g.uniform(0.85, 1.15), pan=pan)
    foot_bus = (dry_steps * 0.72
                + conv_stereo(dry_steps * inside[:, None], ir_dun) * 0.75
                + conv_stereo(dry_steps * outside[:, None], ir_val) * 0.22)

    # 2. Alpine valley wind (muffled inside dungeon, opens dramatically on the bridge!)
    gust = np.exp(0.32 * drift(15, 0.22, n) + 0.15 * drift(16, 0.85, n))
    gust /= gust.mean()
    wind = np.zeros((n, 2), dtype=np.float64)
    for ch in range(2):
        low = noise(n, 30 + ch, band(55, 340, 1)) * gust * 0.65
        whistle = noise(n, 32 + ch, band(420, 1400, 2)) * (gust ** 1.4) * 0.25
        air = noise(n, 34 + ch, band(1800, 6200, 1)) * (gust ** 1.8) * flut(n, 36 + ch, 3, 24, 0.7) * 0.14
        wind[:, ch] = (low + whistle + air) * (0.025 + 0.068 * outside)

    # 3. 3D spatialized crackling braziers + swinging lantern flame
    fire_bus = np.zeros((n, 2), dtype=np.float64)
    brazier_pts = [(4.5, -2.48, 2.88), (4.5, 2.48, 2.88), (11.5, -2.48, 2.88), (18.5, 2.48, 2.88)]
    for k, pos in enumerate(brazier_pts):
        f_mono = (noise(n, 50 + k, band(90, 520, 1)) * flut(n, 60 + k, 4, 28, 0.9) * 0.25
                  + noise(n, 70 + k, band(2400, 9000, 2)) * np.maximum(0.0, flut(n, 80 + k, 12, 70, 1.3) - 1.2) * 0.12)
        fire_bus += place_3d(f_mono, np.array(pos), eye, rot, fps=fps, near=3.5, spread=0.80) * 0.16

    # 4. 3D spatialized Ancient Mana Waystone arcane hum + sword rune surge
    rp = np.interp(t, fr, tr['rune_power'][:, 1])
    shimmer = 1.0 + 0.18 * np.sin(2.0 * np.pi * 3.8 * t)
    arcane_mono = (tone(np.full(n, 146.83), np.ones(n) * 0.35, h2=0.15, h3=0.08)
                   + tone(np.full(n, 220.0), np.ones(n) * 0.25, h2=0.12)
                   + tone(np.full(n, 440.0 + 3.0 * np.sin(2.0 * np.pi * 0.7 * t)), np.ones(n) * 0.12)
                   + tone(np.full(n, 659.25), np.ones(n) * 0.08)) * shimmer * (0.20 + 0.14 * rp)
    arcane_bus = place_3d(arcane_mono, np.array([13.5, -1.68, 2.0]), eye, rot, fps=fps, near=5.5, spread=0.78) * 0.20
    arcane_bus = arcane_bus * 0.65 + conv_stereo(arcane_bus, ir_val) * 0.45

    # 5. Overhead Wyvern wingbeats + deep resonant fantasy roar (u = 0.56..0.76)
    wyv_mono = np.zeros(n, dtype=np.float64)
    t_roar = dur * 0.60
    r_dur = min(1.8, dur * 0.22)
    rn = max(64, int(r_dur * SR))
    rq = np.linspace(0.0, 1.0, rn)
    rf = 128.0 * (1.0 + 0.28 * ss(0.0, 0.18, rq) - 0.38 * rq ** 1.2) * (1.0 + 0.05 * noise(rn, 91, band(18, 95, 1)))
    roar = (tone(rf, hump(rn, 0.10, 0.45), h2=0.65, h3=0.40) * 0.55
            + noise(rn, 92, band(240, 1300, 1)) * hump(rn, 0.12, 0.40) * 0.45)
    put(wyv_mono, t_roar, roar, 0.85)
    # Massive leathery wing whooshes
    for w_off in (-0.35, 0.12, 0.60):
        at_w = t_roar + w_off
        if 0.05 < at_w < dur - 0.3:
            wn = int(0.38 * SR)
            whoosh = noise(wn, 95 + int(at_w * 10), band(55, 420, 2)) * hump(wn, 0.35, 0.55)
            put(wyv_mono, at_w, whoosh, 0.72)
    wyv_bus = place_3d(wyv_mono, tr['wyvern_pos'][:, 1], eye, rot, fps=fps, near=26.0, spread=0.85)
    wyv_bus = (wyv_bus * 0.55 + conv_stereo(wyv_bus, ir_val) * 0.85) * 0.28

    # 6. Subtle heroic dark-fantasy atmospheric string/horn fifth (D2 73.4 Hz + A2 110 Hz)
    swell = ss(0.18, 0.36, u) * (1.0 - 0.25 * ss(0.88, 1.0, u))
    drone_m = (tone(np.full(n, 73.42), swell * 0.45, h2=0.22, h3=0.10)
               + tone(np.full(n, 110.0), swell * 0.30, h2=0.18, h3=0.06)) * (0.9 + 0.1 * drift(99, 0.25, n))
    drone_bus = np.stack([drone_m, drone_m], axis=1) * 0.075

    stems = dict(
        footsteps=foot_bus,
        wind=wind,
        fire=fire_bus,
        arcane=arcane_bus,
        wyvern=wyv_bus,
        score_drone=drone_bus,
    )
    mix, stats = master_and_save(stems, out_wav, gain=1.38, fade_in=min(0.30, dur * 0.12), fade_out=min(0.50, dur * 0.15))
    if qa_png:
        events = tr['events'] if 'events' in tr else None
        render_audio_qa(mix, stats, qa_png, events=events)


if __name__ == '__main__':
    bd = sys.argv[1]
    wav = sys.argv[2]
    qa = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(wav), 'audio_qa.png')
    build_audio(bd, wav, qa)
