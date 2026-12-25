"""Starter Procedural 3D Spatial Audio ('Golden Canopy' demo template).

Synthesizes forest wind, spatialized birdsong, and dragonfly wing hum 100% in NumPy
directly from build/track.npz, plus outputs audio_qa.png spectrogram for visual QA.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from audio_kit import (  # noqa: E402
    SR, add_stereo, band, conv_stereo, drift, flut, hump,
    make_forest_ir, master_and_save, noise, place_3d, put,
    render_audio_qa, rng, ss, tone,
)


def bird_note(f0, f1, dur, bend=0.0, h2=0.05):
    n = max(16, int(dur * SR))
    q = np.linspace(0.0, 1.0, n)
    f = f0 + (f1 - f0) * q + bend * np.sin(np.pi * q)
    return tone(f, hump(n, 0.18, 0.35), h2=h2)


def synth_song(dur, seed, base_f, gap):
    g = rng(seed)
    buf = np.zeros(int(dur * SR), dtype=np.float64)
    at = g.uniform(0.08, min(0.5, dur * 0.4))
    while at < dur - 0.15:
        for k in range(g.integers(3, 6)):
            d = g.uniform(0.055, 0.11)
            f0 = base_f * g.uniform(0.88, 1.15)
            put(buf, at + k * (d + 0.025), bird_note(f0, f0 * g.uniform(0.80, 1.25), d, g.uniform(-350, 350)), g.uniform(0.55, 1.0))
        at += gap * g.uniform(0.75, 1.25)
    return buf


def build_audio(build_dir, out_wav, qa_png=None):
    tr = dict(np.load(os.path.join(build_dir, 'track.npz')))
    fps = int(tr['fps'])
    eye = tr['eye'][:, 1]
    rot = tr['R'][:, 1]
    dur = len(eye) / float(fps)
    n = int(round(dur * SR))
    t = np.arange(n) / float(SR)

    # 1. Forest wind & rustling canopy leaves
    gust = np.exp(0.28 * drift(11, 0.35, n) + 0.12 * drift(12, 1.1, n))
    gust /= gust.mean()
    amb = np.zeros((n, 2), dtype=np.float64)
    for ch in range(2):
        low = noise(n, 20 + ch, band(70, 420, 1)) * gust * 0.55
        mid = noise(n, 22 + ch, band(380, 1600, 1)) * (gust ** 1.3) * 0.25
        leaves = noise(n, 24 + ch, band(2000, 7200, 1)) * (gust ** 1.7) * flut(n, 26 + ch, 4, 34, 0.85) * 0.20
        amb[:, ch] = (low + mid + leaves) * 0.065

    # 2. Spatialized 3D birdsong with synthetic forest reverb
    ir = make_forest_ir(40, rt=0.9, dur=1.2)
    dry_birds = np.zeros((n, 2), dtype=np.float64)
    flock = [
        (3800.0, 1.6, (12.0, -7.0, 7.0), 0.50, 101),
        (5100.0, 2.2, (8.0, 11.0, 9.0), 0.42, 102),
        (2600.0, 2.8, (-5.0, 9.0, 6.0), 0.45, 103),
    ]
    for bf, gap, pos, lev, sd in flock:
        s = synth_song(dur, sd, bf, gap)
        dry_birds += place_3d(s * lev, np.array(pos), eye, rot, fps=fps)
    birds = (dry_birds * 0.45 + conv_stereo(dry_birds, ir) * 0.75) * 0.22

    # 3. Foreground dragonfly iridescent wing hum (spatialized to hero_pos!)
    wing_f = 135.0 + 18.0 * np.sin(2.0 * np.pi * 1.1 * t)
    hum_mono = (tone(wing_f, np.ones(n), h2=0.45, h3=0.22) * 0.14
                + noise(n, 55, band(400, 2600, 2)) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 24.0 * t)) * 0.08)
    hero_buzz = place_3d(hum_mono, tr['hero_pos'][:, 1], eye, rot, fps=fps, near=0.65, spread=0.85) * 0.18

    # 4. Crisp foley leaf-brush ticks at track events
    foley = np.zeros((n, 2), dtype=np.float64)
    g = rng(88)
    events = tr['events'] if 'events' in tr else np.array([])
    for k, at in enumerate(events):
        tick = noise(int(0.09 * SR), 200 + k, band(1800, 7800, 2)) * hump(int(0.09 * SR), 0.08, 0.75) * 0.12
        add_stereo(foley, float(at), tick, gain=0.45, pan=g.uniform(-0.4, 0.4))

    stems = dict(ambience=amb, birds=birds, hero_buzz=hero_buzz, foley=foley)
    mix, stats = master_and_save(stems, out_wav, gain=2.85, fade_in=min(0.25, dur * 0.15), fade_out=min(0.40, dur * 0.20))
    if qa_png:
        render_audio_qa(mix, stats, qa_png, events=events)


if __name__ == '__main__':
    bd = sys.argv[1]
    wav = sys.argv[2]
    qa = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(wav), 'audio_qa.png')
    build_audio(bd, wav, qa)
