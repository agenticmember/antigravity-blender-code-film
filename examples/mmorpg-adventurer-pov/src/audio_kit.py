"""Procedural 3D Spatial Audio Engine & Visual Spectrogram QA (Zero Samples).

Inspired by Squirrel View's track-driven NumPy synthesis, upgraded for Antigravity
with automated loudness/clipping verification and a visual spectrogram + event-sync
plot (audio_qa.png) so multimodal agents can inspect audio quality directly.
"""
import math
import os
import wave
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d
from scipy.signal import fftconvolve, stft

SR = 48000


def ss(a, b, x):
    q = np.clip((x - a) / max(b - a, 1e-12), 0.0, 1.0)
    return q * q * (3.0 - 2.0 * q)


def rng(seed):
    return np.random.default_rng(int(seed))


def filt(x, fn, sr=SR):
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    return np.fft.irfft(np.fft.rfft(x) * fn(f), len(x))


def band(lo, hi, order=2):
    return lambda f: 1.0 / np.sqrt((1.0 + (lo / np.maximum(f, 1.0)) ** (2 * order)) * (1.0 + (f / hi) ** (2 * order)))


def noise(n, seed, fn, sr=SR):
    y = filt(rng(seed).normal(size=int(n)), fn, sr)
    return y / (y.std() + 1e-9)


def drift(seed, fc, n, sr=SR):
    m = max(int(n / sr * fc * 8) + 16, 32)
    y = gaussian_filter1d(rng(seed).normal(size=m), 3.2, mode='wrap')
    return np.interp(np.arange(n) / sr * fc * 8, np.arange(m), y / (y.std() + 1e-9))


def flut(n, seed, lo, hi, k, order=1, sr=SR):
    """Organic amplitude flutter without freak spikes."""
    return np.exp(k * np.clip(noise(n, seed, band(lo, hi, order), sr), -2.6, 1.9) - 0.5 * k * k)


def hump(n, a=0.18, b=0.35):
    q = np.linspace(0.0, 1.0, int(n))
    return ss(0.0, a, q) * (1.0 - ss(1.0 - b, 1.0, q))


def tone(f, amp, h2=0.06, h3=0.015, sr=SR):
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    return (np.sin(ph) + h2 * np.sin(2.0 * ph + 0.7) + h3 * np.sin(3.0 * ph)) * amp


def ring(fs, ds, am, dur, g, sr=SR):
    q = np.arange(int(dur * sr)) / sr
    out = sum(a * np.sin(2.0 * np.pi * f * q + g.uniform(0.0, 6.283)) * np.exp(-q / d) for f, d, a in zip(fs, ds, am))
    return out * (1.0 - np.exp(-q / 0.0002))


def burst(dur, lo, hi, g, attack=0.001, decay=0.02, order=2, sr=SR):
    n = int(dur * sr)
    q = np.arange(n) / sr
    x = filt(g.normal(size=n), band(lo, hi, order), sr)
    return x / (x.std() + 1e-9) * (1.0 - np.exp(-q / attack)) * np.exp(-q / decay)


def thump(g, f, d=0.024, a=1.0, sr=SR):
    return ring([f, f * 1.9, f * 3.1], [d, d * 0.55, d * 0.3], [a, 0.42 * a, 0.2 * a], 0.22, g, sr)


def put(buf, at_sec, x, gain=1.0, sr=SR):
    i = int(at_sec * sr)
    n = min(len(x), len(buf) - i)
    if n > 0 and i >= 0:
        buf[i:i + n] += x[:n] * gain


def add_stereo(bus, at_sec, x, gain=1.0, pan=0.0, sr=SR):
    i = int(at_sec * sr)
    n = min(len(x), len(bus) - i)
    if n > 0 and i >= 0:
        p = float(np.clip(pan, -1.0, 1.0))
        bus[i:i + n, 0] += x[:n] * gain * math.sqrt(0.5 * (1.0 - p))
        bus[i:i + n, 1] += x[:n] * gain * math.sqrt(0.5 * (1.0 + p))


def place_3d(mono_sig, pos, eye_frames, rot_frames, fps=30, near=10.0, spread=0.72, sr=SR):
    """Spatialize a mono sound at 3D world `pos` relative to moving/turning camera (ITD + pan + distance)."""
    n = len(mono_sig)
    t = np.arange(n) / float(sr)
    fr = np.arange(len(eye_frames)) / float(fps)

    def tk(x, sm=2.0):
        x = gaussian_filter1d(np.asarray(x, float), sm, axis=0) if sm > 0 else np.asarray(x, float)
        return np.interp(t, fr, x)

    p = np.asarray(pos, float)
    rel = (p if p.ndim == 2 else p[None]) - eye_frames
    c = np.einsum('nij,ni->nj', rot_frames, rel)  # right, up, -fwd
    d = np.linalg.norm(rel, axis=1)
    h = np.hypot(c[:, 0], c[:, 2]) + 0.3
    s_ = tk(c[:, 0] / h, 2.5)
    f_ = tk(-c[:, 2] / h, 2.5)
    dt = tk(d, 3.0)
    gain = near / np.maximum(dt, 1.5) * (0.82 + 0.18 * f_)
    out = np.empty((n, 2), dtype=np.float64)
    for k, ear in ((0, -1.0), (1, 1.0)):
        out[:, k] = np.interp(t - dt / 343.0 + ear * 0.00030 * s_, t, mono_sig, left=0.0, right=0.0) * gain * np.sqrt(np.clip(0.5 * (1.0 + ear * spread * s_), 0.02, 1.0))
    return out


def make_forest_ir(seed=40, rt=1.0, dur=1.4, sr=SR):
    m = int(dur * sr)
    q = np.arange(m) / sr
    o = np.empty((m, 2), dtype=np.float64)
    for k in range(2):
        g = rng(seed + k)
        a = (noise(m, seed + 10 + k, band(250, 5200, 1), sr) * np.exp(-6.9 * q / rt) * 0.65
             + noise(m, seed + 20 + k, band(180, 1500, 1), sr) * np.exp(-6.9 * q / (rt * 1.35)) * 0.5)
        e = np.zeros(m)
        for _ in range(24):
            e[int(g.uniform(0.012, 0.16) * sr)] += g.choice([-1, 1]) * g.uniform(0.3, 1.0) * 9.0
        o[:, k] = a * ss(0.004, 0.03, q) + filt(e, band(200, 4200, 1), sr) * np.exp(-q / 0.07)
    return o / (np.sqrt((o ** 2).sum(0).mean()) + 1e-9)


def conv_stereo(x, ir):
    n = len(x)
    return np.stack([fftconvolve(x[:, k], ir[:, k])[:n] for k in range(2)], axis=1)


def master_and_save(stems, out_wav, gain=1.5, limit=0.82, fade_in=0.35, fade_out=0.60, sr=SR):
    """Sum stems, apply smooth lookahead limiter + soft saturation + TPDF dither -> 16-bit stereo WAV."""
    mix = sum(stems.values())
    n = len(mix)
    t = np.arange(n) / float(sr)
    dur = n / float(sr)
    fade = ss(0.0, fade_in, t) * (1.0 - ss(max(0.0, dur - fade_out), dur, t))
    mix = mix * fade[:, None] * float(gain)

    pk = np.abs(mix).max(axis=1)
    g = np.minimum(1.0, float(limit) / np.maximum(pk, 1e-9))
    g = gaussian_filter1d(minimum_filter1d(g, int(0.012 * sr)), 0.004 * sr)
    mix = mix * g[:, None]
    mix = np.tanh(mix * 1.05) / 1.05

    peak = float(np.abs(mix).max())
    rms = float(np.sqrt((mix ** 2).mean()))
    peak_db = 20.0 * math.log10(max(peak, 1e-9))
    rms_db = 20.0 * math.log10(max(rms, 1e-9))
    crest_db = peak_db - rms_db
    clipped = int((np.abs(mix) >= 0.995).sum())

    print(f'@@ Audio master: peak={peak:.3f} ({peak_db:.1f} dBFS)  rms={rms:.4f} ({rms_db:.1f} dBFS)  crest={crest_db:.1f} dB  min_lim_gain={g.min():.2f}  clips={clipped}', flush=True)
    for k, x in stems.items():
        sr_rms = float(np.sqrt((x ** 2).mean()))
        sr_pk = float(np.abs(x).max())
        print(f'   stem {k:<12s} rms={sr_rms:.4f} ({20*math.log10(max(sr_rms,1e-9)):6.1f} dB)  peak={sr_pk:.3f}', flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(out_wav)), exist_ok=True)
    dither = rng(1).triangular(-1.0, 0.0, 1.0, mix.shape) / 32767.0
    pcm = (np.clip(mix * 0.97 + dither, -1.0, 1.0) * 32767.0).astype('<i2')
    with wave.open(out_wav, 'wb') as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

    return mix, dict(peak=peak, peak_db=peak_db, rms=rms, rms_db=rms_db, crest_db=crest_db, clipped=clipped, min_lim=float(g.min()))


def render_audio_qa(mix, stats, out_png, events=None, sr=SR):
    """Render waveform + log-frequency spectrogram + event markers so Antigravity can visually inspect audio."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    n = len(mix)
    dur = n / float(sr)
    mono = mix.mean(axis=1)
    t = np.arange(n) / float(sr)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 6), sharex=True, gridspec_kw={'height_ratios': [1, 1.6]})
    fig.patch.set_facecolor('#111418')

    # Downsampled waveform envelope
    bins = min(1800, n)
    step = max(1, n // bins)
    tb = t[:bins * step:step]
    lo = mix[:bins * step, 0].reshape(bins, step).min(axis=1)
    hi = mix[:bins * step, 0].reshape(bins, step).max(axis=1)
    lo_r = mix[:bins * step, 1].reshape(bins, step).min(axis=1)
    hi_r = mix[:bins * step, 1].reshape(bins, step).max(axis=1)

    ax1.set_facecolor('#181c22')
    ax1.fill_between(tb, lo, hi, color='#4cc9f0', alpha=0.65, label='L')
    ax1.fill_between(tb, lo_r, hi_r, color='#f72585', alpha=0.45, label='R')
    ax1.axhline(0.85, color='#ffbe0b', ls='--', lw=0.8, alpha=0.7)
    ax1.axhline(-0.85, color='#ffbe0b', ls='--', lw=0.8, alpha=0.7)
    ax1.set_ylim(-1.05, 1.05)
    ax1.set_ylabel('Amplitude', color='#e0e6ed')
    ax1.tick_params(colors='#a0aab5')
    ax1.legend(loc='upper right', fontsize=8, facecolor='#111418', labelcolor='#e0e6ed')
    ax1.set_title(
        f"Audio QA — Peak {stats['peak_db']:.1f} dBFS | RMS {stats['rms_db']:.1f} dBFS | "
        f"Crest {stats['crest_db']:.1f} dB | Clips {stats['clipped']} | Limiter min {stats['min_lim']:.2f}",
        color='#ffffff', fontsize=11, pad=8
    )

    f, ts, Zxx = stft(mono, fs=sr, nperseg=1024, noverlap=768)
    mag_db = 20.0 * np.log10(np.abs(Zxx) + 1e-7)
    ax2.set_facecolor('#181c22')
    ax2.pcolormesh(ts, np.maximum(f, 20.0), mag_db, shading='gouraud', cmap='magma', vmin=-85, vmax=-10)
    ax2.set_yscale('log')
    ax2.set_ylim(30, sr / 2.0)
    ax2.set_ylabel('Freq (Hz)', color='#e0e6ed')
    ax2.set_xlabel('Time (s)', color='#e0e6ed')
    ax2.tick_params(colors='#a0aab5')

    if events is not None and len(events):
        for ev_t in events:
            if 0.0 <= ev_t <= dur:
                ax1.axvline(ev_t, color='#06d6a0', lw=0.9, alpha=0.65)
                ax2.axvline(ev_t, color='#06d6a0', lw=0.9, alpha=0.55)

    plt.tight_layout()
    plt.savefig(out_png, dpi=130, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f'@@ Audio QA spectrogram saved -> {out_png}', flush=True)
