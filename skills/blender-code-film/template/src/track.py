"""Starter Performance Track Baker ('Golden Canopy' demo template).

Bakes 3 shutter moments per frame into build/track.npz:
eye, R, quat, foc, fst, ev, lid, slow, tau, hero_pos, hero_wing, events.
Runs automated physics & framing diagnostics before rendering.
"""
import math
import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro

FPS = int(os.environ.get('FPS', '30'))
DUR = float(os.environ.get('DUR', '30'))
NF = max(4, int(round(FPS * DUR)))
DT = 1.0 / 240.0
SUN_AZ_DEG = 16.0
SUN_EL_DEG = 11.5


def ss(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mj(x):
    x = np.clip(x, 0.0, 1.0)
    return x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)


def unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def wob(T, f, seed, n=4):
    g = np.random.default_rng(seed)
    return sum(np.sin(2.0 * np.pi * f * g.uniform(0.6, 1.5) * T + g.uniform(0.0, 6.283)) for _ in range(n)) / math.sqrt(n)


def limb_center(s):
    """Parametric mossy oak limb curve (s in metres)."""
    s = np.asarray(s, float)
    x = s
    y = 0.22 * np.sin(0.55 * s) - 0.06 * s
    z = 2.40 + 0.14 * np.sin(0.70 * s + 0.4) + 0.05 * s
    return np.stack([x, y, z], axis=-1)


def limb_radius(s):
    return 0.135 * np.exp(-0.14 * np.asarray(s, float)) + 0.032


def rot_cam(fwd, up, roll):
    z = -unit(fwd)
    x = unit(np.cross(up, z))
    y = np.cross(z, x)
    c, s = np.cos(roll)[..., None], np.sin(roll)[..., None]
    return np.stack([x * c + y * s, y * c - x * s, z], axis=-1)


def build_track(build_dir):
    T = np.arange(-0.1, DUR + 0.15, DT)
    u = np.clip(T / max(DUR, 1e-3), 0.0, 1.0)
    Z = np.array([0.0, 0.0, 1.0])

    # Smooth biological glide slightly offset along gnarled mossy limb
    s_pos = 0.35 + 2.80 * mj(u)
    base = limb_center(s_pos)
    rad = limb_radius(s_pos)
    bob = 0.010 * np.sin(2.0 * np.pi * 2.2 * T) * ss(0.05, 0.20, u) * (1.0 - ss(0.82, 0.96, u))
    eye = base + Z * (rad + 0.125 + bob)[:, None]
    eye[:, 1] += 0.045 + 0.014 * wob(T, 0.6, 11)
    eye = gaussian_filter1d(eye, 0.02 / DT, axis=0, mode='nearest')

    # Saccadic look slightly downward-forward toward backlit clearing & dragonfly
    fwd0 = unit(limb_center(s_pos + 0.05) - limb_center(s_pos - 0.05))
    fwd0[:, 2] *= 0.25
    fwd0 = unit(fwd0)
    yaw = np.radians(9.0 * np.sin(2.0 * np.pi * 0.55 * u) - 4.0 * mj((u - 0.35) / 0.25) + 0.9 * wob(T, 1.1, 13))
    pit = np.radians(2.0 + 4.0 * np.sin(np.pi * u) - 2.0 * ss(0.55, 0.85, u) + 0.6 * wob(T, 1.3, 15))
    rol = np.radians(2.2 * np.sin(2.0 * np.pi * u) + 0.35 * wob(T, 0.8, 17))

    up0 = unit(Z - fwd0 * (fwd0 * Z).sum(-1, keepdims=True))
    left0 = np.cross(up0, fwd0)
    horiz = fwd0 * np.cos(yaw)[:, None] + left0 * np.sin(yaw)[:, None]
    fwd = unit(horiz * np.cos(pit)[:, None] + up0 * np.sin(pit)[:, None])

    # Foreground hero: iridescent dragonfly hovering clearly in backlit gap ~0.26-0.34m ahead
    hero_pos = eye + fwd * (0.27 + 0.06 * np.sin(np.pi * u))[:, None] + left0 * (0.045 * np.sin(2.0 * np.pi * 0.8 * u + 0.4))[:, None] + up0 * (0.015 + 0.022 * np.sin(2.0 * np.pi * 1.1 * u))[:, None]
    hero_wing = np.sin(2.0 * np.pi * 24.0 * T) * 0.55

    # Focus locked onto hero dragonfly, then gently opens to backlit canopy
    hero_dist = np.linalg.norm(hero_pos - eye, axis=1)
    foc = hero_dist * (1.0 - 0.35 * ss(0.78, 0.96, u)) + 2.2 * (0.35 * ss(0.78, 0.96, u))
    fst = np.full_like(T, 14.0)
    ev = 0.05 + 0.20 * np.sin(np.pi * u)
    lid = (1.0 - ss(0.0, 0.12, u)) * 0.65 * (DUR >= 5.0)
    slow = np.ones_like(T)

    # Sample 3 shutter moments [-0.25, 0, +0.25] per frame
    tc = np.arange(NF) / float(FPS)
    tt = tc[:, None] + np.array([-0.25, 0.0, 0.25]) / float(FPS)

    def sample(arr):
        q = np.clip((tt - T[0]) / DT, 0.0, len(T) - 1.001)
        i0 = q.astype(int)
        a = (q - i0)[(...,) + (None,) * (arr.ndim - 1)]
        return arr[i0] * (1.0 - a) + arr[i0 + 1] * a

    R = rot_cam(sample(fwd), sample(up0), sample(rol))
    quat = Ro.from_matrix(R.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(NF, 3, 4)

    az, el = math.radians(SUN_AZ_DEG), math.radians(SUN_EL_DEG)
    sun_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)

    # Event timestamps (for procedural audio sync + spectrogram QA markers)
    events = np.linspace(0.25, max(0.3, DUR - 0.25), max(3, int(DUR * 1.5)))

    out = dict(
        fps=np.int32(FPS),
        dur=np.float64(DUR),
        lens=np.float64(21.0),
        fisheye=np.int32(1),
        mist_depth=np.float64(180.0),
        sun_az=np.float64(SUN_AZ_DEG),
        sun_el=np.float64(SUN_EL_DEG),
        sun_dir=sun_dir,
        eye=sample(eye),
        R=R,
        quat=quat,
        foc=sample(foc),
        fst=sample(fst),
        ev=sample(ev),
        lid=sample(lid),
        slow=sample(slow),
        tau=tt,
        hero_pos=sample(hero_pos),
        hero_wing=sample(hero_wing),
        events=events,
    )
    os.makedirs(build_dir, exist_ok=True)
    np.savez(os.path.join(build_dir, 'track.npz'), **{k: np.asarray(v) for k, v in out.items()})

    # Automated physics & framing sanity report
    e = out['eye'][:, 1]
    vel = np.linalg.norm(np.diff(e, axis=0), axis=1) * FPS
    ang = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[1:, 1], R[:-1, 1]) - 1.0) / 2.0, -1.0, 1.0)))
    clearance = (e[:, 2] - (limb_center(s_pos[::max(1, len(s_pos)//NF)][:NF])[:, 2] + limb_radius(s_pos[::max(1, len(s_pos)//NF)][:NF])[:NF])) * 100.0
    rel_hero = np.einsum('nij,ni->nj', R[:, 1], out['hero_pos'][:, 1] - e)
    in_frame = (-rel_hero[:, 2] > 0.05) & (np.abs(np.arctan2(rel_hero[:, 0], -rel_hero[:, 2])) < math.radians(48))
    print(f'@@ Track baked: {NF} frames @ {FPS} fps ({DUR:.1f}s)', flush=True)
    print(f'   max_speed={vel.max():.2f} m/s  max_turn={ang.max():.2f} deg/frame  min_limb_clearance={clearance.min():.1f} cm', flush=True)
    print(f'   hero_in_frame={int(in_frame.sum())}/{NF} frames', flush=True)


if __name__ == '__main__':
    build_track(sys.argv[1] if len(sys.argv) > 1 else '../build')
