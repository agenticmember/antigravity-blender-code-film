"""Chronicle of Ashenvale — First-Person Photorealistic MMORPG Adventurer POV Track Baker.

Bakes 3 shutter moments per frame into build/track.npz:
- Camera eye path (dungeon archway -> stone castle bridge -> mana waystone -> citadel charge)
- Biological human stride bob, saccadic glances, Wyvern sky-track, iris exposure adaptation
- Right-hand Runic Broadsword + gauntlet pose, left-hand swinging iron lantern pendulum
- Arcane rune surge, Wyvern flight trajectory, and exact footstep/event timestamps for 3D audio.
"""
import math
import os
import sys
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Ro

FPS = int(os.environ.get('FPS', '30'))
DUR = float(os.environ.get('DUR', '30'))
NF = max(6, int(round(FPS * DUR)))
DT = 1.0 / 240.0

# Low golden-hour sun directly behind the distant Citadel spires & alpine pass
SUN_AZ_DEG = 8.0
SUN_EL_DEG = 10.5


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


def sacc(u, keys_list, v0=0.0):
    """Minimum-jerk saccades keyed in normalized film progress u in [0, 1]."""
    o = np.full_like(u, float(v0), dtype=float)
    prev = float(v0)
    for u_start, val, u_dur in keys_list:
        e = mj((u - u_start) / max(u_dur, 1e-4))
        o = o + e * (float(val) - prev)
        prev = float(val)
    return o


def rot_cam(fwd, up, roll):
    z = -unit(fwd)
    x = unit(np.cross(up, z))
    y = np.cross(z, x)
    c, s = np.cos(roll)[..., None], np.sin(roll)[..., None]
    return np.stack([x * c + y * s, y * c - x * s, z], axis=-1)


def build_track(build_dir):
    T = np.arange(-0.12, DUR + 0.16, DT)
    u = np.clip(T / max(DUR, 1e-3), 0.0, 1.0)
    Z = np.array([0.0, 0.0, 1.0])

    # 1. Forward travel x(u):
    #    u=0.00..0.24: emerge from dungeon archway (-4.6m -> +0.8m)
    #    u=0.24..0.56: steady stride onto bridge toward glowing Mana Waystone (+0.8m -> +12.2m)
    #    u=0.56..0.76: slow pause by Waystone looking up at Wyvern flyover (+12.2m -> +14.6m)
    #    u=0.76..1.00: heroic sprint across bridge toward Citadel gate (+14.6m -> +25.5m)
    x_pos = (
        -4.6
        + 5.4 * mj(u / 0.24)
        + 11.4 * ss(0.22, 0.58, u)
        + 2.4 * ss(0.58, 0.76, u)
        + 10.9 * mj((u - 0.76) / 0.24)
    )
    spd = np.gradient(x_pos, DT)
    # Stride phase proportional to distance travelled (1 step ~= 0.78m)
    dist_walked = np.maximum.accumulate(x_pos - x_pos[0])
    stride_ph = dist_walked / 0.78
    # Extract exact footfall timestamps for armored boots audio sync
    step_events = []
    valid_mask = (T >= 0.05) & (T <= DUR - 0.05)
    t_v, ph_v, x_v = T[valid_mask], stride_ph[valid_mask], x_pos[valid_mask]
    for k in range(1, int(np.floor(ph_v[-1])) + 1):
        t_step = float(np.interp(k, ph_v, t_v))
        x_step = float(np.interp(t_step, t_v, x_v))
        surf = 0 if x_step < 0.2 else 1  # 0 = echoing dungeon stone, 1 = open bridge
        step_events.append((t_step, surf, k % 2))

    # Human stride head bob & subtle lateral sway
    move_en = np.clip(spd / 1.2, 0.0, 1.4)
    bob_z = -0.026 * np.abs(np.sin(np.pi * stride_ph)) * np.minimum(move_en, 1.1)
    sway_y = 0.022 * np.sin(np.pi * stride_ph) * np.minimum(move_en, 1.0)
    path_y = -0.22 * ss(0.42, 0.62, u) * (1.0 - ss(0.74, 0.88, u))  # drift slightly toward Waystone on right

    eye = np.stack([
        x_pos,
        path_y + sway_y + 0.008 * wob(T, 0.7, 11),
        1.68 + bob_z + 0.005 * wob(T, 0.9, 12),
    ], axis=-1)
    eye = gaussian_filter1d(eye, 0.015 / DT, axis=0, mode='nearest')

    # 2. First-person gaze: Dungeon exit -> Valley vista -> Waystone glance -> Wyvern sky-snap -> Citadel charge
    yaw_deg = sacc(u, [
        (0.08, 4.0, 0.08),
        (0.24, -10.0, 0.10),   # glance right across sunlit alpine valley
        (0.38, 6.0, 0.10),     # scan left parapet & banner
        (0.50, -14.0, 0.09),   # focus on glowing Blue Mana Waystone on right
        (0.60, 4.0, 0.06),     # SNAP to Wyvern sweeping across spires
        (0.68, -12.0, 0.08),   # track Wyvern banking right
        (0.77, 0.0, 0.07),     # lock dead-ahead onto Citadel Gate
    ], v0=-2.0) + 0.45 * wob(T, 0.85, 14)

    pit_deg = sacc(u, [
        (0.06, 1.5, 0.08),
        (0.24, 5.5, 0.10),     # look up at towering Gothic Citadel as arch opens
        (0.42, 2.5, 0.08),
        (0.50, -3.5, 0.08),    # glance toward Mana Waystone & runic blade
        (0.58, 17.5, 0.06),    # SNAP UPWARD framing soaring Wyvern + Citadel spires!
        (0.70, 14.0, 0.07),
        (0.77, 4.0, 0.06),     # lock onto Citadel portcullis gatehouse for charge
    ], v0=-2.0) + 0.35 * wob(T, 1.1, 15) - 1.1 * np.abs(np.sin(np.pi * stride_ph)) * np.minimum(move_en, 1.0)

    rol_deg = sacc(u, [
        (0.24, -1.5, 0.10),
        (0.50, 2.0, 0.08),
        (0.58, -3.5, 0.06),    # dramatic head tilt tracking Wyvern
        (0.77, 0.0, 0.07),
    ], v0=0.0) + 0.65 * np.sin(np.pi * stride_ph) * np.minimum(move_en, 1.0)

    yaw = np.radians(yaw_deg)
    pit = np.radians(pit_deg)
    rol = np.radians(rol_deg)
    fwd0 = np.broadcast_to(np.array([1.0, 0.0, 0.0]), (len(T), 3))
    up0 = np.broadcast_to(Z, (len(T), 3))
    left0 = np.cross(up0, fwd0)
    horiz = fwd0 * np.cos(yaw)[:, None] + left0 * np.sin(yaw)[:, None]
    fwd = unit(horiz * np.cos(pit)[:, None] + up0 * np.sin(pit)[:, None])

    # 3. Focus, narrow f/22 aperture (sharp foreground sword & lantern + deep vista), iris exposure adaptation
    foc = np.exp(sacc(u, [
        (0.20, math.log(4.5), 0.10),
        (0.50, math.log(2.8), 0.08),
        (0.58, math.log(14.0), 0.06),
        (0.77, math.log(6.0), 0.08),
    ], v0=math.log(2.4)))
    fst = np.full_like(T, 32.0)
    in_dungeon = 1.0 - ss(-1.2, 1.4, x_pos)
    ev = 1.55 * in_dungeon + (-0.10) * (1.0 - in_dungeon) - 0.15 * ss(0.58, 0.68, u) * (1.0 - ss(0.73, 0.80, u))
    lid = np.zeros_like(T)
    if DUR >= 8.0:
        lid = (1.0 - ss(0.0, 0.04, u)) * 0.9 + np.exp(-((u - 0.76) / 0.008) ** 2) * 0.85

    # 4. Hero weapon & lantern animation
    guard = ss(0.56, 0.62, u) * (1.0 - ss(0.75, 0.82, u))
    inspect = ss(0.45, 0.53, u) * (1.0 - ss(0.58, 0.65, u))
    sprint = ss(0.77, 0.84, u)
    rune_power = 1.2 + 5.2 * ss(0.42, 0.54, u) * (1.0 - 0.30 * ss(0.78, 0.95, u)) + 0.35 * np.sin(2.0 * np.pi * 2.4 * T)

    # Lantern pendulum & flame flicker
    lantern_swing = 0.12 * np.sin(np.pi * stride_ph - 0.6) * np.minimum(move_en, 1.2) + 0.035 * wob(T, 1.4, 21)
    lantern_energy = 24.0 + 4.5 * wob(T, 7.5, 22) + 2.5 * np.sin(2.0 * np.pi * 11.3 * T)

    # Wyvern dramatic swoop right into the backlit golden gap at u=0.58..0.68!
    wu = (u - 0.62) / 0.18
    wyvern_pos = np.stack([
        34.0 + 5.0 * np.cos(np.clip(wu, -1.5, 1.5)),
        -2.5 - 26.0 * wu,
        13.2 + 3.2 * (wu ** 2) + 0.85 * np.sin(2.0 * np.pi * 1.9 * T),
    ], axis=-1)
    wyvern_wing = np.sin(2.0 * np.pi * 2.2 * T) * 0.60

    # Sample 3 shutter sub-moments [-0.20, 0, +0.20] per frame
    tc = np.arange(NF) / float(FPS)
    tt = tc[:, None] + np.array([-0.20, 0.0, 0.20]) / float(FPS)

    def sample(arr):
        q = np.clip((tt - T[0]) / DT, 0.0, len(T) - 1.001)
        i0 = q.astype(int)
        a = (q - i0)[(...,) + (None,) * (arr.ndim - 1)]
        return arr[i0] * (1.0 - a) + arr[i0 + 1] * a

    R = rot_cam(sample(fwd), sample(up0), sample(rol))
    quat = Ro.from_matrix(R.reshape(-1, 3, 3)).as_quat(scalar_first=True).reshape(NF, 3, 4)

    az, el = math.radians(SUN_AZ_DEG), math.radians(SUN_EL_DEG)
    sun_dir = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=np.float64)

    # Combine key dramatic markers for audio_qa.png vertical lines
    key_events = [s[0] for s in step_events]
    key_events += [DUR * 0.24, DUR * 0.52, DUR * 0.62, DUR * 0.78]

    out = dict(
        fps=np.int32(FPS),
        dur=np.float64(DUR),
        lens=np.float64(20.0),       # ~106 deg epic cinematic POV (no action-cam distortion)
        fisheye=np.int32(1),
        mist_depth=np.float64(280.0),
        sun_az=np.float64(SUN_AZ_DEG),
        sun_el=np.float64(SUN_EL_DEG),
        sun_dir=sun_dir,
        # Atmospheric golden-valley parameters consumed by post_fx.py
        haze_beta=np.float64(0.0052),
        haze_h=np.float64(55.0),
        haze_amb=np.array([0.14, 0.19, 0.28], dtype=np.float32),
        haze_sun=np.array([2.1, 1.38, 0.72], dtype=np.float32),
        haze_disc=np.float64(180.0),
        shaft_strength=np.float64(0.42),
        dust_col=np.array([1.0, 0.78, 0.48], dtype=np.float32),
        dust_gain=np.float64(0.85),
        # Baked channels (NF, 3, ...)
        eye=sample(eye),
        R=R,
        quat=quat,
        foc=sample(foc),
        fst=sample(fst),
        ev=sample(ev),
        lid=sample(lid),
        slow=np.ones((NF, 3), dtype=np.float64),
        tau=tt,
        stride_ph=sample(stride_ph),
        move_en=sample(move_en),
        guard=sample(guard),
        inspect=sample(inspect),
        sprint=sample(sprint),
        rune_power=sample(rune_power),
        lantern_swing=sample(lantern_swing),
        lantern_energy=sample(lantern_energy),
        wyvern_pos=sample(wyvern_pos),
        wyvern_wing=sample(wyvern_wing),
        steps=np.array(step_events, dtype=np.float64) if step_events else np.zeros((0, 3), dtype=np.float64),
        events=np.array(sorted(key_events), dtype=np.float64),
    )
    os.makedirs(build_dir, exist_ok=True)
    np.savez(os.path.join(build_dir, 'track.npz'), **{k: np.asarray(v) for k, v in out.items()})

    # Physics & framing diagnostics
    e = out['eye'][:, 1]
    vel = np.linalg.norm(np.diff(e, axis=0), axis=1) * FPS
    ang = np.degrees(np.arccos(np.clip((np.einsum('nij,nij->n', R[1:, 1], R[:-1, 1]) - 1.0) / 2.0, -1.0, 1.0)))
    print(f'@@ MMORPG Track baked: {NF} frames @ {FPS} fps ({DUR:.1f}s), {len(step_events)} footsteps', flush=True)
    print(f'   x_range=[{e[:,0].min():.2f}, {e[:,0].max():.2f}]m  max_speed={vel.max():.2f} m/s  max_turn={ang.max():.2f} deg/frame', flush=True)


if __name__ == '__main__':
    build_track(sys.argv[1] if len(sys.argv) > 1 else '../build')
