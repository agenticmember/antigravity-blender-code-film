"""Unified Optical & Temporal Finishing Pipeline for Antigravity Procedural Films.

Combines the strongest finishing techniques from Squirrel View and Logan View:
1. Camera-known depth-aware temporal reprojection denoising (Numba JIT)
2. Multi-pass hero/world alpha compositing (prevents haze halos on close moving heroes)
3. Exponential height-based atmospheric haze + Henyey-Greenstein sun scatter
4. Screen-space radial light shafts (god rays through canopy/architecture)
5. Wave-slope water glitter & post-denoise pinpoint stars
6. 9-subframe motion-blurred, depth-occluded bokeh airborne dust/pollen motes
7. FFT-convolved radial-ray biological/optical eye glare + multi-scale bloom
8. Soft out-of-focus blinking eyelids with warm subsurface light bleed
9. True 3D AgX LUT trilinear tone mapping, chromatic fringe, split-tone grade, vignette, organic grain
"""
import os
import sys
from multiprocessing import get_context
import cv2
import numba as nb
import numpy as np
import OpenEXR
import scipy.fft as fft


def ss(a, b, x):
    t = np.clip((x - a) / max(b - a, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def hg(c, g):
    return (1.0 - g * g) / (4.0 * np.pi * np.maximum(1.0 + g * g - 2.0 * g * c, 1e-4) ** 1.5)


# ------------------------------------------------------------------ EXR reader
def read_exr(path, mist_depth=250.0):
    """Read linear beauty RGB, optional alpha, and mist distance in metres from multilayer EXR."""
    c = m = a = None
    f = OpenEXR.File(path)
    for part in f.parts:
        pname = part.name()
        for cname, ch in part.channels.items():
            full = f'{pname}.{cname}'
            arr = np.asarray(ch.pixels, np.float32)
            if 'Combined' in full or 'RGBA' in full:
                if arr.ndim == 3:
                    c = arr[..., :3]
                    if arr.shape[-1] > 3:
                        a = arr[..., 3]
            elif 'Mist' in full:
                m = (arr if arr.ndim == 2 else arr[..., 0]) * float(mist_depth)
    if c is None:
        raise RuntimeError(f'No Combined RGB channel found in {path}')
    c = np.nan_to_num(c, nan=0.0, posinf=2000.0, neginf=0.0).clip(0.0, 4000.0)
    if m is None:
        m = np.full(c.shape[:2], float(mist_depth), np.float32)
    return c, m, a


# ------------------------------------------------------------------ camera rays
def cam_rays(w, h, lens=21.0, fisheye=True):
    """Unit view rays in camera space (x right, y up, -z forward)."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    X, Y = (x + 0.5) - w * 0.5, h * 0.5 - (y + 0.5)
    if fisheye:
        K = 2.0 * (lens / 36.0) * w
        r = np.hypot(X, Y) + 1e-6
        s = np.clip(r / K, 0.0, 0.9999)
        c = np.sqrt(1.0 - s * s)
        return np.stack([2.0 * s * c * X / r, 2.0 * s * c * Y / r, 2.0 * s * s - 1.0], -1).astype(np.float32)
    fpx = (lens / 36.0) * w
    v = np.stack([X, Y, np.full_like(X, -fpx)], -1)
    return (v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)).astype(np.float32)


# ------------------------------------------------------------------ temporal reprojection denoiser
@nb.njit(fastmath=True)
def _warp_fisheye(cam, m, e, Ri, ej, Rj, K, mx, my, dd):
    h, w = m.shape
    M = Rj.T.astype(np.float32) @ Ri.astype(np.float32)
    o = (Rj.T @ (e - ej)).astype(np.float32)
    kf = np.float32(K)
    hw, hh = np.float32(w * 0.5), np.float32(h * 0.5)
    for y in range(h):
        for x in range(w):
            a, b, c = cam[y, x, 0], cam[y, x, 1], cam[y, x, 2]
            z = m[y, x]
            X = (M[0, 0] * a + M[0, 1] * b + M[0, 2] * c) * z + o[0]
            Y = (M[1, 0] * a + M[1, 1] * b + M[1, 2] * c) * z + o[1]
            Z = (M[2, 0] * a + M[2, 1] * b + M[2, 2] * c) * z + o[2]
            d = np.sqrt(X * X + Y * Y + Z * Z) + 1e-9
            q = kf * np.sqrt(max(0.0, 0.5 * (1.0 + Z / d))) / (np.sqrt(X * X + Y * Y) + 1e-12)
            mx[y, x] = hw + q * X - 0.5
            my[y, x] = hh - q * Y - 0.5
            dd[y, x] = d


@nb.njit(fastmath=True)
def _warp_pinhole(cam, m, e, Ri, ej, Rj, fpx, mx, my, dd):
    h, w = m.shape
    M = Rj.T.astype(np.float32) @ Ri.astype(np.float32)
    o = (Rj.T @ (e - ej)).astype(np.float32)
    ff = np.float32(fpx)
    hw, hh = np.float32(w * 0.5), np.float32(h * 0.5)
    for y in range(h):
        for x in range(w):
            a, b, c = cam[y, x, 0], cam[y, x, 1], cam[y, x, 2]
            z = m[y, x]
            X = (M[0, 0] * a + M[0, 1] * b + M[0, 2] * c) * z + o[0]
            Y = (M[1, 0] * a + M[1, 1] * b + M[1, 2] * c) * z + o[1]
            Z = (M[2, 0] * a + M[2, 1] * b + M[2, 2] * c) * z + o[2]
            d = np.sqrt(X * X + Y * Y + Z * Z) + 1e-9
            if Z >= -1e-4:
                mx[y, x], my[y, x], dd[y, x] = -99.0, -99.0, d
            else:
                mx[y, x] = hw + ff * (X / -Z) - 0.5
                my[y, x] = hh - ff * (Y / -Z) - 0.5
                dd[y, x] = d


def _squash(c):
    return cv2.GaussianBlur(c / (c + 0.25), (0, 0), 1.4)


def temporal_reproject(loader, i, eye, rot, ev, cam, lens=21.0, fisheye=True, reach=2):
    """Depth- & color-gated temporal accumulation along known camera trajectory."""
    c, m, _ = loader(i)
    h, w = m.shape
    n_frames = len(ev)
    near = [j for step in range(1, reach + 1) for j in (i - step, i + step) if 0 <= j < n_frames]
    todo = []
    for j in near:
        ang = np.degrees(np.arccos(np.clip((np.trace(rot[i, 1].T @ rot[j, 1]) - 1.0) / 2.0, -1.0, 1.0)))
        dist = np.linalg.norm(eye[i, 1] - eye[j, 1])
        if ang < 2.0 * abs(i - j) and dist < 0.08 * abs(i - j) and ang < 4.5:
            if loader(j) is not None:
                todo.append(j)
    if not todo:
        return c, m, 1.0

    acc = c.copy()
    wt = np.ones((h, w), np.float32)
    ref = _squash(c)
    mx, my, dd = (np.empty((h, w), np.float32) for _ in range(3))
    K = 2.0 * (lens / 36.0) * w
    fpx = (lens / 36.0) * w

    for j in todo:
        cj, mj, _ = loader(j)
        if fisheye:
            _warp_fisheye(cam, m, eye[i, 1], rot[i, 1], eye[j, 1], rot[j, 1], K, mx, my, dd)
        else:
            _warp_pinhole(cam, m, eye[i, 1], rot[i, 1], eye[j, 1], rot[j, 1], fpx, mx, my, dd)
        gain = np.float32(2.0 ** (ev[i] - ev[j]))
        q = np.maximum(cv2.remap(cj, mx, my, cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(-9, -9, -9)), -1.0)
        z = cv2.remap(mj, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-9.0)
        bad = (q.min(-1) < -0.05) | (z < 0) | (mx < 1) | (my < 1) | (mx >= w - 2) | (my >= h - 2)
        q = np.maximum(q * gain, 0.0)
        weight = np.exp(-((z - dd) / (0.05 * dd + 0.005)) ** 2 - (np.abs(_squash(q) - ref).max(-1) / 0.04) ** 2) * (0.88 - 0.12 * abs(i - j))
        weight[bad] = 0.0
        acc += q * weight[..., None]
        wt += weight
    return acc / wt[..., None], m, float(wt.mean())


# ------------------------------------------------------------------ atmospheric haze & shafts
def analytical_haze(c, m, world_rays, eye_pos, sun_dir, mist_depth=250.0,
                    beta=0.0035, scale_h=45.0, amb=(0.14, 0.22, 0.34),
                    sun_col=(1.8, 1.35, 0.85), disc_energy=0.0):
    sky = m >= (mist_depth * 0.995)
    z0 = max(float(eye_pos[2]), 0.0)
    dz = world_rays[..., 2]
    q = np.where(np.abs(dz) < 1e-4, 1e-4, dz) * m / scale_h
    tau = beta * np.exp(-z0 / scale_h) * m * np.where(np.abs(q) < 1e-3, 1.0, (1.0 - np.exp(-np.clip(q, -25.0, 25.0))) / np.where(q == 0, 1.0, q))
    tau = np.where(sky, beta * np.exp(-z0 / scale_h) * scale_h * 1.4 * np.exp(-np.maximum(dz, 0.0) * 6.0), np.minimum(tau, 6.0))
    tr = np.exp(-tau)[..., None].astype(np.float32)
    cs = world_rays @ np.asarray(sun_dir, np.float32)
    lit = np.array(amb, np.float32) + np.array(sun_col, np.float32) * (0.28 * hg(cs, 0.68) + 0.12 * hg(cs, 0.15))[..., None]
    out = c * tr + lit * (1.0 - tr)
    if disc_energy > 0.0:
        ang = np.arccos(np.clip(cs, -1.0, 1.0))
        disc = np.where(sky, 1.0 - ss(np.radians(0.28), np.radians(0.45), ang), 0.0)[..., None]
        out = out + disc * np.array(sun_col, np.float32) * float(disc_energy)
    return out


def screen_shafts(c, m, world_rays, sun_dir, R_cam, mist_depth=250.0,
                  lens=21.0, fisheye=True, sun_col=(1.0, 0.83, 0.62), strength=0.35):
    """Multi-pass screen-space radial god rays cut by foliage/branches/towers."""
    sv_cam = np.asarray(sun_dir, np.float32) @ R_cam.astype(np.float32)  # (right, up, -fwd)
    fwd = -sv_cam[2]
    if fwd < 0.15 or strength <= 0.0:
        return c
    h, w = c.shape[:2]
    hh, ww = max(h // 4, 32), max(w // 4, 32)
    sky = cv2.resize((m >= mist_depth * 0.99).astype(np.float32), (ww, hh), interpolation=cv2.INTER_AREA)
    d_lo = cv2.resize(world_rays, (ww, hh), interpolation=cv2.INTER_AREA)
    ang = np.arccos(np.clip(d_lo @ np.asarray(sun_dir, np.float32), -1.0, 1.0))
    src = sky * (np.exp(-(ang / 0.10) ** 2) + 0.18 * np.exp(-(ang / 0.28) ** 2))
    if fisheye:
        K = 2.0 * (lens / 36.0) * ww
        r = K * np.sqrt(max(0.0, (1.0 - fwd) * 0.5))
        s = math.hypot(sv_cam[0], sv_cam[1]) + 1e-9
        X, Y = ww * 0.5 + r * sv_cam[0] / s, hh * 0.5 - r * sv_cam[1] / s
    else:
        fpx = (lens / 36.0) * ww
        X, Y = ww * 0.5 + fpx * (sv_cam[0] / fwd), hh * 0.5 - fpx * (sv_cam[1] / fwd)

    a = src
    for step in (0.014, 0.055, 0.18):
        acc = np.zeros_like(a)
        for k in range(8):
            z = 1.0 - step * k
            M = np.float32([[z, 0.0, X * (1.0 - z)], [0.0, z, Y * (1.0 - z)]])
            acc += cv2.warpAffine(a, M, (ww, hh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP) * (0.92 ** k)
        a = acc / 6.0
    a = cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC).clip(0.0)
    return c + a[..., None] * np.array(sun_col, np.float32) * float(strength) * float(ss(0.15, 0.55, fwd))


# ------------------------------------------------------------------ 9-subframe bokeh airborne dust
@nb.njit(fastmath=True)
def _dab(img, m, x, y, d, r, I, col):
    h, w = m.shape
    s2 = 0.42 + r * r / 4.0
    g0 = 1.0 / (6.28319 * s2)
    b = min(1.0, max(0.0, (r - 1.2) / 1.8))
    b = b * b * (3.0 - 2.0 * b)
    s = 1.0 + 0.24 * r
    d0 = 1.0 / (3.14159 * (r * r + s * s / 5.0))
    q = max(3.2 * np.sqrt(s2) * (b < 1.0), (r + s) * (b > 0.0))
    for v in range(max(0, int(y - q)), min(h - 1, int(y + q) + 1) + 1):
        for u in range(max(0, int(x - q)), min(w - 1, int(x + q) + 1) + 1):
            a2 = (u + 0.5 - x) ** 2 + (v + 0.5 - y) ** 2
            if a2 > q * q:
                continue
            k = 0.0
            if b < 1.0:
                k += (1.0 - b) * g0 * np.exp(-a2 / (2.0 * s2))
            if b > 0.0:
                e = min(1.0, max(0.0, (r + s - np.sqrt(a2)) / (2.0 * s)))
                k += b * d0 * e * e * (3.0 - 2.0 * e) * (0.84 + 0.32 * min(1.3, a2 / max(r * r, 1e-4)))
            z = m[v, u]
            if z < d:
                k *= max(0.0, 1.0 - (d - z) / (0.12 * d + 0.002))
            for ch in range(3):
                img[v, u, ch] += I * k * col[ch]


@nb.njit(fastmath=True)
def _draw_grains(img, m, X, Y, D, R, L, col):
    h, w = m.shape
    ns, n = X.shape
    for i in range(n):
        if L[:, i].max() <= 0.0:
            continue
        r = R[:, i].max() + 4.0
        if X[:, i].max() < -r or X[:, i].min() > w + r or Y[:, i].max() < -r or Y[:, i].min() > h + r:
            continue
        for k in range(ns - 1):
            dx, dy = X[k + 1, i] - X[k, i], Y[k + 1, i] - Y[k, i]
            q = max(1, int(np.ceil(np.sqrt(dx * dx + dy * dy) / max(0.5, 0.22 * R[k, i]))))
            for j in range(q):
                f = (j + 0.5) / q
                u = (k + f) / (ns - 1)
                t = min(1.0, min(u, 1.0 - u) / 0.25)
                I = (L[k, i] * (1.0 - f) + L[k + 1, i] * f) * t * t * (3.0 - 2.0 * t) / 0.75 / (ns - 1) / q
                if I > 0.0:
                    _dab(img, m, X[k, i] + dx * f, Y[k, i] + dy * f,
                         D[k, i] * (1.0 - f) + D[k + 1, i] * f,
                         R[k, i] * (1.0 - f) + R[k + 1, i] * f, I, col)


class BokehDust:
    """Floating pollen/dust motes with depth occlusion, circle-of-confusion bokeh & shutter streaks."""

    def __init__(self, eye_track, rot_track, count=1800, seed=42):
        g = np.random.default_rng(seed)
        nf = len(eye_track)
        idx = g.integers(0, nf, count)
        fwd = -rot_track[idx, 1, :, 2]
        rad = g.uniform(0.25, 1.0, count) ** 0.7 * 4.0
        jitter = g.normal(size=(count, 3))
        self.p = eye_track[idx, 1] + fwd * rad[:, None] + jitter * (0.45 * rad)[:, None]
        self.v = np.stack([g.normal(0.04, 0.04, count), g.normal(0.01, 0.04, count), g.normal(-0.015, 0.025, count)], 1)
        self.ph = g.uniform(0.0, 6.283, (count, 3))
        self.w = g.uniform(1.2, 6.5, count)
        self.I = 10.0 ** g.normal(-0.3, 0.38, count)

    def apply(self, img, m, i, eye, rot, foc, fst, ev, sun_dir, fps=30,
              lens=21.0, fisheye=True, sun_col=(1.0, 0.86, 0.66), gain=0.65, moments=5):
        h, w = img.shape[:2]
        K = 2.0 * (lens / 36.0) * w
        pxr = K * 0.5
        fpx = (lens / 36.0) * w
        ex = 2.0 ** float(ev)
        A = 0.050 / max(float(fst), 2.0)
        t0 = i / float(fps)
        sv = np.asarray(sun_dir, float)
        xs, ys, ds, rs, ls, oks = [], [], [], [], [], []
        for b in range(moments):
            u = (b / max(moments - 1, 1)) * 2.0 - 1.0
            j, wt = (0, -u) if u < 0 else (2, u)
            e = eye[i, 1] * (1.0 - wt) + eye[i, j] * wt
            R = rot[i, 1] * (1.0 - wt) + rot[i, j] * wt
            R = R / (np.linalg.norm(R, axis=0, keepdims=True) + 1e-12)
            t = t0 + u * 0.18 / float(fps)
            P = self.p + self.v * t + 0.025 * np.sin(1.4 * t + self.ph)
            c = (P - e) @ R
            d = np.linalg.norm(c, axis=1) + 1e-9
            cz = c[:, 2] / d
            if fisheye:
                q = K * np.sqrt(np.clip((1.0 + cz) * 0.5, 0.0, 1.0)) / (np.hypot(c[:, 0], c[:, 1]) + 1e-9)
                X, Y = w * 0.5 + q * c[:, 0], h * 0.5 - q * c[:, 1]
            else:
                X, Y = w * 0.5 + fpx * (c[:, 0] / np.minimum(c[:, 2], -1e-4) * -1.0), h * 0.5 - fpx * (c[:, 1] / np.minimum(c[:, 2], -1e-4) * -1.0)
            r = 0.5 * A * np.abs(1.0 / d - 1.0 / max(float(foc), 0.05)) * pxr
            cs = ((P - e) @ sv) / d
            phase = 0.75 * hg(cs, 0.65) + 0.25 * hg(cs, -0.15)
            tw = 0.6 + 0.4 * np.sin(self.w * t + self.ph[:, 0])
            r1 = np.maximum(r, 0.55)
            L = self.I * tw * phase * gain * ex / (d * d) * (r1 * r1 / (r1 + 0.35) ** 2)
            ok = (cz < -0.1) & (d > 0.05) & (d < 8.0) & (r < 60.0)
            xs.append(X); ys.append(Y); ds.append(d); rs.append(r); ls.append(L); oks.append(ok)

        X, Y, D, R_, L, OK = map(np.array, (xs, ys, ds, rs, ls, oks))
        good = OK.all(0) & (L.max(0) > 1e-4)
        if not good.any():
            return img
        lay = np.zeros_like(img, dtype=np.float32)
        col = np.array(sun_col, np.float32) * 8.0
        _draw_grains(lay, m.astype(np.float32), X[:, good].astype(np.float32), Y[:, good].astype(np.float32),
                     D[:, good].astype(np.float32), R_[:, good].astype(np.float32), L[:, good].astype(np.float32), col)
        return img + lay / (1.0 + lay.max(-1, keepdims=True) / 0.65)


# ------------------------------------------------------------------ optics: glare, eyelids, AgX, grade, grain
_psf_cache = {}


def glare(c, threshold=16.0):
    """Multi-scale bloom + FFT radial-ray biological/optical glare."""
    h, w = c.shape[:2]
    h2, w2 = max(h // 2, 32), max(w // 2, 32)
    s = cv2.resize(c, (w2, h2), interpolation=cv2.INTER_AREA)
    k = w2 / 960.0
    q = np.minimum(s, 50.0)
    lo = cv2.resize(q, (max(w2 // 4, 8), max(h2 // 4, 8)), interpolation=cv2.INTER_AREA)
    bloom = (0.015 * cv2.GaussianBlur(q, (0, 0), max(0.5, 1.6 * k))
             + 0.010 * cv2.GaussianBlur(q, (0, 0), max(1.0, 6.0 * k))
             + cv2.resize(0.010 * cv2.GaussianBlur(lo, (0, 0), max(1.0, 6.0 * k))
                          + 0.010 * cv2.GaussianBlur(lo, (0, 0), max(2.0, 22.0 * k), borderType=cv2.BORDER_REPLICATE),
                          (w2, h2), interpolation=cv2.INTER_LINEAR))
    hot = np.clip(s - threshold, 0.0, 800.0)
    rays_out = np.zeros_like(s)
    if hot.max() > 0.0:
        fh, fw = fft.next_fast_len(h2 + int(320 * k) + 64), fft.next_fast_len(w2 + int(320 * k) + 64)
        key = (fh, fw, round(k, 2))
        if key not in _psf_cache:
            y, x = np.mgrid[0:fh, 0:fw].astype(np.float32)
            y -= fh // 2
            x -= fw // 2
            r2 = (x * x + y * y) / max(k * k, 1e-4)
            a = np.arctan2(y, x)
            g = np.random.default_rng(8)
            ray = np.zeros_like(a)
            for n in (7, 11, 17, 26, 41, 63):
                ray += np.cos(n * a + g.uniform(0.0, 6.283)) * g.uniform(0.5, 1.0)
            ray = np.exp(0.48 * ray / (ray.std() + 1e-6) * np.clip(np.sqrt(r2) / 14.0, 0.0, 1.0))
            p = 0.022 / (r2 + 50.0) * ray / (ray.mean() + 1e-6) * np.exp(-np.sqrt(r2) / 360.0) / max(k * k, 1e-4)
            _psf_cache[key] = fft.rfft2(np.fft.ifftshift(p))
        psf_f = _psf_cache[key]
        for ch in range(3):
            rays_out[..., ch] = np.maximum(fft.irfft2(fft.rfft2(hot[..., ch], (fh, fw)) * psf_f, (fh, fw))[:h2, :w2], 0.0)
        rays_out *= np.array([1.0, 0.88, 0.72], np.float32)
    return c * 0.96 + cv2.resize(rays_out + bloom, (w, h), interpolation=cv2.INTER_LINEAR)


def eyelids(c, k, warm=0.8):
    if k <= 1e-4:
        return c
    h, w = c.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    xn = (xx - w * 0.5) / (w * 0.5)
    soft = h * 0.095
    o = (1.0 - float(k)) ** 0.85
    mid = h * (0.50 + 0.16 * float(k))
    half = -soft + o * (h * 0.80 + soft)
    arch = 1.0 - 0.30 * xn * xn * o
    up, lo = mid - half * arch * 1.06, mid + half * arch * 0.86
    M = (ss(up - soft, up + soft, yy) * (1.0 - ss(lo - soft, lo + soft, yy))) ** 1.5
    M = M[..., None].astype(np.float32)
    return c * M + (1.0 - M) * np.array([0.020, 0.0045, 0.0018], np.float32) * float(warm)


@nb.njit(fastmath=True)
def agx_lut(c, lut, lo, hi, gain):
    h, w, _ = c.shape
    out = np.empty_like(c)
    n = lut.shape[0] - 1
    f0 = np.float32(n / (hi - lo))
    mn = np.float32(2.0 ** lo)
    for y in range(h):
        for x in range(w):
            v0 = min(max((np.log2(max(c[y, x, 0] * gain, mn)) - lo) * f0, 0.0), n - 1e-3)
            v1 = min(max((np.log2(max(c[y, x, 1] * gain, mn)) - lo) * f0, 0.0), n - 1e-3)
            v2 = min(max((np.log2(max(c[y, x, 2] * gain, mn)) - lo) * f0, 0.0), n - 1e-3)
            i, j, k = int(v0), int(v1), int(v2)
            a, b, d = v0 - i, v1 - j, v2 - k
            for z in range(3):
                e = (lut[i, j, k, z] * (1.0 - a) + lut[i + 1, j, k, z] * a) * (1.0 - b) + (lut[i, j + 1, k, z] * (1.0 - a) + lut[i + 1, j + 1, k, z] * a) * b
                g = (lut[i, j, k + 1, z] * (1.0 - a) + lut[i + 1, j, k + 1, z] * a) * (1.0 - b) + (lut[i, j + 1, k + 1, z] * (1.0 - a) + lut[i + 1, j + 1, k + 1, z] * a) * b
                out[y, x, z] = e * (1.0 - d) + g * d
    return out


def chromatic_fringe(c, amount=0.00045):
    if amount <= 0.0:
        return c
    h, w = c.shape[:2]
    out = c.copy()
    for ch, s in ((0, 1.0 - amount), (2, 1.0 + amount)):
        M = np.float32([[s, 0.0, (1.0 - s) * w * 0.5], [0.0, s, (1.0 - s) * h * 0.5]])
        out[..., ch] = cv2.warpAffine(c[..., ch], M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    return np.maximum(out, 0.0)


def suppress_fireflies(c, ratio=3.5):
    """Clamp isolated single-pixel Cycles Monte Carlo fireflies without softening edges."""
    lum = c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722
    med = cv2.medianBlur(lum.astype(np.float32), 3)
    cap = np.maximum(med * ratio + 0.05, 0.25)
    scale = np.where(lum > cap, cap / np.maximum(lum, 1e-6), 1.0)
    return c * scale[..., None].astype(np.float32)


def edge_denoise_linear(c, strength=0.65):
    """Two-stage edge-preserving linear-space denoise for distro Blender builds lacking OIDN."""
    if strength <= 0.0:
        return c
    y = np.log1p(np.maximum(c, 0.0)).astype(np.float32)
    f1 = cv2.bilateralFilter(y, d=5, sigmaColor=float(0.24 * strength + 0.06), sigmaSpace=3.0)
    f2 = cv2.bilateralFilter(f1, d=7, sigmaColor=float(0.18 * strength + 0.04), sigmaSpace=4.0)
    return np.expm1(np.maximum(y * (1.0 - strength) + f2 * strength, 0.0)).astype(np.float32)


def film_finish(c, lut, lo, hi, i, gain=1.0, vignette=0.22, fringe_amt=0.00045, grain_amt=0.0055):
    h, w = c.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rr = np.hypot(xx - w * 0.5, yy - h * 0.5) / max(math.hypot(w * 0.5, h * 0.5), 1.0)
    vig = (1.0 - vignette * ss(0.38, 1.12, rr) ** 1.2)[..., None].astype(np.float32)
    x = agx_lut(np.ascontiguousarray(chromatic_fringe(c * vig, fringe_amt), np.float32),
                lut, np.float32(lo), np.float32(hi), np.float32(gain))
    # Subtle neutral split-tone (warm lights, cool shadows, slight saturation lift)
    l = (x @ np.array([0.2627, 0.6780, 0.0593], np.float32))[..., None]
    x = l + (x - l) * 1.06
    x = x + (np.array([0.007, 0.002, -0.009], np.float32) * ss(0.38, 0.95, l)
             + np.array([-0.003, 0.000, 0.005], np.float32) * (1.0 - ss(0.0, 0.40, l))).astype(np.float32)
    if grain_amt > 0.0:
        n = cv2.GaussianBlur(np.random.default_rng(1000 + i).normal(size=(h, w, 1)).astype(np.float32), (0, 0), 0.62)
        n = n / (n.std() + 1e-6)
        x = x + n[..., None] * (grain_amt * 0.35 + grain_amt * np.sqrt(np.clip(l, 0.0, 1.0)) * (1.0 - 0.72 * np.clip(l, 0.0, 1.0)))
    return (np.clip(x, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


# ------------------------------------------------------------------ CLI batch runner
import math  # noqa: E402


def run_batch(build_dir, exr_dir, out_dir, frames_arg='all', procs=4,
              temporal=True, dust=True, shafts=True, haze=True):
    os.makedirs(out_dir, exist_ok=True)
    tr = dict(np.load(os.path.join(build_dir, 'track.npz')))
    lut_data = np.load(os.path.join(build_dir, 'agx.npz'))
    lut = lut_data['mhc'].astype(np.float32)
    lo, hi = float(lut_data['lo']), float(lut_data['hi'])
    fps = int(tr['fps']) if 'fps' in tr else 30
    nf = len(tr['eye'])
    lens = float(tr['lens']) if 'lens' in tr else 21.0
    fisheye = bool(int(tr['fisheye'])) if 'fisheye' in tr else True
    mist_depth = float(tr['mist_depth']) if 'mist_depth' in tr else 250.0
    sun_dir = tr['sun_dir'].astype(np.float32) if 'sun_dir' in tr else np.array([-0.7, 0.5, 0.4], np.float32)

    if frames_arg == 'all':
        ids = list(range(nf))
    elif '-' in frames_arg:
        a, st = (frames_arg.split('/') + ['1'])[:2]
        lo_f, hi_f = map(int, a.split('-'))
        ids = list(range(lo_f, hi_f + 1, int(st)))
    else:
        ids = [int(v) for v in frames_arg.split(',') if v.strip()]

    dust_sim = BokehDust(tr['eye'], tr['R'], count=1600, seed=42) if dust else None
    cache = {}

    def load_world(idx):
        if idx not in cache:
            p_w = os.path.join(exr_dir, f'w_{idx:04d}.exr')
            p_f = os.path.join(exr_dir, f'f{idx:04d}.exr')
            p = p_w if os.path.exists(p_w) else p_f
            cache[idx] = read_exr(p, mist_depth) if os.path.exists(p) else None
            for k in [k for k in cache if abs(k - idx) > 3]:
                del cache[k]
        return cache[idx]

    cam_cache = {}
    done = 0
    for i in ids:
        lid = float(tr['lid'][i, 1]) if 'lid' in tr else 0.0
        base_data = load_world(i)
        if base_data is None and lid < 0.999:
            continue
        if lid >= 0.999:
            c = np.zeros((1080, 1920, 3), np.float32)
            c = eyelids(c, 1.0, 0.4)
        else:
            c0, m0, _ = base_data
            h, w = c0.shape[:2]
            if (w, h) not in cam_cache:
                cam_cache[(w, h)] = cam_rays(w, h, lens, fisheye)
            cam = cam_cache[(w, h)]
            if temporal and len(ids) > 1:
                c, m, wt_mean = temporal_reproject(load_world, i, tr['eye'], tr['R'], tr['ev'][:, 1], cam, lens, fisheye, reach=2)
            else:
                c, m, wt_mean = c0.copy(), m0, 1.0
            c = suppress_fireflies(c, ratio=3.5)
            pd_str = float(os.environ.get('POST_DENOISE', '0.45' if wt_mean < 1.35 else '0.18'))
            if pd_str > 0.0:
                c = edge_denoise_linear(c, strength=pd_str)

            # Optional clean distance pass (for scenes with volumetric steam/smoke)
            p_d = os.path.join(exr_dir, f'd_{i:04d}.exr')
            if os.path.exists(p_d):
                _, m, _ = read_exr(p_d, mist_depth)

            world_r = np.einsum('hwj,kj->hwk', cam, tr['R'][i, 1].astype(np.float32))
            if haze:
                h_beta = float(tr['haze_beta']) if 'haze_beta' in tr else 0.0035
                h_scale = float(tr['haze_h']) if 'haze_h' in tr else 45.0
                h_amb = tuple(tr['haze_amb'].tolist()) if 'haze_amb' in tr else (0.14, 0.22, 0.34)
                h_sun = tuple(tr['haze_sun'].tolist()) if 'haze_sun' in tr else (1.8, 1.35, 0.85)
                h_disc = float(tr['haze_disc']) if 'haze_disc' in tr else 0.0
                c = analytical_haze(c, m, world_r, tr['eye'][i, 1], sun_dir, mist_depth=mist_depth,
                                    beta=h_beta, scale_h=h_scale, amb=h_amb, sun_col=h_sun, disc_energy=h_disc)
            if shafts:
                sh_str = float(tr['shaft_strength']) if 'shaft_strength' in tr else 0.35
                c = screen_shafts(c, m, world_r, sun_dir, tr['R'][i, 1], mist_depth=mist_depth,
                                  lens=lens, fisheye=fisheye, strength=sh_str)

            # Composite hero layer over world AFTER haze (eliminates depth-haze edge halos)
            p_b = os.path.join(exr_dir, f'b_{i:04d}.exr')
            if os.path.exists(p_b):
                hb, _, ha = read_exr(p_b, mist_depth)
                hb = suppress_fireflies(hb, ratio=4.0)
                if pd_str > 0.0:
                    hb = edge_denoise_linear(hb, strength=pd_str * 0.65)
                if ha is not None:
                    c = c * (1.0 - ha[..., None]) + hb

            if dust_sim is not None:
                d_col = tuple(tr['dust_col'].tolist()) if 'dust_col' in tr else (1.0, 0.86, 0.66)
                d_gain = float(tr['dust_gain']) if 'dust_gain' in tr else 0.65
                c = dust_sim.apply(c, m, i, tr['eye'], tr['R'], tr['foc'][i, 1], tr['fst'][i, 1],
                                   tr['ev'][i, 1], sun_dir, fps=fps, lens=lens, fisheye=fisheye,
                                   sun_col=d_col, gain=d_gain)
            c = glare(c)
            if lid > 1e-4:
                c = eyelids(c, lid, 0.7)

        png = film_finish(c, lut, lo, hi, i, gain=float(2.0 ** 0.25))
        cv2.imwrite(os.path.join(out_dir, f'p{i:04d}.png'), png[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 2])
        done += 1
    print(f'@@ post_fx finished {done}/{len(ids)} frames -> {out_dir}', flush=True)


if __name__ == '__main__':
    bd, exr_d, out_d = sys.argv[1:4]
    fr = sys.argv[4] if len(sys.argv) > 4 else 'all'
    pr = int(sys.argv[5]) if len(sys.argv) > 5 else 4
    run_batch(bd, exr_d, out_d, fr, pr)
