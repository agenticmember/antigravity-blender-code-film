"""Starter Procedural 3D World ('Golden Canopy' demo template).

100% procedural geometry, procedural shaders, Geometry Nodes leaf/tree instancing,
and animated iridescent dragonfly hero — zero external models or textures.
"""
import math
import os
import sys
import bpy
import numpy as np
from mathutils import Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl_core import (  # noqa: E402
    Build, NT, camera, drive, euler_from, fbm, grid_faces, material,
    mesh, obj, reset, rot_axis, scatter, sky, unit, upd_mesh,
)
from track import limb_center, limb_radius  # noqa: E402


# ------------------------------------------------------------------ procedural shaders
def bark_mat():
    m, t = material('oak_bark')
    if not t:
        return m
    p = t.pos
    fissure = t.noise(t.vec(t.m('MULTIPLY', t.xyz(p)[0], 2.2), t.m('MULTIPLY', t.xyz(p)[1], 18.0), t.m('MULTIPLY', t.xyz(p)[2], 18.0)), 1.0, 7.0, 0.72)
    fine = t.noise(p, 55.0, 4.0, 0.65)
    nz = t.xyz(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]
    patch = t.noise(p, 3.8, 5.0, 0.65)
    # Patchy velvet moss only on upper bark ridges so rich dark oak bark dominates
    moss_mask = t.m('MULTIPLY', t.rng(nz, 0.65, 0.92, smooth=True), t.rng(patch, 0.50, 0.68, smooth=True))
    bark_c = t.ramp(fissure, [(0.22, (0.024, 0.016, 0.010)), (0.52, (0.075, 0.048, 0.028)), (0.82, (0.145, 0.105, 0.068))])
    moss_c = t.mix(fine, (0.030, 0.070, 0.010, 1.0), (0.130, 0.205, 0.028, 1.0))
    col = t.mix(moss_mask, bark_c, moss_c)
    b = t.bump(fissure, 0.026, 1.0)
    b = t.bump(fine, 0.005, 0.85, b)
    t.out(t.principled(col, rough=t.rng(moss_mask, 0.0, 1.0, 0.82, 0.94), normal=b, Specular_IOR_Level=0.30))
    return m


def leaf_mat():
    m, t = material('oak_leaf')
    if not t:
        return m
    uv = t.uv
    rnd = t.rand
    x, y, _ = t.xyz(uv)
    mid = t.rng(t.m('ABSOLUTE', t.m('SUBTRACT', y, 0.5)), 0.0, 0.045, 1.0, 0.0)
    vein = t.m('MAXIMUM', mid, t.rng(t.m('ABSOLUTE', t.m('SINE', t.m('MULTIPLY', t.m('ADD', x, t.m('MULTIPLY', t.m('ABSOLUTE', t.m('SUBTRACT', y, 0.5)), 0.8)), 34.0))), 0.0, 0.12, 0.6, 0.0))
    base = t.ramp(rnd, [(0.0, (0.045, 0.120, 0.016)), (0.50, (0.125, 0.195, 0.022)), (0.82, (0.310, 0.200, 0.026)), (1.0, (0.380, 0.130, 0.022))])
    col = t.mix(t.m('MULTIPLY', vein, 0.45), base, (0.28, 0.31, 0.08, 1.0))
    b = t.bump(vein, 0.0014, 0.85)
    p = t.principled(col, rough=0.34, normal=b, Specular_IOR_Level=0.45)
    tl = t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, 0.49, 1.18, 2.2), 1: b})
    t.out(t.n('ShaderNodeMixShader', {0: 0.52, 1: p, 2: tl}))
    return m


def floor_mat():
    m, t = material('forest_floor')
    if not t:
        return m
    p = t.pos
    n1 = t.noise(p, 0.45, 5.0, 0.65)
    n2 = t.noise(p, 4.5, 4.0, 0.6)
    col = t.mix(n1, (0.032, 0.024, 0.014, 1.0), t.mix(n2, (0.060, 0.085, 0.018, 1.0), (0.120, 0.068, 0.024, 1.0)))
    b = t.bump(n2, 0.03, 0.85)
    t.out(t.principled(col, rough=0.90, normal=b, Specular_IOR_Level=0.22))
    return m


def dragonfly_body_mat():
    m, t = material('dragonfly_body')
    if not t:
        return m
    fres = t.n('ShaderNodeLayerWeight', {'Blend': 0.35}).outputs['Facing']
    col = t.mix(fres, (0.015, 0.36, 0.44, 1.0), (0.18, 0.78, 0.50, 1.0))
    t.out(t.principled(col, rough=0.14, Metallic=0.82, Coat_Weight=0.70, Coat_Roughness=0.06))
    return m


def dragonfly_wing_mat():
    m, t = material('dragonfly_wing')
    if not t:
        return m
    uv = t.uv
    cell = t.n('ShaderNodeTexVoronoi', {'Vector': uv, 'Scale': 24.0}, feature='DISTANCE_TO_EDGE').outputs[0]
    vein = t.rng(cell, 0.0, 0.085, 1.0, 0.0)
    col = t.mix(vein, (0.85, 0.95, 1.0, 1.0), (0.14, 0.10, 0.04, 1.0))
    p = t.principled(col, rough=0.08, Metallic=0.35, Coat_Weight=0.9, Specular_IOR_Level=0.85)
    tr = t.n('ShaderNodeBsdfTransparent', {0: (0.86, 0.93, 0.98, 1.0)})
    t.out(t.n('ShaderNodeMixShader', {0: t.rng(vein, 0.0, 1.0, 0.62, 0.08), 1: p, 2: tr}))
    return m


# ------------------------------------------------------------------ procedural geometry builders
def build_leaf_mesh(mat, seed=1, size=0.18):
    """Curled lobed oak leaf mesh (parametric planform + transverse cup + curl)."""
    g = np.random.default_rng(seed)
    rows, cols = 10, 4
    u = np.linspace(0.0, 1.0, rows + 1)[:, None]
    v = np.linspace(-1.0, 1.0, cols + 1)[None, :]
    u, v = np.broadcast_arrays(u, v)
    lobe = 0.30 * np.sin(np.pi * u) ** 0.75 * (1.0 + 0.28 * np.sin(14.0 * u + g.uniform(0.0, 1.0)))
    x = u * size
    y = v * lobe * size
    z = 0.014 * (v * v) - 0.020 * (u * u) + 0.005 * np.sin(9.0 * u) * v
    V = np.stack([x, y, z], axis=-1).reshape(-1, 3)
    UV = np.stack([u, v * 0.5 + 0.5], axis=-1).reshape(-1, 2)
    return mesh(f'leaf_{seed}', V, grid_faces(rows + 1, cols + 1), mats=(mat,), uv=UV, smooth=True)


def build_oak_world(m_bark, m_leaf, m_floor):
    g = np.random.default_rng(7)
    # 1. Hero gnarled oak limb with strong bark ridge relief
    s = np.linspace(-0.4, 5.4, 110)
    C = limb_center(s)
    r = limb_radius(s)
    sides = 28
    ang = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    from bl_core import parallel_frames
    _, N, B = parallel_frames(C)
    V = []
    for i in range(len(s)):
        knot = (1.0 + 0.09 * np.sin(3.0 * ang + 1.8 * s[i])
                + 0.05 * np.cos(8.0 * ang - 3.6 * s[i])
                + 0.025 * np.sin(13.0 * ang + 7.0 * s[i]))
        ring = C[i][None] + (r[i] * knot)[:, None] * (np.cos(ang)[:, None] * N[i][None] + np.sin(ang)[:, None] * B[i][None])
        V.append(ring)
    V = np.concatenate(V, axis=0)
    limb_o = obj(mesh('hero_limb', V, grid_faces(len(s), sides, True)[:, ::-1], mats=(m_bark,), smooth=True), 'hero_limb')

    # Side twigs framing the left/right edges (keeping central corridor open for dragonfly & backlit vista)
    tw = Build()
    twig_tips = []
    for k in range(16):
        sk = g.uniform(0.7, 4.8)
        p0 = limb_center(sk)
        side = 1.0 if k % 2 == 0 else -1.0
        dir_ = unit(np.array([g.uniform(0.15, 0.55), side * g.uniform(0.75, 1.25), g.uniform(0.15, 0.65)]))
        L = g.uniform(0.55, 1.25)
        pts = np.array([p0 + dir_ * (L * q) + np.array([0.0, 0.0, 0.14 * q * q]) for q in np.linspace(0.0, 1.0, 9)])
        tw.tube(pts, np.linspace(0.022, 0.004, 9), sides=7, m=0)
        for q in pts[4:]:
            twig_tips.append(q)
    obj(tw.mesh('hero_twigs', (m_bark,), smooth=True), 'hero_twigs')

    # 2. Forest floor terrain + mossy boulders
    gx = np.linspace(-18.0, 34.0, 72)
    gy = np.linspace(-22.0, 22.0, 72)
    X, Y = np.meshgrid(gx, gy, indexing='ij')
    Z = 0.65 * fbm(X * 0.08, Y * 0.08, seed=3, octaves=4) - 0.15
    V_g = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
    obj(mesh('ground', V_g, grid_faces(len(gx), len(gy)), mats=(m_floor,), smooth=True), 'ground')

    # 3. Background oak trees WITH attached lush canopy crowns (no bare stick silhouettes)
    tr_b = Build()
    pts_tr = np.array([[0.0, 0.0, -0.4], [0.08, -0.05, 2.2], [-0.07, 0.09, 5.2], [0.10, 0.04, 8.6]])
    tr_b.tube(pts_tr, [0.46, 0.30, 0.22, 0.07], sides=10, m=0)
    crown_anchors = [[0.10, 0.04, 8.4]]
    for ang_b in (0.3, 1.4, 2.5, 3.6, 4.7, 5.7):
        r1 = 1.6 + 0.4 * math.sin(ang_b * 2.0)
        r2 = 3.1 + 0.6 * math.cos(ang_b * 3.0)
        z0 = 4.2 + 0.7 * math.sin(ang_b)
        bp = np.array([[0.0, 0.0, z0], [math.cos(ang_b) * r1, math.sin(ang_b) * r1, z0 + 1.5], [math.cos(ang_b) * r2, math.sin(ang_b) * r2, z0 + 2.9]])
        tr_b.tube(bp, [0.16, 0.09, 0.03], sides=7, m=0)
        crown_anchors.append(bp[1].tolist())
        crown_anchors.append(bp[2].tolist())
    tree_me = tr_b.mesh('bg_oak', (m_bark,), smooth=True)

    n_trees = 56
    tx = g.uniform(-8.0, 30.0, n_trees)
    ty = g.uniform(-18.0, 18.0, n_trees)
    keep = (np.abs(ty) > 2.4) | (tx < -1.0) | (tx > 6.5)
    tx, ty = tx[keep], ty[keep]
    tz = 0.65 * fbm(tx * 0.08, ty * 0.08, seed=3, octaves=4) - 0.25
    t_rot = g.uniform(0.0, 6.283, len(tx))
    t_scl = g.uniform(0.80, 1.40, len(tx))
    scatter('forest_trees', [tree_me], np.stack([tx, ty, tz], 1), rotz=t_rot, scale=t_scl)

    # 4. Dense sunlit canopy leaves anchored to twig tips + every tree's crown anchors
    leaf_meshes = [build_leaf_mesh(m_leaf, seed=k + 1, size=0.22) for k in range(4)]
    l_pos, l_scl = [], []
    for tip in twig_tips:
        for _ in range(18):
            l_pos.append(tip + g.normal(0.0, 0.14, 3))
            l_scl.append(g.uniform(0.75, 1.15))
    # Attach lush foliage clusters directly around each background tree's branches!
    for ti in range(len(tx)):
        ca, sa = math.cos(t_rot[ti]), math.sin(t_rot[ti])
        base_t = np.array([tx[ti], ty[ti], tz[ti]])
        for ax, ay, az in crown_anchors:
            wx = base_t[0] + (ax * ca - ay * sa) * t_scl[ti]
            wy = base_t[1] + (ax * sa + ay * ca) * t_scl[ti]
            wz = base_t[2] + az * t_scl[ti]
            for _ in range(9):
                l_pos.append([wx + g.normal(0.0, 0.65), wy + g.normal(0.0, 0.65), wz + g.normal(0.0, 0.45)])
                l_scl.append(g.uniform(1.8, 3.2))
    l_pos = np.array(l_pos, dtype=np.float32)
    l_scl = np.array(l_scl, dtype=np.float32)
    l_eul = np.stack([g.uniform(-0.9, 0.9, len(l_pos)), g.uniform(-0.9, 0.9, len(l_pos)), g.uniform(0.0, 6.283, len(l_pos))], 1)
    scatter('canopy_leaves', leaf_meshes, l_pos, euler=l_eul, scale=l_scl,
            idx=g.integers(0, len(leaf_meshes), len(l_pos)))
    return limb_o


class DragonflyHero:
    """Procedural iridescent dragonfly hero with articulated flapping translucent wings."""

    def __init__(self, m_body, m_wing):
        scale = 1.65
        b = Build()
        prof = [
            (0.0022 * scale, -0.058 * scale), (0.0036 * scale, -0.042 * scale),
            (0.0038 * scale, -0.020 * scale), (0.0048 * scale, -0.005 * scale),
            (0.0095 * scale, 0.005 * scale), (0.0110 * scale, 0.015 * scale),
            (0.0072 * scale, 0.023 * scale), (0.0090 * scale, 0.029 * scale),
            (0.0022 * scale, 0.034 * scale),
        ]
        b.lathe(prof, sides=16, m=0)
        v, f, m = b.arrays()
        R = rot_axis((0, 1, 0), math.pi / 2.0)
        self.body_o = obj(mesh('hero_body', v @ R.T, f, mats=(m_body,), smooth=True), 'hero_body', blur=True)

        u = np.linspace(0.0, 1.0, 10)[:, None]
        w = np.linspace(-1.0, 1.0, 5)[None, :]
        u, w = np.broadcast_arrays(u, w)
        chord = 0.013 * scale * (np.sin(np.pi * u ** 0.72) ** 0.65)
        span = 0.068 * scale * u
        wx = w * chord
        wy = span
        wz = 0.0016 * scale * np.sin(np.pi * u)
        self.wing_base = np.stack([wx, wy, wz], -1).reshape(-1, 3)
        self.wing_uv = np.stack([u, w * 0.5 + 0.5], -1).reshape(-1, 2)
        self.wing_f = grid_faces(10, 5)
        self.scale = scale

        self.wings = []
        for idx, (side, fore) in enumerate(((1, True), (-1, True), (1, False), (-1, False))):
            V0 = self.wing_base.copy()
            V0[:, 1] *= side
            if not fore:
                V0[:, 0] *= 1.15
                V0[:, 1] *= 0.90
            wo = obj(mesh(f'hero_wing_{idx}', V0, self.wing_f if side > 0 else self.wing_f[:, ::-1],
                          mats=(m_wing,), uv=self.wing_uv, smooth=True), f'hero_wing_{idx}', blur=True)
            self.wings.append((wo, side, fore))
        self.parts = [self.body_o, *[w_[0] for w_ in self.wings]]

    def set(self, pos, wing_angle):
        self.body_o.location = Vector(pos)
        self.body_o.rotation_euler = (0.0, -0.10, 0.55)
        for wo, side, fore in self.wings:
            ox = (0.009 if fore else -0.003) * self.scale
            wo.location = Vector(pos) + Vector((ox, 0.004 * self.scale * side, 0.006 * self.scale))
            flap = float(wing_angle) * (1.0 if fore else -0.85) * side
            wo.rotation_euler = (flap, -0.10, 0.55 + (0.08 if fore else -0.14) * side)


# ------------------------------------------------------------------ Film class consumed by render_engine.py
class Film:
    def __init__(self, build_dir, spp=24, scale=1.0):
        self.tr = dict(np.load(os.path.join(build_dir, 'track.npz')))
        self.fps = int(self.tr['fps'])
        self.nf = len(self.tr['eye'])
        self.mist_depth = float(self.tr['mist_depth'])
        w, h = int(round(1920 * scale)), int(round(1080 * scale))
        self.sc, self.backend = reset(spp=spp, w=w, h=h, fps=self.fps, nf=self.nf, shutter=0.35)
        sky(az_deg=float(self.tr['sun_az']), el_deg=float(self.tr['sun_el']),
            sun_energy=9.0, sky_strength=0.22, mist_depth=self.mist_depth)
        self.cam = camera(lens=float(self.tr['lens']), fisheye=bool(int(self.tr['fisheye'])))

        m_bark, m_leaf, m_floor = bark_mat(), leaf_mat(), floor_mat()
        m_df_b, m_df_w = dragonfly_body_mat(), dragonfly_wing_mat()
        build_oak_world(m_bark, m_leaf, m_floor)
        self.hero = DragonflyHero(m_df_b, m_df_w)

        self.hero_names = {o.name for o in self.hero.parts}
        self.world_objs = [o for o in self.sc.objects if o.name not in self.hero_names and o.type == 'MESH']

        # Drive camera across 3 shutter sub-moments for true motion blur
        f3 = (np.arange(self.nf)[:, None] + np.array([-0.25, 0.0, 0.25])).ravel()
        drive(self.cam, f3, self.tr['eye'].reshape(-1, 3), self.tr['quat'].reshape(-1, 4))

    def plan_spp(self, i):
        return 24 if self.backend == 'CPU' else 48

    def set(self, i):
        self.sc.frame_set(int(i))
        self.cam.data.dof.focus_distance = float(self.tr['foc'][i, 1])
        self.cam.data.dof.aperture_fstop = float(self.tr['fst'][i, 1])
        self.hero.set(self.tr['hero_pos'][i, 1], self.tr['hero_wing'][i, 1])
        self.sc.cycles.seed = int(i) * 7 + 1

    def set_layer(self, layer):
        """Multi-pass separation: 'w' = world without hero, 'b' = hero over transparent alpha."""
        is_hero = (layer == 'b')
        for o in self.hero.parts:
            o.visible_camera = is_hero
        for o in self.world_objs:
            o.visible_camera = not is_hero
        self.sc.render.film_transparent = is_hero
