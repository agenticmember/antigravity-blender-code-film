"""Chronicle of Ashenvale — Photorealistic First-Person MMORPG Procedural 3D World & Adventurer Rig.

100% pure Python/NumPy geometry, procedural Cycles shaders, Geometry Nodes pine forest instancing,
vaulted dungeon exit tunnel, arched castle bridge with blazing iron braziers, fluttering guild banners,
levitating Mana Waystone, towering Gothic Citadel, alpine mountain gorge, soaring Wyvern,
and articulated first-person Forged Runic Broadsword + Iron Gauntlet + Swinging Wrought-Iron Lantern.
"""
import math
import os
import sys
import bpy
import numpy as np
from mathutils import Euler, Matrix, Vector

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl_core import (  # noqa: E402
    Build, NT, camera, drive, fbm, grid_faces, material,
    mesh, obj, reset, rot_axis, scatter, sky, unit,
)


# ------------------------------------------------------------------ procedural PBR materials
def stone_mat(name='castle_stone', moss=0.45, wet=0.22):
    m, t = material(name)
    if not t:
        return m
    p = t.pos
    x, y, z = t.xyz(p)
    # Procedural ashlar block pattern + organic chisel fracture
    blk = t.n('ShaderNodeTexBrick', {
        'Vector': t.vec(t.m('MULTIPLY', x, 1.15), t.m('MULTIPLY', t.m('ADD', y, z), 1.45), 0.0),
        'Scale': 1.2, 'Mortar Size': 0.025, 'Mortar Smooth': 0.35, 'Bias': 0.0,
        'Brick Width': 0.85, 'Row Height': 0.42,
    })
    macro = t.noise(p, 0.35, 5.0, 0.65)
    micro = t.noise(p, 14.0, 6.0, 0.70)
    cracks = t.n('ShaderNodeTexVoronoi', {'Vector': p, 'Scale': 4.8}, feature='DISTANCE_TO_EDGE').outputs[0]
    rock = t.ramp(t.m('ADD', t.m('MULTIPLY', macro, 0.6), t.m('MULTIPLY', micro, 0.4)), [
        (0.22, (0.048, 0.050, 0.055)),
        (0.55, (0.115, 0.112, 0.108)),
        (0.85, (0.205, 0.195, 0.175)),
    ])
    # Darken mortar joints and fracture seams
    col = t.mix(t.m('MULTIPLY', blk.outputs['Fac'], 0.72), rock, (0.022, 0.024, 0.020, 1.0))
    col = t.mix(t.rng(cracks, 0.0, 0.06, 0.55, 0.0), col, (0.018, 0.018, 0.020, 1.0))
    # Moss on upward-facing crevices
    nz = t.xyz(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]
    m_mask = t.m('MULTIPLY', t.rng(nz, 0.52, 0.88, smooth=True), t.rng(t.noise(p, 2.2, 5.0, 0.65), 0.48 - 0.18 * moss, 0.68, smooth=True))
    moss_c = t.mix(micro, (0.028, 0.068, 0.012, 1.0), (0.095, 0.145, 0.025, 1.0))
    col = t.mix(t.m('MULTIPLY', m_mask, float(moss)), col, moss_c)

    # Subtle wet patches on cobblestones catching torch & rune reflections
    puddle = t.rng(t.noise(p, 0.85, 4.0, 0.6), 0.58, 0.74, smooth=True)
    rough = t.rng(t.m('MULTIPLY', puddle, float(wet)), 0.0, 1.0, 0.78, 0.16)
    b = t.bump(blk.outputs['Fac'], 0.014, 0.85)
    b = t.bump(micro, 0.008, 0.80, b)
    b = t.bump(cracks, 0.006, 0.55, b)
    t.out(t.principled(col, rough=rough, normal=b, Specular_IOR_Level=0.45))
    return m


def forged_steel_mat():
    m, t = material('forged_steel')
    if not t:
        return m
    loc = t.local
    grain = t.noise(t.vec(t.m('MULTIPLY', t.xyz(loc)[0], 24.0), t.m('MULTIPLY', t.xyz(loc)[1], 180.0), t.m('MULTIPLY', t.xyz(loc)[2], 180.0)), 1.0, 5.0, 0.65)
    wear = t.noise(loc, 18.0, 4.0, 0.6)
    col = t.mix(wear, (0.36, 0.39, 0.44, 1.0), (0.72, 0.76, 0.82, 1.0))
    b = t.bump(grain, 0.0005, 0.45)
    t.out(t.principled(col, rough=t.rng(wear, 0.25, 0.75, 0.12, 0.32), normal=b, Metallic=0.96, Coat_Weight=0.25, Coat_Roughness=0.10))
    return m


def dark_iron_mat():
    m, t = material('dark_iron')
    if not t:
        return m
    loc = t.local
    n = t.noise(loc, 45.0, 5.0, 0.7)
    col = t.mix(n, (0.045, 0.048, 0.055, 1.0), (0.145, 0.150, 0.165, 1.0))
    t.out(t.principled(col, rough=t.rng(n, 0.25, 0.75, 0.26, 0.52), normal=t.bump(n, 0.0012, 0.7), Metallic=0.92))
    return m


def antique_bronze_mat():
    m, t = material('antique_bronze')
    if not t:
        return m
    n = t.noise(t.local, 35.0, 4.0, 0.65)
    col = t.mix(n, (0.28, 0.18, 0.065, 1.0), (0.64, 0.44, 0.17, 1.0))
    t.out(t.principled(col, rough=t.rng(n, 0.25, 0.75, 0.18, 0.42), normal=t.bump(n, 0.0008, 0.5), Metallic=0.94))
    return m


def leather_mat():
    m, t = material('worn_leather')
    if not t:
        return m
    n = t.noise(t.local, 60.0, 5.0, 0.72)
    col = t.mix(n, (0.042, 0.022, 0.012, 1.0), (0.135, 0.072, 0.036, 1.0))
    t.out(t.principled(col, rough=0.68, normal=t.bump(n, 0.0015, 0.75), Specular_IOR_Level=0.35))
    return m


def rune_glow_mat(name='rune_glow', strength=3.0):
    m, t = material(name)
    if not t:
        return m
    p = t.n('ShaderNodeBsdfPrincipled', {
        'Base Color': (0.15, 0.72, 1.0, 1.0),
        'Roughness': 0.12,
        'Emission Color': (0.18, 0.78, 1.0, 1.0),
        'Emission Strength': float(strength),
    })
    p.name = 'rune_bsdf'
    t.out(p)
    return m


def fire_mat(name='fire_flame', strength=14.0):
    m, t = material(name)
    if not t:
        return m
    n = t.noise(t.pos, 6.5, 4.0, 0.6)
    col = t.ramp(n, [(0.25, (1.0, 0.20, 0.02)), (0.60, (1.0, 0.55, 0.08)), (0.90, (1.0, 0.90, 0.55))])
    em = t.n('ShaderNodeEmission', {'Color': col, 'Strength': float(strength)})
    em.name = 'fire_em'
    t.out(em)
    return m


def banner_mat():
    m, t = material('guild_banner')
    if not t:
        return m
    p = t.pos
    weave = t.noise(p, 85.0, 3.0, 0.6)
    gold_stripe = t.rng(t.m('ABSOLUTE', t.m('SUBTRACT', t.m('FRACT', t.m('MULTIPLY', t.xyz(p)[2], 0.45)), 0.5)), 0.0, 0.08, 1.0, 0.0)
    crimson = t.mix(weave, (0.16, 0.015, 0.015, 1.0), (0.34, 0.032, 0.028, 1.0))
    col = t.mix(gold_stripe, crimson, (0.58, 0.42, 0.12, 1.0))
    t.out(t.principled(col, rough=0.82, normal=t.bump(weave, 0.002, 0.6), Sheen_Weight=0.45))
    return m


def obsidian_mat():
    m, t = material('obsidian_waystone')
    if not t:
        return m
    n = t.noise(t.pos, 7.0, 5.0, 0.65)
    col = t.mix(n, (0.018, 0.022, 0.030, 1.0), (0.055, 0.065, 0.082, 1.0))
    t.out(t.principled(col, rough=t.rng(n, 0.2, 0.8, 0.14, 0.36), normal=t.bump(n, 0.006, 0.7), Metallic=0.25, Coat_Weight=0.5))
    return m


def mountain_mat():
    m, t = material('alpine_mountain')
    if not t:
        return m
    p = t.pos
    z = t.xyz(p)[2]
    nz = t.xyz(t.n('ShaderNodeNewGeometry').outputs['Normal'])[2]
    n = t.noise(p, 0.07, 6.0, 0.68)
    rock = t.mix(n, (0.042, 0.046, 0.054, 1.0), (0.125, 0.118, 0.112, 1.0))
    forest_col = t.mix(n, (0.022, 0.048, 0.018, 1.0), (0.055, 0.082, 0.028, 1.0))
    col = t.mix(t.rng(z, -22.0, 22.0, 0.85, 0.0, smooth=True), rock, forest_col)
    snow = t.m('MULTIPLY', t.rng(z, 38.0, 68.0, smooth=True), t.rng(nz, 0.45, 0.78, smooth=True))
    col = t.mix(snow, col, (0.72, 0.76, 0.82, 1.0))
    t.out(t.principled(col, rough=0.88, normal=t.bump(n, 0.35, 0.9), Specular_IOR_Level=0.25))
    return m


def pine_mat():
    m, t = material('alpine_pine')
    if not t:
        return m
    rnd = t.rand
    n = t.noise(t.pos, 2.5, 4.0, 0.6)
    col = t.ramp(t.m('ADD', t.m('MULTIPLY', rnd, 0.65), t.m('MULTIPLY', n, 0.35)), [
        (0.15, (0.015, 0.036, 0.014)),
        (0.55, (0.032, 0.068, 0.022)),
        (0.90, (0.068, 0.098, 0.028)),
    ])
    p = t.principled(col, rough=0.68, normal=t.bump(n, 0.04, 0.8), Specular_IOR_Level=0.28)
    tl = t.n('ShaderNodeBsdfTranslucent', {0: t.hsv(col, 0.49, 1.15, 1.6)})
    t.out(t.n('ShaderNodeMixShader', {0: 0.25, 1: p, 2: tl}))
    return m


def wyvern_mat():
    m, t = material('wyvern_scale')
    if not t:
        return m
    n = t.noise(t.local, 6.0, 4.0, 0.6)
    col = t.mix(n, (0.018, 0.016, 0.020, 1.0), (0.065, 0.045, 0.038, 1.0))
    t.out(t.principled(col, rough=0.45, normal=t.bump(n, 0.04, 0.8), Specular_IOR_Level=0.50))
    return m


# ------------------------------------------------------------------ world architecture builders
def build_dungeon_and_bridge(m_stone, m_iron, m_fire, m_banner, m_rune):
    """Build vaulted Gothic dungeon exit tunnel + stone castle bridge + braziers + guild banners."""
    b = Build()
    # 1. Vaulted dungeon floor, side walls & gothic stone arch ribs (x = -7.5 .. +0.4)
    b.box((-7.8, -3.2, -0.8), (0.5, 3.2, 0.0), m=0)          # floor slab
    b.box((-7.8, -3.6, 0.0), (0.4, -2.15, 3.9), m=0)         # right wall
    b.box((-7.8, 2.15, 0.0), (0.4, 3.6, 3.9), m=0)           # left wall
    b.box((-7.8, -3.6, 3.55), (0.4, 3.6, 5.2), m=0)          # vaulted stone roof massif
    # Carved gothic arch ribs framing the sunlit exit
    for rx in (-6.2, -4.1, -2.0, -0.05):
        ang = np.linspace(0.0, np.pi, 19)
        arch_pts = np.stack([np.full_like(ang, rx), 2.18 * np.cos(ang), 1.85 + 1.85 * np.sin(ang)], axis=-1)
        b.tube(arch_pts, 0.24, sides=8, m=0)
        # Side wall stone pilasters
        b.box((rx - 0.26, -2.35, 0.0), (rx + 0.26, -1.92, 2.1), m=0)
        b.box((rx - 0.26, 1.92, 0.0), (rx + 0.26, 2.35, 2.1), m=0)
    # Stone archway exit portal lintel & flanking watchtowers
    b.box((-0.6, -5.2, -22.0), (0.9, -2.2, 8.8), m=0)
    b.box((-0.6, 2.2, -22.0), (0.9, 5.2, 8.8), m=0)
    b.box((-0.6, -5.2, 4.1), (0.9, 5.2, 6.2), m=0)

    # 2. Grand Stone Bridge Deck & Under-Arches (x = 0.2 .. 34.0, width = 4.8m)
    b.box((0.2, -2.55, -0.65), (34.5, 2.55, 0.0), m=0)
    # Deep masonry bridge piers plunging into the alpine gorge
    for px in (2.5, 11.5, 20.5, 29.5):
        b.box((px - 1.25, -2.75, -36.0), (px + 1.25, 2.75, -0.6), m=0)
    # Parapet side walls + carved stone crenellation merlons
    b.box((0.5, -2.65, 0.0), (34.0, -2.22, 0.92), m=0)
    b.box((0.5, 2.22, 0.0), (34.0, 2.65, 0.92), m=0)
    for mx in np.arange(1.2, 33.5, 1.9):
        for side in (-1.0, 1.0):
            b.box((mx - 0.55, side * 2.43 - 0.24, 0.92), (mx + 0.55, side * 2.43 + 0.24, 1.26), m=0)

    # Tall carved bridge obelisk pillars + iron braziers + crimson banners
    brazier_positions = []
    for bx in (4.5, 11.5, 18.5, 25.5):
        for side in (-1.0, 1.0):
            cy = side * 2.48
            # Stone pedestal pillar
            b.box((bx - 0.42, cy - 0.42, 0.0), (bx + 0.42, cy + 0.42, 2.05), m=0)
            # Wrought-iron brazier bowl on top + glowing charcoal bed + multi-tongue jagged flames
            b.lathe([(0.16, 2.05), (0.12, 2.22), (0.34, 2.42), (0.38, 2.58), (0.28, 2.58), (0.22, 2.40)], sides=10, m=1, c=(bx, cy))
            for fk, (fo_x, fo_y, fh, fr) in enumerate(((0.0, 0.0, 0.62, 0.14), (0.10, 0.06, 0.45, 0.10), (-0.09, 0.08, 0.48, 0.10), (0.04, -0.10, 0.40, 0.09))):
                fpts = np.array([
                    [bx + fo_x, cy + fo_y, 2.46],
                    [bx + fo_x + 0.05 * math.sin(bx + fk), cy + fo_y + 0.04 * math.cos(fk), 2.46 + fh * 0.45],
                    [bx + fo_x - 0.04 * math.cos(bx + fk), cy + fo_y + 0.05 * math.sin(fk), 2.46 + fh * 0.80],
                    [bx + fo_x + 0.03 * math.sin(fk * 2.0), cy + fo_y, 2.46 + fh],
                ])
                b.tube(fpts, [fr, fr * 0.72, fr * 0.34, 0.008], sides=6, m=2)
            brazier_positions.append((bx, cy, 2.95))
            # Iron banner pole + fluttering guild banner
            pole_x = bx + 0.55
            b.tube([[pole_x, cy, 1.2], [pole_x, cy, 4.9]], [0.04, 0.03], sides=6, m=1)
            b.tube([[pole_x, cy, 4.75], [pole_x, cy - side * 0.85, 4.75]], [0.025, 0.025], sides=6, m=1)
            # Wavy cloth banner mesh
            u = np.linspace(0.0, 1.0, 8)[:, None]
            v = np.linspace(0.0, 1.0, 6)[None, :]
            u, v = np.broadcast_arrays(u, v)
            by_w = cy - side * (0.12 + 0.68 * v)
            bz_w = 4.72 - 1.95 * u
            bx_w = pole_x + 0.14 * np.sin(3.2 * u + bx) * u + 0.06 * np.cos(4.0 * v) * u
            V_ban = np.stack([bx_w, by_w, bz_w], -1).reshape(-1, 3)
            b.add(V_ban, grid_faces(8, 6), m=3)

    # Subtle dungeon wall mana crystal shards on left wall (x = -2.8)
    for k, (cx, cz, tilt) in enumerate(((-3.1, 1.45, 0.2), (-2.85, 1.32, -0.3), (-2.65, 1.52, 0.1))):
        b.lathe([(0.02, 0.0), (0.09, 0.12), (0.07, 0.34), (0.005, 0.46)], sides=6, m=4, c=(cx, 2.02))

    # Individual raised worn cobblestones along center bridge for real specular breakup
    g = np.random.default_rng(19)
    n_cob = 220
    cx = g.uniform(-4.5, 31.0, n_cob)
    cy = g.uniform(-2.0, 2.0, n_cob)
    cw = g.uniform(0.18, 0.42, n_cob)
    cd = g.uniform(0.14, 0.34, n_cob)
    ch = g.uniform(0.012, 0.032, n_cob)
    lo = np.stack([cx - cw * 0.5, cy - cd * 0.5, -0.01 * np.ones(n_cob)], 1)
    hi = np.stack([cx + cw * 0.5, cy + cd * 0.5, ch], 1)
    b.boxes(lo, hi, m=0)

    arch_o = obj(b.mesh('dungeon_bridge', (m_stone, m_iron, m_fire, m_banner, m_rune), smooth=False), 'dungeon_bridge')

    # Add real warm flickering Cycles POINT lights inside the dungeon & at bridge braziers
    lights = []
    L_dun = bpy.data.lights.new('dungeon_torch', 'POINT')
    L_dun.energy, L_dun.color, L_dun.shadow_soft_size = 48.0, (1.0, 0.58, 0.22), 0.22
    lights.append((obj(L_dun, 'dungeon_torch', M=Matrix.Translation((-2.8, -1.75, 2.15))), 48.0))
    for k, (bx, cy, bz) in enumerate(brazier_positions):
        Lb = bpy.data.lights.new(f'brazier_light_{k}', 'POINT')
        Lb.energy, Lb.color, Lb.shadow_soft_size = 85.0, (1.0, 0.48, 0.15), 0.35
        lights.append((obj(Lb, f'brazier_light_{k}', M=Matrix.Translation((bx, cy, bz))), 85.0))
    # Warm recessed torch glow inside the Citadel gatehouse arch (instead of flat glowing box!)
    L_gate = bpy.data.lights.new('gate_hearth', 'POINT')
    L_gate.energy, L_gate.color, L_gate.shadow_soft_size = 620.0, (1.0, 0.54, 0.18), 0.85
    lights.append((obj(L_gate, 'gate_hearth', M=Matrix.Translation((40.2, 0.0, 3.6))), 620.0))
    return arch_o, lights


def build_waystone(m_obs, m_rune):
    """Glowing Ancient Blue Mana Waystone + rotating levitating arcane rings at (13.5, -1.65)."""
    wx, wy = 13.5, -1.68
    b = Build()
    b.lathe([(0.85, 0.0), (0.72, 0.22), (0.58, 0.36)], sides=8, m=0, c=(wx, wy))
    b.lathe([(0.12, 0.55), (0.38, 0.95), (0.34, 2.35), (0.24, 3.05), (0.02, 3.55)], sides=6, m=0, c=(wx, wy))
    for rz in (1.25, 1.85, 2.45):
        b.lathe([(0.39, rz - 0.04), (0.40, rz + 0.04)], sides=6, m=1, c=(wx, wy))
    stone_o = obj(b.mesh('mana_waystone', (m_obs, m_rune), smooth=False), 'mana_waystone')

    rings = []
    for k, rad in enumerate((0.68, 0.92)):
        rb = Build()
        ang = np.linspace(0.0, 2.0 * np.pi, 32)
        pts = np.stack([rad * np.cos(ang), rad * np.sin(ang), np.zeros_like(ang)], -1)
        rb.tube(pts, 0.026, sides=6, m=0)
        ro = obj(rb.mesh(f'waystone_ring_{k}', (m_rune,), smooth=True), f'waystone_ring_{k}',
                 M=Matrix.Translation((wx, wy, 1.95)), blur=True)
        rings.append(ro)

    Lw = bpy.data.lights.new('waystone_light', 'POINT')
    Lw.energy, Lw.color, Lw.shadow_soft_size = 75.0, (0.20, 0.78, 1.0), 0.45
    l_obj = obj(Lw, 'waystone_light', M=Matrix.Translation((wx - 0.2, wy + 0.4, 2.0)))
    return stone_o, rings, l_obj


def build_citadel_and_valley(m_stone, m_fire, m_mtn, m_pine, m_iron):
    """Towering Gothic Citadel Fortress with real arched portcullis gatehouse, flying buttresses & battlements."""
    c = Build()
    # 1. Outer Gatehouse with real pointed Gothic archway & wrought-iron portcullis grate (m=0 stone, m=1 fire, m=2 iron)
    c.box((34.0, -14.5, -35.0), (42.5, -3.1, 15.5), m=0)
    c.box((34.0, 3.1, -35.0), (42.5, 14.5, 15.5), m=0)
    c.box((34.0, -14.5, 6.8), (42.5, 14.5, 15.5), m=0)
    # Recessed vaulted stone passage behind portcullis (dark architectural depth!)
    c.box((34.0, -3.4, -0.6), (47.5, 3.4, 0.0), m=0)
    c.box((46.5, -4.0, 0.0), (48.0, 4.0, 7.5), m=0)
    # Pointed Gothic arch voussoirs framing the gatehouse opening
    ang = np.linspace(0.0, np.pi, 21)
    g_arch = np.stack([np.full_like(ang, 34.1), 3.15 * np.cos(ang), 3.6 + 3.2 * (np.sin(ang) ** 0.85)], -1)
    c.tube(g_arch, 0.42, sides=8, m=0)
    # Raised iron portcullis grate teeth hanging inside upper archway!
    for py in np.linspace(-2.5, 2.5, 9):
        c.tube([[35.2, py, 3.4], [35.2, py, 6.7]], [0.06, 0.06], sides=6, m=2)
    for pz in (4.0, 5.1, 6.1):
        c.tube([[35.2, -2.9, pz], [35.2, 2.9, pz]], [0.055, 0.055], sides=6, m=2)
    # Gatehouse battlement crenellations across top rim
    for my in np.arange(-13.5, 14.0, 2.4):
        c.box((33.8, my - 0.65, 15.5), (35.4, my + 0.65, 17.1), m=0)
    # Flanking drum watchtowers with pointed conical roofs
    for sy in (-8.2, 8.2):
        c.lathe([(3.5, -30.0), (3.2, 18.5), (3.6, 19.6), (3.6, 21.5)], sides=12, m=0, c=(36.8, sy))
        c.lathe([(3.9, 21.3), (2.2, 26.5), (0.15, 32.5)], sides=12, m=2, c=(36.8, sy))  # dark iron/slate roof

    # 2. Grand Inner Gothic Keep with projecting stone buttress ribs, rose window & soaring spires
    c.box((48.0, -18.5, -35.0), (74.0, 18.5, 26.5), m=0)
    # Vertical Gothic buttress piers across the keep face (breaks up flat wall!)
    for by in (-15.5, -10.5, -5.2, 5.2, 10.5, 15.5):
        c.box((46.4, by - 0.85, 0.0), (48.4, by + 0.85, 27.8), m=0)
        c.lathe([(1.1, 27.8), (0.12, 32.2)], sides=6, m=0, c=(47.4, by))
    # Cathedral rose-window stone frame + warm stained glow on upper keep
    r_ang = np.linspace(0.0, 2.0 * np.pi, 24)
    rose = np.stack([np.full_like(r_ang, 47.8), 3.0 * np.cos(r_ang), 18.5 + 3.0 * np.sin(r_ang)], -1)
    c.tube(rose, 0.32, sides=8, m=0)
    for spoke in range(8):
        sa = spoke * math.pi / 4.0
        c.tube([[47.8, 0.0, 18.5], [47.8, 2.9 * math.cos(sa), 18.5 + 2.9 * math.sin(sa)]], [0.10, 0.10], sides=6, m=2)
    c.box((48.0, -2.4, 16.2), (48.3, 2.4, 20.8), m=1)

    c.box((54.0, -11.0, 26.5), (68.0, 11.0, 42.5), m=0)
    # Central spire + 4 flanking gothic needle spires with dark slate roofs
    c.lathe([(5.8, 42.5), (4.6, 54.0)], sides=8, m=0, c=(61.0, 0.0))
    c.lathe([(5.0, 53.8), (2.4, 65.0), (0.18, 79.0)], sides=8, m=2, c=(61.0, 0.0))
    for sx, sy, h0, h1 in ((51.0, -14.5, 26.5, 57.0), (51.0, 14.5, 26.5, 57.0),
                           (70.0, -15.5, 26.5, 61.0), (70.0, 15.5, 26.5, 61.0)):
        c.lathe([(2.8, h0), (2.3, h0 + 13.0)], sides=8, m=0, c=(sx, sy))
        c.lathe([(2.6, h0 + 12.8), (0.14, h1)], sides=8, m=2, c=(sx, sy))
    # Subtle warm arrow-slit windows
    for wz in (11.5, 22.0, 32.5):
        for wy in (-12.5, -7.8, 7.8, 12.5):
            c.box((47.7, wy - 0.25, wz), (48.2, wy + 0.25, wz + 1.8), m=1)
    obj(c.mesh('gothic_citadel', (m_stone, m_fire, m_iron), smooth=False), 'gothic_citadel')

    # 3. Alpine Valley & Distant Jagged Fantasy Peaks
    gx = np.linspace(-30.0, 230.0, 110)
    gy = np.linspace(-130.0, 130.0, 110)
    X, Y = np.meshgrid(gx, gy, indexing='ij')
    gorge = -32.0 * np.exp(-(Y / 26.0) ** 2) * np.exp(-((X - 18.0) / 36.0) ** 2)
    ridges = 26.0 * (1.0 - np.exp(-(np.abs(Y) / 38.0) ** 1.6)) * (0.65 + 0.45 * fbm(X * 0.018, Y * 0.018, seed=7, octaves=5))
    far_peaks = 88.0 * np.clip((X - 88.0) / 110.0, 0.0, 1.0) ** 1.35 * (0.45 + 0.75 * np.abs(fbm(X * 0.014, Y * 0.014, seed=13, octaves=5, ridged=True)))
    pass_dip = 1.0 - 0.55 * np.exp(-((Y - 12.0) / 34.0) ** 2)
    Z = gorge + ridges + far_peaks * pass_dip - 4.0 + 4.5 * fbm(X * 0.04, Y * 0.04, seed=21, octaves=4)
    obj(mesh('alpine_valley', np.stack([X, Y, Z], -1).reshape(-1, 3), grid_faces(len(gx), len(gy)), mats=(m_mtn,), smooth=True), 'alpine_valley')

    # 4. Instanced Evergreen Alpine Pine Forest blanketing the gorge flanks
    pb = Build()
    pb.tube([[0.0, 0.0, -0.5], [0.0, 0.0, 5.5]], [0.28, 0.08], sides=6, m=0)
    for tier, (z0, z1, r0) in enumerate(((1.4, 3.8, 1.9), (3.0, 5.6, 1.55), (4.7, 7.3, 1.15), (6.3, 8.8, 0.72))):
        pb.lathe([(r0, z0), (r0 * 0.45, (z0 + z1) * 0.55), (0.04, z1)], sides=9, m=1)
    pine_me = pb.mesh('alpine_pine_tpl', (m_iron, m_pine), smooth=False)

    g = np.random.default_rng(31)
    n_pines = 680
    px = g.uniform(-12.0, 115.0, n_pines)
    py = g.uniform(-75.0, 75.0, n_pines)
    clear = (np.abs(py) > 6.5) & ~((px > 32.0) & (px < 78.0) & (np.abs(py) < 22.0))
    px, py = px[clear], py[clear]
    gorge_p = -32.0 * np.exp(-(py / 26.0) ** 2) * np.exp(-((px - 18.0) / 36.0) ** 2)
    ridges_p = 26.0 * (1.0 - np.exp(-(np.abs(py) / 38.0) ** 1.6)) * (0.65 + 0.45 * fbm(px * 0.018, py * 0.018, seed=7, octaves=5))
    far_p = 88.0 * np.clip((px - 88.0) / 110.0, 0.0, 1.0) ** 1.35 * (0.45 + 0.75 * np.abs(fbm(px * 0.014, py * 0.014, seed=13, octaves=5, ridged=True)))
    pz = gorge_p + ridges_p + far_p * (1.0 - 0.55 * np.exp(-((py - 12.0) / 34.0) ** 2)) - 4.3 + 4.5 * fbm(px * 0.04, py * 0.04, seed=21, octaves=4)
    scatter('alpine_forest', [pine_me], np.stack([px, py, pz], 1),
            rotz=g.uniform(0.0, 6.283, len(px)),
            scale=g.uniform(0.85, 1.85, len(px)))


class Wyvern:
    """Distant soaring dark Wyvern / Dragon sweeping across the backlit Citadel spires."""

    def __init__(self, mat):
        b = Build()
        spine = np.array([
            [-7.2, 0.0, -0.4], [-4.2, 0.0, -0.1], [-1.6, 0.0, 0.2],
            [0.0, 0.0, 0.45], [2.0, 0.0, 0.35], [4.0, 0.0, 1.0], [5.4, 0.0, 0.75],
        ])
        b.tube(spine, [0.10, 0.28, 0.58, 0.92, 0.62, 0.38, 0.25], sides=8, m=0, cap=True)
        self.body_o = obj(b.mesh('wyvern_body', (mat,), smooth=True), 'wyvern_body', blur=True)

        u = np.linspace(0.0, 1.0, 9)[:, None]
        v = np.linspace(0.0, 1.0, 6)[None, :]
        u, v = np.broadcast_arrays(u, v)
        span = 11.2 * u
        chord = (3.8 * (1.0 - 0.62 * u) + 0.8 * np.sin(np.pi * u * 2.5)) * (1.0 - v)
        wx = 1.6 - chord - 2.0 * u * u
        wy = span
        wz = 0.60 * np.sin(np.pi * u) - 0.45 * v * (1.0 - 0.5 * u)
        V_w = np.stack([wx, wy, wz], -1).reshape(-1, 3)
        F_w = grid_faces(9, 6)
        self.wings = []
        for side in (1, -1):
            Vw = V_w.copy()
            Vw[:, 1] *= side
            wo = obj(mesh(f'wyvern_wing_{side}', Vw, F_w if side > 0 else F_w[:, ::-1], mats=(mat,), smooth=True),
                     f'wyvern_wing_{side}', blur=True)
            self.wings.append((wo, side))

    def set(self, pos, wing_ang):
        base_rot = Euler((0.28, -0.12, -1.65), 'XYZ')
        self.body_o.location = Vector(pos)
        self.body_o.rotation_euler = base_rot
        M = Matrix.Translation(pos) @ base_rot.to_matrix().to_4x4()
        for wo, side in self.wings:
            W = M @ Matrix.Rotation(float(wing_ang) * side, 4, 'X')
            wo.matrix_world = W


# ------------------------------------------------------------------ First-Person Adventurer Foreground Rig (Hero Pass)
class AdventurerRig:
    """First-person right-hand Forged Runic Broadsword + Iron Plate Gauntlet,
    and left-hand Wrought-Iron Swinging Adventurer Lantern with active Cycles light."""

    def __init__(self, m_steel, m_iron, m_bronze, m_leather, m_rune, m_fire):
        sb = Build()
        z_b = np.linspace(0.04, 0.86, 18)
        w_b = 0.034 * (1.0 - 0.30 * ((z_b - 0.04) / 0.82) ** 1.4) * np.where(z_b > 0.72, (0.86 - z_b) / 0.14, 1.0)
        w_b = np.maximum(w_b, 0.001)
        t_b = 0.010 * (1.0 - 0.42 * ((z_b - 0.04) / 0.82))
        ring_v = []
        for zb, wb, tb in zip(z_b, w_b, t_b):
            ring_v.append([
                [0.0, wb, zb], [tb, wb * 0.28, zb], [tb * 0.55, 0.0, zb], [tb, -wb * 0.28, zb],
                [0.0, -wb, zb], [-tb, -wb * 0.28, zb], [-tb * 0.55, 0.0, zb], [-tb, wb * 0.28, zb],
            ])
        ring_v = np.array(ring_v, float)
        sb.add(ring_v.reshape(-1, 3), grid_faces(len(z_b), 8, True)[:, ::-1], m=0)
        for sx in (-1.0, 1.0):
            sb.box((sx * 0.0046 - 0.0014, -0.0048, 0.09), (sx * 0.0046 + 0.0014, 0.0048, 0.58), m=4)
        qg = np.linspace(-0.12, 0.12, 13)
        q_pts = np.stack([0.0 * qg, qg, 0.032 + 0.020 * (qg / 0.12) ** 2], -1)
        sb.tube(q_pts, 0.015 * (1.0 + 0.35 * np.exp(-(qg / 0.03) ** 2)), sides=8, m=2, cap=True)
        sb.lathe([(0.016, -0.14), (0.018, -0.06), (0.017, 0.025)], sides=10, m=3)
        sb.lathe([(0.012, -0.14), (0.026, -0.165), (0.022, -0.19), (0.006, -0.205)], sides=8, m=2)
        sb.lathe([(0.044, -0.34), (0.040, -0.16), (0.036, -0.09)], sides=10, m=1, c=(-0.012, -0.018))
        sb.lathe([(0.046, -0.18), (0.048, -0.15), (0.042, -0.13)], sides=10, m=2, c=(-0.012, -0.018))
        for fz in (-0.012, -0.036, -0.060, -0.084):
            fa = np.linspace(-0.4, 3.7, 9)
            fpts = np.stack([0.026 * np.cos(fa), 0.026 * np.sin(fa), np.full_like(fa, fz)], -1)
            sb.tube(fpts, 0.0105, sides=6, m=1, cap=True)
        self.sword_o = obj(sb.mesh('adventurer_sword', (m_steel, m_iron, m_bronze, m_leather, m_rune), smooth=True),
                           'adventurer_sword', blur=True)

        # 2. Crisp Medieval Wrought-Iron Lantern (taller Gothic cap + bold iron cage ribs + controlled inner candle flame!)
        lb = Build()
        lb.lathe([(0.012, 0.035), (0.025, 0.01), (0.055, -0.02), (0.088, -0.055), (0.082, -0.068)], sides=8, m=1)
        lb.lathe([(0.078, -0.225), (0.086, -0.242), (0.052, -0.265)], sides=8, m=1)
        # 6 bold wrought-iron vertical cage bars + middle cross-band so iron silhouette reads super crisply!
        for k in range(6):
            a = k * math.pi / 3.0
            rx, ry = 0.072 * math.cos(a), 0.072 * math.sin(a)
            lb.tube([[rx, ry, -0.055], [rx, ry, -0.230]], [0.0085, 0.0085], sides=6, m=1)
        ring_a = np.linspace(0.0, 2.0 * np.pi, 17)
        lb.tube(np.stack([0.073 * np.cos(ring_a), 0.073 * np.sin(ring_a), np.full_like(ring_a, -0.14)], -1), 0.006, sides=6, m=2)
        # Compact flame inside lantern (doesn't blow out the iron cage!)
        lb.lathe([(0.008, -0.205), (0.020, -0.170), (0.016, -0.132), (0.003, -0.100)], sides=10, m=5)
        self.lantern_o = obj(lb.mesh('adventurer_lantern', (m_steel, m_iron, m_bronze, m_leather, m_rune, m_fire), smooth=True),
                             'adventurer_lantern', blur=True)

        ab = Build()
        ab.lathe([(0.042, -0.32), (0.036, -0.10), (0.032, -0.02)], sides=10, m=3)
        ab.lathe([(0.044, -0.20), (0.046, -0.12), (0.040, -0.08)], sides=10, m=1)
        self.larm_o = obj(ab.mesh('adventurer_larm', (m_steel, m_iron, m_bronze, m_leather), smooth=True),
                          'adventurer_larm', blur=True)

        Ll = bpy.data.lights.new('hero_lantern_light', 'POINT')
        Ll.energy, Ll.color, Ll.shadow_soft_size = 24.0, (1.0, 0.56, 0.18), 0.10
        self.lantern_light = obj(Ll, 'hero_lantern_light')
        self.parts = [self.sword_o, self.lantern_o, self.larm_o]

    def set(self, eye, R_cam, stride_ph, move_en, guard, inspect, sprint, swing, l_energy):
        right = R_cam[:, 0]
        up = R_cam[:, 1]
        fwd = -R_cam[:, 2]
        M_cam = Matrix(np.column_stack([right, fwd, up])).to_4x4()

        # Heroic RPG combat-ready sword stance: ALWAYS visibly framed on right third!
        bob_r = 0.014 * math.sin(math.pi * stride_ph) * min(move_en, 1.2)
        bob_u = -0.015 * abs(math.cos(math.pi * stride_ph)) * min(move_en, 1.2)
        sw_local = (
            right * (0.24 - 0.09 * guard - 0.05 * inspect + bob_r)
            + fwd * (0.48 + 0.03 * inspect - 0.04 * guard)
            + up * (-0.19 + 0.09 * guard + 0.05 * inspect + 0.02 * sprint + bob_u)
        )
        sw_rot = Euler((
            math.radians(-16.0 + 14.0 * guard - 10.0 * inspect - 6.0 * sprint),
            math.radians(24.0 - 44.0 * guard - 14.0 * inspect),
            math.radians(-32.0 + 34.0 * guard + 18.0 * inspect),
        ), 'XYZ').to_matrix().to_4x4()
        self.sword_o.matrix_world = Matrix.Translation(eye + sw_local) @ M_cam @ sw_rot

        # Crisp left-hand wrought-iron lantern held slightly further out & lower-left
        la_local = (
            right * (-0.33 - 0.02 * guard - bob_r * 0.7)
            + fwd * (0.56 + 0.03 * (1.0 - sprint))
            + up * (-0.14 + 0.03 * (1.0 - guard) - bob_u * 0.6)
        )
        lan_world = eye + la_local
        pend = Matrix.Rotation(float(swing), 4, 'Y') @ Matrix.Rotation(float(swing) * 0.5, 4, 'X')
        self.lantern_o.matrix_world = Matrix.Translation(lan_world) @ pend
        self.lantern_light.location = Vector(lan_world) + Vector((0.0, 0.0, -0.15))
        self.lantern_light.data.energy = float(l_energy)

        larm_rot = Euler((math.radians(-68.0), math.radians(-18.0), math.radians(15.0)), 'XYZ').to_matrix().to_4x4()
        self.larm_o.matrix_world = Matrix.Translation(lan_world + right * -0.02 - fwd * 0.04 + up * 0.02) @ M_cam @ larm_rot


# ------------------------------------------------------------------ Film controller for render_engine.py
class Film:
    def __init__(self, build_dir, spp=24, scale=1.0):
        self.tr = dict(np.load(os.path.join(build_dir, 'track.npz')))
        self.fps = int(self.tr['fps'])
        self.nf = len(self.tr['eye'])
        self.mist_depth = float(self.tr['mist_depth'])
        w, h = int(round(1920 * scale)), int(round(1080 * scale))
        self.sc, self.backend = reset(spp=spp, w=w, h=h, fps=self.fps, nf=self.nf, shutter=0.32)

        sky(az_deg=float(self.tr['sun_az']), el_deg=float(self.tr['sun_el']),
            sun_energy=10.5, sky_strength=0.26, sun_color=(1.0, 0.78, 0.50),
            haze=1.8, clouds=0.55, mist_depth=self.mist_depth)
        self.cam = camera(lens=float(self.tr['lens']), fisheye=bool(int(self.tr['fisheye'])))

        # Build PBR materials
        m_stone = stone_mat('castle_stone', moss=0.42, wet=0.35)
        m_steel = forged_steel_mat()
        m_iron = dark_iron_mat()
        m_bronze = antique_bronze_mat()
        m_leather = leather_mat()
        self.m_rune = rune_glow_mat('rune_glow', strength=2.5)
        m_fire = fire_mat('fire_flame', strength=9.5)
        m_banner = banner_mat()
        m_obs = obsidian_mat()
        m_mtn = mountain_mat()
        m_pine = pine_mat()
        m_wyv = wyvern_mat()

        # Build MMORPG World + Hero
        _, self.fire_lights = build_dungeon_and_bridge(m_stone, m_iron, m_fire, m_banner, self.m_rune)
        _, self.way_rings, self.way_light = build_waystone(m_obs, self.m_rune)
        build_citadel_and_valley(m_stone, m_fire, m_mtn, m_pine, m_iron)
        self.wyvern = Wyvern(m_wyv)
        self.hero = AdventurerRig(m_steel, m_iron, m_bronze, m_leather, self.m_rune, m_fire)

        self.hero_names = {o.name for o in self.hero.parts}
        self.world_objs = [o for o in self.sc.objects if o.name not in self.hero_names and o.type == 'MESH']

        f3 = (np.arange(self.nf)[:, None] + np.array([-0.20, 0.0, 0.20])).ravel()
        drive(self.cam, f3, self.tr['eye'].reshape(-1, 3), self.tr['quat'].reshape(-1, 4))

    def plan_spp(self, i):
        return 20 if self.backend == 'CPU' else 64

    def set(self, i):
        self.sc.frame_set(int(i))
        tr = self.tr
        t = i / float(self.fps)
        self.cam.data.dof.focus_distance = float(tr['foc'][i, 1])
        self.cam.data.dof.aperture_fstop = float(tr['fst'][i, 1])

        self.hero.set(
            tr['eye'][i, 1], tr['R'][i, 1],
            float(tr['stride_ph'][i, 1]), float(tr['move_en'][i, 1]),
            float(tr['guard'][i, 1]), float(tr['inspect'][i, 1]),
            float(tr['sprint'][i, 1]), float(tr['lantern_swing'][i, 1]),
            float(tr['lantern_energy'][i, 1]),
        )
        # Animate arcane rune emission surge & waystone rings
        rp = float(tr['rune_power'][i, 1])
        bsdf = self.m_rune.node_tree.nodes.get('rune_bsdf')
        if bsdf:
            bsdf.inputs['Emission Strength'].default_value = rp
        self.way_light.data.energy = 45.0 + 38.0 * rp
        for k, ro in enumerate(self.way_rings):
            s = 1.0 if k == 0 else -1.0
            ro.rotation_euler = (0.45 * math.sin(t * 1.4 + k), 0.35 * math.cos(t * 1.1 + k), s * t * (1.2 + 0.4 * k))

        # Flicker bridge braziers organically
        for k, (lo, base_e) in enumerate(self.fire_lights):
            lo.data.energy = base_e * (0.85 + 0.18 * math.sin(13.0 * t + k * 2.1) + 0.10 * math.cos(29.0 * t + k * 3.7))

        # Position soaring Wyvern
        self.wyvern.set(tr['wyvern_pos'][i, 1], float(tr['wyvern_wing'][i, 1]))
        self.sc.cycles.seed = int(i) * 7 + 1

    def set_layer(self, layer):
        is_hero = (layer == 'b')
        for o in self.hero.parts:
            o.visible_camera = is_hero
        for o in self.world_objs:
            o.visible_camera = not is_hero
        self.sc.render.film_transparent = is_hero
