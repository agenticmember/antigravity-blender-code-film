"""Antigravity Procedural Cinema Core (Blender 4.0 - 5.1+ portable).

Combines the procedural NumPy mesh/noise/shader/instancing patterns of Squirrel View
and Logan View with universal GPU+CPU auto-detection and Blender 4.x/5.x shims.
Zero external assets required.
"""
import math
import os
import bpy
import numpy as np
from mathutils import Matrix, Vector


# ------------------------------------------------------------------ maths & curves
def ss(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / max(b - a, 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def mj(x):
    """Minimum-jerk quintic ease (natural biological saccades & reaches)."""
    x = np.clip(np.asarray(x, float), 0.0, 1.0)
    return x ** 3 * (10.0 - 15.0 * x + 6.0 * x * x)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def perp(v, n):
    return unit(v - n * (v * n).sum(-1, keepdims=True))


def rot_axis(axis, angle):
    x, y, z = unit(np.asarray(axis, float))
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    return np.array([
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ])


def euler_from(X, Z):
    """XYZ Euler angles for frames with x-axis X and z-axis ~Z (n x 3)."""
    X = unit(X)
    Y = unit(np.cross(Z, X))
    Zz = np.cross(X, Y)
    return np.stack([
        np.arctan2(Y[:, 2], Zz[:, 2]),
        -np.arcsin(np.clip(X[:, 2], -1.0, 1.0)),
        np.arctan2(X[:, 1], X[:, 0]),
    ], axis=1)


def _hash2(ix, iy, seed):
    n = (ix.astype(np.int64) * 374761393 + iy.astype(np.int64) * 668265263 + int(seed) * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def vnoise(x, y, seed=0):
    """Smooth quintic value noise in [-1, 1] over arbitrary NumPy arrays."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ix, iy = np.floor(x), np.floor(y)
    fx, fy = x - ix, y - iy
    u = fx ** 3 * (fx * (fx * 6.0 - 15.0) + 10.0)
    v = fy ** 3 * (fy * (fy * 6.0 - 15.0) + 10.0)
    a, b = _hash2(ix, iy, seed), _hash2(ix + 1, iy, seed)
    c, d = _hash2(ix, iy + 1, seed), _hash2(ix + 1, iy + 1, seed)
    return ((a * (1.0 - u) + b * u) * (1.0 - v) + (c * (1.0 - u) + d * u) * v) * 2.0 - 1.0


def fbm(x, y, seed=0, octaves=5, ridged=False):
    s, amp, norm = 0.0, 1.0, 0.0
    for o in range(octaves):
        n = vnoise(x * (2 ** o) + 17.3 * o, y * (2 ** o) - 9.1 * o, seed + o)
        s = s + amp * ((1.0 - 2.0 * np.abs(n)) if ridged else n)
        norm += amp
        amp *= 0.5
    return s / norm


# ------------------------------------------------------------------ geometry & meshes
def grid_faces(n, m, wrap=False):
    i, j = np.meshgrid(np.arange(n - 1), np.arange(m if wrap else m - 1), indexing='ij')
    k = (j + 1) % m
    return np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + k, i * m + k], axis=-1).reshape(-1, 4)


def parallel_frames(P, up=(0.0, 0.0, 1.0)):
    """Parallel-transport Bishop frames along a 3D polyline (zero twist flips)."""
    P = np.asarray(P, float)
    T = unit(np.gradient(P, axis=0))
    N = np.zeros_like(P)
    u = np.array(up, float)
    if abs(float(T[0] @ u)) > 0.95:
        u = np.array([1.0, 0.0, 0.0])
    N[0] = unit(u - T[0] * (T[0] @ u))
    for i in range(1, len(P)):
        v = N[i - 1] - T[i] * (N[i - 1] @ T[i])
        N[i] = v / (np.linalg.norm(v) + 1e-12)
    return T, N, np.cross(T, N)


def mesh(name, v, faces, mats=(), attrs=None, uv=None, mat_index=None, seam=False, smooth=True):
    """Build a Blender mesh directly from NumPy arrays with optional UV seam repair."""
    if isinstance(faces, list) and len(faces) and np.ndim(faces[0]) == 2:
        face_list = [np.asarray(f, np.int32) for f in faces if len(f)]
    else:
        face_list = [np.asarray(faces, np.int32)]
    me = bpy.data.meshes.new(name)
    v = np.asarray(v, np.float32)
    me.vertices.add(len(v))
    me.vertices.foreach_set('co', v.ravel())
    loops = np.concatenate([f.ravel() for f in face_list])
    sizes = np.concatenate([np.full(len(f), f.shape[1], np.int32) for f in face_list])
    me.loops.add(len(loops))
    me.loops.foreach_set('vertex_index', loops)
    me.polygons.add(len(sizes))
    me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32))
    me.polygons.foreach_set('loop_total', sizes)
    me.polygons.foreach_set('use_smooth', np.full(len(sizes), bool(smooth), bool))
    if mat_index is not None:
        me.polygons.foreach_set('material_index', np.asarray(mat_index, np.int32))
    if uv is not None:
        uv_arr = np.asarray(uv, np.float32)
        if seam and len(face_list) == 1:
            f0 = face_list[0]
            q = uv_arr[f0].copy()
            rg = q[..., 0].max(1) - q[..., 0].min(1)
            bad = rg > 0.5
            per = np.where(rg > 1.0, 2.0, 1.0)
            lo = (q[..., 0].max(1, keepdims=True) - q[..., 0]) > 0.5
            q[..., 0] += (lo & bad[:, None]) * per[:, None]
            me.uv_layers.new(name='UVMap').uv.foreach_set('vector', q.reshape(-1))
        else:
            me.uv_layers.new(name='UVMap').uv.foreach_set('vector', uv_arr[loops].ravel())
    for k, a in (attrs or {}).items():
        a = np.asarray(a, np.float32)
        dtype = 'FLOAT' if a.ndim == 1 else 'FLOAT_VECTOR'
        at = me.attributes.new(k, dtype, 'POINT')
        at.data.foreach_set('value' if a.ndim == 1 else 'vector', a.ravel())
    if isinstance(mats, bpy.types.Material):
        mats = (mats,)
    for m in mats:
        if m is not None:
            me.materials.append(m)
    me.update()
    return me


def obj(me, name=None, M=None, blur=False, coll=None):
    o = bpy.data.objects.new(name or me.name, me)
    (coll or bpy.context.scene.collection).objects.link(o)
    if M is not None:
        o.matrix_world = Matrix(M)
    if hasattr(o, 'cycles'):
        o.cycles.use_motion_blur = bool(blur)
    return o


def upd_mesh(o, V, vel=None):
    me = o.data
    me.vertices.foreach_set('co', np.asarray(V, np.float32).ravel())
    if vel is not None:
        a = me.attributes.get('velocity') or me.attributes.new('velocity', 'FLOAT_VECTOR', 'POINT')
        a.data.foreach_set('vector', np.asarray(vel, np.float32).ravel())
    me.update()


def curves_obj(name, n, k, rad, attrs, mat):
    """Create procedural hair/fur curves object for Cycles RIBBONS rendering."""
    cu = bpy.data.hair_curves.new(name)
    cu.add_curves([int(k)] * int(n))
    a = cu.attributes.get('radius') or cu.attributes.new('radius', 'FLOAT', 'POINT')
    a.data.foreach_set('value', np.asarray(rad, np.float32).ravel())
    for q, v in (attrs or {}).items():
        b = cu.attributes.new(q, 'FLOAT', 'CURVE')
        b.data.foreach_set('value', np.asarray(v, np.float32))
    if mat is not None:
        cu.materials.append(mat)
    o = bpy.data.objects.new(name, cu)
    bpy.context.scene.collection.objects.link(o)
    return o


def upd_curves(o, P):
    cu = o.data
    cu.attributes['position'].data.foreach_set('vector', np.asarray(P, np.float32).ravel())
    cu.update_tag()
    o.update_tag()


class Build:
    """Fast NumPy batch mesh builder (boxes, lathes, parallel-transport tubes)."""
    BOX = np.array([[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]])

    def __init__(self):
        self.v, self.f4, self.f3, self.m4, self.m3, self.n = [], [], [], [], [], 0

    def add(self, v, f, m=0):
        v, f = np.asarray(v, float), np.asarray(f, np.int32)
        (self.f4 if f.shape[1] == 4 else self.f3).append(f + self.n)
        (self.m4 if f.shape[1] == 4 else self.m3).append(np.full(len(f), int(m), np.int32))
        self.v.append(v)
        self.n += len(v)

    def box(self, lo, hi, m=0):
        self.boxes(np.array([lo], float), np.array([hi], float), m)

    def boxes(self, lo, hi, m=0):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        q = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
        v = lo[:, None] + (hi - lo)[:, None] * q[None]
        self.add(v.reshape(-1, 3), (self.BOX[None] + 8 * np.arange(len(lo))[:, None, None]).reshape(-1, 4), m)

    def lathe(self, prof, sides=16, m=0, c=(0.0, 0.0), square=False, start=0.0):
        prof = np.asarray(prof, float)
        n = 4 if square else int(sides)
        a = np.arange(n) / n * 2.0 * np.pi + (np.pi / 4.0 if square else start)
        r = prof[:, 0] * (math.sqrt(2.0) if square else 1.0)
        v = np.stack([c[0] + r[:, None] * np.cos(a), c[1] + r[:, None] * np.sin(a), np.repeat(prof[:, 1:2], n, 1)], -1)
        self.add(v.reshape(-1, 3), grid_faces(len(prof), n, True)[:, ::-1], m)

    def tube(self, P, r, sides=8, m=0, cap=False):
        P = np.asarray(P, float)
        r = np.broadcast_to(np.asarray(r, float), len(P)).copy()
        if cap:
            e0, e1 = unit(P[0] - P[1]), unit(P[-1] - P[-2])
            P = np.concatenate([[P[0] + e0 * r[0] * 0.6, P[0] + e0 * r[0] * 0.45], P, [P[-1] + e1 * r[-1] * 0.45, P[-1] + e1 * r[-1] * 0.6]])
            r = np.concatenate([[1e-4, r[0] * 0.7], r, [r[-1] * 0.7, 1e-4]])
        _, N, B = parallel_frames(P)
        a = np.arange(sides) / sides * 2.0 * np.pi
        v = P[:, None] + r[:, None, None] * (N[:, None] * np.cos(a)[None, :, None] + B[:, None] * np.sin(a)[None, :, None])
        self.add(v.reshape(-1, 3), grid_faces(len(P), sides, True)[:, ::-1], m)

    def arrays(self):
        return np.concatenate(self.v), [np.concatenate(q) for q in (self.f4, self.f3) if q], np.concatenate(self.m4 + self.m3)

    def mesh(self, name, mats, smooth=True):
        v, f, m = self.arrays()
        return mesh(name, v, f, mats, mat_index=m, smooth=smooth)


# ------------------------------------------------------------------ geometry nodes instancing
_scatter_group = None


def _get_scatter_tree():
    global _scatter_group
    if _scatter_group is not None and _scatter_group.name in bpy.data.node_groups:
        return _scatter_group
    g = bpy.data.node_groups.new('ag_scatter', 'GeometryNodeTree')
    g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry')
    g.interface.new_socket('Set', in_out='INPUT', socket_type='NodeSocketCollection')
    g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
    n, l = g.nodes, g.links
    gi, go = n.new('NodeGroupInput'), n.new('NodeGroupOutput')
    ci = n.new('GeometryNodeCollectionInfo')
    ci.inputs['Separate Children'].default_value = True
    ci.inputs['Reset Children'].default_value = True
    ip = n.new('GeometryNodeInstanceOnPoints')
    ip.inputs['Pick Instance'].default_value = True

    def attr(name, ty):
        a = n.new('GeometryNodeInputNamedAttribute')
        a.data_type = ty
        a.inputs['Name'].default_value = name
        return a.outputs[0]

    l.new(gi.outputs[0], ip.inputs['Points'])
    l.new(gi.outputs[1], ci.inputs['Collection'])
    l.new(ci.outputs[0], ip.inputs['Instance'])
    l.new(attr('idx', 'INT'), ip.inputs['Instance Index'])
    try:
        er = n.new('FunctionNodeEulerToRotation')
        l.new(attr('rot', 'FLOAT_VECTOR'), er.inputs[0])
        l.new(er.outputs[0], ip.inputs['Rotation'])
    except RuntimeError:
        l.new(attr('rot', 'FLOAT_VECTOR'), ip.inputs['Rotation'])
    l.new(attr('scl', 'FLOAT_VECTOR'), ip.inputs['Scale'])
    l.new(ip.outputs[0], go.inputs[0])
    _scatter_group = g
    return g


def scatter(name, meshes, pos, rotz=None, scale=1.0, idx=None, euler=None):
    """Instance meshes[idx] on points using Geometry Nodes (thousands of copies at O(1) memory)."""
    pos = np.asarray(pos, np.float32)
    n = len(pos)
    if not n:
        return None
    col = bpy.data.collections.new(name + '_set')
    for i, me in enumerate(meshes):
        col.objects.link(bpy.data.objects.new(f'{name}_{i:04d}', me))
    e = np.zeros((n, 3), np.float32) if euler is None else np.asarray(euler, np.float32).copy()
    if rotz is not None:
        e[:, 2] = rotz
    if np.ndim(scale) == 0:
        s = np.full((n, 3), float(scale), np.float32)
    elif np.ndim(scale) == 1:
        s = np.repeat(np.asarray(scale, np.float32)[:, None], 3, axis=1)
    else:
        s = np.asarray(scale, np.float32)
    me = bpy.data.meshes.new(name + '_pts')
    me.vertices.add(n)
    me.vertices.foreach_set('co', pos.ravel())
    me.attributes.new('rot', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.ascontiguousarray(e, np.float32).ravel())
    me.attributes.new('scl', 'FLOAT_VECTOR', 'POINT').data.foreach_set('vector', np.ascontiguousarray(s, np.float32).ravel())
    me.attributes.new('idx', 'INT', 'POINT').data.foreach_set('value', np.asarray(np.zeros(n) if idx is None else idx, np.int32))
    me.update()
    o = obj(me, name)
    mod = o.modifiers.new('scatter', 'NODES')
    mod.node_group = _get_scatter_tree()
    set_id = [s_ for s_ in mod.node_group.interface.items_tree if s_.name == 'Set'][0].identifier
    mod[set_id] = col
    return o


# ------------------------------------------------------------------ fluent shader builder
class NT:
    def __init__(self, tree, clear=True):
        self.t = tree
        if clear:
            tree.nodes.clear()

    def put(self, sock, v):
        if isinstance(v, bpy.types.Node):
            v = v.outputs[0]
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, sock)
        elif sock.type == 'RGBA' and len(v) == 3:
            sock.default_value = (*v, 1.0)
        else:
            sock.default_value = v

    def n(self, kind, ins=None, **props):
        d = self.t.nodes.new(kind)
        for k, v in props.items():
            setattr(d, k, v)
        for k, v in (ins or {}).items():
            self.put(d.inputs[k], v)
        return d

    def m(self, op, a, b=0.0, c=0.0, clamp=False):
        return self.n('ShaderNodeMath', {0: a, 1: b, 2: c}, operation=op, use_clamp=bool(clamp)).outputs[0]

    def vm(self, op, a, b=(0.0, 0.0, 0.0)):
        d = self.n('ShaderNodeVectorMath', {0: a, 1: b}, operation=op)
        return d.outputs['Value' if op in ('DOT_PRODUCT', 'LENGTH', 'DISTANCE') else 'Vector']

    def mix(self, f, a, b, blend='MIX'):
        d = self.t.nodes.new('ShaderNodeMix')
        d.data_type, d.blend_type = 'RGBA', blend
        self.put(d.inputs[0], f)
        self.put(d.inputs[6], a)
        self.put(d.inputs[7], b)
        return d.outputs[2]

    def ramp(self, v, stops, interp='LINEAR'):
        d = self.n('ShaderNodeValToRGB', {0: v})
        e = d.color_ramp
        e.interpolation = interp
        while len(e.elements) < len(stops):
            e.elements.new(0.5)
        for q, (p, c) in zip(e.elements, stops):
            q.position = p
            q.color = (*c, 1.0) if len(c) == 3 else c
        return d.outputs[0]

    def rng(self, v, a, b, c=0.0, d=1.0, smooth=True):
        return self.n('ShaderNodeMapRange', {0: v, 1: a, 2: b, 3: c, 4: d}, interpolation_type='SMOOTHSTEP' if smooth else 'LINEAR').outputs[0]

    def attr(self, k, vec=False):
        return self.n('ShaderNodeAttribute', attribute_name=k).outputs['Vector' if vec else 'Fac']

    def img(self, filepath, uv, cs='sRGB', interp='Linear', ext='REPEAT'):
        name = os.path.basename(filepath)
        im = bpy.data.images.get(name) or bpy.data.images.load(filepath)
        im.colorspace_settings.name = cs
        return self.n('ShaderNodeTexImage', {0: uv}, image=im, interpolation=interp, extension=ext).outputs[0]

    def noise(self, v, scale, detail=3.0, rough=0.55, dist=0.0, dim='3D'):
        return self.n('ShaderNodeTexNoise', {'Vector': v, 'Scale': scale, 'Detail': detail, 'Roughness': rough, 'Distortion': dist}, noise_dimensions=dim).outputs[0]

    def hsv(self, c, h=0.5, s=1.0, v=1.0):
        return self.n('ShaderNodeHueSaturation', {'Hue': h, 'Saturation': s, 'Value': v, 'Color': c}).outputs[0]

    def xyz(self, v):
        return self.n('ShaderNodeSeparateXYZ', {0: v}).outputs

    def vec(self, x, y, z=0.0):
        return self.n('ShaderNodeCombineXYZ', {0: x, 1: y, 2: z}).outputs[0]

    def bump(self, h, dist, strength=1.0, normal=None):
        i = {'Height': h, 'Distance': dist, 'Strength': strength}
        if normal is not None:
            i['Normal'] = normal
        return self.n('ShaderNodeBump', i).outputs[0]

    def principled(self, color, rough=0.75, normal=None, **kw):
        i = {'Base Color': color, 'Roughness': rough}
        if normal is not None:
            i['Normal'] = normal
        i.update({k.replace('_', ' '): v for k, v in kw.items()})
        return self.n('ShaderNodeBsdfPrincipled', i).outputs[0]

    def out(self, shader, **kw):
        return self.n('ShaderNodeOutputMaterial', {0: shader, **kw})

    @property
    def pos(self):
        return self.n('ShaderNodeNewGeometry').outputs['Position']

    @property
    def local(self):
        return self.n('ShaderNodeTexCoord').outputs['Object']

    @property
    def uv(self):
        return self.n('ShaderNodeUVMap').outputs[0]

    @property
    def rand(self):
        return self.n('ShaderNodeObjectInfo').outputs['Random']


def material(name):
    m = bpy.data.materials.get(name)
    if m:
        return m, None
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, NT(m.node_tree)


# ------------------------------------------------------------------ animation (Blender 4.x & 5.x)
def qcont(q):
    """Keep consecutive quaternions on the same hemisphere (prevents 360-deg flips)."""
    q = np.asarray(q, float).copy()
    s = np.sign((q[1:] * q[:-1]).sum(axis=1))
    s[s == 0] = 1.0
    q[1:] *= np.cumprod(s)[:, None]
    return q


def animate(o, path, frames, vals):
    """Bulk linear f-curve writer compatible with both Blender 4.x and 5.x layered actions."""
    ad = o.animation_data or o.animation_data_create()
    if not ad.action:
        act = bpy.data.actions.new(o.name)
        ad.action = act
        if hasattr(act, 'slots'):
            slot = act.slots.new(id_type='OBJECT', name=o.name)
            ad.action_slot = slot
    vals = np.asarray(vals, float).reshape(len(frames), -1)
    if hasattr(ad.action, 'slots'):
        from bpy_extras import anim_utils
        cb = anim_utils.action_ensure_channelbag_for_slot(ad.action, ad.action_slot)
        fcurves = cb.fcurves
    else:
        fcurves = ad.action.fcurves
    for k in range(vals.shape[1]):
        fc = fcurves.new(path, index=k)
        fc.keyframe_points.add(len(frames))
        fc.keyframe_points.foreach_set('co', np.stack([frames, vals[:, k]], 1).ravel())
        fc.keyframe_points.foreach_set('interpolation', np.full(len(frames), 1, np.int32))
        fc.extrapolation = 'CONSTANT'
        fc.update()


def drive(o, frames, loc=None, quat=None, scale=None):
    o.rotation_mode = 'QUATERNION'
    if loc is not None:
        animate(o, 'location', frames, loc)
    if quat is not None:
        animate(o, 'rotation_quaternion', frames, qcont(quat))
    if scale is not None:
        animate(o, 'scale', frames, scale)


# ------------------------------------------------------------------ scene, device, camera, sky
def reset(spp=32, w=1920, h=1080, fps=30, nf=900, shutter=0.35, denoise=True):
    """Reset to empty scene and pick best available GPU backend, falling back safely to CPU."""
    global _scatter_group
    _scatter_group = None
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if 'cycles' not in bpy.context.preferences.addons:
        bpy.ops.preferences.addon_enable(module='cycles')
    p = bpy.context.preferences.addons['cycles'].preferences

    picked = 'CPU'
    for kind in ('OPTIX', 'CUDA', 'METAL', 'HIP', 'ONEAPI'):
        try:
            p.compute_device_type = kind
            p.get_devices()
        except Exception:
            continue
        if any(d.type == kind for d in p.devices):
            for d in p.devices:
                d.use = (d.type == kind)
            picked = kind
            break

    sc = bpy.context.scene
    r, c = sc.render, sc.cycles
    r.engine = 'CYCLES'
    if picked == 'CPU':
        c.device = 'CPU'
        c.denoising_use_gpu = False
    else:
        c.device = 'GPU'
        c.denoising_use_gpu = True

    c.samples = int(spp)
    c.use_adaptive_sampling = False
    c.use_denoising = bool(denoise)
    if c.use_denoising:
        try:
            c.denoiser = 'OPENIMAGEDENOISE'
            c.denoising_input_passes = 'RGB_ALBEDO_NORMAL'
        except TypeError:
            c.use_denoising = False
            print('@@ Note: Blender build has no OIDN denoiser; relying on post_fx temporal denoising', flush=True)
    c.max_bounces = 7
    c.diffuse_bounces = 3
    c.glossy_bounces = 2
    c.transmission_bounces = 4
    c.transparent_max_bounces = 8
    c.volume_bounces = 0
    c.caustics_reflective = False
    c.caustics_refractive = False
    c.sample_clamp_indirect = 6.0
    c.blur_glossy = 0.5
    if hasattr(c, 'use_light_tree'):
        c.use_light_tree = False

    r.resolution_x, r.resolution_y, r.resolution_percentage = int(w), int(h), 100
    r.use_persistent_data = True
    r.use_motion_blur = True
    r.motion_blur_shutter = float(shutter)
    if hasattr(r, 'motion_blur_position'):
        r.motion_blur_position = 'CENTER'
    elif hasattr(c, 'motion_blur_position'):
        c.motion_blur_position = 'CENTER'
    r.fps = int(fps)
    sc.frame_start, sc.frame_end = 0, int(nf) - 1
    print(f'@@ Cycles backend: {picked} ({w}x{h} @ {spp} spp)', flush=True)
    return sc, picked


def set_multilayer_exr(sc, mist_depth=250.0, alpha=False):
    vl = sc.view_layers[0]
    vl.use_pass_z = False
    vl.use_pass_mist = True
    if sc.world:
        m = sc.world.mist_settings
        m.start, m.depth, m.falloff = 0.0, float(mist_depth), 'LINEAR'
    f = sc.render.image_settings
    if hasattr(f, 'media_type'):
        f.media_type = 'MULTI_LAYER_IMAGE'
    f.file_format = 'OPEN_EXR_MULTILAYER'
    f.color_depth = '16'
    f.exr_codec = 'DWAA'
    f.color_mode = 'RGBA' if alpha else 'RGB'
    sc.render.use_file_extension = False


def camera(lens=21.0, fisheye=True, clip_start=0.004, clip_end=20000.0, use_dof=True):
    """Create cinema or equisolid fisheye camera (lens=21mm ~= 100deg, 18.5mm ~= 116deg)."""
    c = bpy.data.cameras.new('eye')
    c.sensor_width, c.sensor_height, c.sensor_fit = 36.0, 20.25, 'HORIZONTAL'
    if fisheye:
        c.type = 'PANO'
        c.panorama_type = 'FISHEYE_EQUISOLID'
        c.fisheye_lens = float(lens)
        c.fisheye_fov = math.pi
    else:
        c.type = 'PERSP'
        c.lens = float(lens)
    c.clip_start, c.clip_end = float(clip_start), float(clip_end)
    c.dof.use_dof = bool(use_dof)
    o = obj(c, 'eye', blur=True)
    o.rotation_mode = 'QUATERNION'
    bpy.context.scene.camera = o
    return o


def sun_vec(az_deg, el_deg):
    az, el = math.radians(az_deg), math.radians(el_deg)
    return np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])


def sky(az_deg=150.0, el_deg=18.0, sun_energy=8.5, sky_strength=0.22,
        sun_color=(1.0, 0.86, 0.66), haze=1.4, clouds=0.45, mist_depth=250.0):
    """Physical sky + matching directional sun lamp (Blender 4.x NISHITA & 5.1 MULTIPLE_SCATTERING)."""
    sc = bpy.context.scene
    az, el = math.radians(az_deg), math.radians(el_deg)
    L = bpy.data.lights.new('sun', 'SUN')
    L.energy, L.angle, L.color = float(sun_energy), 0.0095, sun_color
    sun_obj = obj(L, 'sun')
    sun_obj.rotation_mode = 'QUATERNION'
    sun_obj.rotation_quaternion = Vector(sun_vec(az_deg, el_deg)).to_track_quat('Z', 'Y')

    w = bpy.data.worlds.new('sky')
    sc.world = w
    w.use_nodes = True
    t = NT(w.node_tree)
    s = t.n('ShaderNodeTexSky')
    try:
        s.sky_type = 'MULTIPLE_SCATTERING'
    except TypeError:
        s.sky_type = 'NISHITA'
    s.sun_disc = False
    s.sun_elevation = el
    s.sun_rotation = math.pi / 2.0 - az
    s.altitude = 100.0
    if hasattr(s, 'aerosol_density'):
        s.aerosol_density = float(haze)
    elif hasattr(s, 'dust_density'):
        s.dust_density = float(haze)

    col = s
    if clouds > 0.0:
        d = t.n('ShaderNodeTexCoord').outputs['Generated']
        x, y, z = t.xyz(d)
        zz = t.m('MAXIMUM', z, 0.05)
        q = t.vec(t.m('DIVIDE', x, zz), t.m('MULTIPLY', t.m('DIVIDE', y, zz), 2.0), 1.5)
        c_mask = t.rng(t.noise(q, 0.9, 6.0, 0.6, 0.7), 0.50, 0.80, 0.0, float(clouds))
        c_mask = t.m('MULTIPLY', c_mask, t.rng(z, 0.02, 0.18))
        col = t.mix(c_mask, s, (6.5, 6.5, 6.8, 1.0))

    t.n('ShaderNodeOutputWorld', {0: t.n('ShaderNodeBackground', {0: col, 1: float(sky_strength)})})
    w.cycles.sampling_method = 'MANUAL'
    w.cycles.sample_map_resolution = 512
    w.mist_settings.start, w.mist_settings.depth, w.mist_settings.falloff = 0.0, float(mist_depth), 'LINEAR'
    return sun_obj, s
