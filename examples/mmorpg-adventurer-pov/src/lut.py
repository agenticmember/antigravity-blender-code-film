"""Export Blender's AgX tone-mapping 3D LUT to .npz for fast out-of-Blender finishing.

Automatically falls back to a high-accuracy analytical AgX inset/sigmoid LUT if
PyOpenColorIO is unavailable in the local Blender Python build.
"""
import os
import sys
import numpy as np


def analytical_agx(rgb):
    """Troy Sobotka / Blender AgX inset + sigmoid approximation (linear -> sRGB 0..1)."""
    rgb = np.maximum(rgb, 0.0)
    # AgX inset matrix (desaturates intense primaries toward white like real film)
    M_in = np.array([
        [0.842479062253094, 0.0784335999999992, 0.0792237451477643],
        [0.0423282422610123, 0.878468636469772, 0.0791661274605434],
        [0.0423756549057051, 0.0784336, 0.879142973793104],
    ], dtype=np.float32)
    M_out = np.array([
        [1.19687900512017, -0.0528968517574562, -0.0529716355144438],
        [-0.0980208811401368, 1.15190312990417, -0.0980434501171241],
        [-0.0990297440797205, -0.0989611768448433, 1.15107367264116],
    ], dtype=np.float32)
    x = rgb @ M_in.T
    min_ev, max_ev = -12.47393, 4.026069
    x = np.clip((np.log2(np.maximum(x, 1e-10)) - min_ev) / (max_ev - min_ev), 0.0, 1.0)
    # 6th-order polynomial AgX contrast curve
    x2 = x * x
    x4 = x2 * x2
    y = (15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4
         - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232)
    y = np.clip(y @ M_out.T, 0.0, 1.0)
    # Medium-High Contrast punch
    y = np.clip(y ** 1.12, 0.0, 1.0)
    return y.astype(np.float32)


def export_lut(out_path, N=65, lo=-14.0, hi=8.0):
    g = np.linspace(0.0, 1.0, N)
    L = 2.0 ** (lo + (hi - lo) * g)
    L[0] = 0.0
    R, G, B = np.meshgrid(L, L, L, indexing='ij')
    grid = np.stack([R, G, B], -1).astype(np.float32).reshape(-1, 3).copy(order='C')

    res = {}
    used_ocio = False
    try:
        import bpy
        import PyOpenColorIO as OCIO
        cfg_path = os.path.join(bpy.utils.system_resource('DATAFILES'), 'colormanagement', 'config.ocio')
        c = OCIO.Config.CreateFromFile(cfg_path)
        src = c.getRoleColorSpace('scene_linear') if hasattr(c, 'getRoleColorSpace') else 'Linear Rec.709'
        for name, look in (('mhc', 'AgX - Medium High Contrast'), ('base', 'AgX - Base Contrast')):
            vt = OCIO.DisplayViewTransform(src=src, display='sRGB', view='AgX')
            pipe = OCIO.LegacyViewingPipeline()
            pipe.setDisplayViewTransform(vt)
            pipe.setLooksOverrideEnabled(True)
            pipe.setLooksOverride(look)
            proc = pipe.getProcessor(c, c.getCurrentContext())
            cpu = proc.getDefaultCPUProcessor()
            a = grid.copy()
            cpu.applyRGB(a)
            res[name] = a.reshape(N, N, N, 3).astype(np.float32)
        used_ocio = True
        print(f'@@ AgX LUT exported from Blender OCIO ({src}) -> {out_path}', flush=True)
    except Exception as exc:
        print(f'@@ OCIO unavailable ({exc}); generating analytical AgX LUT -> {out_path}', flush=True)
        a = analytical_agx(grid).reshape(N, N, N, 3)
        res['mhc'] = a
        res['base'] = np.clip(a ** (1.0 / 1.12), 0.0, 1.0).astype(np.float32)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, lut=res['mhc'], mhc=res['mhc'], base=res['base'],
                        lo=np.float32(lo), hi=np.float32(hi), ocio=np.int32(int(used_ocio)))


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else sys.argv[1:]
    export_lut(args[0])
