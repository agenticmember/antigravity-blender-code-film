"""Bulletproof Resumable & Chunked Cycles Renderer (Single-Pass & Multi-Pass).

Combines:
- Chunked Blender execution (LOT frames per process, exit status 3 while more remain)
- Atomic .part.exr writes (safe stop & resume anytime)
- Progressive step-0 interleave (every 4th frame first, then fill-in)
- Automatic black-hole / NaN / Inf frame health validation & chunk discard/retry
- Multi-pass hero/world alpha separation (optional, prevents haze halos on close hero)
"""
import os
import sys
import time
import bpy
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bl_core import set_multilayer_exr  # noqa: E402

LOT = int(os.environ.get('RENDER_LOT', '50'))


import subprocess


_EXR_CHECK_SNIPPET = r"""
import sys, numpy as np, OpenEXR
p, thresh, is_alpha = sys.argv[1], float(sys.argv[2]), bool(int(sys.argv[3]))
f = OpenEXR.File(p)
rgb = None
for part in f.parts:
    for cname, ch in part.channels.items():
        full = f"{part.name()}.{cname}"
        if "Combined" in full or "RGBA" in full:
            arr = np.asarray(ch.pixels, np.float32)
            if arr.ndim == 3:
                rgb = arr[..., :3]
                break
    if rgb is not None:
        break
if rgb is None:
    print("no Combined channel"); sys.exit(2)
if not np.isfinite(rgb).all():
    print("non-finite pixels"); sys.exit(2)
if not is_alpha:
    zf = float((rgb.max(-1) <= 0.0).mean())
    if zf > thresh:
        print(f"black_hole={zf:.4f}"); sys.exit(2)
print("ok")
"""


def check_exr_health(path, black_thresh=0.05, is_alpha_pass=False):
    """Validate multilayer EXR out-of-process using $PY OpenEXR (avoids Blender C++ ABI conflicts)."""
    if not os.path.exists(path) or os.path.getsize(path) < 2048:
        return False, 'file missing or too small'
    py_exe = os.environ.get('PY')
    if not py_exe or not os.path.exists(py_exe):
        return True, 'size_ok'
    res = subprocess.run(
        [py_exe, '-c', _EXR_CHECK_SNIPPET, path, str(black_thresh), '1' if is_alpha_pass else '0'],
        capture_output=True, text=True, timeout=15,
    )
    msg = (res.stdout.strip() or res.stderr.strip() or f'rc={res.returncode}')
    return (res.returncode == 0), msg


def parse_frames(arg, nf):
    if arg == 'all':
        return [i for q in ((0,), (2,), (1, 3)) for i in range(nf) if i % 4 in q]
    if '-' in arg:
        span, st = (arg.split('/') + ['1'])[:2]
        lo, hi = map(int, span.split('-'))
        return list(range(lo, min(hi, nf - 1) + 1, int(st)))
    return [int(v) for v in arg.split(',') if v.strip()]


def render_frames(film, build_dir, out_dir, frames_arg='all', spp=0, multipass=False, mist_depth=250.0):
    os.makedirs(out_dir, exist_ok=True)
    tr = film.tr
    nf = len(tr['eye'])
    seq = parse_frames(frames_arg, nf)
    lid = tr['lid'][:, 1] if 'lid' in tr else np.zeros(nf)

    def frame_done(idx):
        return os.path.exists(os.path.join(out_dir, f'ok_{idx:04d}'))

    todo = [i for i in seq if 0 <= i < nf and lid[i] < 0.999 and not frame_done(i)]
    if not todo:
        print('@@ All requested frames already rendered.', flush=True)
        return 0

    t0 = time.time()
    batch = todo[:LOT]
    done_in_batch = []

    for n, i in enumerate(batch, 1):
        t1 = time.time()
        film.set(i)
        frame_spp = int(spp) if int(spp) > 0 else int(film.plan_spp(i))
        sc = film.sc
        sc.cycles.film_exposure = float(2.0 ** float(tr['ev'][i, 1]))

        bt = 0.02 if (sc.cycles.device == 'GPU' and sc.cycles.use_denoising) else 0.55

        if multipass and hasattr(film, 'set_layer'):
            for q in ('w', 'b'):
                film.set_layer(q)
                set_multilayer_exr(sc, mist_depth=mist_depth, alpha=(q == 'b'))
                sc.cycles.samples = max(12, int(frame_spp * (0.75 if q == 'b' else 1.0)))
                p = os.path.join(out_dir, f'{q}_{i:04d}.exr')
                tmp = p + '.part.exr'
                sc.render.filepath = tmp
                bpy.ops.render.render(write_still=True)
                os.replace(tmp, p)
                ok, reason = check_exr_health(p, black_thresh=bt, is_alpha_pass=(q == 'b'))
                if not ok:
                    print(f'@@ CORRUPT frame {i} layer {q}: {reason}; discarding batch of {len(done_in_batch)+1}', flush=True)
                    for j in [*done_in_batch, i]:
                        for rm in (f'w_{j:04d}.exr', f'b_{j:04d}.exr', f'ok_{j:04d}'):
                            rp = os.path.join(out_dir, rm)
                            if os.path.exists(rp):
                                os.remove(rp)
                    return 3
        else:
            set_multilayer_exr(sc, mist_depth=mist_depth, alpha=False)
            sc.cycles.samples = frame_spp
            p = os.path.join(out_dir, f'f{i:04d}.exr')
            tmp = p + '.part.exr'
            sc.render.filepath = tmp
            bpy.ops.render.render(write_still=True)
            os.replace(tmp, p)
            ok, reason = check_exr_health(p, black_thresh=bt, is_alpha_pass=False)
            if not ok:
                print(f'@@ CORRUPT frame {i}: {reason}; discarding batch of {len(done_in_batch)+1}', flush=True)
                for j in [*done_in_batch, i]:
                    for rm in (f'f{j:04d}.exr', f'ok_{j:04d}'):
                        rp = os.path.join(out_dir, rm)
                        if os.path.exists(rp):
                            os.remove(rp)
                return 3

        open(os.path.join(out_dir, f'ok_{i:04d}'), 'w').close()
        done_in_batch.append(i)
        avg = (time.time() - t0) / n
        eta_min = avg * (len(todo) - n) / 60.0
        print(f'@@ frame {i:04d}  {time.time()-t1:.1f}s  ({n}/{len(todo)})  avg {avg:.1f}s  eta {eta_min:.1f} min', flush=True)

    return 3 if len(todo) > LOT else 0


if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:]
    build_dir = args[0]
    out_dir = args[1]
    frames_arg = args[2] if len(args) > 2 else 'all'
    spp = int(args[3]) if len(args) > 3 else 0
    scale = float(args[4]) if len(args) > 4 else 1.0
    multipass = bool(int(args[5])) if len(args) > 5 else False

    import world_scene
    film = world_scene.Film(build_dir, spp=max(spp, 16), scale=scale)
    rc = render_frames(film, build_dir, out_dir, frames_arg=frames_arg, spp=spp, multipass=multipass, mist_depth=film.mist_depth)
    sys.exit(rc)
