"""Build an annotated storyboard contact sheet for Antigravity's visual look-dev loop."""
import os
import re
import sys
import cv2
import numpy as np


def make_sheet(out_path, tile_w, cols, paths, track_npz=None):
    imgs = []
    tr = dict(np.load(track_npz)) if track_npz and os.path.exists(track_npz) else None
    fps = int(tr['fps']) if tr and 'fps' in tr else 30

    for p in paths:
        im = cv2.imread(p)
        if im is None:
            continue
        h = int(round(im.shape[0] * tile_w / im.shape[1]))
        tile = cv2.resize(im, (tile_w, h), interpolation=cv2.INTER_AREA)
        m = re.search(r'(\d+)\.png$', os.path.basename(p))
        label = os.path.basename(p)
        if m:
            idx = int(m.group(1))
            label = f'f{idx:04d}  t={idx/fps:.2f}s'
            if tr is not None and idx < len(tr['ev']):
                label += f"  ev={tr['ev'][idx,1]:+.1f}  foc={tr['foc'][idx,1]:.2f}m"
        cv2.rectangle(tile, (0, 0), (tile_w, 26), (16, 18, 22), -1)
        cv2.putText(tile, label, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (80, 240, 255), 1, cv2.LINE_AA)
        imgs.append(tile)

    if not imgs:
        raise SystemExit('No valid PNGs found for contact sheet.')

    th, tw = imgs[0].shape[:2]
    rows = -(-len(imgs) // cols)
    sheet = np.full((rows * th, cols * tw, 3), 18, np.uint8)
    for k, tile in enumerate(imgs):
        r, c = divmod(k, cols)
        sheet[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    cv2.imwrite(out_path, sheet)
    print(f'@@ Contact sheet ({len(imgs)} tiles, {cols}x{rows}) -> {out_path}', flush=True)


if __name__ == '__main__':
    out_p = sys.argv[1]
    tw = int(sys.argv[2])
    cols = int(sys.argv[3])
    rest = sys.argv[4:]
    tr_npz = None
    if rest and rest[0].endswith('.npz'):
        tr_npz = rest[0]
        rest = rest[1:]
    make_sheet(out_p, tw, cols, rest, tr_npz)
