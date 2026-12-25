"""Automated Video Sequence QA: missing frames, black holes, temporal jumps, exposure flicker, and dual contact sheets."""
import json
import os
import sys
import cv2
import numpy as np


def scan_run(run_dir):
    png_dir = os.path.join(run_dir, 'png')
    files = sorted(f for f in os.listdir(png_dir) if f.startswith('p') and f.endswith('.png'))
    if not files:
        raise SystemExit(f'No PNG frames found in {png_dir}')
    n = int(files[-1][1:5]) + 1
    frames = [cv2.imread(os.path.join(png_dir, f'p{i:04d}.png')) for i in range(n)]
    missing = [i for i, f in enumerate(frames) if f is None]
    black = [i for i, f in enumerate(frames) if f is not None and float(f.mean()) < 1.0]

    def write_grid(name, ids, w=320, c=6):
        if not ids:
            return
        sample = next(f for f in frames if f is not None)
        h = int(round(sample.shape[0] * w / sample.shape[1]))
        rows = -(-len(ids) // c)
        S = np.full((rows * h, c * w, 3), 18, np.uint8)
        for k, i in enumerate(ids):
            if frames[i] is None:
                continue
            im = cv2.resize(frames[i], (w, h), interpolation=cv2.INTER_AREA)
            cv2.putText(im, f'f{i:04d}', (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
            r, col = divmod(k, c)
            S[r * h:(r + 1) * h, col * w:(col + 1) * w] = im
        cv2.imwrite(os.path.join(run_dir, f'{name}.png'), S)

    step = max(1, n // 48)
    mid = max(1, n // 2)
    write_grid('qa_sheet_1', list(range(0, mid, step)))
    write_grid('qa_sheet_2', list(range(mid, n, step)))

    valid = [f for f in frames if f is not None]
    jumps, flicker = [], []
    if len(valid) == n and n >= 5:
        d = [float(np.abs(frames[i].astype(np.int16) - frames[i - 1].astype(np.int16)).mean()) for i in range(1, n)]
        m = [float(f.mean()) for f in frames]
        for i in range(2, n - 2):
            med = float(np.median(d[max(0, i - 6):min(n - 1, i + 5)]))
            if d[i - 1] > 2.6 * med + 4.5:
                jumps.append(dict(frame=i, diff=round(d[i - 1], 2), local_median=round(med, 2)))
        for i in range(1, n - 1):
            delta = m[i] - 0.5 * (m[i - 1] + m[i + 1])
            if abs(delta) > 5.0:
                flicker.append(dict(frame=i, luma_delta=round(delta, 2)))

    report = dict(
        frames_expected=n,
        frames_found=len(valid),
        missing=missing[:20],
        near_black=black[:20],
        jumps=jumps[:20],
        flicker=flicker[:20],
        passed=(len(missing) == 0 and len(jumps) == 0 and len(flicker) == 0),
    )
    with open(os.path.join(run_dir, 'qa_report.json'), 'w') as fp:
        json.dump(report, fp, indent=2)
    print('@@ QA REPORT:', json.dumps(report), flush=True)


if __name__ == '__main__':
    scan_run(sys.argv[1])
