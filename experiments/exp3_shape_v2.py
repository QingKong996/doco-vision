"""Experiment 3: Fit leak-free 2-stage (coarse + fine) class-specific degree-4 symmetric
polynomial kernel box refiner + IoU/hit50 predictor (`shape_v2`) on VOC12 (held_) and VOC12+07 (full).
Zero gradient descent (exact Cholesky ssyrk+sposv), zero per-image disk cache (~120MB final model)."""
import logging
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from voc import CLASSES, development_sets
from checkpoints import load, save
from workers import map_images
import alignment
import shape

DATA = "data/VOCdevkit"
N_CLS = len(CLASSES)


def solve_class(label, data, border, count=768, fine_only=False):
    even, odd, y = data
    if fine_only:
        mask = y[:, 4] >= 0.42
        if mask.sum() < 200:
            mask = y[:, 4] >= 0.25
        even, odd, y = even[mask], odd[mask], y[mask]

    rng = np.random.default_rng((2200 if fine_only else 1200) + label)
    k = min(len(y), count)
    subset = rng.choice(len(y), k, replace=False)
    center = even.mean(0, dtype=np.float32)
    a, b = shape.normalize(even[subset].astype(np.float32), odd[subset].astype(np.float32), center)
    u, v = (x.astype(np.float16).astype(np.float32) for x in (a, b))

    # Even predicts 5 residual targets: [dy, dw, dh, overlap, hit50]
    # Odd predicts 1 residual target: [dx]
    matrices = [np.zeros((p, p), np.float32, order="F") for p in (k + 1, k)]
    rhs = [np.zeros((k + 1, 5), np.float32), np.zeros((k, 1), np.float32)]
    b_even = border["border_even"][label]   # (D_e, 5)
    b_bias = border["border_bias"][label]   # (5,)
    b_odd = border["border_odd"][label]     # (D_o,)

    for offset in range(0, len(y), 2048):
        take = slice(offset, offset + 2048)
        e, o = even[take].astype(np.float32), odd[take].astype(np.float32)
        target_e = y[take, 1:6].copy()
        target_e -= e @ b_even + b_bias
        target_o = y[take, 0:1].copy()
        target_o[:, 0] -= o @ b_odd
        first, second = shape.kernel(e, o, center, u, v)
        if fine_only:
            scale = np.sqrt((y[take, 4:5]).clip(.4, 1.))
        else:
            scale = np.sqrt((2. * y[take, 4:5]).clip(.35, 1.))
        for j, (block, values) in enumerate((
            (np.column_stack((first, np.ones(len(e), np.float32))), target_e * scale),
            (second, target_o * scale),
        )):
            block *= scale
            rhs[j] += block.T @ values
            matrices[j] = ssyrk(1., block.T, beta=1., c=matrices[j], lower=True, overwrite_c=True)

    alpha = 3.5 if fine_only else 2.5
    for m in matrices:
        idx = np.arange(len(m) - int(m is matrices[0]))
        m[idx, idx] += alpha
    _, coef_e, err0 = sposv(matrices[0], rhs[0], lower=True, overwrite_a=True)
    _, coef_o, err1 = sposv(matrices[1], rhs[1], lower=True, overwrite_a=True)
    if err0 or err1:
        raise np.linalg.LinAlgError(f"Cholesky failed ({err0}, {err1})")
    return dict(
        center=center, u=u.astype(np.float16), v=v.astype(np.float16),
        even=coef_e.astype(np.float32), odd=coef_o.astype(np.float32),
    )


def main():
    t0 = perf_counter()
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    train07, train12, _ = development_sets(DATA, None, None)
    paths = train07 + train12
    n07 = len(train07)

    # Load exact leak-free alignment_cross.npz from views-full cache
    align_path, = Path("runs/views-full/.cache").glob("*/alignment_cross.npz")
    align_all = load(align_path)
    border_full = {k: v for k, v in align_all.items() if k.startswith("border_")}
    border_held = {k[5:]: v for k, v in align_all.items() if k.startswith("held_border_")}

    logging.info("Collecting 10x10 alignment descriptors for %d images (train07=%d, train12=%d)...",
                 len(paths), n07, len(train12))
    groups = [[] for _ in CLASSES]
    counts = [0 for _ in CLASSES]
    for i, row in enumerate(map_images(alignment.examples, paths, workers)):
        if row is not None:
            even, odd, cls, y = row
            for label in np.unique(cls):
                mask = cls == label
                groups[label].append((even[mask], odd[mask], y[mask]))
                counts[label] += int(i < n07)
        if (i + 1) % 2000 == 0 or i + 1 == len(paths):
            logging.info("Extracted %d/%d images in %.1fs", i + 1, len(paths), perf_counter() - t0)

    out_dir = Path("runs/exp/shape_v2")
    out_dir.mkdir(parents=True, exist_ok=True)
    held_params = dict(border_held)
    full_params = dict(border_full)

    with threadpool_limits(limits=min(12, workers), user_api="blas"):
        for label, group in enumerate(groups):
            n_h = counts[label]
            data_held = tuple(map(np.concatenate, zip(*group[n_h:])))
            data_full = tuple(map(np.concatenate, zip(*group)))
            group.clear()
            for fine_only, tag in [(False, "c"), (True, "f")]:
                p_h = solve_class(label, data_held, border_held, count=768, fine_only=fine_only)
                p_f = solve_class(label, data_full, border_full, count=768, fine_only=fine_only)
                for k, v in p_h.items():
                    held_params[f"k{tag}_{label}_{k}"] = v
                for k, v in p_f.items():
                    full_params[f"k{tag}_{label}_{k}"] = v
            logging.info("Solved %s (held=%d full=%d) in %.1fs",
                         CLASSES[label], len(data_held[2]), len(data_full[2]), perf_counter() - t0)
            del data_held, data_full

    save(out_dir / "held.npz", held_params)
    save(out_dir / "full.npz", full_params)
    logging.info("Saved shape_v2 held & full models in %.1fs", perf_counter() - t0)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
