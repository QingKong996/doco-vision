"""Experiment 7b: Extract ALL 6 orthogonal visual encoders uniformly on the top N=40 unified
shortlist boxes (`runs/exp/pool_v2/{heldout,cache}_shortlist.npz`) for train07 (strictly VOC12-only
`held_` models!) and val (VOC12+07 `full` models!).
Encoders:
  1. crops_v2 (6-band Opponent-Color + Dual-LBP + RootSIFT + Exterior Ring, Dual Heads A & B)
  2. landmarks_v2 (24x24 high-res 192-word mirrored HOG+LBP+YCrCb Fisher grid, 7 targets)
  3. adaptive (9-scale native-resolution box-relative Fisher with 8 spatial moments)
  4. parts (object-aligned 96-word local part Fisher)
  5. templates (scale-normalized 8x8 symmetric HOG+LBP+YCrCb templates)
Saves 2 compact fp16 archives (~135MB total) in ~2.5 min on 48 cores!"""
import logging
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from threadpoolctl import threadpool_limits

for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parent / 'helpers', Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[2]):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
from voc import CLASSES, development_sets
from checkpoints import load, save
from fisher import read_image
from workers import map_images
import adaptive
import parts
import templates
import exp4_crops_v2 as crops_v2
import exp6_landmarks_v2 as landmarks_v2

DATA = "data/VOCdevkit"
OUT = Path("runs/exp/grand_feats")
N_BOX = 40


def load_models(group):
    held = group == "heldout"
    prefix = "held_" if held else ""
    sp_cache, = [p for p in Path("runs/separate-parts/.cache").glob("*") if (p / "adaptive.npz").is_file()]

    # 1. crops_v2
    c2_vocab = load(Path("runs/exp/crops_v2/vocab.npz"))
    c2_params = load(Path("runs/exp/crops_v2") / ("heldout.npz" if held else "combined.npz"))
    # Pre-expand fp16 weights once per worker for fast BLAS
    c2_params["w_a"] = c2_params["w_a"].astype(np.float32, copy=False)
    c2_params["w_b"] = c2_params["w_b"].astype(np.float32, copy=False)

    # 2. landmarks_v2
    lm2_vocab = load(Path("runs/exp/landmarks_v2/vocab.npz"))
    lm2_coef = load(Path("runs/exp/landmarks_v2/coefficients.npz"))
    lm2_model = dict(lm2_vocab, even=lm2_coef[prefix + "even"], odd=lm2_coef[prefix + "odd"])

    # 3. adaptive (9-scale native-resolution box-relative Fisher)
    ad = load(sp_cache / "adaptive.npz")
    ad_model = {k: v for k, v in ad.items() if k.startswith("adaptive_") and k not in ("adaptive_weights", "adaptive_intercept")}
    ad_model["adaptive_weights"] = ad[prefix + "adaptive_weights"]
    ad_model["adaptive_intercept"] = ad[prefix + "adaptive_intercept"]

    # 4. templates + parts
    tm = load(sp_cache / "templates.npz")
    tm_model = dict(template_weights=tm[prefix + "template_weights"], template_bias=tm[prefix + "template_bias"])
    pt = load(sp_cache / "parts.npz")
    pt_model = {k: v for k, v in pt.items() if k.startswith("part_vocab_")}
    pt_model["part_weights"] = pt[prefix + "part_weights"]
    pt_model["part_bias"] = pt[prefix + "part_bias"]

    return dict(c2_vocab=c2_vocab, c2_params=c2_params, lm2=lm2_model,
                ad=ad_model, tm=tm_model, pt=pt_model)


def extract_one(item, models):
    path, boxes = item
    image = read_image(path)
    boxes = boxes[:N_BOX]
    # Deduplicate exact coordinates so shared boxes are encoded once
    uniq, inv = np.unique(boxes, axis=0, return_inverse=True)

    # 1. crops_v2 (6-band single-pass)
    vecs = np.stack([crops_v2.encode_6bands(image, b, models["c2_vocab"]) for b in uniq])
    sa, sp, se, sagn, sp_b, se_b = crops_v2.classify_6bands(vecs, models["c2_params"])

    # 2. landmarks_v2 (24x24 192-word)
    lm2 = landmarks_v2.scores(image, uniq, models["lm2"])  # (U, 7, 20)

    # 3. adaptive (9-scale native-resolution box-relative Fisher)
    adap = adaptive.score(image, uniq, models["ad"])       # (U, 20)

    # 4. templates + parts (shared integral tables!)
    tables = {}
    tmpl = templates.score_regions(image, uniq, models["tm"], tables)
    grid = templates.grids(image, uniq, tables=tables)
    part = parts.scores(grid, uniq, models["pt"])

    return (
        sa[inv].astype(np.float16),      # (K, 6, 20)
        sp[inv].astype(np.float16),      # (K, 20)
        se[inv].astype(np.float16),      # (K, 20)
        sagn[inv].astype(np.float16),    # (K,)
        sp_b[inv].astype(np.float16),    # (K, 6, 20)
        se_b[inv].astype(np.float16),    # (K, 6, 20)
        lm2[inv].astype(np.float16),     # (K, 7, 20)
        adap[inv].astype(np.float16),    # (K, 20)
        tmpl[inv].astype(np.float16),    # (K, 20)
        part[inv].astype(np.float16),    # (K, 20)
    )


def run_group(group, paths, workers):
    t0 = perf_counter()
    sl = load(Path("runs/exp/pool_v2") / f"{group}_shortlist.npz")
    assert sl["names"].tolist() == [p.stem for p in paths]
    cuts = np.cumsum(sl["sizes"])[:-1]
    boxes_list = [b[:N_BOX] for b in np.split(sl["boxes"], cuts)]
    models = load_models(group)
    items = list(zip(paths, boxes_list, strict=True))
    logging.info("Extracting grand features (%s, %d images, up to %d boxes/img) with %d workers...",
                 group, len(paths), N_BOX, workers)
    outs = []
    for i, row in enumerate(map_images(extract_one, items, workers, models=models), 1):
        outs.append(row)
        if i % 500 == 0 or i == len(paths):
            logging.info("  %s %d/%d in %.1fs", group, i, len(paths), perf_counter() - t0)
    keys = ("sa", "sp", "se", "sagn", "sp_b", "se_b", "lm2", "adap", "tmpl", "part")
    stacked = {k: np.concatenate([r[j] for r in outs], axis=0) for j, k in enumerate(keys)}
    stacked["names"] = np.array([p.stem for p in paths])
    stacked["sizes"] = np.array([len(r[0]) for r in outs], np.int32)
    OUT.mkdir(parents=True, exist_ok=True)
    save(OUT / f"{group}.npz", stacked)
    logging.info("Saved %s (%d total boxes) in %.1fs", OUT / f"{group}.npz", stacked["sizes"].sum(), perf_counter() - t0)


def main():
    workers = int(sys.argv[1]) if len(sys.argv) > 1 else 44
    train07, _, val = development_sets(DATA, None, None)
    run_group("heldout", train07, workers)
    run_group("cache", val, workers)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cv2.setNumThreads(1)
    with threadpool_limits(limits=1, user_api="blas"):
        main()
