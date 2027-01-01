"""Pool distributions of signed gradients, color and position at box-relative scales."""

from itertools import islice
import logging

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

import checkpoints
from fisher import read_image, vocabulary
from fitting import RidgeFit
from regions import gradient_map, proposals
from voc import CLASSES, iou, objects
from workers import map_images

SCALES = (9, 13, 18, 25, 35, 50, 70, 99, 140)
DIM, WORDS = 48, 128
RESIDUALS, MOMENTS = 2*DIM + 1, 8


def patches(image, active=None):
    h, w = image.shape[:2]
    aspect = np.clip(w/h, .33, 3.)**.46
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    for i, n in enumerate(SCALES):
        if active is not None and not len(active[i]):
            continue
        nx, ny = round(n*aspect), round(n/aspect)
        interp = cv2.INTER_AREA if max(w, h) > 3*n else cv2.INTER_LINEAR
        frame = cv2.resize(lab, (nx*3, ny*3), interpolation=interp)
        gray = cv2.GaussianBlur(frame[:, :, 0], (3, 3), .6)
        flow = gradient_map(gray, signed=True)
        hist = cv2.blur(cv2.blur(flow, (3, 3)), (3, 3))[1::3, 1::3]
        blocks = np.lib.stride_tricks.sliding_window_view(hist, (4, 4), axis=(0, 1))
        x = np.maximum(blocks.reshape(-1, 128), 0.)
        scale = np.sqrt(np.einsum("ij,ij->i", x, x) + 225)
        x /= scale[:, None]
        np.minimum(x, .23, out=x)
        x /= x.sum(1, keepdims=True) + .12
        np.sqrt(x, out=x)
        color = cv2.resize(frame, (nx, ny), interpolation=cv2.INTER_AREA).astype(np.float32)
        color = cv2.blur((color-128.)/np.float32([700., 250., 250.]), (2, 2))
        blocks = np.lib.stride_tricks.sliding_window_view(color, (4, 4), axis=(0, 1))
        four = blocks[:, :, :, 1::2, 1::2].reshape(-1, 3, 4)
        avg = four.mean(2)
        delta = (four-avg[:, :, None]).reshape(-1, 12)
        yield i, np.column_stack((x, .65*avg, 1.3*delta, .04*np.log(scale/130.))), ny, nx


def selected_levels(boxes, wh):
    side = np.sqrt(np.prod((boxes[:, 2:]-boxes[:, :2])/wh, axis=1))
    layers = np.searchsorted(SCALES, 25./np.maximum(.01, side), side="right")
    return np.clip(layers, 4, len(SCALES))


def sample(path):
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    return np.vstack([x[rng.choice(len(x), min(len(x), 30), replace=False)]
                      for _, x, _, _ in patches(read_image(path))])


def codebook(paths, workers):
    subset = np.random.default_rng(42).choice(paths, min(620, len(paths)), replace=False)
    x = np.vstack(list(map_images(sample, subset, workers)))
    logging.info("Estimating the scale vocabulary from %d patches", len(x))
    with threadpool_limits(limits=min(workers, 8), user_api="blas"):
        pca = PCA(n_components=DIM, svd_solver="covariance_eigh", whiten=True)
        z = pca.fit_transform(x.astype(np.float64)).astype(np.float32)
        gm = GaussianMixture(WORDS, covariance_type="diag", reg_covar=.06, random_state=42,
                             init_params="k-means++", max_iter=35, tol=.01).fit(z)
    return vocabulary(pca, gm)


def encode(raw, model):
    z = (raw-model["offset"]) @ model["projection"]
    centers, sigma = model["centers"], model["sigma"]
    precision = 1/(sigma*sigma)
    logp = z @ (precision*centers).T - .5*(z*z) @ precision.T + model["bias"]
    rows = np.arange(len(z))
    best = logp.argmax(1)
    peak = logp[rows, best].copy()
    logp[rows, best] = -np.inf
    second = logp.argmax(1)
    weight = 1/(1+np.exp((logp[rows, second]-peak)*.84))
    weight[weight > .96] = 1.
    idx = np.column_stack((best, second)).astype(np.int32)
    response = np.column_stack((weight, 1-weight))
    diff = (z[:, None, :]-centers[idx])/sigma[idx]
    vec = np.empty((len(raw), 2, RESIDUALS), np.float32)
    vec[:, :, 0] = 1.5
    vec[:, :, 1:DIM+1] = diff
    vec[:, :, DIM+1:] = (diff*diff-1)*.70710678
    vec *= response[:, :, None]
    return idx, vec


def memberships(grid, nx, ny):
    size = grid[:, 2:] - grid[:, :2]
    lo = np.maximum(2, np.ceil(grid[:, :2]-.045*size)).astype(np.int32)
    hi = np.minimum([nx-1, ny-1], np.ceil(grid[:, 2:]+.045*size)).astype(np.int32)
    width, height = np.maximum(0, hi-lo).T
    count = width*height
    rows = np.repeat(np.arange(len(grid), dtype=np.int32), count)
    start = np.cumsum(count, dtype=np.int32)-count
    offset = np.arange(len(rows), dtype=np.int32)-start[rows]
    y, x = np.divmod(offset, width[rows])
    col, line = x+lo[rows, 0], y+lo[rows, 1]
    idx = ((line-2)*(nx-3)+col-2)*2
    u = (col.astype(np.float32)-grid[rows, 0])*2/size[rows, 0]-1
    v = (line.astype(np.float32)-grid[rows, 1])*2/size[rows, 1]-1
    log_scale = np.log(np.sqrt(size.prod(1))/13)
    return rows, idx, u, v, log_scale[rows]


def pool(xy, levels, values, model):
    rows, cols = [], []
    offsets = 0
    moments = np.zeros((MOMENTS, len(xy)*WORDS), np.float32)
    for key, vectors, ny, nx in levels:
        grid = xy*np.float32([nx, ny, nx, ny])
        box, idx, u, v, scale = memberships(grid, nx, ny)
        a = np.abs(u)
        moment = (1.5*(a-.5), v, u*u-.33, v*v-.33, u*v, u, scale, a*v)
        for rank in (0, 1):
            keep = slice(None) if rank == 0 else vectors[idx+1, 0] > 0
            patch = idx[keep]+rank
            dst = box[keep]*WORDS + key[patch]
            mass = vectors[patch, 0]
            rows.append(dst)
            cols.append(patch+offsets)
            for target, x in zip(moments, moment):
                target += np.bincount(dst, mass*x[keep], minlength=len(target))
        offsets += len(vectors)

    dst, src = np.concatenate(rows), np.concatenate(cols)
    mapping = csr_matrix((np.ones(len(dst), np.float32), (dst, src)), shape=(len(xy)*WORDS, offsets))
    result = np.hstack((mapping @ values, moments.T)).reshape(len(xy), WORDS, RESIDUALS+MOMENTS)
    mass = np.maximum(result[:, :, 0].sum(1), 1)
    result /= np.sqrt(mass[:, None, None]*model["mass"][None, :, None])
    np.copysign(np.sqrt(np.abs(result)), result, out=result)
    result[:, :, RESIDUALS:] *= 1.12
    norm = np.sqrt(np.einsum("ijk,ijk->ij", result, result))
    result /= (2+norm[:, :, None])**.45
    x = result.reshape(len(result), -1)
    x /= np.sqrt(np.einsum("ij,ij->i", x, x)[:, None]+1.e-7)
    return x


def batches(image, boxes, model, batch=120):
    wh = np.float32(image.shape[1::-1])
    boxes = np.asarray(boxes, np.float32)
    xy = boxes / np.tile(wh, 2)
    layers = selected_levels(boxes, wh)
    active = [np.flatnonzero((layers > j) & (layers <= j+4)) for j in range(len(SCALES))]
    window = []
    for j, raw, ny, nx in patches(image, active):
        key, vectors = encode(raw, model)
        # Each window uses four consecutive levels, encoded once and reused by nearby scales.
        window.append((key.ravel(), vectors.reshape(-1, RESIDUALS), ny, nx))
        window = window[-4:]
        ids = np.flatnonzero(layers == j+1)
        if not len(ids):
            continue
        values = np.vstack([item[1] for item in window])
        for i in range(0, len(ids), batch):
            keep = ids[i:i+batch]
            yield keep, pool(xy[keep], window, values, model)
        del values


def features(image, boxes, model):
    result = np.empty((len(boxes), WORDS*(RESIDUALS+MOMENTS)), np.float32)
    for ids, block in batches(image, boxes, model):
        result[ids] = block
    return result


def examples(path, model):
    image = read_image(path)
    boxes = proposals(image)
    quality = np.zeros(len(boxes))
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    rows = []
    h, w = image.shape[:2]
    for label, box, difficult in objects(path):
        overlap = iou(boxes, box)
        quality = np.maximum(quality, overlap)
        if difficult:
            continue
        i = CLASSES.index(label)
        rows.append((box, i, 1.))
        close = np.flatnonzero((overlap >= .55) & (overlap < .85))
        if len(close):
            j = rng.choice(close)
            rows.append((boxes[j], i, overlap[j]))
        size = np.subtract(box[2:], box[:2])
        delta = np.tile(size, 2)*rng.uniform(-.16, .16, 4)
        jitter = np.rint(box+delta).clip(0, [w, h, w, h]).astype(np.int32)
        if (jitter[:2] < jitter[2:]).all():
            rows.append((jitter, i, iou(jitter, box)))
    for lo, hi, n in [(0., .20, 6), (.20, .38, 4)]:
        ids = np.flatnonzero((quality >= lo) & (quality < hi))
        rows.extend((boxes[j], len(CLASSES), 1.) for j in rng.permutation(ids)[:n])
    if not rows:
        return None
    b, y, q = zip(*rows)
    b, y = np.int32(b), np.int32(y)
    size = np.sqrt((b[:, 2:]-b[:, :2]).prod(1))
    weight = np.where(y < len(CLASSES), 1., .85)*np.where(size < 60, 1.25, 1.)
    return features(image, b, model).astype(np.float16), y, weight, .65+.35*np.float32(q)


def parameters(model):
    return {k[9:]: v for k, v in model.items() if k.startswith("adaptive_")}


def solve(fit):
    gram, rhs = fit.gram, fit.rhs
    count = gram[-1, -1]
    var = np.maximum(.0001, gram.diagonal()[:-1]-gram[-1, :-1]**2/count)
    residual = rhs[:-1] - gram[-1, :-1, None]*(rhs[-1]/count)
    strength = (residual**2/np.maximum(rhs[-1], 1.)).sum(1)/var
    penalty = 3.5*np.clip(strength/max(np.median(strength), 1e-8), .3, 5.)**(-.65)
    plain, adjusted = fit.solve(), fit.solve(penalty)
    return tuple(.5*(a+b) for a, b in zip(plain, adjusted))


def fit(train07, train12, model, workers, cache=None):
    ridge = RidgeFit(WORDS*(RESIDUALS+MOMENTS), 2.2)
    result = {"adaptive_" + k: v for k, v in model.items()}
    for prefix, paths in (("held_", train12), ("", train07)):
        folder = cache / (prefix + "examples") if cache is not None else None
        rows = checkpoints.features(examples, paths, workers, folder, model=model)
        rows = (r for r in rows if r is not None)
        count = 0
        while batch := list(islice(rows, 512)):
            with threadpool_limits(limits=min(workers, 12), user_api="blas"):
                ridge.add(*(np.concatenate(values) for values in zip(*batch)))
            count += len(batch)
            if count % 2048 == 0:
                logging.info("Adaptive fit %d/%d images", count, len(paths))
        with threadpool_limits(limits=min(workers, 6), user_api="blas"):
            weights, bias = solve(ridge)
        result[prefix+"adaptive_weights"] = weights
        result[prefix+"adaptive_intercept"] = bias
    return result


def score(image, boxes, model):
    result = np.empty((len(boxes), len(CLASSES)), np.float32)
    for ids, block in batches(image, boxes, parameters(model)):
        result[ids] = block @ model["adaptive_weights"] + model["adaptive_intercept"]
    return result
