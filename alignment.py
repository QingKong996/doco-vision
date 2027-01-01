"""Class-specific correction from foreground and border appearance."""

import logging

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from checkpoints import features
from fisher import read_image
from regions import proposals
from templates import MIRROR, grids
from voc import CLASSES, iou, objects


def describe(image, boxes, tables=None):
    boxes = np.asarray(boxes, np.float32)
    grid = grids(image, boxes, tables=tables)
    right = np.take(grid[:, :, 9:4:-1], MIRROR, axis=3)
    size = boxes[:, 2:]-boxes[:, :2]
    center = boxes[:, :2]+.5*size
    wh = np.float32(image.shape[1::-1])
    offset = center/wh-.5
    aspect = np.log(size[:, 0]/size[:, 1]).clip(-2., 2.)
    a = np.minimum(boxes[:, :2]/size, 1.)
    b = np.minimum((wh-boxes[:, 2:])/size, 1.)
    even = np.column_stack((aspect, aspect**2*.55, offset[:, 1], np.abs(offset),
                            a[:, 0]+b[:, 0]-1., a[:, 1], b[:, 1], size/wh,
                            np.log(np.sqrt(size.prod(1))/90).clip(-2., 2.)))
    odd = np.column_stack((offset[:, 0], a[:, 0]-b[:, 0],
                           offset[:, 0]*aspect, (a[:, 0]-b[:, 0])*aspect))

    def block(data, meta):
        data[:, :, :, 27:33] *= .64
        data[:, :, :, 33:] *= .78
        x = data.reshape(len(data), -1)
        x /= np.sqrt(np.einsum("ij,ij->i", x, x)[:, None]+1.)
        return np.column_stack((x, .14*meta))

    # Horizontal offsets reverse sign on reflection. Other targets stay unchanged.
    left = grid[:, :, :5]
    return block(left+right, even), block(left-right, odd)


def examples(path):
    rng = np.random.default_rng(int(path.stem.replace("_", "")))
    items = [(CLASSES.index(name), box) for name, box, d in objects(path) if not d]
    if not items:
        return None
    image = read_image(path)
    h, w = image.shape[:2]
    labels, gt = (np.asarray(v) for v in zip(*items))
    raw = proposals(image)
    overlaps = iou(raw[:, None], gt)
    pairs = []
    for i, box in enumerate(gt):
        keep = []
        for lo, hi, n in ((.17, .32, 1), (.32, .48, 3), (.48, .65, 3), (.65, .85, 2), (.85, 1., 1)):
            idx = np.flatnonzero((overlaps[:, i] >= lo) & (overlaps[:, i] < hi))
            keep.extend(rng.permutation(idx)[:n])
        width = box[2:]-box[:2]
        mid = box[:2]+width*.5
        scale = rng.normal(size=(10, 2))*.23+rng.normal(size=(10, 1))*.25+.07
        size = width*np.exp(scale)
        centers = mid+rng.normal(size=(10, 2))*width*np.linspace(.04, .30, 10)[:, None]
        jitter = np.rint(np.hstack((centers-size/2, centers+size/2))).clip(0, [w, h, w, h])
        rows = np.vstack((raw[keep], jitter.astype(np.int32)))
        rows = rows[(rows[:, 2:]-rows[:, :2] >= 3).all(1)]
        candidates = gt[labels == labels[i]]
        match = iou(rows[:, None], candidates)
        idx = np.flatnonzero(match.max(1) >= .16)
        if len(idx):
            pairs.append((rows[idx], candidates[match[idx].argmax(1)], np.full(len(idx), labels[i])))
    if not pairs:
        return None
    boxes, truth, cls = map(np.concatenate, zip(*pairs))
    size = boxes[:, 2:]-boxes[:, :2]
    shift = ((truth[:, 2:]+truth[:, :2])-(boxes[:, 2:]+boxes[:, :2]))/(2*size)
    scale = np.log((truth[:, 2:]-truth[:, :2])/size)
    overlap = iou(boxes, truth)
    even, odd = describe(image, boxes)
    y = np.column_stack((shift.clip(-.55, .55), scale.clip(-.9, .9), overlap, overlap >= .5))
    return even.astype(np.float16), odd.astype(np.float16), cls, y.astype(np.float32)


def collect(paths, workers, cache=None, holdout=0):
    rows = features(examples, paths, workers, cache)
    groups = [[] for _ in CLASSES]
    counts = [0 for _ in CLASSES]
    for i, row in enumerate(rows):
        if row is None:
            continue
        even, odd, cls, y = row
        for label in np.unique(cls):
            mask = cls == label
            groups[label].append((even[mask], odd[mask], y[mask]))
            counts[label] += i < holdout
    return groups, counts


def fit(paths, workers, cache=None, holdout=0):
    groups, counts = collect(paths, workers, cache, holdout)
    result = {}
    if holdout:
        partial = solve([g[n:] for g, n in zip(groups, counts)], workers)
        result.update({"held_"+k: v for k, v in partial.items()})
    result.update(solve(groups, workers))
    return result


def solve(groups, workers):
    logging.info("Fitting boundary adjustments for %d object categories", sum(map(bool, groups)))
    even, odd, _ = next(group[0] for group in groups if group)
    result = dict(even=np.zeros((len(CLASSES), even.shape[1], 5), np.float32),
                  odd=np.zeros((len(CLASSES), odd.shape[1]), np.float32),
                  bias=np.zeros((len(CLASSES), 5), np.float32))
    with threadpool_limits(limits=min(workers, 8), user_api="blas"):
        for i, group in enumerate(groups):
            if not group:
                continue
            even, odd, y = map(np.concatenate, zip(*group))
            group.clear()
            weights = np.clip(y[:, 4]*2, .35, 1.)
            reg = Ridge(alpha=2.75, solver="cholesky", copy_X=False)
            reg.fit(even.astype(np.float32), y[:, 1:], sample_weight=weights)
            result["even"][i] = reg.coef_.T
            result["bias"][i] = reg.intercept_
            reg.set_params(fit_intercept=False)
            reg.fit(odd.astype(np.float32), y[:, 0], sample_weight=weights)
            result["odd"][i] = reg.coef_
    return {"border_"+key: value for key, value in result.items()}


def move(image, boxes, labels, model, step, tables):
    even, odd = describe(image, boxes, tables)
    x = np.einsum("ij,ij->i", odd, model["border_odd"][labels])
    other = np.einsum("ij,ijk->ik", even, model["border_even"][labels]) + model["border_bias"][labels]
    delta = np.column_stack((x, other))
    return step_boxes(image, boxes, delta, step), .6*delta[:, 4]+.4*delta[:, 5]


def step_boxes(image, boxes, delta, step):
    wh = np.array(image.shape[1::-1])
    size = boxes[:, 2:]-boxes[:, :2]
    center = boxes[:, :2]+.5*size + size*np.clip(step*delta[:, :2], -.42, .42)
    radius = .5*size*np.exp(np.clip(step*delta[:, 2:4], -.56, .56))
    left = np.rint(center-radius).clip(0, wh-1)
    right = np.rint(center+radius).clip(left+1, wh)
    return np.hstack((left, right)).astype(int)


def align(image, boxes, labels, scores, model, tables=None):
    first, q1 = move(image, boxes, labels, model, 1., tables)
    boxes, q2 = move(image, first, labels, model, .6, tables)
    quality = np.clip(.55*q1+.45*q2-.6, -.65, .4)
    area = (boxes[:, 2:]-boxes[:, :2]).prod(1)/np.prod(image.shape[:2])
    # Weight the odds to keep the final confidence bounded.
    scores = np.minimum(scores, 1.-1.e-6)
    weighted = scores*np.exp(1.2*quality)*(.27/(.05+area))**.16
    scores = weighted/(1.-scores+weighted)
    return boxes, scores, first, q1, q2


def correct(image, boxes, labels, scores, model, tables=None):
    boxes, scores, _, _, _ = align(image, boxes, labels, scores, model, tables)
    higher = scores[None, :] > scores[:, None]
    same = labels[:, None] == labels
    cover = (iou(boxes[:, None], boxes)*same*higher).max(1)
    return boxes, scores*np.exp(-3.2*np.maximum(0., cover-.22)**2)
