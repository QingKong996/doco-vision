"""Fit residual box offsets using a reflection-symmetric polynomial kernel."""

import logging

import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from threadpoolctl import threadpool_limits

import alignment
from voc import CLASSES


def normalize(even, odd, center):
    left = even-center
    right = odd.copy()
    for x in (left, right):
        x[:, :1800].reshape(-1, 10, 5, 36)[..., 27:] *= .8
        x[:, 1800:] *= .72
    norm = np.sqrt(np.einsum("ij,ij->i", left, left)+np.einsum("ij,ij->i", right, right)+.08)
    return left/norm[:, None], right/norm[:, None]


def kernel(even, odd, center, u, v):
    a, b = normalize(even, odd, center)
    direct, reverse = a @ u.T, b @ v.T
    first = np.square(.65+direct+reverse)
    second = np.square(.65+direct-reverse)
    first *= first
    second *= second
    return (first+second)*.175, (first-second)*.175


def regress(gram, rhs, intercept):
    k = len(rhs)-int(intercept)
    idx = np.arange(k)
    gram[idx, idx] += 2.5
    _, coef, error = sposv(gram, rhs, lower=True, overwrite_a=True)
    if error:
        raise np.linalg.LinAlgError(f"Boundary kernel projection failed ({error})")
    return coef


def solve(label, data, model, count):
    even, odd, y = data
    rng = np.random.default_rng(1200+label)
    k = min(len(y), count)
    subset = rng.choice(len(y), k, replace=False)
    center = even.mean(0, dtype=np.float32)
    a, b = normalize(even[subset].astype(np.float32), odd[subset].astype(np.float32), center)
    u, v = (x.astype(np.float16).astype(np.float32) for x in (a, b))
    matrices = [np.zeros((p, p), np.float32, order="F") for p in (k+1, k)]
    rhs = [np.zeros((k+1, 3), np.float32), np.zeros((k, 1), np.float32)]
    for offset in range(0, len(y), 2048):
        take = slice(offset, offset+2048)
        e, o = even[take].astype(np.float32), odd[take].astype(np.float32)
        target = y[take, :4].copy()
        target[:, 1:] -= e @ model["border_even"][label, :, :3]+model["border_bias"][label, :3]
        target[:, 0] -= o @ model["border_odd"][label]
        first, second = kernel(e, o, center, u, v)
        scale = np.sqrt((2*y[take, 4:5]).clip(.35, 1.))
        target *= scale
        for j, (block, values) in enumerate(((np.column_stack((first, np.ones(len(e), np.float32))),
                                              target[:, 1:]), (second, target[:, :1]))):
            block *= scale
            rhs[j] += block.T @ values
            matrices[j] = ssyrk(1., block.T, beta=1., c=matrices[j], lower=True, overwrite_c=True)
    return dict(center=center, u=u.astype(np.float16), v=v.astype(np.float16),
                even=regress(matrices[0], rhs[0], True), odd=regress(matrices[1], rhs[1], False))


def fit(paths, model, workers, cache=None, count=768):
    groups, _ = alignment.collect(paths, workers, cache)
    result = {}
    with threadpool_limits(limits=min(8, workers), user_api="blas"):
        for label, group in enumerate(groups):
            if not group:
                continue
            data = tuple(map(np.concatenate, zip(*group)))
            group.clear()
            params = solve(label, data, model, count)
            logging.info("Learned %s boundary kernel from %d examples", CLASSES[label], len(data[2]))
            result.update({f"curve_{label}_{k}": value for k, value in params.items()})
            del data
    return result


def shift(even, odd, labels, model):
    dx = np.einsum("ij,ij->i", odd, model["border_odd"][labels])
    delta = np.einsum("ij,ijk->ik", even, model["border_even"][labels, :, :3])
    delta += model["border_bias"][labels, :3]
    for label in np.unique(labels):
        prefix = f"curve_{label}_"
        if prefix+"center" not in model:
            continue
        ids = np.flatnonzero(labels == label)
        # Expand each active class once per worker instead of upcasting on every matrix product.
        for key in (prefix+"u", prefix+"v"):
            model[key] = model[key].astype(np.float32, copy=False)
        a, b = kernel(even[ids], odd[ids], model[prefix+"center"], model[prefix+"u"], model[prefix+"v"])
        w = model[prefix+"even"]
        delta[ids] += a @ w[:-1]+w[-1]
        dx[ids] += b @ model[prefix+"odd"][:, 0]
    return np.column_stack((dx, delta))


def correct(image, moved, labels, model, tables, steps=(1., .6)):
    boxes = moved
    for step in steps:
        even, odd = alignment.describe(image, boxes, tables)
        delta = shift(even, odd, labels, model)
        boxes = alignment.step_boxes(image, boxes, delta, step)
    return boxes
