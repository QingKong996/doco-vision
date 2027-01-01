"""Accumulate least-squares statistics in bounded image batches."""

from itertools import islice
import logging

import numpy as np
from scipy.linalg.blas import ssyrk
from scipy.linalg.lapack import sposv
from threadpoolctl import threadpool_limits

from voc import CLASSES


class RidgeFit:
    def __init__(self, width, alpha):
        self.alpha = alpha
        self.gram = np.zeros((width+1, width+1), np.float32, order="F")
        self.rhs = np.zeros((width+1, len(CLASSES)), np.float32)
        self.targets = np.eye(len(CLASSES)+1, dtype=np.float32)[:, :-1]

    def add(self, x, labels=None, weights=None, quality=None):
        if not len(x):
            return
        rows = np.ones((len(x), len(self.gram)), np.float32)
        rows[:, :-1] = x
        if labels is not None:
            targets = self.targets[labels]
            if quality is not None:
                targets *= quality[:, None]
            if weights is not None:
                scale = np.sqrt(weights)[:, None]
                rows *= scale
                targets *= scale
            self.rhs += rows.T @ targets
        self.gram = ssyrk(1., rows.T, beta=1., c=self.gram, lower=True, overwrite_c=True)

    def solve(self, penalty=None):
        a = self.gram.copy(order="F")
        idx = np.arange(len(a)-1)
        a[idx, idx] += self.alpha if penalty is None else penalty
        _, coef, error = sposv(a, self.rhs, lower=True, overwrite_a=True)
        if error:
            raise np.linalg.LinAlgError(f"Region Cholesky factorization failed ({error})")
        return coef[:-1].copy(), coef[-1].copy()


def fit_splits(fit, batches, workers, prefix):
    result = {}
    initial = None
    for split, rows in batches:
        count, reserve = 0, []
        while batch := list(islice(rows, 512)):
            x, labels, weights, negatives = zip(*batch)
            with threadpool_limits(limits=min(workers, 12), user_api="blas"):
                fit.add(np.vstack(x), np.concatenate(labels), np.concatenate(weights))
            reserve.extend(row for row in negatives if row is not None and len(row))
            count += len(batch)
            if count % 2048 == 0:
                logging.info("%s fit %d images", prefix, count)
        with threadpool_limits(limits=min(workers, 6), user_api="blas"):
            if reserve:
                if initial is None:
                    initial, _ = fit.solve()
                for start in range(0, len(reserve), 256):
                    group = reserve[start:start+256]
                    background = np.vstack(group).astype(np.float32)
                    scores = background @ initial
                    # Mine a hard negative per class per image, counting shared boxes once.
                    offsets = np.cumsum([0] + [len(r) for r in group])
                    keep = [i + np.unique(scores[i:j].argmax(0))
                            for i, j in zip(offsets[:-1], offsets[1:])]
                    fit.add(background[np.concatenate(keep)])
            weights, bias = fit.solve()
        result[split + prefix + "weights"] = weights
        result[split + prefix + "bias"] = bias
    return result
