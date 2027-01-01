"""Class-conditioned box regression for approximate proposals."""

import numpy as np
from sklearn.linear_model import Ridge

from voc import CLASSES


def targets(candidates, box, scores, label):
    indices = np.flatnonzero(scores >= .32)
    if not len(indices):
        return []
    order = indices[np.argsort(scores[indices], kind="stable")]
    select = np.linspace(0, len(order)-1, min(6, len(order))).round().astype(int)
    samples = candidates[order[select]]
    truth = np.asarray(box)
    sizes = samples[:, 2:] - samples[:, :2]
    shift = (truth[:2] + truth[2:] - samples[:, :2] - samples[:, 2:]) / (2*sizes)
    scale = np.log((truth[2:] - truth[:2]) / sizes)
    return list(zip(samples, [label]*len(samples), np.hstack((shift, scale))))


def features(xy, hog):
    size = np.log(np.maximum(.01, xy[:, 2:] - xy[:, :2]))
    center = xy[:, :2] + xy[:, 2:] - 1
    return np.hstack((hog, .25*size, .25*center, .25*center**2, .25*(xy == 0), .25*(xy == 1))).astype(np.float32)


def fit(samples):
    x, labels, y = zip(*samples)
    x, labels, y = np.vstack(x), np.concatenate(labels), np.vstack(y)
    weights = np.zeros((len(CLASSES), x.shape[1]+1, 4), np.float32)
    for label in range(len(CLASSES)):
        mask = labels == label
        if mask.sum() >= 8:
            ridge = Ridge(alpha=2., solver="cholesky").fit(x[mask], y[mask])
            weights[label, :-1] = ridge.coef_.T
            weights[label, -1] = ridge.intercept_
    return weights


def correct(boxes, indices, labels, xy, hog, weights, wh):
    x = features(xy[indices], hog[indices])
    w = weights[labels]
    delta = np.einsum("ij,ijk->ik", x, w[:, :-1]) + w[:, -1]
    size = boxes[:, 2:] - boxes[:, :2]
    center = boxes[:, :2] + size * (.5 + .8*delta[:, :2].clip(-.3, .3))
    radius = .5*size * np.exp(.8*delta[:, 2:].clip(-.55, .55))
    lt = np.rint(center-radius).clip(0, wh-1)
    rb = np.rint(center+radius).clip(lt+1, wh)
    return np.hstack((lt, rb)).astype(int)
