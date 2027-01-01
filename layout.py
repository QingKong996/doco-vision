"""Estimate class-specific size, position and occupancy from image-level evidence."""

import xml.etree.ElementTree as ET

import numpy as np
from sklearn.decomposition import PCA

from voc import CLASSES, objects

X, Y = np.meshgrid(np.arange(3)/3, np.arange(3)/3)
ORIGINS = np.column_stack((X.ravel(), Y.ravel()))
CENTERS = ORIGINS + 1/6
BANDS = (.015, .065, .24)
SHAPES = (.65, 1.45)
WIDTH = 32


def targets(path):
    xml = ET.parse(path.parent.parent / "Annotations" / path.with_suffix(".xml").name)
    w, h = (float(xml.findtext("size/"+k)) for k in ("width", "height"))
    rows = np.zeros((len(CLASSES)+1, WIDTH), np.float32)
    ignore = np.zeros(len(rows), bool)
    for name, box, difficult in objects(path):
        label = CLASSES.index(name)
        if difficult:
            ignore[label] = True
            continue
        b = np.asarray(box)/[w, h, w, h]
        size = b[2:]-b[:2]
        area = size.prod()
        point = .5*(b[:2]+b[2:])
        intersect = np.minimum(b[2:], ORIGINS+1/3)-np.maximum(b[:2], ORIGINS)
        occupancy = 9*np.maximum(0., intersect).prod(1)
        radius = np.sqrt(area)*.22+.103
        heat = np.exp(-.5*((CENTERS-point)**2).sum(1)/radius**2)
        ratio = (box[2]-box[0])/(box[3]-box[1])
        # The final row estimates the layout shared by all categories.
        for row in (rows[label], rows[-1]):
            row[0] = 1
            row[1] += 1
            row[2] = max(row[2], np.sqrt(area))
            row[3:12] = np.maximum(row[3:12], occupancy)
            row[12:21] = np.maximum(row[12:21], heat)
            row[21+np.searchsorted(BANDS, area)] = 1.
            row[25+np.searchsorted(SHAPES, ratio)] = 1.
            row[28:] += np.r_[point, size]
    rows[:, 28:] /= np.maximum(rows[:, 1:2], 1.)
    rows[:, 1] = np.log1p(rows[:, 1])
    rows[ignore & (rows[:, 0] == 0), 0] = -1.
    return rows


def compress(rows, rank=48):
    x = rows.copy()
    for label in range(len(CLASSES)):
        present = x[:, label, 0]
        valid = present >= 0
        present[~valid] = present[valid].mean() if valid.any() else 0.
    x = x.reshape(len(x), -1)
    mean = x.mean(0)
    scale = x.std(0).clip(.04)
    x -= mean
    x /= scale
    pca = PCA(n_components=min(rank, len(x)), svd_solver="covariance_eigh")
    encoded = pca.fit_transform(x).astype(np.float32)
    return encoded, dict(layout_matrix=pca.components_*scale, layout_mean=mean+pca.mean_*scale)


def expand(scene, params):
    n = len(CLASSES)
    position = scene[..., n:] @ params["layout_matrix"] + params["layout_mean"]
    return np.concatenate((scene[..., :n], position), axis=-1)


def features(boxes, labels, wh, strength, scene):
    layout = scene.reshape(len(CLASSES)+1, WIDTH)
    norm = boxes/np.tile(wh, 2)
    length = norm[:, 2:]-norm[:, :2]
    area = length.prod(1)
    center = norm[:, :2]+length/2
    ratio = (boxes[:, 2]-boxes[:, 0])/(boxes[:, 3]-boxes[:, 1])
    band, shape = np.digitize(area, BANDS), np.digitize(ratio, SHAPES)
    overlap = np.minimum(norm[:, None, 2:], ORIGINS+1/3) - np.maximum(norm[:, None, :2], ORIGINS)
    mass = np.maximum(overlap, 0).prod(2)
    size = np.sqrt(area)
    distances = ((center[:, None]-CENTERS)**2).sum(2)
    influence = np.exp(-distances/(2*(.105+.15*size[:, None])**2))
    i = np.arange(len(boxes))
    cues = []
    for y in (layout[labels], np.broadcast_to(layout[-1], (len(labels), WIDTH))):
        present, count, span = y[:, :3].T
        den = np.maximum(.1, present)
        hit, heat = y[:, 3:12], y[:, 12:21]
        occupancy = (mass*hit).sum(1)/area
        position = (heat*influence).sum(1)/influence.sum(1)
        peak = heat[i, distances.argmin(1)]
        bucket, aspect = y[i, band+21], y[i, shape+25]
        error = y[:, 28:30]-center*present[:, None]
        spread = np.abs(y[:, 30:32]-length*present[:, None])
        cues.extend([present, count, span, span-size*present, span/den-size, count-present*.69,
                     bucket, aspect, bucket-present, aspect-present, bucket*strength, aspect*strength,
                     occupancy, position, peak, occupancy*strength, position*strength, occupancy/den,
                     occupancy-present, position-present, occupancy-position, occupancy-position+strength,
                     peak-heat.max(1), hit.max(1)-occupancy, peak-position, error,
                     np.linalg.norm(error, axis=1), spread, spread.sum(1)])
    return np.column_stack(cues).astype(np.float32)
