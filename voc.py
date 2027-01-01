from hashlib import sha256
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

CLASSES = tuple("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split())


def subset(root, year, split, count):
    base = Path(root) / f"VOC{year}"
    ids = (base / "ImageSets/Main" / f"{split}.txt").read_text().split()
    indices = np.random.default_rng(42).permutation(len(ids))[:count]
    return [base / "JPEGImages" / f"{ids[i]}.jpg" for i in indices]


FIT_SPLITS = ("VOC2007/train", "VOC2012/trainval")
VALIDATION = "VOC2007/val"


def image_digest(paths):
    return sha256("\n".join(p.stem for p in paths).encode()).hexdigest()


def validation_set(root, count, stats, fit_ids=()):
    if tuple(stats.get("fit_splits", FIT_SPLITS)) != FIT_SPLITS or stats.get("evaluation_split", VALIDATION) != VALIDATION:
        raise ValueError("Only development models and VOC2007 val predictions can be evaluated here")
    paths = subset(root, 2007, "val", count)
    if len({p.stem for p in paths}) != len(paths):
        raise ValueError("Duplicate image IDs in VOC2007 val")
    if set(fit_ids).intersection(p.stem for p in paths):
        raise ValueError("Model training images overlap VOC2007 val")
    if "val_digest" in stats and image_digest(paths) != stats["val_digest"]:
        raise ValueError("VOC2007 val IDs differ from the recorded evaluation split")
    return paths


def development_sets(root, train, val):
    train07 = subset(root, 2007, "train", train)
    train12 = subset(root, 2012, "trainval", train)
    validation = subset(root, 2007, "val", val)
    files = train07 + train12 + validation
    if len({p.stem for p in files}) != len(files):
        raise ValueError("Duplicate image IDs in the VOC development splits")
    return train07, train12, validation


def annotation(image):
    return ET.parse(image.parent.parent / "Annotations" / image.with_suffix(".xml").name)


def image_size(image):
    xml = annotation(image)
    return int(xml.findtext("size/width")), int(xml.findtext("size/height"))


def objects(image):
    xml = annotation(image)
    for obj in xml.findall("object"):
        x, y, r, b = (int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        yield obj.findtext("name"), (x - 1, y - 1, r, b), int(obj.findtext("difficult", "0"))


def iou(boxes, box):
    a, b = np.asarray(boxes), np.asarray(box)
    overlap = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    area = np.maximum(overlap, 0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - area
    return area / union
