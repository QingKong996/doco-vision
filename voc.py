from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

CLASSES = tuple("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split())


def subset(root, year, split, count):
    base = Path(root) / f"VOC{year}"
    ids = (base / "ImageSets/Main" / f"{split}.txt").read_text().split()
    indices = np.random.default_rng(42).permutation(len(ids))[:count]
    return [base / "JPEGImages" / f"{ids[i]}.jpg" for i in indices]


def objects(image):
    xml = ET.parse(image.parent.parent / "Annotations" / image.with_suffix(".xml").name)
    for obj in xml.findall("object"):
        x, y, r, b = (int(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax"))
        yield obj.findtext("name"), (x - 1, y - 1, r, b), int(obj.findtext("difficult", "0"))


def iou(boxes, box):
    a, b = np.asarray(boxes), np.asarray(box)
    overlap = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    area = np.maximum(overlap, 0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - area
    return area / union
