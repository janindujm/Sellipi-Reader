"""Data augmentation: turns ~100 drawings per letter into ~1000 training images."""
import math

import cv2
import numpy as np

from .config import IMG_SIZE
from .preprocess import normalize_char

WORK = 128  # augment at higher resolution, then downsample


def _affine(img, rng):
    c = WORK / 2
    angle = rng.uniform(-12, 12)
    scale = rng.uniform(0.85, 1.1)
    shear_x = rng.uniform(-0.22, 0.22)
    sx = rng.uniform(0.85, 1.15)          # aspect-ratio change
    rot = cv2.getRotationMatrix2D((c, c), angle, scale)
    rot = np.vstack([rot, [0, 0, 1]])
    shear = np.array([[sx, shear_x, -shear_x * c + (1 - sx) * c], [0, 1, 0], [0, 0, 1]])
    m = (rot @ shear)[:2]
    return cv2.warpAffine(img, m, (WORK, WORK), flags=cv2.INTER_LINEAR, borderValue=0)


def _elastic(img, rng, alpha=7.0, sigma=6.0):
    dx = cv2.GaussianBlur(rng.uniform(-1, 1, img.shape).astype(np.float32), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur(rng.uniform(-1, 1, img.shape).astype(np.float32), (0, 0), sigma) * alpha
    gx, gy = np.meshgrid(np.arange(WORK, dtype=np.float32), np.arange(WORK, dtype=np.float32))
    return cv2.remap(img, gx + dx, gy + dy, cv2.INTER_LINEAR, borderValue=0)


def _thickness(img, rng):
    r = rng.random()
    k = int(rng.integers(2, 5))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    if r < 0.3:
        return cv2.dilate(img, kernel)
    if r < 0.5:
        eroded = cv2.erode(img, kernel)
        if (eroded > 40).sum() > 0.4 * (img > 40).sum():  # don't erase thin strokes
            return eroded
    return img


def augment_one(base128: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    img = _affine(base128, rng)
    if rng.random() < 0.6:
        img = _elastic(img, rng)
    img = _thickness(img, rng)
    if rng.random() < 0.3:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    out = normalize_char(img, IMG_SIZE)
    if out is None:
        out = normalize_char(base128, IMG_SIZE)
    if rng.random() < 0.2:  # light speckle noise
        noise = (rng.random(out.shape) < 0.004) * 255
        out = np.maximum(out, noise.astype(np.uint8))
    return out


def augment_letter(raw_inks: list[np.ndarray], target: int, seed: int = 0):
    """Yield (source_index, variant_index, img) until `target` images exist.
    The first variant of each source is the clean normalized original."""
    rng = np.random.default_rng(seed)
    bases = [normalize_char(ink, WORK) for ink in raw_inks]
    sources = [(i, b) for i, b in enumerate(bases) if b is not None]
    if not sources:
        return
    per_src = math.ceil(target / len(sources))
    produced = 0
    for v in range(per_src):
        for i, base in sources:
            if produced >= target:
                return
            img = normalize_char(base, IMG_SIZE) if v == 0 else augment_one(base, rng)
            produced += 1
            yield i, v, img
