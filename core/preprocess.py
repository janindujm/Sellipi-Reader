"""Image decoding and normalization shared by training and recognition.

Convention: an "ink" image is uint8, 0 = background, 255 = full ink.
"""
import base64

import cv2
import numpy as np

from .config import IMG_SIZE

INK_THRESHOLD = 40


def decode_data_url(data_url: str) -> np.ndarray:
    """Decode a canvas PNG data URL into a grayscale image (dark ink on white)."""
    b64 = data_url.split(",", 1)[1] if "," in data_url else data_url
    buf = np.frombuffer(base64.b64decode(b64), dtype=np.uint8)
    return decode_png_bytes(buf)


def decode_png_bytes(buf: np.ndarray) -> np.ndarray:
    img = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError("Could not decode image")
    return to_gray(img)


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    if img.shape[2] == 4:  # composite transparent pixels onto white
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        rgb = img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)
        img = rgb.astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def gray_to_ink(gray: np.ndarray) -> np.ndarray:
    ink = 255 - gray
    ink[ink < INK_THRESHOLD] = 0
    return ink


def load_ink(path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)  # works with non-ASCII paths
    return gray_to_ink(decode_png_bytes(buf))


def normalize_char(ink: np.ndarray, size: int = IMG_SIZE, margin: float = 0.12):
    """Crop to the ink bounding box, pad to a centered square, resize.
    Returns None when there is no ink."""
    ys, xs = np.nonzero(ink > INK_THRESHOLD)
    if len(xs) == 0:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    crop = ink[y0:y1 + 1, x0:x1 + 1]
    h, w = crop.shape
    side = int(max(h, w) * (1 + 2 * margin)) + 2
    square = np.zeros((side, side), dtype=np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2
    square[oy:oy + h, ox:ox + w] = crop
    interp = cv2.INTER_AREA if side > size else cv2.INTER_LINEAR
    return cv2.resize(square, (size, size), interpolation=interp)


def save_png(path, img: np.ndarray):
    ok, enc = cv2.imencode(".png", img)
    if not ok:
        raise IOError(f"Could not encode {path}")
    enc.tofile(str(path))
