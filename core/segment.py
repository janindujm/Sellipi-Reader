"""Split a written page into lines -> words -> characters.

Brahmi letters can be made of several disconnected strokes (e.g. 'i' is three
dots, vowel marks may float above/below), so connected components are merged
when they overlap horizontally or when a small piece sits close to another.
"""
import cv2
import numpy as np

from .preprocess import INK_THRESHOLD


def _runs(mask_1d):
    """Return [start, end) runs where mask is True."""
    runs, start = [], None
    for i, v in enumerate(mask_1d):
        if v and start is None:
            start = i
        elif not v and start is not None:
            runs.append([start, i]); start = None
    if start is not None:
        runs.append([start, len(mask_1d)])
    return runs


def find_lines(binary):
    rows = _runs(binary.any(axis=1))
    if not rows:
        return []
    heights = sorted(e - s for s, e in rows)
    med = heights[len(heights) // 2]
    # merge bands separated by small gaps (vowel marks above/below letters)
    merged = [rows[0]]
    for s, e in rows[1:]:
        if s - merged[-1][1] < max(12, 0.35 * med):
            merged[-1][1] = e
        else:
            merged.append([s, e])
    # attach tiny bands (stray dots) to nearest real line
    big = max(e - s for s, e in merged)
    lines = [b for b in merged if b[1] - b[0] >= 0.25 * big]
    for b in merged:
        if b in lines:
            continue
        nearest = min(lines, key=lambda L: min(abs(b[0] - L[1]), abs(L[0] - b[1])))
        nearest[0], nearest[1] = min(nearest[0], b[0]), max(nearest[1], b[1])
    return sorted(lines)


def _merge_components(boxes, ref):
    """boxes: list of dict(x0,x1,y0,y1,ids). Iteratively merge pieces of one glyph."""
    small = lambda b: max(b["x1"] - b["x0"], b["y1"] - b["y0"]) < 0.3 * ref
    changed = True
    while changed:
        changed = False
        boxes.sort(key=lambda b: b["x0"])
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, b = boxes[i], boxes[j]
                overlap = min(a["x1"], b["x1"]) - max(a["x0"], b["x0"])
                min_w = max(1, min(a["x1"] - a["x0"], b["x1"] - b["x0"]))
                gap = -overlap
                if overlap >= 0.3 * min_w or ((small(a) or small(b)) and gap < 0.2 * ref) \
                        or (small(a) and small(b) and gap < 0.45 * ref):
                    a.update(x0=min(a["x0"], b["x0"]), x1=max(a["x1"], b["x1"]),
                             y0=min(a["y0"], b["y0"]), y1=max(a["y1"], b["y1"]),
                             ids=a["ids"] + b["ids"])
                    boxes.pop(j)
                    changed = True
                    break
            if changed:
                break
    return sorted(boxes, key=lambda b: b["x0"])


def segment(ink, word_gap=0.5, single=False):
    """Returns list of lines; each line is a list of words; each word is a list of
    chars: {"box": [x, y, w, h], "ink": cropped ink image}."""
    binary = (ink > INK_THRESHOLD).astype(np.uint8)
    if not binary.any():
        return []
    if single:
        ys, xs = np.nonzero(binary)
        box = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        return [[[{"box": box, "ink": ink}]]]

    result = []
    for y0, y1 in find_lines(binary):
        band_bin = binary[y0:y1]
        band_ink = ink[y0:y1]
        n, labels, stats, _ = cv2.connectedComponentsWithStats(band_bin, connectivity=8)
        boxes = []
        for k in range(1, n):
            x, y, w, h, area = stats[k]
            if area < 6:  # speckle
                continue
            boxes.append({"x0": x, "x1": x + w, "y0": y, "y1": y + h, "ids": [k]})
        if not boxes:
            continue
        ref = float(y1 - y0)
        tall = [b["y1"] - b["y0"] for b in boxes if b["y1"] - b["y0"] > 0.3 * ref]
        if tall:  # letter height estimate, robust to matras inflating the band
            ref = float(np.median(tall))
        chars = _merge_components(boxes, ref)

        words, current = [], []
        for i, c in enumerate(chars):
            if current and c["x0"] - chars[i - 1]["x1"] > word_gap * ref:
                words.append(current); current = []
            mask = np.isin(labels[c["y0"]:c["y1"], c["x0"]:c["x1"]], c["ids"])
            crop = np.where(mask, band_ink[c["y0"]:c["y1"], c["x0"]:c["x1"]], 0).astype(np.uint8)
            current.append({"box": [int(c["x0"]), int(c["y0"] + y0),
                                    int(c["x1"] - c["x0"]), int(c["y1"] - c["y0"])],
                            "ink": crop})
        if current:
            words.append(current)
        result.append(words)
    return result
