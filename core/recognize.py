"""Load the trained model and read characters / words / sentences."""
import json
import threading

import numpy as np
import torch

from .config import LABELS_PATH, MODEL_PATH
from .labels import glyph
from .model import BrahmiCNN, to_tensor
from .preprocess import normalize_char
from .segment import segment

_lock = threading.Lock()
_cache = {"mtime": None, "model": None, "labels": None}


def model_available():
    return MODEL_PATH.exists() and LABELS_PATH.exists()


def _load():
    mtime = MODEL_PATH.stat().st_mtime
    if _cache["mtime"] != mtime:  # reload automatically after re-training
        labels = json.loads(LABELS_PATH.read_text(encoding="utf-8"))
        model = BrahmiCNN(len(labels))
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
        model.eval()
        _cache.update(mtime=mtime, model=model, labels=labels)
    return _cache["model"], _cache["labels"]


def classify(inks):
    """inks: list of ink crops. Returns list of top-3 predictions."""
    with _lock:
        model, labels = _load()
        imgs = [normalize_char(i) for i in inks]
        x = np.stack(imgs)
        with torch.no_grad():
            probs = torch.softmax(model(to_tensor(x)), dim=1).numpy()
    out = []
    for p in probs:
        top = np.argsort(p)[::-1][:3]
        out.append([{"label": labels[k], "glyph": glyph(labels[k]), "prob": float(p[k])}
                    for k in top])
    return out


def read_page(ink, mode="auto", word_gap=0.5):
    lines = segment(ink, word_gap=word_gap, single=(mode == "letter"))
    flat = [c for line in lines for word in line for c in word]
    if not flat:
        return {"lines": [], "text": "", "brahmi": "", "chars": []}
    preds = classify([c["ink"] for c in flat])

    k, out_lines, chars = 0, [], []
    for li, line in enumerate(lines):
        out_words = []
        for wi, word in enumerate(line):
            w_chars = []
            for c in word:
                top = preds[k]; k += 1
                item = {"box": c["box"], "line": li, "word": wi, "top": top}
                w_chars.append(item); chars.append(item)
            out_words.append({
                "text": "".join(c["top"][0]["label"] for c in w_chars),
                "syllables": [c["top"][0]["label"] for c in w_chars],
                "brahmi": "".join(c["top"][0]["glyph"] or "?" for c in w_chars),
                "confidence": float(np.mean([c["top"][0]["prob"] for c in w_chars])),
            })
        out_lines.append({"words": out_words,
                          "text": " ".join(w["text"] for w in out_words),
                          "brahmi": " ".join(w["brahmi"] for w in out_words)})
    return {"lines": out_lines,
            "text": "\n".join(l["text"] for l in out_lines),
            "brahmi": "\n".join(l["brahmi"] for l in out_lines),
            "chars": chars}
