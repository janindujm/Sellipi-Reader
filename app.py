"""Brahmi handwriting reader.

    python app.py
    http://127.0.0.1:5000/collect    -> draw & save training data, train the model
    http://127.0.0.1:5000/recognize  -> write Brahmi and read it back
"""
import json

from flask import Flask, jsonify, redirect, render_template, request, url_for

from core import dataset
from core.config import (AUGMENT_TARGET, DEFAULT_EPOCHS, HISTORY_PATH, RAW_DIR,
                         TARGET_PER_LETTER)
from core.labels import BRAHMI, clean_label, glyph
from core.preprocess import decode_data_url, gray_to_ink
from core import recognize as rec
from core import train

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024


@app.route("/")
def index():
    return redirect(url_for("collect"))


@app.route("/collect")
def collect():
    return render_template("collect.html", target=TARGET_PER_LETTER, aug_target=AUGMENT_TARGET,
                           epochs=DEFAULT_EPOCHS, brahmi=BRAHMI, raw_dir=str(RAW_DIR))


@app.route("/recognize")
def recognize_page():
    return render_template("recognize.html")


# ---------- dataset API ----------
@app.get("/api/labels")
def api_labels():
    writer = dataset.clean_writer(request.args.get("writer", ""))
    return jsonify([{"label": k, "count": total, "mine": mine, "glyph": glyph(k)}
                    for k, (total, mine) in dataset.counts(writer).items()])


NAME_ERROR = "Enter your name first (letters/numbers only) so files from different people don't clash."


@app.post("/api/save")
def api_save():
    data = request.get_json(force=True)
    label = clean_label(data.get("label", ""))
    if not label:
        return jsonify(error="Invalid letter name. Use a-z, 0-9, _ or - (e.g. ka, kha, aa)."), 400
    writer = dataset.clean_writer(data.get("writer", ""))
    if not writer:
        return jsonify(error=NAME_ERROR), 400
    path, count = dataset.save_drawing(label, data["image"], writer)
    return jsonify(label=label, count=count, file=path.name)


@app.post("/api/delete_last")
def api_delete_last():
    data = request.get_json(force=True)
    label = clean_label(data.get("label", ""))
    writer = dataset.clean_writer(data.get("writer", ""))
    if not label:
        return jsonify(error="Invalid letter"), 400
    if not writer:
        return jsonify(error=NAME_ERROR), 400
    path, count = dataset.delete_last(label, writer)
    return jsonify(label=label, count=count, deleted=path.name if path else None)


# ---------- training API ----------
@app.post("/api/train")
def api_train():
    data = request.get_json(silent=True) or {}
    target = max(100, min(5000, int(data.get("target", AUGMENT_TARGET))))
    epochs = max(1, min(100, int(data.get("epochs", DEFAULT_EPOCHS))))
    if not train.start_background(target, epochs):
        return jsonify(error="Training is already running"), 409
    return jsonify(ok=True)


@app.get("/api/train/status")
def api_train_status():
    return jsonify(train.STATUS.snapshot())


@app.get("/api/model")
def api_model():
    info = {"available": rec.model_available()}
    if HISTORY_PATH.exists():
        h = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        info.update(labels=h["labels"], best_acc=h["best_acc"])
    return jsonify(info)


# ---------- recognition API ----------
@app.post("/api/recognize")
def api_recognize():
    if not rec.model_available():
        return jsonify(error="No trained model yet. Collect data and click Train on /collect."), 400
    data = request.get_json(force=True)
    ink = gray_to_ink(decode_data_url(data["image"]))
    mode = data.get("mode", "auto")
    word_gap = float(data.get("word_gap", 0.5))
    return jsonify(rec.read_page(ink, mode=mode, word_gap=word_gap))


if __name__ == "__main__":
    app.run(debug=False, threaded=True, port=5000)
