"""Augment the raw dataset and train the CNN. Runs in a background thread
(from the web UI) or directly:  python -m core.train"""
import json
import shutil
import threading
import time

import numpy as np
import torch
import torch.nn as nn

from . import dataset
from .augment import augment_letter
from .config import (AUG_DIR, AUGMENT_TARGET, BATCH_SIZE, DEFAULT_EPOCHS, HISTORY_PATH,
                     IMG_SIZE, LABELS_PATH, MODEL_PATH, SAVE_AUGMENTED_IMAGES, VAL_FRACTION)
from .model import BrahmiCNN, to_tensor
from .preprocess import load_ink, save_png


class TrainStatus:
    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        self.state = "idle"      # idle | augmenting | training | done | error
        self.progress = 0.0      # 0..1 for the current phase
        self.message = ""
        self.log = []
        self.history = []
        self.started = None

    def update(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)
            if "message" in kw:
                self.log.append(f"[{time.strftime('%H:%M:%S')}] {kw['message']}")
                self.log = self.log[-200:]

    def snapshot(self):
        with self.lock:
            return {"state": self.state, "progress": self.progress, "message": self.message,
                    "log": list(self.log), "history": list(self.history)}

    @property
    def running(self):
        return self.state in ("augmenting", "training")


STATUS = TrainStatus()


def build_augmented(labels, target, status):
    """Returns train/val arrays. Validation = augmentations of held-out originals,
    so the val accuracy reflects drawings the model has never seen."""
    if SAVE_AUGMENTED_IMAGES and AUG_DIR.exists():
        shutil.rmtree(AUG_DIR, ignore_errors=True)
    AUG_DIR.mkdir(parents=True, exist_ok=True)

    xtr, ytr, xva, yva = [], [], [], []
    rng = np.random.default_rng(42)
    for ci, label in enumerate(labels):
        files = dataset.list_images(label)
        inks = [load_ink(p) for p in files]
        n_val = int(round(len(inks) * VAL_FRACTION)) if len(inks) >= 10 else 0
        val_src = set(rng.choice(len(inks), n_val, replace=False).tolist()) if n_val else set()
        out_dir = AUG_DIR / label
        if SAVE_AUGMENTED_IMAGES:
            out_dir.mkdir(parents=True, exist_ok=True)
        for src, var, img in augment_letter(inks, target, seed=ci):
            if src in val_src:
                xva.append(img); yva.append(ci)
            else:
                xtr.append(img); ytr.append(ci)
            if SAVE_AUGMENTED_IMAGES:
                save_png(out_dir / f"{files[src].stem}_v{var:03d}.png", img)
        status.update(progress=(ci + 1) / len(labels),
                      message=f"Augmented '{label}': {len(files)} drawings -> {target} images")

    def arr(x, y):
        if not x:
            return np.zeros((0, IMG_SIZE, IMG_SIZE), np.uint8), np.zeros((0,), np.int64)
        return np.stack(x), np.array(y, dtype=np.int64)

    return (*arr(xtr, ytr), *arr(xva, yva))


def evaluate(model, x, y):
    if len(x) == 0:
        return None, None
    model.eval()
    correct, loss_sum = 0, 0.0
    crit = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for i in range(0, len(x), 512):
            xb, yb = to_tensor(x[i:i + 512]), torch.from_numpy(y[i:i + 512])
            out = model(xb)
            loss_sum += crit(out, yb).item()
            correct += (out.argmax(1) == yb).sum().item()
    return correct / len(x), loss_sum / len(x)


def run_training(target=AUGMENT_TARGET, epochs=DEFAULT_EPOCHS, status=STATUS):
    try:
        status.reset()
        status.update(state="augmenting", started=time.time(), message="Starting augmentation")
        labels = dataset.all_labels()
        if len(labels) < 2:
            raise ValueError("Need drawings for at least 2 letters before training.")

        xtr, ytr, xva, yva = build_augmented(labels, target, status)
        status.update(state="training", progress=0.0,
                      message=f"Training on {len(xtr)} images, validating on {len(xva)} "
                              f"({len(labels)} letters, {epochs} epochs)")

        torch.manual_seed(0)
        model = BrahmiCNN(len(labels))
        opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
        steps_per_epoch = max(1, int(np.ceil(len(xtr) / BATCH_SIZE)))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, epochs=epochs,
                                                    steps_per_epoch=steps_per_epoch)
        crit = nn.CrossEntropyLoss(label_smoothing=0.05)
        best_acc, history = -1.0, []

        for ep in range(1, epochs + 1):
            model.train()
            perm = np.random.permutation(len(xtr))
            run_loss, run_correct = 0.0, 0
            for s in range(steps_per_epoch):
                idx = perm[s * BATCH_SIZE:(s + 1) * BATCH_SIZE]
                if len(idx) < 2:
                    continue
                xb, yb = to_tensor(xtr[idx]), torch.from_numpy(ytr[idx])
                opt.zero_grad()
                out = model(xb)
                loss = crit(out, yb)
                loss.backward()
                opt.step()
                sched.step()
                run_loss += loss.item() * len(idx)
                run_correct += (out.argmax(1) == yb).sum().item()
                status.update(progress=((ep - 1) + (s + 1) / steps_per_epoch) / epochs)

            tr_acc, tr_loss = run_correct / len(xtr), run_loss / len(xtr)
            va_acc, va_loss = evaluate(model, xva, yva)
            score = va_acc if va_acc is not None else tr_acc
            history.append({"epoch": ep, "train_acc": tr_acc, "train_loss": tr_loss,
                            "val_acc": va_acc, "val_loss": va_loss})
            if score >= best_acc:
                best_acc = score
                torch.save(model.state_dict(), MODEL_PATH)
                LABELS_PATH.write_text(json.dumps(labels, indent=2), encoding="utf-8")
            va_txt = f", val acc {va_acc:.3f}" if va_acc is not None else ""
            status.update(history=list(history),
                          message=f"Epoch {ep}/{epochs}: train acc {tr_acc:.3f}, loss {tr_loss:.3f}{va_txt}")

        HISTORY_PATH.write_text(json.dumps({"labels": labels, "history": history,
                                            "best_acc": best_acc}, indent=2), encoding="utf-8")
        mins = (time.time() - status.started) / 60
        status.update(state="done", progress=1.0,
                      message=f"Finished in {mins:.1f} min. Best accuracy {best_acc:.3f}. Model saved.")
    except Exception as e:  # surface errors to the UI
        status.update(state="error", message=f"Error: {e}")


def start_background(target, epochs):
    if STATUS.running:
        return False
    STATUS.state = "augmenting"  # claim immediately so double clicks don't start two runs
    threading.Thread(target=run_training, args=(target, epochs), daemon=True).start()
    return True


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=AUGMENT_TARGET)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    a = ap.parse_args()
    run_training(a.target, a.epochs)
    for line in STATUS.log:
        print(line)
