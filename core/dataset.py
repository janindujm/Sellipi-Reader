"""Reading/writing the raw hand-drawn dataset on disk.

File names: <label>_<writer>_<n>.png  (e.g. ka_janindu_0001.png). Including the
writer's name means datasets collected by different people can be merged by
simply copying folders together. Older files without a writer
(<label>_<n>.png) are still read.
"""
import re

from .config import RAW_DIR
from .preprocess import save_png, decode_data_url

_NUM_RE = re.compile(r"_(\d+)\.png$")
_WRITER_RE = re.compile(r"^[a-z0-9]{1,20}$")


def clean_writer(name: str) -> str | None:
    name = re.sub(r"[^a-z0-9]", "", (name or "").strip().lower())[:20]
    return name if _WRITER_RE.match(name) else None


def letter_dir(label: str):
    return RAW_DIR / label


def _writer_of(path, label: str) -> str:
    rest = path.stem[len(label) + 1:]          # strip "<label>_"
    parts = rest.rsplit("_", 1)
    return parts[0] if len(parts) == 2 else ""


def _num(path) -> int:
    return int(_NUM_RE.search(path.name).group(1))


def list_images(label: str, writer: str | None = None):
    d = letter_dir(label)
    if not d.exists():
        return []
    files = [p for p in d.glob("*.png") if _NUM_RE.search(p.name)]
    if writer is not None:
        files = [p for p in files if _writer_of(p, label) == writer]
    return sorted(files, key=lambda p: (_writer_of(p, label), _num(p)))


def all_labels():
    return sorted(p.name for p in RAW_DIR.iterdir() if p.is_dir() and list_images(p.name))


def counts(writer: str | None = None):
    """{label: (total, by_this_writer)}"""
    return {lab: (len(list_images(lab)), len(list_images(lab, writer)) if writer else 0)
            for lab in all_labels()}


def save_drawing(label: str, data_url: str, writer: str):
    gray = decode_data_url(data_url)
    d = letter_dir(label)
    d.mkdir(parents=True, exist_ok=True)
    mine = list_images(label, writer)
    nxt = _num(mine[-1]) + 1 if mine else 1
    path = d / f"{label}_{writer}_{nxt:04d}.png"
    save_png(path, gray)
    return path, len(mine) + 1


def delete_last(label: str, writer: str):
    files = list_images(label, writer)
    if not files:
        return None, 0
    files[-1].unlink()
    return files[-1], len(files) - 1
