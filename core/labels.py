"""Transliteration labels and their Brahmi Unicode glyphs (U+11000 block)."""
import re

BRAHMI = {
    # independent vowels
    "a": "\U00011005", "aa": "\U00011006", "i": "\U00011007", "ii": "\U00011008",
    "u": "\U00011009", "uu": "\U0001100A", "e": "\U0001100F", "ai": "\U00011010",
    "o": "\U00011011", "au": "\U00011012",
    # consonants
    "ka": "\U00011013", "kha": "\U00011014", "ga": "\U00011015", "gha": "\U00011016",
    "nga": "\U00011017", "ca": "\U00011018", "cha": "\U00011019", "ja": "\U0001101A",
    "jha": "\U0001101B", "nya": "\U0001101C", "tta": "\U0001101D", "ttha": "\U0001101E",
    "dda": "\U0001101F", "ddha": "\U00011020", "nna": "\U00011021", "ta": "\U00011022",
    "tha": "\U00011023", "da": "\U00011024", "dha": "\U00011025", "na": "\U00011026",
    "pa": "\U00011027", "pha": "\U00011028", "ba": "\U00011029", "bha": "\U0001102A",
    "ma": "\U0001102B", "ya": "\U0001102C", "ra": "\U0001102D", "la": "\U0001102E",
    "va": "\U0001102F", "sha": "\U00011030", "ssa": "\U00011031", "sa": "\U00011032",
    "ha": "\U00011033", "lla": "\U00011034",
}

_LABEL_RE = re.compile(r"^[a-z0-9_\-]{1,32}$")


def clean_label(label: str) -> str | None:
    """Labels become folder names. Windows folders are case-insensitive, so
    labels are lower-cased (use 'tta' for retroflex ṭa, not 'Ta')."""
    if not label:
        return None
    label = label.strip().lower().replace(" ", "_")
    return label if _LABEL_RE.match(label) else None


def glyph(label: str) -> str:
    return BRAHMI.get(label, "")
