from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset"
RAW_DIR = DATASET_DIR / "raw"              # your hand-drawn images (full canvas PNGs)
AUG_DIR = DATASET_DIR / "augmented"        # normalized + augmented 48x48 images
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "brahmi_cnn.pt"
LABELS_PATH = MODEL_DIR / "labels.json"
HISTORY_PATH = MODEL_DIR / "history.json"

IMG_SIZE = 48                 # model input size (48x48 grayscale)
TARGET_PER_LETTER = 100       # how many drawings to collect per letter
AUGMENT_TARGET = 1000         # images per letter after augmentation
DEFAULT_EPOCHS = 15
BATCH_SIZE = 128
VAL_FRACTION = 0.1            # fraction of *original drawings* held out for validation

# Writing 1000 PNGs per letter to disk lets you inspect the augmented data,
# but OneDrive will sync every file. Set False to augment in memory only.
SAVE_AUGMENTED_IMAGES = True

for d in (RAW_DIR, AUG_DIR, MODEL_DIR):
    d.mkdir(parents=True, exist_ok=True)
