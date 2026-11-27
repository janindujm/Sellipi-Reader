# Brahmi Handwriting Reader

Draw your own Brahmi dataset in the browser, augment it, train a CNN, and then
read handwritten Brahmi letters, words and sentences.

## Run

```
pip install flask numpy opencv-python-headless
pip install torch --index-url https://download.pytorch.org/whl/cpu
python app.py          (or double-click run.bat)
```

| URL | Purpose |
|---|---|
| http://127.0.0.1:5000/collect | Build the dataset and train |
| http://127.0.0.1:5000/recognize | Write Brahmi and read it back |

## 1. Collect (`/collect`)

1. Type the letter's English transliteration (`a`, `aa`, `ka`, `kha`, `tta` …) and press **Enter** / **Set**.
   The Brahmi glyph is shown as a reference when the name is a known letter.
2. Draw the letter and press **Enter**. The image is saved, and the canvas clears for the next one.
3. Repeat until the counter reaches 100, then set the next letter.

Keys: `Enter` saves and clears · `Esc` clears · `Ctrl+Z` undoes a stroke.
**Delete last saved drawing** removes a bad sample.

Images are saved as `dataset/raw/<letter>/<letter>_<your name>_0001.png`.
Labels are lower-cased because Windows folder names are case-insensitive.
For example, use `ta` for dental ta and `tta` for retroflex ṭa.

## Collecting together (several writers)

1. Clone the repo, install the requirements, and run `python app.py`.
2. On `/collect`, enter **your name** first. Every file is saved as
   `dataset/raw/<letter>/<letter>_<name>_<n>.png` (e.g. `ka_janindu_0001.png`).
   This means two people's drawings never have the same file name.
3. Draw 100 of each letter. The counter shows *your* drawings, and the total from everyone is shown below it.
4. Share your drawings: `git add dataset/raw && git commit -m "Add drawings" && git pull && git push`.
5. After pulling everyone's drawings, click **Augment & Train**. More writers means the model learns more handwriting styles.

`dataset/augmented/` and `models/` are not in git. They are regenerated locally by training.

## 2. Train

Click **Augment & Train**. For each letter:

1. **Augmentation:** the ~100 drawings are expanded to 1000 images using random rotation (±12°),
   scale, shear, aspect change, elastic warping, stroke thickening/thinning, blur and noise.
   They are saved to `dataset/augmented/<letter>/`.
2. **Training:** a compact CNN (48×48 input) is trained with AdamW and a one-cycle learning-rate schedule.
   10% of the *original* drawings, together with all their augmented copies, are held out for validation.
   This makes the reported accuracy reflect drawings the model has never seen.

The best model is saved to `models/brahmi_cnn.pt`, with `models/labels.json` and `models/history.json`.
The recognize page loads the new model automatically.
On this laptop's CPU, expect about 1 minute per epoch for 40 letters × 1000 images.

Training also runs from the command line: `python -m core.train --target 1000 --epochs 15`.

## 3. Recognize (`/recognize`)

Write anywhere on the wide canvas. The page is segmented like this:

- **Lines**: horizontal ink bands. Write each new line on a new row.
- **Characters**: connected strokes. Pieces that overlap horizontally, or small marks close to each other, are merged.
  This is what lets multi-part letters such as `i` (three dots) or floating vowel marks stay together.
- **Words**: a gap larger than *word spacing* × letter height starts a new word. Adjust the slider if words split or join wrongly.

The output shows the transliteration, the Brahmi Unicode text, boxes on the canvas, and the top-3 guesses with confidence for every character.
Use **Single letter** mode to classify the whole canvas as one character.

## Tips for accuracy

- Vary your writing a little while collecting (size, slant, speed). Augmentation helps, but real variety helps more.
- Consonant + vowel-sign combinations (e.g. `ki`, `ku`) can be trained as their own labels. They then read as one syllable.
- Write roughly the same pen thickness relative to letter size on both pages.
- `SAVE_AUGMENTED_IMAGES` in `core/config.py` can be set to `False` to keep the 1000-per-letter images in memory only.
  This avoids OneDrive syncing thousands of files.

## Project layout

```
app.py              Flask server + JSON API
core/config.py      paths and settings
core/preprocess.py  decode, crop, center, resize (shared by train & recognize)
core/augment.py     data augmentation
core/model.py       CNN
core/train.py       augmentation + training (background thread)
core/segment.py     line / word / character segmentation
core/recognize.py   inference
core/labels.py      transliteration → Brahmi Unicode
templates/, static/ web pages
dataset/raw/        your drawings
models/             trained model
```
