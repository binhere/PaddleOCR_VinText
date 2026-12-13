# VinText-Line: Vietnamese Text-Line Dataset Preparation & PaddleOCR Recognition

A toolkit for converting the word-level **VinText** Vietnamese scene text dataset into **PaddleOCR** recognition datasets (word-level, text-line-level, and merged), together with training, inference, and benchmarking notebooks for fine-tuning **PP-OCRv5 (`PP-OCRv5_mobile_rec`)** on Vietnamese text.

## Overview

The original [VinText](https://github.com/VinAIResearch/dict-guided?tab=readme-ov-file) dataset provides word-level quadrilateral annotations. However, modern OCR pipelines such as PaddleOCR perform best when recognition models are trained on **full text lines** (as well as single words).

This repository provides a complete pipeline to:
1. Convert original VinText word annotations into PaddleOCR recognition format (`rec_word_data`).
2. Automatically group VinText words into text lines using a pretrained PaddleOCR text detector (`PP-OCRv5_mobile_det`).
3. Manually annotate or refine difficult images using an interactive **Streamlit** polygon-grouping UI.
4. Export perspective-cropped text-line images and labels (`rec_textline_data`), and optionally merge them with word-level data (`rec_merged_data`).
5. Fine-tune, evaluate, export, and benchmark **PP-OCRv5 Mobile Recognition** models on Vietnamese text.

---

## Repository Structure

```text
vintext_line/
├── dataset/
│   ├── 01_create_word_data.py          # Step 1: Convert VinText words to PaddleOCR format
│   ├── 02-1_group_words_by_pretrain.py # Step 2: Auto-group words into lines via PaddleOCR det
│   ├── 02-2_label_tool.py              # Step 3 (Optional): Streamlit UI for manual line grouping
│   ├── 02-3_merge_json_label.py        # Step 4 (Optional): Merge auto & manual JSON labels
│   ├── 02-4_create_textline_data.py    # Step 5: Convert grouped JSONs to PaddleOCR rec dataset
│   ├── 03_merge_data.py                # Step 6 (Optional): Merge text-line & word datasets
│   ├── utils.py                        # Geometry, parsing, grouping, and perspective-crop helpers
│   ├── vi_dict.txt                     # Custom Vietnamese character dictionary
│   ├── requirements.txt                # Python dependencies for dataset scripts & UI tool
│   ├── data_insight.ipynb              # Exploratory dataset analysis (outputs dataset_analysis.csv)
│   ├── demo.ipynb                      # Visualization of polygon ordering and line grouping
│   ├── readme.md                       # Short dataset preparation notes
│   ├── vietnamese_original/            # Original VinText dataset (see setup below)
│   ├── grouped_labels_auto/            # Generated JSON line groups (auto)
│   ├── grouped_labels_manual/          # Generated JSON line groups (manual)
│   ├── grouped_labels_final/           # Merged JSON line groups (auto + manual)
│   ├── rec_word_data/                  # Generated word-level PaddleOCR dataset
│   ├── rec_textline_data/              # Generated text-line PaddleOCR dataset
│   └── rec_merged_data/                # Generated combined dataset (word + text-line)
├── train/
│   └── train-paddleocr-rec.ipynb       # Fine-tuning, evaluation, and export of PP-OCRv5_mobile_rec
├── infer/
│   ├── infer-paddleocr-rec.ipynb       # End-to-end inference and input-resolution benchmarks
│   └── huggingface.jpg                 # Sample test image
├── models/                             # Trained & exported inference models (gitignored)
│   ├── v3_recMerge_ep40_char25_evalTest/
│   └── v5_recMerge_ep40_char40_evalTest/
└── document.pdf                        # Visual step-by-step documentation & UI guide
```

---

## Installation

### Dataset Preparation & Labeling Tool

```bash
pip install -r dataset/requirements.txt
```

Key dependencies: `paddleocr==3.2.0`, `streamlit==1.40.0`, `streamlit-drawable-canvas==0.9.3`, `opencv-python==4.10.0.84`, `shapely==2.0.7`, `matplotlib==3.9.2`, `numpy==1.26.4`, `tqdm==4.67.0`.

### Training & Inference

Ensure training, evaluation, export, and inference use a consistent PaddlePaddle version (as used in the notebooks):

```bash
# GPU (CUDA 12.6)
pip install paddlepaddle-gpu==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
pip install paddleocr==3.2.0 python-Levenshtein

# CPU
pip install paddlepaddle==3.0.0 paddleocr==3.2.0 python-Levenshtein
```

---

## Original VinText Dataset Setup

1. Download the original VinText dataset:
   - Official repository: [VinAIResearch/dict-guided (VinText)](https://github.com/VinAIResearch/dict-guided?tab=readme-ov-file)
   - Dataset archive: [Google Drive](https://drive.google.com/file/d/1UUQhNvzgpZy7zXBFQp0Qox-BBjunZ0ml/view?usp=sharing)

2. Place and organize the dataset under `dataset/vietnamese_original/` with the following folder names (note that some folders are renamed from the original release to match the scripts):

```text
dataset/vietnamese_original/
├── labels/          # gt_1.txt ... gt_2000.txt
├── train_images/    # im0001.jpg ... im1200.jpg
├── test_images/     # im1201.jpg ... im1500.jpg
├── unseen_images/   # im1501.jpg ... im2000.jpg
├── general_dict.txt
└── vn_dictionary.txt
```

Each ground-truth file (`gt_<id>.txt`) follows the VinText format:

```text
x1,y1,x2,y2,x3,y3,x4,y4,TRANSCRIPT
```

Words with transcript `###` (illegible/don't-care) or empty text are automatically skipped. Training uses the custom Vietnamese character dictionary at `dataset/vi_dict.txt`.

---

## Dataset Preparation Pipeline

> **Note:** All dataset scripts below assume your working directory is `dataset/`.
> ```bash
> cd dataset
> ```

### Step 1: Convert Single-Word Dataset (`01_create_word_data.py`)

Converts word-level VinText annotations into perspective-cropped images and PaddleOCR tab-separated label files (`<rel_img_path>\t<text>`).

- **Input:** `vietnamese_original/`
- **Output:** `rec_word_data/` (`train_images/`, `test_images/`, `unseen_images/`, `train_labels.txt`, `test_labels.txt`, `unseen_labels.txt`)

```bash
python 01_create_word_data.py
```

### Step 2: Auto-Group Words into Text Lines (`02-1_group_words_by_pretrain.py`)

Uses the pretrained `PP-OCRv5_mobile_det` text detector to predict text-line polygons and group enclosed VinText words into lines (requiring at least 2 words per line, filtering multi-row conflicts in `auto` mode, and splitting long lines of ≥ 26 characters into overlapping subsets).

- **Input:** `vietnamese_original/`
- **Output:**
  - `grouped_labels_auto/` — one `grouped_<idx>.json` file per image
  - `log.json` / `log_keep.json` *(optional)* — list of images with few detected lines for manual review in Step 3 (uncomment the logging block in the script to generate it)

```bash
python 02-1_group_words_by_pretrain.py
```

*(Tip: Adjust `start` and `end` in the script to process a specific image range or resume an interrupted run.)*

### Step 3: Manual Grouping UI Tool (`02-2_label_tool.py`, Optional)

Gives you full manual control to group words into text lines—either from scratch or by reviewing flagged images from a JSON log (e.g., `log_keep.json`).

- **Input:** `vietnamese_original/` (and optional JSON log uploaded in the sidebar)
- **Output:** `grouped_labels_manual/` — one `grouped_<idx>.json` file per saved image

```bash
streamlit run 02-2_label_tool.py
```

#### UI Tool Guide

- **Sidebar:**
  - **JSON log:** Upload a review log JSON (e.g., `log_keep.json`) to step directly through flagged images.
  - **Image Index:** Jump to any image index (`1`–`2000`) when no JSON log is loaded.
- **Drawing on the Canvas:**
  - Red boxes show original VinText word annotations; draw green polygons around words belonging to the same text line.
  - **Left-click** to place polygon vertices.
  - **Right-click** once to close/finish the polygon.
  - **Right-click** a second time to delete the polygon you just drew.
- **Controls:**
  - **`90°` toggle:** Preview only — rotates cropped previews 90° counter-clockwise when `height > width` so you can verify orientation. Saved coordinates are unchanged.
  - **`Split` toggle:** Splits long text lines (≥ 26 characters and ≥ 3 words) into two overlapping subsets in addition to the full line.
  - **`Refer canvas` toggle:** When enabled, uses the **first point** of each drawn polygon as the reference corner to align the full line's bounding box. When disabled, uses the first point of the first sorted word box. *(Applies to full-line alignment only; not supported for split subsets.)*
  - **`Save` / `Back` / `Next`:** Save (or overwrite) `grouped_<idx>.json` and preview cropped lines, or navigate between images.

> **Recommended Workflow:** Enable **`Refer canvas`** and draw each polygon **clockwise**, making sure the **first point** is the **top-left corner of the text's reading orientation** (and the second point is the top-right corner along the reading direction). This ensures both horizontal and vertical/rotated text lines are cropped right-side up.

### Step 4: Merge Auto & Manual JSON Labels (`02-3_merge_json_label.py`, Optional)

Combines `grouped_labels_auto/` and `grouped_labels_manual/` into `grouped_labels_final/`. Manual annotations overwrite automatic ones when both exist for the same image. Skip this step if you only used Step 2.

- **Input:** `grouped_labels_auto/`, `grouped_labels_manual/`
- **Output:** `grouped_labels_final/`

```bash
python 02-3_merge_json_label.py
```

### Step 5: Create PaddleOCR Text-Line Dataset (`02-4_create_textline_data.py`)

Crops each grouped text line using perspective transform and writes PaddleOCR-format label files.

- **Input:** `grouped_labels_final/` *(configurable via `JSON_DIR` to use `grouped_labels_auto` or `grouped_labels_manual`)*
- **Output:** `rec_textline_data/` (`train_images/`, `test_images/`, `unseen_images/`, `train_labels.txt`, `test_labels.txt`, `unseen_labels.txt`)

```bash
python 02-4_create_textline_data.py
```

*(Note: By default `do_rotate = False` and crops with `height > width` are skipped to filter out inaccurate auto-grouped lines. Only set `do_rotate = True` if you annotated manually **without** `Refer canvas`.)*

### Step 6: Merge Word & Text-Line Datasets (`03_merge_data.py`, Optional)

Combines `rec_textline_data/` and `rec_word_data/` into a single dataset for training on both isolated words and multi-word text lines. Skip this step if you only want one of them.

- **Input:** `rec_textline_data/`, `rec_word_data/`
- **Output:** `rec_merged_data/`

```bash
python 03_merge_data.py
```

### Dataset Statistics

Sample counts generated by this pipeline:

| Dataset | Train | Test | Unseen | Total |
| :--- | ---: | ---: | ---: | ---: |
| `rec_word_data` | 25,776 | 7,201 | 10,068 | 43,045 |
| `rec_textline_data` | 6,969 | 1,622 | 2,440 | 11,031 |
| `rec_merged_data` | 32,745 | 8,823 | 12,508 | 54,076 |

### Exploratory Analysis (Optional)

- `dataset/data_insight.ipynb` — analyzes character/word length distributions and aspect ratios across splits, exporting `dataset/dataset_analysis.csv`.
- `dataset/demo.ipynb` — visualizes VinText vs. PaddleOCR polygon vertex ordering and cropped line previews.

---

## Training

See [train/train-paddleocr-rec.ipynb](train/train-paddleocr-rec.ipynb) for the complete training, evaluation, and model export workflow on Kaggle/GPU.

### Key Configuration (`PP-OCRv5_mobile_rec`)

- **Pretrained weights:** `PP-OCRv5_mobile_rec_pretrained.pdparams`
- **Dataset:** `rec_merged_data` (trained on `train`, evaluated on `test`, tested on `unseen`)
- **Character dictionary:** `dataset/vi_dict.txt` (`use_space_char: true`)
- **Training schedule:** 40 epochs, Adam optimizer with Cosine learning rate schedule
- **Input shape:** `[3, 48, 320]`
- **Max text length:** `25` (`v3_recMerge_ep40_char25_evalTest`) or `40` (`v5_recMerge_ep40_char40_evalTest`)

### Recorded Evaluation Results (`v5`, `max_text_length=40`)

| Split | Accuracy | Normalized Edit Distance | FPS |
| :--- | ---: | ---: | ---: |
| Validation (`test`, best epoch 39) | 72.91% | 0.8847 | 189.41 |
| Unseen (`unseen_labels.txt`) | 75.85% | 0.9128 | 183.76 |

---

## Inference & Benchmarking

See [infer/infer-paddleocr-rec.ipynb](infer/infer-paddleocr-rec.ipynb) for qualitative tests on real-world Vietnamese images and quantitative benchmarks across input resolutions.

### Quick Inference Example

```python
from paddleocr import PaddleOCR

ocr = PaddleOCR(
    use_textline_orientation=False,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_recognition_model_name="PP-OCRv5_mobile_rec",
    text_recognition_model_dir="models/v5_recMerge_ep40_char40_evalTest/infer",
)

result = ocr.predict("infer/huggingface.jpg")
print(result[0]["rec_texts"])
```

### Resolution Benchmark Findings (Long Vietnamese Text Lines, ≥ 40 chars)

Experiments in `infer/infer-paddleocr-rec.ipynb` compared aspect-ratio-preserving (`auto`) resizing against fixed input heights (`32`, `48`, `64`) and widths (`320`, `480`, `640`):

- **Vertical resolution is the dominant factor:** Minimizing geometric distortion (`auto`, which frequently selects `height=32`) yielded the lowest accuracy (~44–46%). Increasing input height to `64` raised accuracy to **77.50%**, likely by preserving Vietnamese diacritics and vertical stroke detail.
- **Width helps once height is sufficient:** At `height=32`, increasing width gave only minor gains due to the vertical resolution bottleneck. At `height=64`, wider inputs (`480`, `640`) consistently reduced normalized edit distance even after thresholded accuracy saturated.

---

## References

- [VinText (VinAIResearch/dict-guided)](https://github.com/VinAIResearch/dict-guided?tab=readme-ov-file)
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR)
- Visual step-by-step instructions and UI screenshots: [document.pdf](document.pdf)
