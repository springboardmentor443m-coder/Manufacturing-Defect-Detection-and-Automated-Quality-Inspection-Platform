# VisionInspect AI

## Technical Implementation Guide: Dataset Preparation, Model Development, Evaluation, and Deployment

**Project:** Manufacturing Defect Detection & Quality Inspection System  
**Implementation timeline:** 8 weeks  
**Dataset:** MVTec AD (original, 2019), initially `bottle`, `metal_nut`, and `tile`  
**Modeling tracks:** U-Net (supervised segmentation), PatchCore (normal-only anomaly detection), optional ResNet18 (defect classification)  
**Version:** 1.1 | 17 November 2026

> **Scope and validation note.** This document specifies dataset preparation, model implementation, experimental protocols, evaluation, and application integration. The MVTec AD benchmark structure is distinguished from custom supervised experiments. The resulting system is a research prototype, not a validated safety-critical inspection system.

---

## 1. System Objectives and Scope

The inspection workflow is designed to address three operational requirements:

1. **Anomaly detection:** Determine whether the product appears normal or anomalous.
2. **Defect localization:** Identify which image pixels represent the defect.
3. **Quality-control response:** Measure and categorize the finding, then apply an inspection rule to recommend pass, review, rework, or reject.

In this project, the input is an image of a product. The system will return an **anomaly/defect score**, a **visual heatmap or binary mask**, a **quality-control decision**, and a stored inspection report. Defect-type naming is an optional enhancement, subject to label availability.

### 1.1 Functional Scope

| Component | Planned approach | Model training required? |
|---|---|---|
| Normal vs defective product | PatchCore anomaly score; alternatively image-level decision from U-Net mask | PatchCore builds a memory bank rather than training a new CNN end-to-end |
| Pixel-level defect localization | U-Net and PatchCore anomaly map | **Train U-Net**; configure PatchCore using normal images |
| Defect type | Optional ResNet18 image/region classifier | Only if labeled samples are sufficient |
| Size/location measurement | OpenCV and mask post-processing | No |
| Severity and accept/reject | Explicit product-specific rules | No |
| Uploads, reports, analytics | Backend, frontend, database | No ML training |

**Modeling rationale:** U-Net learns from labeled defective examples, whereas PatchCore models normal appearance. Their comparative evaluation measures localization quality, false-alarm behavior, and operational trade-offs.

### 1.2 Minimum Acceptance Scenario

For each chosen category, a user can select a product type, upload an image, see the predicted defective region, receive a documented pass/review/reject recommendation, and view that inspection in an analytics dashboard. The evaluation demonstration must include **correct examples and failure cases**, not only attractive heatmaps.

### 1.3 Model Types and Functional Roles

- **CNN:** A neural network family that learns spatial visual patterns.
- **U-Net:** A CNN with an encoder-decoder structure and skip connections; outputs a pixel-level probability map.
- **Segmentation:** Predicting a label for each pixel. Here the initial task is **binary**: defective (1) or normal (0).
- **PatchCore:** An industrial anomaly detection method using pretrained CNN features, a memory bank of normal patches, and nearest-neighbor comparisons.
- **Supervised learning:** Learning with input images and known target masks (U-Net).
- **Normal-only / unsupervised anomaly detection:** Learning normal appearance without using labeled defects to fit the normal representation (PatchCore).
- **ResNet18:** A relatively small CNN that can be fine-tuned to output defect-type probabilities.

---

## 2. Dataset Specification and Directory Layout

The original **MVTec AD** dataset contains **15 product and texture categories, 5,354 images**, and pixel-accurate annotations for defects in the test portion. The default training portion contains **only normal images**. The dataset is intended for industrial anomaly detection, not originally for supervised U-Net training. See [1] and [2] under References.

### 2.1 Initial Product Category Scope

| Category | Kind | Selection rationale |
|---|---|---|
| `bottle` | Object | Clear object, damaged/contaminated regions, intuitive visual demo |
| `metal_nut` | Object | Industrial mechanical part; deformation and surface defects |
| `tile` | Texture | Different problem: defects in repeating surface patterns |

The initial implementation shall cover **`bottle`**. Following end-to-end validation, expand to **`metal_nut`** and **`tile`**. Training all 15 categories is outside the initial scope.

### 2.2 Original folder structure

```text
mvtec_ad/
└── bottle/
    ├── train/
    │   └── good/
    │       ├── 000.png
    │       └── ...
    ├── test/
    │   ├── good/
    │   ├── broken_large/
    │   ├── broken_small/
    │   └── contamination/
    ├── ground_truth/
    │   ├── broken_large/
    │   │   ├── 000_mask.png
    │   │   └── ...
    │   ├── broken_small/
    │   └── contamination/
    ├── license.txt
    └── readme.txt
```

**Directory semantics:**

| Location | What it contains | Usage in pipeline |
|---|---|---|
| `train/good` | Defect-free images | Normal examples for PatchCore; also U-Net normal examples with zero masks |
| `test/good` | Normal images, held out originally | Final normal test images in the custom experiment |
| `test/<defect_type>` | Defective images grouped by type | Potential supervised training/validation/final-test images after deliberate re-splitting |
| `ground_truth/<defect_type>` | Pixel masks paired with defective images | U-Net targets and evaluation ground truth |

The exact defect folder names vary across product categories. Never assume that a `tile` defect folder is called `broken_large` simply because a `bottle` folder is.

### 2.3 How an image matches its ground-truth mask

```text
bottle/test/broken_large/000.png
                     ↕
bottle/ground_truth/broken_large/000_mask.png
```

The mask is an image the same width and height as its source. Pixel values indicate **background/normal = 0** and **defect = nonzero** (typically 255 in the stored mask). Convert masks to binary 0/1 before computing a segmentation loss.

### 2.4 Why are there no `good` masks?

A defect-free product image has no defective pixels. Its correct target is simply an all-black image of the **same height and width**:

```python
import numpy as np
from PIL import Image

image = Image.open(".../bottle/train/good/000.png").convert("RGB")
normal_mask = np.zeros((image.height, image.width), dtype=np.uint8)
```

Do not treat a missing ground-truth file for `good` as missing annotation. But **do** treat a missing mask for a defective test image as a data-integrity error.

### 2.5 Dataset Visual QA and Integrity Review

Before training, generate a visual QA report containing five normal samples, five defective samples, the corresponding masks, and defect overlays. Include sample counts by product category and defect type. Inspect alignment and missing-mask exceptions before running model optimization.

---

## 3. Kaggle Environment and Repository Layout

### 3.1 Environment

1. Create a Kaggle Notebook and attach the MVTec AD dataset as an **Input**.
2. Enable a GPU accelerator if available. A GPU is useful for U-Net and CNN inference; PatchCore also benefits from feature extraction on GPU.
3. Keep dataset images **read-only** under `/kaggle/input/...`.
4. Save manifests, trained weights, plots, and reports under `/kaggle/working/...`.
5. Record package versions, random seed, configuration, and dataset category in each experiment.

Example discovery cell (find the real input path instead of guessing the Kaggle dataset slug):

```python
from pathlib import Path

matches = list(Path("/kaggle/input").glob("**/bottle/train/good"))
assert matches, "MVTec AD not found; attach the dataset in Kaggle Inputs"
DATA_ROOT = matches[0].parents[2]  # directory containing bottle/, metal_nut/, ...
print("Dataset root:", DATA_ROOT)
print("Bottle normal images:", len(list((DATA_ROOT / "bottle/train/good").glob("*.png"))))
```

### 3.2 Suggested repository layout

```text
visioninspect-ai/
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_manifest_and_splits.ipynb
│   ├── 03_unet_training.ipynb
│   ├── 04_patchcore_training.ipynb
│   ├── 05_model_evaluation.ipynb
│   └── 06_optional_classifier.ipynb
├── src/
│   ├── data/                  # readers, manifests, transforms
│   ├── models/                # U-Net, PatchCore adapter, optional classifier
│   ├── evaluation/            # metrics and visualization helpers
│   └── inference/             # common prediction interface
├── configs/                   # model and data settings
├── reports/                   # charts and experiment summaries
├── backend/                   # inspection endpoints
├── frontend/                  # dashboard
└── README.md
```

**Suggested baseline libraries:** Python, PyTorch, torchvision, Pillow/OpenCV, pandas, NumPy, scikit-learn, matplotlib, and `anomalib` for PatchCore. `segmentation-models-pytorch` may simplify U-Net experiments. Pin and record the actual working library versions used in Kaggle; examples in this guide are instructional, not a tested full notebook.

---

## 4. Dataset Reorganization and Split Protocol

**Do this before training any supervised model.** Create **CSV manifests**, not move or rename the original images. A manifest records each image path, product category, defect type, mask path (where applicable), and designated data split (train, validation, or test).

### 4.1 Why the original split is not sufficient for U-Net

- In the **original MVTec benchmark**, `train/good` contains only normal images; `test` contains the defective images and masks. This is appropriate for PatchCore.
- A conventional **supervised U-Net** needs defective input images paired with defective ground-truth masks **during training**.
- Consequently, supervised U-Net training requires allocating **some original test defects** to a new supervised training set and reserve **other defects** for validation and a final held-out test.

**Never** train U-Net on all original `test` defects and then report metrics on those same images. That is data leakage.

### 4.2 Experimental Protocol Definitions

| Protocol | Training access | Evaluation | How to describe the result |
|---|---|---|---|
| **A. Original MVTec normal-only benchmark** | Only original `train/good`; use test masks solely for evaluation | Original full test set | Normal-only benchmark; appropriate for PatchCore |
| **B. Custom supervised experiment split** | U-Net: designated normal + defective training examples. PatchCore: only designated normal training examples | **Same held-out custom test images** for both models | Custom split; supervised vs normal-only comparison, **not** directly comparable to published official benchmark scores |

**Protocol B** is the primary application-level comparison. Protocol A may be evaluated separately as a reference benchmark. Results from the two protocols must be reported independently.

### 4.3 Proposed Protocol B split per category

**The following represents a custom experimental split, not an official MVTec split:**

- From original `train/good`: use approximately **85% for training**, **15% for validation**. These are normal images only.
- From original `test/<defect_type>`: split **within every defect-type folder** into approximately **60% supervised train / 20% validation / 20% final test**.
- From original `test/good`: keep **100% as final held-out normal test** images.
- If there are very few samples of a particular defect type, ensure at least one remains in validation and test when feasible; state when a class is too small to evaluate reliably.

**Important nuance:** U-Net now has access to some defective labels, whereas PatchCore does not. The common held-out set makes evaluation comparable operationally, but not equal in supervision or training budget. State that difference explicitly in every report.

### 4.4 What the resulting manifest looks like

| image_path | mask_path | category | defect_type | is_anomaly | project_split |
|---|---|---|---|---:|---|
| `.../bottle/train/good/000.png` | empty | bottle | good | 0 | train |
| `.../bottle/test/broken_large/001.png` | `.../ground_truth/broken_large/001_mask.png` | bottle | broken_large | 1 | train |
| `.../bottle/test/contamination/008.png` | `.../ground_truth/contamination/008_mask.png` | bottle | contamination | 1 | val |
| `.../bottle/test/good/010.png` | empty | bottle | good | 0 | test |

Paths above are illustrative. A missing `mask_path` is permitted **only** when `is_anomaly = 0`.

### 4.5 Reproducible split-manifest starter code

The following illustrates **Protocol B** and writes one CSV per category. It includes basic checks and creates deterministic splits. It does not alter the dataset.

```python
from pathlib import Path
import random
import pandas as pd

ROOT = DATA_ROOT                 # set in the Kaggle discovery cell
OUT = Path("/kaggle/working/manifests")
OUT.mkdir(parents=True, exist_ok=True)
CATEGORIES = ["bottle", "metal_nut", "tile"]
SEED = 42

def choose_splits(paths, train_frac=0.60, val_frac=0.20, seed=42):
    paths = list(sorted(paths))
    if len(paths) < 3:
        raise ValueError("Too few defect images to form 3 splits")
    rng = random.Random(seed)
    rng.shuffle(paths)
    n = len(paths)
    n_val = max(1, round(n * val_frac))
    n_test = max(1, round(n * (1 - train_frac - val_frac)))
    if n_val + n_test >= n:
        n_val, n_test = 1, 1
    return (paths[:n - n_val - n_test],
            paths[n - n_val - n_test:n - n_test],
            paths[n - n_test:])

for category in CATEGORIES:
    base = ROOT / category
    rows = []

    def record(img, split, defect_type="good", mask=None):
        rows.append({"image_path": str(img),
                     "mask_path": str(mask) if mask else "",
                     "category": category,
                     "defect_type": defect_type,
                     "is_anomaly": int(defect_type != "good"),
                     "project_split": split})

    good_train = sorted((base / "train/good").glob("*.png"))
    # 2-way normal split; all original train/good images are retained
    rng = random.Random(SEED)
    rng.shuffle(good_train)
    cut = max(1, min(len(good_train)-1, round(len(good_train)*0.85)))
    for img in good_train[:cut]: record(img, "train")
    for img in good_train[cut:]: record(img, "val")
    for img in sorted((base / "test/good").glob("*.png")):
        record(img, "test")

    for defect_dir in sorted((base / "test").iterdir()):
        if not defect_dir.is_dir() or defect_dir.name == "good":
            continue
        defect_type = defect_dir.name
        buckets = choose_splits(defect_dir.glob("*.png"), seed=SEED)
        for split, images in zip(("train", "val", "test"), buckets):
            for img in images:
                mask = base / "ground_truth" / defect_type / f"{img.stem}_mask.png"
                assert mask.is_file(), f"Missing mask: {mask}"
                record(img, split, defect_type, mask)

    df = pd.DataFrame(rows)
    assert df.image_path.is_unique, "Duplicate image across splits"
    assert set(df.project_split) == {"train", "val", "test"}
    path = OUT / f"{category}_custom_split.csv"
    df.to_csv(path, index=False)
    print(category, df.groupby(["project_split", "is_anomaly"]).size(), "\nSaved:", path)
```

> **Code note:** Always inspect the resulting counts and file paths. If ythe copy differs from standard MVTec naming, update the path logic. This code intentionally treats rare defect groups conservatively; the split sizes are approximate rather than guaranteed percentages.

### 4.6 Required integrity checks

- [ ] Every defective image has exactly one corresponding mask.
- [ ] Masks match source image dimensions before resizing.
- [ ] Every normal example gets an implicit all-zero mask.
- [ ] No `image_path` occurs in more than one project split.
- [ ] Augmented versions of an image **never** cross splits.
- [ ] No test images are used for hyperparameter tuning, threshold selection, or model selection.
- [ ] Split counts and random seed are saved to the repository.

---

## 5. Image and Mask Preprocessing

### 5.1 Preprocessing steps

1. Read RGB images consistently; preserve the category name and original dimensions.
2. Resize to a common starting resolution, e.g. **256 × 256**, while recording the resolution. For tiny defects, test **384 × 384** or patch-wise inference later.
3. Convert image pixels to floating point and normalize using the preprocessing required by the selected backbone.
4. Convert the mask to a **binary** array. Resize it with **nearest-neighbor interpolation**, never bilinear interpolation.
5. Apply the **same spatial augmentation** to both image and mask. Apply color/brightness changes only to the image.
6. Visually inspect image/mask overlays **after** transformation.

### 5.2 Which augmentations are safe?

| Reasonable initial augmentations | Risky or must be justified |
|---|---|
| Mild rotations if product orientation permits | Arbitrary cropping that removes tiny defects |
| Horizontal/vertical flip only if physically plausible | Strong geometric warps changing what a real defect looks like |
| Mild brightness/contrast variations | Extreme color shifts hiding defects or creating fake patterns |
| Small translations | Blurring away micro-defects |

Start without heavy augmentation. Establish a baseline and add one controlled change at a time.

### 5.3 PyTorch dataset loader for U-Net

```python
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

class MVTecSegmentationDataset(Dataset):
    def __init__(self, manifest_csv, split="train", size=256):
        df = pd.read_csv(manifest_csv).fillna("")
        self.rows = df.loc[df.project_split == split].reset_index(drop=True)
        self.size = size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows.iloc[idx]
        with Image.open(row.image_path) as f:
            image = f.convert("RGB").resize(
                (self.size, self.size), Image.Resampling.BILINEAR)
        if int(row.is_anomaly) == 1:
            with Image.open(row.mask_path) as f:
                mask = f.convert("L").resize(
                    (self.size, self.size), Image.Resampling.NEAREST)
            mask = (np.asarray(mask) > 0).astype(np.float32)
        else:
            mask = np.zeros((self.size, self.size), dtype=np.float32)

        # RGB image -> float tensor [3,H,W]; binary mask -> [1,H,W]
        x = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        y = torch.from_numpy(mask.copy()).unsqueeze(0)
        return x, y
```

This minimal loader intentionally omits augmentations and pretrained-backbone-specific normalization. Add them deliberately during training. For an ImageNet-pretrained encoder, use its expected mean/std normalization.

### 5.4 Common early failure: all-black predictions

Defects occupy a tiny percentage of pixels. If you train only on normal examples, or the loss overwhelmingly rewards background, U-Net may output black masks for every image. Countermeasures include defective-image sampling, `BCEWithLogitsLoss` plus Dice loss, careful class weighting, and per-defect validation. Do not interpret low pixel loss by itself as evidence of a good segmentation model.

---

## 6. U-Net Supervised Segmentation Pipeline

### 6.1 What U-Net learns

**Input:** a product image, shape `[3, H, W]` (RGB).  
**Target:** a binary mask, shape `[1, H, W]` (0 normal, 1 defect).  
**Output:** raw per-pixel logits; applying sigmoid yields defect probabilities in `[0,1]`.

The encoder extracts image features; the decoder upsamples those features; skip connections help preserve finer spatial detail. A starter configuration is **U-Net with a ResNet18 encoder** (optionally pretrained on ImageNet). This is not the same as a separate defect-type classifier even though both may use ResNet18 components.

### 6.2 Recommended starting configuration

| Setting | First experiment | Why |
|---|---|---|
| Resolution | 256 × 256 | Fast baseline; revisit for tiny defects |
| Output channels | 1 | Binary defect vs normal segmentation |
| Backbone | ResNet18 encoder or small custom U-Net | Compute-efficient baseline |
| Loss | BCE-with-logits + soft Dice | Combines pixel classification and overlap |
| Optimizer | AdamW | Reliable baseline optimizer |
| Learning rate | e.g. 0.0001 | Starting point, not guaranteed best |
| Batch size | 8–16 | Adjust to available GPU RAM |
| Epochs | up to 30–50 with early stopping | Stop on validation performance |
| Model selection | Best validation Dice on defective images + FPR on normal images | Avoids choosing an always-black predictor |

### 6.3 Training procedure

1. Load the **custom training split** for `bottle` and create binary masks for normal images at loading time.
2. Ensure batches include enough defective samples. Consider a sampler if `good` greatly outnumbers defect examples.
3. Forward the image through U-Net; compute logits.
4. Compare logits against the true binary mask using the loss function.
5. Use backpropagation to update parameters.
6. At the end of each epoch, evaluate on the **validation** split; save the best checkpoint.
7. Tune the **probability threshold** using validation data only (do not assume 0.5 is optimal).
8. Evaluate once on the **held-out test** split; save predicted masks and overlays.

### 6.4 Loss functions, simply explained

- **Binary cross entropy (BCE):** Penalizes wrong per-pixel defect probabilities.
- **Dice loss:** Encourages overlap between predicted and true defect regions, useful when defects are small relative to background.
- **Combined loss:** A practical starter is `BCEWithLogitsLoss + DiceLoss`; check the exact implementation handles empty masks correctly.

**Training artifacts:** saved weights, configuration JSON, learning-curve plot, selected threshold, validation results, test predictions, sample overlays, and errors table.

### 6.5 What does U-Net not directly tell us?

Binary U-Net knows where a defect is, but **not** whether it is `contamination` versus `broken_small` unless trained for a different multiclass task. It also cannot infer functional safety risk from a white region alone.

---

## 7. PatchCore Normal-Only Anomaly Detection Pipeline

### 7.1 What PatchCore learns

PatchCore uses a pretrained CNN to extract features from small spatial regions (patches) of **normal training images**. It stores a representative subset of those patch descriptors in a memory bank. For a new image, patches unlike the stored normal examples receive higher anomaly scores. These scores are assembled into an anomaly heatmap.

It **does not require defect masks to create its memory bank** and usually does not update the CNN weights through normal end-to-end gradient training. Calling PatchCore a "trained segmentation CNN" is misleading: it is primarily a **feature-based anomaly detection/localization pipeline**.

### 7.2 Data setup for PatchCore

| Phase | Data | Are defect masks used? |
|---|---|---|
| Memory-bank construction | Custom `train/good` images only | No |
| Normal score calibration | Normal images in custom validation split | No |
| Optional analysis with labeled validation defects | Custom val defects | Only if explicitly declaring a supervised threshold-calibration step |
| Final evaluation | **Same held-out custom test** as U-Net | Yes, for scoring only |

To preserve a **normal-only** operating threshold, choose a percentile of anomaly scores on **normal validation images**. If instead you optimize a threshold against labeled defective validation examples, document that this introduces supervised threshold calibration even though the memory bank itself was normal-only.

### 7.3 PatchCore build steps

1. Load `bottle` normal training images.
2. Use a frozen pretrained feature backbone (commonly a ResNet-style CNN).
3. Extract patch features at chosen intermediate layers.
4. Reduce the memory bank with a representative-sample/coreset strategy to control size.
5. For each validation image, compute patch distances and an anomaly heatmap.
6. Choose image-level and pixel-level thresholds **from validation data**.
7. Evaluate on held-out test images; export image scores, heatmaps, masks, and runtime.

### 7.4 Starting with the Anomalib library

Anomalib provides a built-in `MVTecAD` datamodule and a `Patchcore` model. The snippet below runs the **original benchmark split** as a reference benchmark example:

```python
from anomalib.data import MVTecAD
from anomalib.models import Patchcore
from anomalib.engine import Engine

# Replace root with the directory containing bottle/.
datamodule = MVTecAD(root=str(DATA_ROOT), category="bottle")
model = Patchcore()
engine = Engine()
engine.fit(model=model, datamodule=datamodule)
```

**Do not confuse this with the shared custom-split experiment.** The built-in MVTec datamodule normally follows the original MVTec folder layout. To evaluate PatchCore on the **custom test split**, configure a custom Folder/datamodule or a dataset adapter that reads the saved manifest, and make sure the test images are exactly the same as U-Net's held-out set. Anomalib API parameters can vary between releases; use the documentation for ythe installed version [4].

### 7.5 Interpreting the outputs

- **Image anomaly score:** How unusual the entire image looks relative to the learned normal set.
- **Anomaly map/heatmap:** How unusual each area looks.
- **Binary mask:** Heatmap thresholded to show suspected defective pixels.

PatchCore does **not** directly tell you the semantic defect name (`broken_large`, `contamination`, etc.). A thresholded anomaly map is not necessarily as sharp as an explicitly supervised U-Net mask.

---

## 8. Optional ResNet18 Defect-Type Classification

This is a **stretch goal**. The dataset contains folder-level defect names, but it has few labeled examples in many groups and those names are product-specific. Do not promise strong defect-type classification without checking class counts.

### 8.1 Definition of the task

**Input:** a defective whole image or a crop around a localized defect.  
**Output:** one defect type relevant to that product, for example `broken_large`, `broken_small`, or `contamination` for bottle.

A first version may train a **separate classifier per product**. Do not combine inconsistent folder names across products without first defining a common taxonomy. Likewise, `broken_large` and `broken_small` may reflect size rather than a different physical defect mechanism.

### 8.2 Data and training plan

1. Take **only the designated supervised defect training rows** from the custom manifest.
2. Verify counts per label; skip tiny classes or combine them only with a justified label definition.
3. Optionally crop around each ground-truth defect region **in training**, then in production use predicted regions from U-Net/PatchCore. This creates a train/inference mismatch to measure, not ignore.
4. Fine-tune ResNet18 with a class-weighted cross-entropy loss if suitable.
5. Evaluate per-class precision/recall, macro F1, confusion matrix, and confidence calibration.
6. Include an **unknown/manual review** fallback. A softmax classifier forced to choose a known class cannot reliably identify unseen defect types on its own.

**If classification is weak, remove it from the mandatory application flow.** A reliable defect mask and review recommendation are more valuable than a confidently wrong defect name.

---

## 9. Model Evaluation and Comparative Analysis

**Never judge model quality from a single attractive picture or training accuracy.** Keep training, validation, and test separate. Report all results per product category and, where possible, per defect type.

### 9.1 Three different prediction tasks

| Task | Output | Main metrics |
|---|---|---|
| Image-level anomaly detection | Good vs defective | AUROC, average precision, precision, recall, F1, confusion matrix at chosen threshold |
| Pixel-level localization | Continuous anomaly/probability map | Pixel AUROC, pixel average precision; region-aware metric if implemented |
| Binary defect segmentation | Binary predicted mask | Dice, IoU, pixel precision/recall, normal-image false-positive area |
| Optional defect type | Categorical class | Macro F1, per-class precision/recall, confusion matrix |
| Inspection operation | Time and decision | Latency, false reject rate, missed-defect rate |

### 9.2 Metrics explained with formulas

Let **TP** = correctly predicted defect pixels, **FP** = normal pixels incorrectly marked defective, and **FN** = defect pixels missed.

- **Precision = TP / (TP + FP):** Of the pixels flagged, how many were actually defective?
- **Recall = TP / (TP + FN):** Of the truly defective pixels, how many did the implementation find?
- **Dice = 2TP / (2TP + FP + FN):** How strongly do the predicted and true masks overlap?
- **IoU = TP / (TP + FP + FN):** Intersection over union of predicted and actual defect regions.
- **Image-level AUROC:** Whether the model ranks defective images above normal ones across all possible score thresholds.
- **Pixel AUROC:** Ranking quality at pixel level; because background dominates, **also report pixel average precision and overlap metrics**.

**Empty-mask convention:** For images with no defect, Dice/IoU can be undefined or implementation-dependent. Report region-overlap metrics on **defective test images** and report **false-positive pixel rate / false-alarm images** on good test images. If you also compute overall Dice, define the empty-mask handling explicitly.

### 9.3 Validation is different from testing

- **Validation:** Choose architecture settings, training checkpoint, augmentation, and decision thresholds.
- **Test:** Estimate final generalization. Use test masks **only after all choices are fixed**.
- **Do not repeatedly adjust the system to improve test results.** That effectively turns the test set into a validation set.

### 9.4 Fair U-Net vs PatchCore comparison

For the **custom split**, both models must use:

- Identical held-out test image IDs.
- Identical target mask definitions.
- Clearly documented image sizes and threshold choices.
- The same measurement script for image-level, pixel-level, and runtime metrics.
- An explicit note that **U-Net saw defective masks in training and PatchCore did not**.

Example **reporting template** (fill with measured results; do not invent numbers):

| Category | Model | Image AUROC | Pixel AUROC | Defect Dice | Normal false alarms | ms/image |
|---|---|---:|---:|---:|---:|---:|
| Bottle | U-Net | TBD | TBD | TBD | TBD | TBD |
| Bottle | PatchCore | TBD | TBD | TBD | TBD | TBD |
| Metal Nut | U-Net | TBD | TBD | TBD | TBD | TBD |
| Tile | PatchCore | TBD | TBD | TBD | TBD | TBD |

### 9.5 Required Error Analysis

Include at least fthe representative failure patterns: **false alarms on normal items**, **missed small defects**, **oversized masks covering background**, and **wrong/uncertain defect-type labels** (if classifier used). Discuss likely causes and controlled next experiments. Also include performance by defect type, not merely an average across all defects.

### 9.6 Example evaluation code for Dice and IoU

```python
import numpy as np

def overlap_scores(pred_mask, true_mask):
    pred = np.asarray(pred_mask, dtype=bool)
    true = np.asarray(true_mask, dtype=bool)
    assert pred.shape == true.shape
    tp = np.logical_and(pred, true).sum()
    fp = np.logical_and(pred, ~true).sum()
    fn = np.logical_and(~pred, true).sum()
    if true.sum() == 0:
        # Track normal-image false positives separately.
        return {"dice": np.nan, "iou": np.nan,
                "false_positive_pixels": int(fp)}
    dice = 2 * tp / max(2 * tp + fp + fn, 1)
    iou = tp / max(tp + fp + fn, 1)
    return {"dice": float(dice), "iou": float(iou),
            "false_positive_pixels": int(fp)}
```

### 9.7 Thresholds and calibration

A heatmap or sigmoid output is a **score**, not automatically a valid probability of a physical defect. Choose thresholds on validation samples, show the precision-recall trade-off, and keep threshold configuration alongside the deployed model. Confidence/score magnitude is **not** equivalent to physical severity.

---

## 10. Inspection Post-Processing and Severity Assessment

After segmentation/localization, the application can run classical image-processing steps:

1. Threshold model output using a **validated** threshold.
2. Remove tiny isolated regions only if validation shows that step does not erase genuine micro-defects.
3. Find connected components/contours to get approximate boxes and area.
4. Overlay detections on the original image and generate an inspection summary.
5. Apply category-specific decision rules, with an **uncertain/manual-review** state.

### 10.1 What can be measured from MVTec images?

- **Pixel defect area:** Number of predicted defect pixels.
- **Relative image-area percentage:** Mask area divided by image area.
- **Approximate product-relative area:** Mask area divided by a **separately defined product region of interest (ROI)**.
- **Critical-zone overlap:** Only if the team explicitly defines/annotates those zones.

MVTec AD does **not** supply actual factory-specific critical zones, engineering safety tolerances, or millimeter measurements. Without camera calibration, do not label pixel areas as physical mm².

### 10.2 Reference Inspection Decision Policy

| Condition | Recommended action | Reason |
|---|---|---|
| No detected anomaly above validated threshold | Pass (prototype) | Model found no significant defect evidence |
| Small isolated anomaly in noncritical area | Review | Uncertain/cosmetic issue may be acceptable |
| Large connected anomaly / relevant critical-zone overlap | Reject or rework, per local rule | Configured quality threshold exceeded |
| Low model reliability, conflicting results, or unseen category | Manual review | Avoid unjustified automated action |

The original project statement proposes a weighted severity score using defect size, location, type, and detection confidence. The system can **implement a configurable version**, but should **not treat confidence as physical severity**. Use confidence to trigger manual review, not to inflate a harmless scratch into a critical defect. A real factory needs domain experts to approve thresholds.

### 10.3 Example application response

```json
{
  "inspection_id": "demo-001",
  "product_category": "bottle",
  "model": "unet_bottle_v1",
  "anomaly_detected": true,
  "image_score": 0.91,
  "defect_area_percent_of_image": 1.8,
  "defect_type": null,
  "severity": "review",
  "decision": "manual_review",
  "mask_artifact": "inspections/demo-001/mask.png"
}
```

**Illustrative values only.** A score of `0.91` may be a model score, not a calibrated 91% probability. The `null` defect type is intentional if no validated classifier is used.

---

## 11. Application Integration and Inference Architecture

### 11.1 Recommended production inference flow

```text
Product image + selected category
          |
          v
Validate image and preprocess
          |
          v
Load the selected category's model
   U-Net OR PatchCore
          |
          v
Output probability/anomaly heatmap
          |
          v
Validated threshold -> binary mask
          |
          v
OpenCV: connected regions + area + boxes
          |
          +--> Optional ResNet18 defect-type prediction
          |
          v
Rule engine -> PASS / REVIEW / REWORK / REJECT
          |
          v
Save report, overlay, scores, model version
          |
          v
Inspection history and analytics dashboard
```

**Important:** U-Net and PatchCore are **two competing options**. The live application may expose a model selector for demonstrations, but need not run both for every user request. Choose the deployed default based on held-out performance and operational needs.

### 11.2 Suggested backend endpoints

| Endpoint | Purpose |
|---|---|
| `POST /inspections` | Upload image, category, and requested model; return inspection ID |
| `GET /inspections/{id}` | Fetch status, classification, scores, action, and images |
| `GET /inspections/{id}/overlay` | Return defect overlay image |
| `GET /analytics/overview` | Counts, defect trends, pass/review/reject rates |
| `GET /models` | Supported categories, versions, and limitations |

Store: inspection ID, timestamp, product category, model version, anomaly score, area measurement, decision, optional defect type, latency, and artifact locations. Preserve model configuration so results are reproducible.

### 11.3 Dashboard Functional Requirements

- Image upload and product category selection.
- Original image alongside heatmap and predicted mask.
- Result with decision and manual-review warning when relevant.
- Per-category defect rate and count by day/week.
- Model comparison page for testing/demo use.
- Inspection-history table with reproducible model IDs.

---

## 12. Implementation Roadmap (Eight Weeks)

| Week | Engineering focus | Implementation activities | Acceptance evidence |
|---|---|---|---|
| **1** | Dataset specification | Validate folder structures and labels; inspect overlays; profile class distributions | EDA notebook + documented folder diagram |
| **2** | Data preparation | Build manifest and split code, verify masks, set up PyTorch loader | Reproducible custom splits + integrity-check report |
| **3** | Segmentation training | Train first `bottle` U-Net, log losses and validation metrics | Saved weights + first true/pred mask gallery |
| **4** | Anomaly-model implementation | Build `bottle` PatchCore normal memory bank; choose validation threshold | Heatmaps + anomaly scores + clear protocol label |
| **5** | Evaluation | Compare held-out U-Net/PatchCore, study false positives and tiny defects | Metrics table + error analysis + chosen model |
| **6** | Multi-category expansion and QC rules | Repeat on `metal_nut` and `tile`; implement defect-area and review rules | Per-category outputs + working rule engine |
| **7** | Service integration | API, upload flow, report storage, dashboard and optional classifier | End-to-end demo with versioned inference |
| **8** | Verification and delivery | Final test, latency, regression tests, documentation, demo | Reproducible metrics, release documentation, and demonstration package |

**Scope safeguard:** If Weeks 1–5 slip, finish **one category end-to-end** before increasing model count. ResNet18 and extra product categories are extensions, not reasons to leave the inspection workflow incomplete.

### 12.1 Implementation Workstreams and Ownership

- **Data owner:** Dataset exploration, manifest, transformations, integrity checks.
- **Segmentation owner:** U-Net implementation, training, checkpointing.
- **Anomaly/evaluation owner:** PatchCore, common evaluation, test analysis.
- **Application owner:** Backend, visualization, severity rules, dashboard.

Perform cross-workstream code reviews and maintain shared documentation for data, model, and application interfaces.

---

## 13. Verification Checklist and Acceptance Criteria

### Dataset

- [ ] Category counts and sample images are documented.
- [ ] Every defect image is paired with the correct mask.
- [ ] Original MVTec files are left unchanged.
- [ ] The custom split manifest is committed or saved with seed and dataset version.
- [ ] Split integrity is verified programmatically.

### Models

- [ ] One complete U-Net training run has checkpoint + configuration.
- [ ] One complete PatchCore memory bank and inference path works.
- [ ] No original test images used for unintended training or tuning.
- [ ] Normal image outputs and defective image outputs are both inspected.
- [ ] Optional ResNet18 has class counts, a confusion matrix, and unknown-case handling.

### Evaluation

- [ ] Shared held-out test images are identical for the two core methods.
- [ ] Thresholds are selected on validation data, never final test.
- [ ] Image-level and pixel-level metrics are both reported.
- [ ] Defective-only Dice/IoU and normal false alarms are separated.
- [ ] Results include examples of incorrect predictions and limitations.

### Application

- [ ] Invalid uploads/categories are rejected with clear messages.
- [ ] Each inspection records model version and preprocessing settings.
- [ ] Mask overlay, scores and a sensible review decision appear in the UI.
- [ ] Severity rules do not pretend to know physical safety without expert input.
- [ ] Analytics come from stored inspection records, not hard-coded demo values.

### Documentation

- [ ] README explains setup, dataset paths, training, and reproducing evaluation.
- [ ] Source code has small modules rather than everything in one notebook.
- [ ] Document at least one failure case, its likely cause, and a proposed corrective experiment.
- [ ] Final claims match measured evidence and dataset licensing.

---

## 14. Implementation Constraints and Frequently Asked Questions

**Q1. Why doesn't `ground_truth/good` exist?**  
Good samples have no defective pixels, so use a generated all-zero mask for supervised U-Net. PatchCore needs no mask during training.

**Q2. Can the implementation directly train U-Net on `train/good`?**  
Not meaningfully for defect segmentation. The model would mostly learn to output zero everywhere. You need defective training images with corresponding masks.

**Q3. Can the implementation use the original `test` folder to train U-Net?**  
Only after an explicit **new split** into supervised train, validation, and held-out test, with corresponding disclosure that this is **not the official normal-only benchmark**.

**Q4. Does PatchCore perform segmentation?**  
It produces an anomaly map that can be thresholded into a predicted mask. Unlike U-Net, PatchCore does not learn its segmentation function from defective-image masks.

**Q5. Must the implementation train every category together?**  
No. Begin with one U-Net and one PatchCore memory bank for `bottle`. Then repeat separately per product if time allows.

**Q6. Is a high anomaly score a severity level?**  
No. The score indicates visual atypicality; physical impact requires domain-specific quality rules and often calibration.

**Q7. Are file-level defect folders pixel-level class labels?**  
No. The provided ground-truth masks are binary anomalies. Defect type names live in directory labels, not as multi-class pixel labels inside each mask.

**Q8. Can the implementation publish or sell a commercial service trained with this dataset?**  
The original dataset is under **CC BY-NC-SA 4.0**. Check attribution, noncommercial use, and share-alike obligations before redistribution or commercial deployment [1].

**Q9. What if the model scores well but misses tiny defects?**  
Inspect the image scaling, pixel-level recall, defect-size distribution, and original-resolution overlays. Try higher resolution or tiled inference and re-evaluate on the unchanged held-out test.

**Q10. What if PatchCore has no gradient-descent training epochs?**  
That is expected. Its normal features are extracted using a pretrained CNN and stored in a memory bank; it is still a legitimate anomaly detection model.

---

## 15. Experiment Tracking Schema

For every training run, record the following fields in one CSV or JSON log:

| Field | Example |
|---|---|
| Experiment ID | `bottle_unet_resnet18_256_v01` |
| Model | `U-Net` or `PatchCore` |
| Product category | `bottle` |
| Protocol | `custom_supervised_split_v1` |
| Random seed | `42` |
| Training input list | `manifests/bottle_custom_split.csv` |
| Image resolution | `256x256` |
| Augmentations | `mild_rotation` |
| Hyperparameters | Learning rate, optimizer, epochs / memory-bank settings |
| Validation threshold | e.g. `0.47` (illustrative only) |
| Artifact path | `models/bottle_unet_v01.pt` |
| Test results | Saved metrics JSON and plots |
| Known failure case | `small contamination missed` |

**Reproducibility requirement:** independent executions using identical code revisions, data splits, and configurations should produce comparable results.

---

## 16. Technical Terminology

| Term | Meaning |
|---|---|
| Dataset | Examples used to learn and evaluate a model |
| Feature | Information supplied as model input, e.g. image pixels |
| Label/target | Expected output, e.g. binary defect mask |
| Training split | Data used to fit model parameters |
| Validation split | Data used to choose settings and thresholds |
| Test split | Untouched data used for final evaluation |
| Epoch | One pass through the training dataset |
| Batch | Small group of examples processed together |
| Loss | Quantity optimized during training |
| Overfitting | Learns training examples but generalizes poorly |
| Transfer learning | Reuses pretrained visual features for a new task |
| Mask | Image identifying the pixels belonging to a region |
| Logit | Raw model score before sigmoid/softmax |
| Heatmap | Spatial visualization of continuous anomaly/defect scores |
| Threshold | Score cutoff converting continuous predictions into a decision |
| Data leakage | Information from evaluation improperly influences training/tuning |
| False positive | Good region/product incorrectly flagged |
| False negative | Real defect missed by model |
| Memory bank | Stored representative normal features used by PatchCore |
| Coreset | Compact representative selection from a larger feature set |

---

## 17. References and Implementation Resources

**Dataset facts and original benchmark**

1. MVTec AD official dataset page: https://www.mvtec.com/research-teaching/datasets/mvtec-ad
2. Bergmann et al., *MVTec AD – A Comprehensive Real-World Dataset for Unsupervised Anomaly Detection*, CVPR 2019: https://openaccess.thecvf.com/content_CVPR_2019/html/Bergmann_MVTec_AD_--_A_Comprehensive_Real-World_Dataset_for_Unsupervised_Anomaly_CVPR_2019_paper.html

**Models and implementation references**

3. Roth et al., *Towards Total Recall in Industrial Anomaly Detection* (PatchCore), CVPR 2022: https://openaccess.thecvf.com/content/CVPR2022/html/Roth_Towards_Total_Recall_in_Industrial_Anomaly_Detection_CVPR_2022_paper.html
4. Anomalib getting-started documentation: https://anomalib.readthedocs.io/en/latest/markdown/get_started/anomalib.html
5. Anomalib PatchCore reference: https://anomalib.readthedocs.io/en/latest/markdown/guides/reference/models/image/patchcore.html
6. Segmentation Models PyTorch quick start: https://segmentation-models-pytorch.readthedocs.io/en/latest/quickstart.html
7. TorchMetrics segmentation evaluation reference: https://lightning.ai/docs/torchmetrics/stable/segmentation/dice

**Licensing:** MVTec AD is released under CC BY-NC-SA 4.0. Verify attribution and usage restrictions before distribution or commercial use.
