# VisionInspect AI Notebook Report

**Date:** December 8, 2026  
**Project:** Manufacturing Defect Detection and Automated Quality Inspection Platform

## 1. Purpose

This report explains the three notebooks in simple language. It covers what was tested, how the approach works, why only a few product categories were used, and how the same method can be extended to other categories.

## 2. Main idea

The project uses **anomaly detection**. Instead of needing examples of every possible defect, the system first learns what a normal product looks like. A new image is compared with those normal examples. If it is sufficiently different, it is marked as potentially defective.

This is useful in manufacturing because new or rare defects may not have been labelled in the training data.

The workflow is:

1. Prepare every image in a consistent way.
2. Convert each image into visual features using a pretrained ResNet model.
3. Store features from defect-free images in a normal reference memory bank.
4. Compare a new image with that memory bank and calculate an anomaly score.

## 3. Notebook 1: Stage 1 baseline

**Notebook:** `VisionInspect_AI_Stage1_Anomaly_Detection.ipynb`

Stage 1 is the first, simpler baseline. It uses the **cable** category from the MVTec AD dataset.

### What I did

1. Loaded normal and defective cable images.
2. Converted images to RGB and resized them to a common size.
3. Applied denoising and contrast enhancement.
4. Used an ImageNet-pretrained ResNet50 to create one feature vector for each image.
5. Built a reference set using normal training features only.
6. Used K-nearest-neighbour distances to calculate an anomaly score.
7. Selected a threshold using held-out normal images.
8. Predicted `Normal` or `Anomaly` and displayed example results.

### Lesson from Stage 1

Pretrained visual features can separate normal and unusual images without training a new deep-learning model from the beginning. However, representing the whole image with one vector can lose the exact location of a small defect. This led to PatchCore in Stage 2.

## 4. Notebook 2: Stage 2 PatchCore for cable

**Notebook:** `VisionInspect_AI_Stage2_PatchCore_Anomaly_Detection.ipynb`

Stage 2 improves the baseline by using **local image patches** instead of only one global feature vector.

### How PatchCore works here

The frozen ResNet18 model produces feature maps that retain spatial information. These maps are treated as many small patches from different parts of an image.

Only patches from normal training images are placed in a memory bank. For a new image, each patch is compared with its closest normal patch.

- A large distance from normal patches suggests a defect.
- Patch distances can be arranged into a heatmap.
- The heatmap helps show where the suspected defect is located.

### What I did

1. Used a frozen ImageNet-pretrained ResNet18 backbone.
2. Extracted features from intermediate ResNet layers 2 and 3.
3. Kept the spatial feature grid so small defects were not lost.
4. Built a memory bank from normal cable images only.
5. Used a representative subset of patches to keep memory use practical.
6. Used normal calibration images to select image and pixel thresholds.
7. Evaluated the untouched official test images.
8. Produced anomaly scores, pixel heatmaps, predicted regions, and metrics.

### Stage 2 saved result

The saved artifact used 180 normal images for fitting, 44 normal images for calibration, and 150 test images.

| Metric | Result |
|---|---:|
| Image AUROC | 0.978 |
| Pixel AUROC | 0.973 |
| Accuracy | 0.853 |
| Precision | 1.000 |
| Recall | 0.761 |
| F1 score | 0.864 |

These results show good separation between normal and anomalous cable images in this experiment. They are experimental results, not a guarantee for every product or camera setup.

## 5. Notebook 3: Stage 3 multi-category experiment

**Notebook:** `VisionInspect_AI_Stage3_Multi_Category_PatchCore.ipynb`

Stage 3 checks whether the same PatchCore idea works for more than one product category. The experiment uses:

- cable;
- bottle;
- screw; and
- capsule.

This is not one memory bank shared by all products. The feature extractor and algorithm are shared, but each category gets its own normal memory bank and thresholds. The normal appearance of a bottle is very different from the normal appearance of a screw.

### What I did for every category

1. Loaded normal training images and official test images.
2. Kept some normal images separate for threshold calibration.
3. Extracted local ResNet18 features from layers 2 and 3.
4. Built a category-specific PatchCore memory bank from normal patches.
5. Used a representative coreset to reduce stored patches.
6. Calculated image-level and pixel-level anomaly scores.
7. Generated heatmaps and predicted defect regions.
8. Calculated separate metrics for each category.

The test images were not used to choose thresholds. This makes the evaluation more reliable because the threshold was selected before the final test performance was checked.

## 6. Stage 3 results in simple language

| Category | Image AUROC | Accuracy | Precision | Recall | F1 | Interpretation |
|---|---:|---:|---:|---:|---:|---|
| Cable | 0.953 | 0.813 | 0.985 | 0.707 | 0.823 | Good detection, but some defects were missed. |
| Bottle | 0.998 | 0.988 | 0.984 | 1.000 | 0.992 | Very strong result in this experiment. |
| Screw | 0.607 | 0.275 | 1.000 | 0.025 | 0.049 | The threshold was too conservative and missed most defects. |
| Capsule | 0.864 | 0.523 | 0.979 | 0.431 | 0.599 | Some separation was achieved, but recall needs improvement. |

The results show that the approach can transfer to multiple categories, but the quality is not automatically equal for every category. Screw and capsule need further investigation before production use.

## 7. Why were only a few categories used?

The notebooks are an experiment and progress demonstration, not yet a complete production training run.

The main reasons for using a small set are:

- Each category needs its own normal training images, calibration images, memory bank, and evaluation.
- More categories increase memory use, processing time, and experiment time.
- The goal was first to prove the method on cable, then test it on several different product types.
- A smaller, controlled experiment makes it easier to compare results and find problems.
- The available run focused on validating the pipeline before expanding it.

Using four categories does not mean the method is limited to four categories. It means four categories were selected for the current experiment.

## 8. Can this approach be used for other categories?

Yes. The same method can be used for other MVTec categories or new manufacturing products, provided that suitable normal images are available.

For each new category:

1. Add the category using the same dataset structure.
2. Collect enough defect-free images under realistic camera and lighting conditions.
3. Run the same preprocessing and ResNet18 feature extraction.
4. Build a new memory bank for that category.
5. Keep normal calibration images separate from fitting images.
6. Calculate a category-specific image threshold and pixel threshold.
7. Evaluate on defect examples that were not used for calibration.
8. Review recall and false negatives, not accuracy alone.
9. Tune the category if it misses too many defects.

The algorithm can be reused, but the normal reference data and thresholds must be created separately for each category.

## 9. What is shared and what is category-specific?

### Shared across categories

- Image resizing and preprocessing pipeline.
- ImageNet-pretrained ResNet18 backbone.
- ResNet layers used for local features.
- PatchCore nearest-normal-patch comparison method.
- Heatmap and region-generation logic.
- Evaluation and reporting format.

### Separate for each category

- Normal training images.
- PatchCore memory bank.
- Image anomaly threshold.
- Pixel anomaly threshold.
- Final performance results.

This design is practical because a new product can be added without retraining the entire feature extractor from zero.

## 10. Limitations and next steps

The current notebooks detect whether an image looks abnormal and where the abnormal area may be. They do not yet provide a fully reliable named defect type for every failure mode.

Recommended next steps:

- Add more categories and more normal production images.
- Investigate why screw and capsule recall is low.
- Tune thresholds using a larger calibration set.
- Test different lighting, camera angles, and product orientations.
- Compare results using the same data split for every experiment.
- Add known defect-type classification when labelled defect examples are available.
- Validate the final model on real production images before deployment.

YOLO is not used in these notebooks. It could be considered later if the project needs object detection or classification of known defect types. PatchCore is currently being used for detecting unknown or previously unseen visual deviations.

## 11. Short explanation for the mentor

> I started with a simple global-feature anomaly-detection baseline in Stage 1. In Stage 2, I improved it with PatchCore, which compares local ResNet feature patches against a memory bank made only from normal images. This makes it better suited to small defects and also produces heatmaps showing where the defect may be. In Stage 3, I reused the same method across cable, bottle, screw, and capsule. The model structure is shared, but each category has its own normal memory bank and thresholds. The experiment shows that the approach can be extended to other categories, although each new category needs enough normal data and separate calibration. Bottle and cable performed well, while screw and capsule need more tuning because their recall is currently low.

## 12. Files and outputs

- `notebooks/VisionInspect_AI_Stage1_Anomaly_Detection.ipynb` — baseline global-feature method.
- `notebooks/VisionInspect_AI_Stage2_PatchCore_Anomaly_Detection.ipynb` — cable PatchCore experiment.
- `notebooks/VisionInspect_AI_Stage3_Multi_Category_PatchCore.ipynb` — four-category PatchCore experiment.
- `notebooks/artifacts_stage2_patchcore/` — Stage 2 configuration, metrics, and memory bank.
- `notebooks/artifacts_stage3_multi_category/` — Stage 3 configuration and per-category metrics.

