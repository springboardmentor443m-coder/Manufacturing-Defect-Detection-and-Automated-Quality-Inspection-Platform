# DefectIQ Demo Script

## Recording length: 7–10 minutes

### 00:00–00:30 — Introduction

“Hello, I am Tanisha Sharma. This project is DefectIQ, an automated manufacturing defect detection and quality inspection platform.

The system accepts product images, detects abnormal regions, localizes defects with visual evidence, classifies the defect type, estimates severity, and produces a quality decision.”

### 00:30–01:15 — Landing page

Show the hero section, workflow and product categories.

“The landing page explains the industrial problem: manual inspection can be slow and inconsistent. DefectIQ supports the first inspection stage using computer vision while keeping a human in the loop for uncertain cases.

The platform includes image acquisition, preprocessing, anomaly detection, classification, severity scoring, review, reporting and analytics.”

### 01:15–02:45 — Behind the Intelligence

Open the architecture section and press **Play workflow**.

“This is the implemented Python pipeline, not a notebook-only demonstration. An image enters the system, is validated and transformed, and then passes through the trained inspection components.”

Explain the stages:

1. **Image enters:** receives an uploaded or MVTec product image.
2. **Validate and transform:** prepares the image for model inference.
3. **Extract features:** uses the ResNet-18 feature backbone.
4. **Score normality:** PatchCore compares features with learned normal-product representations.
5. **Localize evidence:** generates an anomaly heatmap and connected defect regions.
6. **Name the defect:** the classifier predicts the defect category.
7. **Assess severity:** calculates an explainable severity score from the detected evidence.
8. **Make the decision:** produces the final quality-control result.

“The Play Workflow highlights each stage, animates the data path and opens a short explanation automatically.”

Switch to **Model training**.

“The training view shows how normal product images are processed, how feature representations are built, how thresholds are calibrated, how the classifier is trained and how the saved artifacts are used during inference.”

### 02:45–03:45 — Results

Show the performance section, charts and evaluation visuals.

“This section presents the verified experimental results. Dataset counts are shown separately from model metrics. The charts allow us to review performance across product categories and understand the evaluation split used.”

“I am showing the results produced by the project evaluation files, rather than inventing or estimating metrics.”

### 03:45–04:45 — Intelligence in Action

Show a defective example and a normal example.

“The gallery compares the original product image with the model input and generated evidence. For a defective example, the heatmap highlights the suspicious region and the connected-region output shows where the anomaly was localized. The classifier and severity module then contribute to the final decision.”

“For a normal example, the anomaly evidence remains low and the product is treated as acceptable according to the decision logic.”

### 04:45–06:15 — Live inspection

Open the inspection or upload page and select a supported MVTec category.

“For a reliable demonstration, I am using a verified image from a supported MVTec category. An unrelated internet image may be outside the training distribution and should not be used as evidence of model performance.”

Upload the image and run inspection.

“The backend now preprocesses the image, extracts features, calculates the anomaly score, creates the heatmap, localizes the evidence, predicts the defect type, estimates severity and stores the inspection result.”

Show the result page.

“The result includes the original image, visual defect evidence, anomaly information, classification, severity and final quality decision. This makes the decision traceable instead of presenting only a label.”

### 06:15–07:00 — Batch workflow

Open the batch page.

“The batch workflow allows multiple product images to be inspected together. It records the product category, image count, source and inspection status so a quality user can track a complete lot.”

### 07:00–07:45 — Reports and analytics

Open reports and analytics.

“Reports convert individual predictions into a quality record. Analytics summarises pass and reject outcomes, defect categories, severity distribution and production trends.”

### 07:45–08:30 — Dataset and models

Open the dataset and models pages.

“The dataset page documents the product categories and image organisation. The models page shows the trained model artifacts and their purpose. Each product category has its own learned inspection behaviour because products have different normal appearances and defect patterns.”

### 08:30–09:00 — Closing

“The complete workflow is: image acquisition, validation, preprocessing, feature extraction, anomaly scoring, defect localization, classification, severity assessment and quality decision.

DefectIQ combines computer-vision inference, visual evidence, human review and production reporting into one industrial inspection platform. This completes my demonstration.”

## Recording checklist

- Start the backend and frontend before recording.
- Use one verified defective MVTec image and one verified normal image.
- Keep the architecture section open before starting the recording.
- Demonstrate **Play workflow**, **Pause**, **Replay** and **Fullscreen**.
- Do not show passwords, tokens, `.env` files or private keys.
- Do not claim that notebooks run the website; the final runtime pipeline is under `backend/app` and `backend/scripts`.
