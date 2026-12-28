
const API_URL = "http://127.0.0.1:8000";

// ==========================================
// HTML ELEMENTS
// ==========================================

const productSelect = document.getElementById("product");
const imageInput = document.getElementById("imageInput");
const uploadArea = document.getElementById("uploadArea");
const imagePreview = document.getElementById("imagePreview");
const previewContainer = document.getElementById("previewContainer");
const fileName = document.getElementById("fileName");
const analyzeBtn = document.getElementById("analyzeBtn");
const message = document.getElementById("message");

const resultPlaceholder = document.getElementById("resultPlaceholder");
const resultContent = document.getElementById("resultContent");
const resultBadge = document.getElementById("resultBadge");

const predictionElement = document.getElementById("prediction");
const anomalyScoreElement = document.getElementById("anomalyScore");
const thresholdElement = document.getElementById("threshold");

// New: Defect classification elements
const defectTypeElement = document.getElementById("defectType");
const classificationConfidenceElement =
    document.getElementById("classificationConfidence");

const heatmapCanvas = document.getElementById("heatmapCanvas");

const overlayImage = document.getElementById("overlayImage");
const overlayCanvas = document.getElementById("overlayCanvas");

const segmentationCanvas = document.getElementById("segmentationCanvas");
const defectAreaElement = document.getElementById("defectArea");
const segmentationStatusElement =
    document.getElementById("segmentationStatus");

let selectedFile = null;
let previewURL = null;


// ==========================================
// LOAD PRODUCTS FROM BACKEND
// ==========================================

async function loadProducts() {

    try {

        const response = await fetch(`${API_URL}/products`);

        if (!response.ok) {
            throw new Error("Unable to load products");
        }

        const data = await response.json();

        productSelect.innerHTML = "";

        data.products.forEach(product => {

            const option = document.createElement("option");

            option.value = product;

            option.textContent = product
                .replace("_", " ")
                .replace(/\b\w/g, char => char.toUpperCase());

            productSelect.appendChild(option);

        });

        message.textContent =
            "Connected to VisionInspect AI backend.";

    } catch (error) {

        message.textContent =
            "Backend connection failed. Please start the FastAPI server.";

        console.error(error);

    }

}


// ==========================================
// IMAGE UPLOAD
// ==========================================

// Open file picker
uploadArea.addEventListener("click", () => {
    imageInput.click();
});


// Handle file selection
imageInput.addEventListener("change", event => {

    handleFile(event.target.files[0]);

});


// Drag and drop
uploadArea.addEventListener("dragover", event => {

    event.preventDefault();

    uploadArea.classList.add("dragover");

});


uploadArea.addEventListener("dragleave", () => {

    uploadArea.classList.remove("dragover");

});


uploadArea.addEventListener("drop", event => {

    event.preventDefault();

    uploadArea.classList.remove("dragover");

    handleFile(event.dataTransfer.files[0]);

});


// ==========================================
// FILE VALIDATION AND PREVIEW
// ==========================================

function handleFile(file) {

    if (!file) return;

    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/webp"
    ];

    if (!allowedTypes.includes(file.type)) {

        message.textContent =
            "Please select a JPG, PNG or WEBP image.";

        return;

    }

    selectedFile = file;

    // Release previous preview URL
    if (previewURL) {
        URL.revokeObjectURL(previewURL);
    }

    previewURL = URL.createObjectURL(file);

    imagePreview.src = previewURL;

    fileName.textContent = file.name;

    previewContainer.style.display = "block";

    message.textContent = "Image selected successfully.";

    // Reset previous results
    resultPlaceholder.style.display = "flex";
    resultContent.style.display = "none";

    resultBadge.textContent = "Awaiting Inspection";
    resultBadge.className = "result-badge";

    resetResults();

}


// ==========================================
// RESET RESULT CANVASES
// ==========================================

function resetResults() {

    const canvases = [
        heatmapCanvas,
        overlayCanvas,
        segmentationCanvas
    ];

    canvases.forEach(canvas => {

        if (!canvas) return;

        const ctx = canvas.getContext("2d");

        ctx.clearRect(
            0,
            0,
            canvas.width,
            canvas.height
        );

    });

    if (overlayImage) {
        overlayImage.removeAttribute("src");
    }

    // Reset segmentation information
    defectAreaElement.textContent = "--";

    segmentationStatusElement.textContent = "--";

    // Reset classification information
    defectTypeElement.textContent = "--";

    classificationConfidenceElement.textContent = "--";

    // Reset prediction information
    predictionElement.textContent = "--";

    anomalyScoreElement.textContent = "--";

    thresholdElement.textContent = "--";

}


// ==========================================
// ANALYZE PRODUCT
// ==========================================

analyzeBtn.addEventListener("click", async () => {

    if (!selectedFile) {

        message.textContent =
            "Please upload an image first.";

        return;

    }

    const product = productSelect.value;

    const formData = new FormData();

    formData.append("product", product);

    formData.append("file", selectedFile);

    analyzeBtn.disabled = true;

    analyzeBtn.textContent = "Analyzing Image...";

    message.textContent =
        "PatchCore, U-Net and ResNet18 are analyzing your product. Please wait...";

    try {

        const response = await fetch(`${API_URL}/predict`, {

            method: "POST",

            body: formData

        });

        const data = await response.json();

        if (!response.ok) {

            throw new Error(
                data.detail || "Prediction failed"
            );

        }

        // Validate model outputs
        if (!Array.isArray(data.heatmap) || data.heatmap.length === 0) {
            throw new Error("Anomaly heatmap is missing from API response.");
        }

        if (!Array.isArray(data.segmentation_mask) ||
            data.segmentation_mask.length === 0) {
            throw new Error("U-Net segmentation mask is missing from API response.");
        }

        displayResults(data);

        message.textContent =
            "Inspection completed successfully!";

    } catch (error) {

        console.error("Prediction error:", error);

        message.textContent =
            `Error: ${error.message}. Check the backend server.`;

    } finally {

        analyzeBtn.disabled = false;

        analyzeBtn.textContent = "✦ Analyze Product";

    }

});


// ==========================================
// DISPLAY ALL RESULTS
// ==========================================

function displayResults(data) {

    resultPlaceholder.style.display = "none";

    resultContent.style.display = "block";

    // ======================================
    // PATCHCORE ANOMALY DETECTION
    // ======================================

    predictionElement.textContent = data.prediction;

    predictionElement.className =
        data.prediction === "Normal"
            ? "normal-text"
            : "defective-text";

    anomalyScoreElement.textContent =
        Number(data.anomaly_score).toFixed(4);

    thresholdElement.textContent =
        Number(data.threshold).toFixed(4);

    resultBadge.textContent = data.prediction;

    resultBadge.className =
        `result-badge ${data.prediction.toLowerCase()}`;


    // ======================================
    // RESNET18 DEFECT CLASSIFICATION
    // ======================================

    if (data.prediction === "Defective") {

        const defectType = data.defect_type || "Unknown";

        defectTypeElement.textContent =
            defectType
                .replace(/_/g, " ")
                .replace(/\b\w/g, char => char.toUpperCase());

        const confidence = Number(data.classification_confidence);

        classificationConfidenceElement.textContent =
            Number.isFinite(confidence)
                ? `${confidence.toFixed(2)}%`
                : "--";

    } else {

        defectTypeElement.textContent = "No defect";

        classificationConfidenceElement.textContent = "--";

    }


    // ======================================
    // PATCHCORE VISUALIZATIONS
    // ======================================

    drawHeatmap(data.heatmap);

    drawOverlay(data.heatmap);


    // ======================================
    // INDEPENDENT U-NET SEGMENTATION
    // ======================================

    drawSegmentation(
        data.segmentation_mask,
        data.prediction,
        data.defect_area_percentage
    );

}


// ==========================================
// PATCHCORE ANOMALY HEATMAP
// ==========================================

function drawHeatmap(heatmap) {

    const ctx = heatmapCanvas.getContext("2d");

    const rows = heatmap.length;

    const cols = heatmap[0].length;

    heatmapCanvas.width = cols;

    heatmapCanvas.height = rows;

    const imageData = ctx.createImageData(cols, rows);

    for (let y = 0; y < rows; y++) {

        for (let x = 0; x < cols; x++) {

            const value = heatmap[y][x];

            const index = (y * cols + x) * 4;

            let red, green, blue;

            // Blue -> Yellow -> Red
            if (value < 128) {

                const t = value / 128;

                red = Math.round(255 * t);

                green = Math.round(180 * t);

                blue = Math.round(255 * (1 - t));

            } else {

                const t = (value - 128) / 127;

                red = 255;

                green = Math.round(180 * (1 - t));

                blue = 0;

            }

            imageData.data[index] = red;

            imageData.data[index + 1] = green;

            imageData.data[index + 2] = blue;

            imageData.data[index + 3] = 255;

        }

    }

    ctx.putImageData(imageData, 0, 0);

}


// ==========================================
// PATCHCORE DEFECT LOCALIZATION OVERLAY
// ==========================================

function drawOverlay(heatmap) {

    const ctx = overlayCanvas.getContext("2d");

    const rows = heatmap.length;

    const cols = heatmap[0].length;

    overlayImage.src = imagePreview.src;

    overlayCanvas.width = cols;

    overlayCanvas.height = rows;

    const imageData = ctx.createImageData(cols, rows);

    for (let y = 0; y < rows; y++) {

        for (let x = 0; x < cols; x++) {

            const value = heatmap[y][x];

            const index = (y * cols + x) * 4;

            if (value < 100) {

                imageData.data[index + 3] = 0;

                continue;

            }

            const intensity = Math.min(
                1,
                (value - 100) / 155
            );

            imageData.data[index] = 255;

            imageData.data[index + 1] =
                Math.round(180 * (1 - intensity));

            imageData.data[index + 2] = 0;

            imageData.data[index + 3] =
                Math.round(40 + intensity * 150);

        }

    }

    ctx.putImageData(imageData, 0, 0);

}


// ==========================================
// U-NET BINARY SEGMENTATION
// ==========================================

function drawSegmentation(mask, prediction, apiDefectArea) {

    const ctx = segmentationCanvas.getContext("2d");

    const rows = mask.length;

    const cols = mask[0].length;

    segmentationCanvas.width = cols;

    segmentationCanvas.height = rows;

    const imageData = ctx.createImageData(cols, rows);

    let defectPixels = 0;

    const totalPixels = rows * cols;

    // Normal images must display an entirely black mask.
    const isNormal = prediction === "Normal";

    for (let y = 0; y < rows; y++) {

        for (let x = 0; x < cols; x++) {

            const index = (y * cols + x) * 4;

            const isDefect =
                !isNormal && Number(mask[y][x]) > 0;

            if (isDefect) {

                // White = Defect
                imageData.data[index] = 255;

                imageData.data[index + 1] = 255;

                imageData.data[index + 2] = 255;

                defectPixels++;

            } else {

                // Black = Background
                imageData.data[index] = 0;

                imageData.data[index + 1] = 0;

                imageData.data[index + 2] = 0;

            }

            imageData.data[index + 3] = 255;

        }

    }

    ctx.putImageData(imageData, 0, 0);


    // ======================================
    // DEFECT AREA CALCULATION
    // ======================================

    const calculatedArea =
        (defectPixels / totalPixels) * 100;

    const apiArea = Number(apiDefectArea);

    const defectPercentage =
        isNormal
            ? 0
            : (
                apiDefectArea !== null &&
                apiDefectArea !== undefined &&
                Number.isFinite(apiArea)
                    ? apiArea
                    : calculatedArea
            );

    defectAreaElement.textContent =
        `${defectPercentage.toFixed(2)}%`;


    // ======================================
    // SEGMENTATION STATUS
    // ======================================

    if (isNormal) {

        segmentationStatusElement.textContent =
            "No Defect";

        segmentationStatusElement.className =
            "normal-text";

    } else if (defectPixels > 0) {

        segmentationStatusElement.textContent =
            "Defect Detected";

        segmentationStatusElement.className =
            "defective-text";

    } else {

        segmentationStatusElement.textContent =
            "No Region Segmented";

        segmentationStatusElement.className =
            "normal-text";

    }

}


// ==========================================
// INITIALIZE DASHBOARD
// ==========================================

loadProducts();
