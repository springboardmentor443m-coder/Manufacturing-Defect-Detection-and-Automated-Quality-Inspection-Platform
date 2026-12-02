
// ==========================================
// 1. GET HTML ELEMENTS
// ==========================================

const inspectionForm = document.getElementById("inspectionForm");
const productSelect = document.getElementById("product");
const imageFile = document.getElementById("imageFile");
const uploadArea = document.getElementById("uploadArea");
const uploadContent = document.getElementById("uploadContent");
const imagePreview = document.getElementById("imagePreview");
const fileName = document.getElementById("fileName");

const inspectButton = document.getElementById("inspectButton");
const loading = document.getElementById("loading");
const errorMessage = document.getElementById("errorMessage");
const resultSection = document.getElementById("resultSection");

const resultProduct = document.getElementById("resultProduct");
const prediction = document.getElementById("prediction");
const anomalyScore = document.getElementById("anomalyScore");
const predictionBadge = document.getElementById("predictionBadge");


// ==========================================
// 2. API CONFIGURATION
// ==========================================

const API_URL = "http://127.0.0.1:8000/predict";


// ==========================================
// 3. IMAGE UPLOAD AND PREVIEW
// ==========================================

uploadArea.addEventListener("click", () => {
    imageFile.click();
});

imageFile.addEventListener("change", () => {

    const file = imageFile.files[0];

    if (!file) {
        return;
    }

    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/bmp"
    ];

    if (!allowedTypes.includes(file.type)) {
        showError("Please select a JPG, PNG or BMP image.");
        imageFile.value = "";
        return;
    }

    hideError();

    const imageURL = URL.createObjectURL(file);

    imagePreview.src = imageURL;
    imagePreview.style.display = "block";

    uploadContent.style.display = "none";

    fileName.textContent = file.name;

    resultSection.classList.add("hidden");
});


// ==========================================
// 4. FORM SUBMISSION
// ==========================================

inspectionForm.addEventListener("submit", async (event) => {

    event.preventDefault();

    const product = productSelect.value;
    const file = imageFile.files[0];

    // Validate product selection
    if (!product) {
        showError("Please select a product.");
        return;
    }

    // Validate image selection
    if (!file) {
        showError("Please upload a product image.");
        return;
    }

    // Prepare form data
    const formData = new FormData();

    formData.append("product", product);
    formData.append("file", file);

    // Show loading state
    hideError();

    resultSection.classList.add("hidden");
    loading.classList.remove("hidden");

    inspectButton.disabled = true;
    inspectButton.textContent = "Inspecting...";

    try {

        // Send image to FastAPI backend
        const response = await fetch(API_URL, {
            method: "POST",
            body: formData
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Prediction request failed."
            );
        }

        if (!data.success || !data.result) {
            throw new Error("Unexpected response from backend.");
        }

        // Display prediction
        displayResult(data.result);

    } catch (error) {

        console.error("Prediction error:", error);

        showError(
            error.message.includes("Failed to fetch")
                ? "Cannot connect to the backend. Make sure FastAPI is running."
                : error.message
        );

    } finally {

        loading.classList.add("hidden");

        inspectButton.disabled = false;
        inspectButton.textContent = "Inspect Product →";
    }

});


// ==========================================
// 5. DISPLAY PREDICTION RESULT
// ==========================================

function displayResult(result) {

    resultProduct.textContent =
        "Product: " + result.product;

    prediction.textContent =
        result.prediction;

    anomalyScore.textContent =
        "Anomaly Score: " + result.anomaly_score.toFixed(6);

    if (result.prediction === "Defective") {

        prediction.style.color = "#dc2626";

        predictionBadge.textContent = "DEFECT DETECTED";

        predictionBadge.style.background = "#fee2e2";
        predictionBadge.style.color = "#b91c1c";

    } else {

        prediction.style.color = "#159b91";

        predictionBadge.textContent = "QUALITY APPROVED";

        predictionBadge.style.background = "#d1fae5";
        predictionBadge.style.color = "#047857";
    }

    resultSection.classList.remove("hidden");

    resultSection.scrollIntoView({
        behavior: "smooth",
        block: "center"
    });
}


// ==========================================
// 6. ERROR MESSAGE FUNCTIONS
// ==========================================

function showError(message) {

    errorMessage.textContent = message;

    errorMessage.classList.remove("hidden");
}

function hideError() {

    errorMessage.classList.add("hidden");
}


// ==========================================
// 7. INITIALIZATION
// ==========================================

console.log("VisionInspect AI frontend loaded successfully!");
