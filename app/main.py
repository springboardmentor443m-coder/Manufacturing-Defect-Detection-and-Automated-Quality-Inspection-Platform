from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
from uuid import UUID, uuid4
from html import escape

import numpy as np
import segmentation_models_pytorch as smp
import torch
from anomalib.engine import Engine
from anomalib.models import Patchcore
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from torch.nn import functional as F

from dotenv import load_dotenv
from google import genai

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Image as ReportImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from pydantic import BaseModel


# ==========================================
# GEMINI AI CONFIGURATION
# ==========================================

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

gemini_client = (
    genai.Client(api_key=GEMINI_API_KEY)
    if GEMINI_API_KEY
    else None
)

GEMINI_MODEL = "gemini-2.5-flash"


# ==========================================
# PROJECT DIRECTORIES
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent

TEMPLATE_DIR = APP_DIR / "templates"
STATIC_DIR = APP_DIR / "static"

DATA_DIR = PROJECT_DIR / "data"
INSPECTION_DIR = DATA_DIR / "inspections"

DATA_DIR.mkdir(parents=True, exist_ok=True)
INSPECTION_DIR.mkdir(parents=True, exist_ok=True)

ALERTS_FILE = DATA_DIR / "alerts.json"
NOTIFICATIONS_FILE = DATA_DIR / "notifications.json"

if not ALERTS_FILE.exists():
    ALERTS_FILE.write_text("[]", encoding="utf-8")

if not NOTIFICATIONS_FILE.exists():
    NOTIFICATIONS_FILE.write_text("[]", encoding="utf-8")


# ==========================================
# REVIEW MODEL
# ==========================================

class ReviewSubmission(BaseModel):
    reviewer_name: str
    final_decision: str
    notes: str = ""


# ==========================================
# ALERT STORAGE
# ==========================================

def save_alert(
    inspection_id: str,
    alert_type: str,
    message: str
):
    """Save an inspection or human-review alert."""

    try:
        alerts = json.loads(
            ALERTS_FILE.read_text(encoding="utf-8")
        )

        if not isinstance(alerts, list):
            alerts = []

    except (OSError, json.JSONDecodeError):
        alerts = []

    alert = {
        "alert_id": str(uuid4()),
        "inspection_id": inspection_id,
        "type": alert_type,
        "message": message,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "is_read": False,
    }

    alerts.append(alert)

    ALERTS_FILE.write_text(
        json.dumps(alerts, indent=2),
        encoding="utf-8",
    )

    return alert


def save_notification(
    inspection_id: str,
    message: str,
    source: str
):
    """Save an inspection notification."""

    try:
        notifications = json.loads(
            NOTIFICATIONS_FILE.read_text(encoding="utf-8")
        )

        if not isinstance(notifications, list):
            notifications = []

    except (OSError, json.JSONDecodeError):
        notifications = []

    notification = {
        "notification_id": str(uuid4()),
        "inspection_id": inspection_id,
        "message": message,
        "source": source,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "is_read": False,
    }

    notifications.append(notification)

    NOTIFICATIONS_FILE.write_text(
        json.dumps(notifications, indent=2),
        encoding="utf-8",
    )

    return notification


# ==========================================
# FASTAPI APPLICATION
# ==========================================

STATIC_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="VisionInspect AI")

app.mount(
    "/static",
    StaticFiles(directory=STATIC_DIR),
    name="static",
)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_PATHS = {
    "bottle": PROJECT_DIR / "models" / "bottle_unet_best.pt",
    "metal_nut": PROJECT_DIR / "models" / "metal_nut_unet_best.pt",
    "tile": PROJECT_DIR / "models" / "tile_unet_best.pt",
}

PATCHCORE_MODEL_PATHS = {
    "bottle": PROJECT_DIR / "models" / "bottle_patchcore.pt",
    "metal_nut": PROJECT_DIR / "models" / "metal_nut_patchcore.pt",
    "tile": PROJECT_DIR / "models" / "tile_patchcore.pt",
}

IMAGE_SIZE = 256

UNET_PIXEL_THRESHOLDS = {
    "bottle": 0.13095448166131973,
    "metal_nut": 0.9932163000106813,
    "tile": 0.3391781926155093,
}

PATCHCORE_PIXEL_THRESHOLDS = {
    "bottle": 38.057870864868164,
    "metal_nut": 39.25307090759279,
    "tile": 40.60513401031494,
}

MAX_IMAGE_BYTES = 15 * 1024 * 1024

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ==========================================
# LOAD U-NET MODELS
# ==========================================

unets = {}

for category_name, checkpoint_path in MODEL_PATHS.items():

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"U-Net checkpoint not found: {checkpoint_path}"
        )

    network = smp.Unet(
        encoder_name="resnet18",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    ).to(device)

    network.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=True,
        )
    )

    network.eval()
    unets[category_name] = network


# ==========================================
# LOAD PATCHCORE MODELS
# ==========================================

patchcore_models = {}

for category_name, checkpoint_path in PATCHCORE_MODEL_PATHS.items():

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"PatchCore checkpoint not found: {checkpoint_path}"
        )

    network = Patchcore(
        backbone="wide_resnet50_2",
        layers=["layer2", "layer3"],
        pre_trained=False,
        coreset_sampling_ratio=0.1,
        num_neighbors=9,
        post_processor=False,
        evaluator=False,
        visualizer=False,
    )

    network.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )
    )

    network.eval()
    patchcore_models[category_name] = network


patchcore_engine = Engine(
    accelerator="cpu",
    devices=1,
    enable_progress_bar=False,
    default_root_dir=str(
        PROJECT_DIR / "data" / "patchcore_runs"
    ),
)


# ==========================================
# PAGE FILE HANDLER
# ==========================================

def page_file(filename: str) -> FileResponse:

    template_path = TEMPLATE_DIR / filename
    static_path = STATIC_DIR / filename

    if template_path.is_file():
        return FileResponse(template_path)

    if static_path.is_file():
        return FileResponse(static_path)

    raise HTTPException(
        status_code=404,
        detail=f"Page file not found: {filename}",
    )


# ==========================================
# INSPECTION PATH VALIDATION
# ==========================================

def get_report_path(inspection_id: str) -> Path:

    try:
        safe_id = str(UUID(inspection_id))

    except (ValueError, TypeError):
        raise HTTPException(
            status_code=404,
            detail="Inspection not found",
        )

    return INSPECTION_DIR / safe_id / "report.json"


# ==========================================
# HEATMAP GENERATION
# ==========================================

def create_relative_heatmap(
    score_map: np.ndarray,
    output_size: tuple[int, int],
) -> Image.Image:

    values = np.asarray(score_map, dtype=np.float32)

    values = np.nan_to_num(
        values,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    low = float(values.min())
    high = float(values.max())

    if high > low:
        values = (values - low) / (high - low)
    else:
        values = np.zeros_like(values)

    red = np.clip(
        1.5 - np.abs(4.0 * values - 3.0),
        0.0,
        1.0,
    )

    green = np.clip(
        1.5 - np.abs(4.0 * values - 2.0),
        0.0,
        1.0,
    )

    blue = np.clip(
        1.5 - np.abs(4.0 * values - 1.0),
        0.0,
        1.0,
    )

    rgb = np.stack(
        (red, green, blue),
        axis=-1,
    )

    rgb = (rgb * 255).astype(np.uint8)

    return Image.fromarray(rgb).resize(
        output_size,
        Image.Resampling.BILINEAR,
    )


# ==========================================
# GEMINI AI QUALITY INSIGHTS
# ==========================================

def generate_ai_quality_insights(
    category: str,
    anomaly_detected: bool,
    defect_area: float,
    model: str
):

    prompt = f"""
You are an AI Quality Inspection Assistant for a
manufacturing defect detection system.

Analyze these inspection results:

Product category: {category}
Anomaly detected: {anomaly_detected}
Defect area percentage: {defect_area:.4f}%
Detection model: {model}

Generate:

1. An alert explaining the screening result.
2. A notification describing the inspection status.
3. Five practical recommendations for further inspection.

Return only valid JSON in this format:

{{
    "alert": {{
        "type": "warning or success",
        "message": "Alert message"
    }},
    "notification": "Notification message",
    "recommendations": [
        "Recommendation 1",
        "Recommendation 2",
        "Recommendation 3",
        "Recommendation 4",
        "Recommendation 5"
    ],
    "human_review_required": false,
    "human_review_optional": true
}}

Important:
- Do not claim that a defect is confirmed.
- Do not guarantee a defect-free product.
- Do not provide machine repair instructions.
- Human review is optional.
- The AI result is a screening result, not a final
  certified quality decision.
- Do not tell the user that human review is compulsory.
- Use the actual inspection values.
"""

    try:

        if gemini_client is None:
            raise RuntimeError(
                "GEMINI_API_KEY is not configured."
            )

        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={
                "response_mime_type": "application/json"
            },
        )

        result_text = response.text

        if not result_text:
            raise ValueError(
                "Gemini returned an empty response."
            )

        ai_result = json.loads(result_text.strip())

        if not isinstance(ai_result, dict):
            raise ValueError(
                "Gemini response is not a JSON object."
            )

        alert = ai_result.get("alert")

        if not isinstance(alert, dict):
            raise ValueError(
                "Gemini alert is missing or invalid."
            )

        if not alert.get("message"):
            raise ValueError(
                "Gemini alert message is missing."
            )

        recommendations = ai_result.get("recommendations")

        if (
            not isinstance(recommendations, list)
            or not recommendations
        ):
            raise ValueError(
                "Gemini recommendations are missing."
            )

        ai_result["alert"]["type"] = (
            "warning" if anomaly_detected else "success"
        )

        ai_result["notification"] = str(
            ai_result.get("notification", "")
        )

        ai_result["recommendations"] = [
            str(item) for item in recommendations
        ]

        ai_result["human_review_required"] = False
        ai_result["human_review_optional"] = True
        ai_result["source"] = "gemini"

        print(
            "Gemini AI insights generated successfully."
        )

        return ai_result

    except Exception as error:

        print(
            "GEMINI AI ERROR:",
            type(error).__name__,
            str(error),
        )

        return {
            "alert": {
                "type": "warning",
                "message": (
                    "Gemini analysis is currently unavailable. "
                    "The model screening result is available, "
                    "and optional human review can be performed."
                ),
            },
            "notification": (
                "Inspection completed. AI-generated insights "
                "are currently unavailable. You can view the "
                "screening result and optionally submit a "
                "human review."
            ),
            "recommendations": [
                "Examine the original inspection image.",
                "Review the predicted defect mask.",
                "Check the anomaly heatmap and defect overlay.",
                "Compare the result with standard quality criteria.",
                "Optionally record a human review decision.",
            ],
            "human_review_required": False,
            "human_review_optional": True,
            "source": "fallback",
        }


# ==========================================
# REWORK / REPAIR ASSESSMENT RECOMMENDATIONS
# ==========================================

def generate_recommendations(
    category: str,
    anomaly_detected: bool,
    defect_area: float,
    model: str
):

    category_checks = {
        "bottle": [
            "Reinspect the bottle surface.",
            "Check the neck, base and visible edges.",
        ],
        "metal_nut": [
            "Reinspect the nut surface and edges.",
            "Check the threads and overall shape.",
        ],
        "tile": [
            "Reinspect the tile surface.",
            "Check the corners and visible edges.",
        ],
    }

    if anomaly_detected:

        return {
            "status": "POSSIBLE ANOMALY FLAGGED",
            "title": "Possible defect detected",
            "category": category,
            "model_used": model,
            "defect_area_percent": round(defect_area, 4),
            "human_review_required": False,
            "human_review_optional": True,
            "recommended_actions": [
                "Examine the original image and predicted defect mask.",
                *category_checks.get(
                    category,
                    ["Reinspect the product surface."],
                ),
                "Refer the product to the quality team if needed.",
                "Perform another inspection after approved rework.",
                "Optionally record a human review decision.",
            ],
            "notice": (
                "These are screening recommendations, not a "
                "confirmed defect diagnosis or automatic "
                "repair instruction."
            ),
        }

    return {
        "status": "NO ANOMALY FLAGGED",
        "title": "No defect flagged during model screening",
        "category": category,
        "model_used": model,
        "defect_area_percent": round(defect_area, 4),
        "human_review_required": False,
        "human_review_optional": True,
        "recommended_actions": [
            "Verify the original image and screening result.",
            "Check that the complete product is visible.",
            "Follow the standard quality inspection procedure.",
            "Optionally record a human review decision.",
        ],
        "notice": (
            "No anomaly was flagged by the model. This does "
            "not guarantee that the product is defect-free."
        ),
    }


# ==========================================
# HEALTH AND HTML PAGES
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "ok",
        "service": "VisionInspect AI",
        "gemini_configured": gemini_client is not None,
    }


@app.get("/")
def home():
    return page_file("index.html")


@app.get("/inspect")
def inspection_page():
    return page_file("inspect.html")


@app.get("/history")
def history_page():
    return page_file("history.html")


@app.get("/history/{inspection_id}")
def inspection_detail_page(inspection_id: str):

    get_report_path(inspection_id)

    return page_file("inspection_detail.html")


@app.get("/reports")
def reports_page():
    return page_file("reports.html")


# ==========================================
# ALERT API
# ==========================================

@app.get("/alerts")
def get_alert_history():

    try:
        alerts = json.loads(
            ALERTS_FILE.read_text(encoding="utf-8")
        )

        if not isinstance(alerts, list):
            alerts = []

    except (OSError, json.JSONDecodeError):
        alerts = []

    alerts.sort(
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )

    return alerts


# ==========================================
# NOTIFICATION API
# ==========================================

@app.get("/notifications")
def get_notifications():

    try:
        notifications = json.loads(
            NOTIFICATIONS_FILE.read_text(
                encoding="utf-8"
            )
        )

        if not isinstance(notifications, list):
            notifications = []

    except (OSError, json.JSONDecodeError):
        notifications = []

    notifications.sort(
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )

    return notifications


# ==========================================
# INSPECTION HISTORY API
# ==========================================

@app.get("/inspections")
def list_inspections():

    history = []

    for report_path in INSPECTION_DIR.glob("*/report.json"):

        try:

            report = json.loads(
                report_path.read_text(encoding="utf-8")
            )

            report["created_at"] = datetime.fromtimestamp(
                report_path.stat().st_mtime,
                tz=timezone.utc,
            ).isoformat()

            history.append(report)

        except (OSError, json.JSONDecodeError):
            continue

    history.sort(
        key=lambda item: item.get("created_at", ""),
        reverse=True,
    )

    return history


@app.get("/inspections/{inspection_id}")
def get_inspection_details(inspection_id: str):

    report_path = get_report_path(inspection_id)

    if not report_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Inspection not found",
        )

    try:

        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError):

        raise HTTPException(
            status_code=500,
            detail="Inspection report could not be read.",
        )

    report["created_at"] = datetime.fromtimestamp(
        report_path.stat().st_mtime,
        tz=timezone.utc,
    ).isoformat()

    return report


# ==========================================
# CREATE INSPECTION
# ==========================================

@app.post("/inspections")
async def create_inspection(
    category: str = Form(...),
    model: str = Form(...),
    image: UploadFile = File(...),
):

    category = category.strip().lower()
    model = model.strip().lower()

    if category not in unets:
        raise HTTPException(
            status_code=400,
            detail="Category must be bottle, metal_nut, or tile.",
        )

    if model not in {"unet", "patchcore"}:
        raise HTTPException(
            status_code=400,
            detail="Model must be unet or patchcore.",
        )

    contents = await image.read()

    if not contents:
        raise HTTPException(
            status_code=400,
            detail="Uploaded image is empty.",
        )

    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(
            status_code=413,
            detail="Image exceeds 15 MB.",
        )

    try:

        with Image.open(BytesIO(contents)) as uploaded:
            original = uploaded.convert("RGB")

    except (UnidentifiedImageError, OSError):

        raise HTTPException(
            status_code=400,
            detail="Please upload a valid image.",
        )

    resized = original.resize(
        (IMAGE_SIZE, IMAGE_SIZE),
        Image.Resampling.BILINEAR,
    )

    pixels = np.asarray(resized).copy()

    tensor = (
        torch.from_numpy(pixels)
        .permute(2, 0, 1)
        .float() / 255.0
    )

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    )[:, None, None]

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    )[:, None, None]

    tensor = (
        (tensor - mean) / std
    ).unsqueeze(0).to(device)

    inspection_id = str(uuid4())

    artifact_dir = INSPECTION_DIR / inspection_id
    artifact_dir.mkdir(parents=True)

    original_path = artifact_dir / "original.png"
    mask_path = artifact_dir / "mask.png"
    heatmap_path = artifact_dir / "heatmap.png"
    overlay_path = artifact_dir / "overlay.png"

    original.save(original_path)

    # --------------------------------------
    # U-NET PREDICTION
    # --------------------------------------

    if model == "unet":

        with torch.inference_mode():

            score_map = torch.sigmoid(
                unets[category](tensor)
            )[0, 0].cpu().numpy()

        anomaly_score = float(score_map.max())

        pixel_threshold = UNET_PIXEL_THRESHOLDS[category]

        threshold_note = (
            "U-Net mask uses the category's validation-selected "
            "pixel threshold. Human review is optional."
        )

    # --------------------------------------
    # PATCHCORE PREDICTION
    # --------------------------------------

    else:

        try:

            predictions = patchcore_engine.predict(
                model=patchcore_models[category],
                data_path=str(original_path),
                return_predictions=True,
            )

        except Exception as exc:

            raise HTTPException(
                status_code=500,
                detail=(
                    "PatchCore prediction failed: "
                    f"{type(exc).__name__}: {exc}"
                ),
            ) from exc

        if not predictions:

            raise HTTPException(
                status_code=500,
                detail="PatchCore returned no prediction.",
            )

        prediction = predictions[0]

        score_map_tensor = (
            prediction.anomaly_map
            .detach()
            .cpu()
            .float()
            .squeeze()
        )

        if score_map_tensor.ndim != 2:

            raise HTTPException(
                status_code=500,
                detail=(
                    "Unexpected PatchCore map shape: "
                    f"{tuple(prediction.anomaly_map.shape)}"
                ),
            )

        score_map = F.interpolate(
            score_map_tensor[None, None],
            size=(IMAGE_SIZE, IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )[0, 0].numpy()

        prediction_score = prediction.pred_score

        if isinstance(prediction_score, torch.Tensor):

            anomaly_score = float(
                prediction_score
                .detach()
                .cpu()
                .reshape(-1)[0]
            )

        else:
            anomaly_score = float(prediction_score)

        pixel_threshold = PATCHCORE_PIXEL_THRESHOLDS[category]

        threshold_note = (
            "PatchCore mask uses the category's validation-selected "
            "pixel threshold. Human review is optional."
        )

    # --------------------------------------
    # DEFECT MASK
    # --------------------------------------

    predicted_mask = score_map >= pixel_threshold

    anomaly_detected = bool(predicted_mask.any())

    quality_status = (
        "FAIL" if anomaly_detected else "PASS"
    )

    defect_pixels = int(predicted_mask.sum())

    area_percent = (
        100.0 * defect_pixels / predicted_mask.size
    )

    # --------------------------------------
    # GEMINI AI INSIGHTS
    # --------------------------------------

    ai_insights = generate_ai_quality_insights(
        category=category,
        anomaly_detected=anomaly_detected,
        defect_area=area_percent,
        model=model,
    )

    # --------------------------------------
    # SAVE VISUAL ARTIFACTS
    # --------------------------------------

    mask_image = Image.fromarray(
        (predicted_mask * 255).astype(np.uint8)
    ).resize(
        original.size,
        Image.Resampling.NEAREST,
    )

    mask_image.save(mask_path)

    create_relative_heatmap(
        score_map,
        original.size,
    ).save(heatmap_path)

    display_image = original.convert("RGBA")

    red_layer = Image.new(
        "RGBA",
        display_image.size,
        (220, 30, 30, 0),
    )

    red_layer.putalpha(
        mask_image.point(
            lambda value: round(value * 110 / 255)
        )
    )

    Image.alpha_composite(
        display_image,
        red_layer,
    ).convert("RGB").save(overlay_path)

    # --------------------------------------
    # INSPECTION RESULT
    # --------------------------------------

    result = {
        "inspection_id": inspection_id,
        "category": category,
        "model": model,
        "anomaly_score": anomaly_score,
        "anomaly_detected": anomaly_detected,
        "quality_status": quality_status,

        # Human review is optional.
        "review_required": False,
        "human_review_required": False,
        "human_review_optional": True,

        "quality_status_note": (
            "This is an AI model screening result. "
            "Human review is optional and can be submitted "
            "when additional verification is needed."
        ),

        "defect_area_percent_of_image": round(
            area_percent,
            4,
        ),

        "decision": "ai_screening",

        "human_review": None,

        "ai_insights": ai_insights,

        "recommendations": ai_insights.get(
            "recommendations",
            [],
        ),

        "pixel_threshold": pixel_threshold,

        "threshold_note": threshold_note,

        "artifacts": {
            "original": (
                f"/inspections/{inspection_id}/artifacts/original"
            ),
            "mask": (
                f"/inspections/{inspection_id}/artifacts/mask"
            ),
            "heatmap": (
                f"/inspections/{inspection_id}/artifacts/heatmap"
            ),
            "overlay": (
                f"/inspections/{inspection_id}/artifacts/overlay"
            ),
        },
    }

    # --------------------------------------
    # SAVE REPORT JSON
    # --------------------------------------

    report_path = artifact_dir / "report.json"

    report_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    # --------------------------------------
    # SAVE AI ALERT
    # --------------------------------------

    ai_alert = ai_insights.get("alert", {})

    save_alert(
        inspection_id=inspection_id,
        alert_type=ai_alert.get("type", "warning"),
        message=ai_alert.get(
            "message",
            "Inspection completed. Human review is optional.",
        ),
    )

    # --------------------------------------
    # SAVE AI NOTIFICATION
    # --------------------------------------

    save_notification(
        inspection_id=inspection_id,
        message=ai_insights.get(
            "notification",
            "Inspection completed. Human review is optional.",
        ),
        source=ai_insights.get("source", "fallback"),
    )

    return result


# ==========================================
# PDF REPORT IMAGE HELPER
# ==========================================

def report_image(path: Path):

    if not path.is_file():
        return "Not available"

    return ReportImage(
        str(path),
        width=78 * mm,
        height=52 * mm,
        kind="proportional",
    )


# ==========================================
# DOWNLOAD INSPECTION PDF
# ==========================================

@app.get("/inspections/{inspection_id}/report.pdf")
def download_inspection_report(inspection_id: str):

    report_path = get_report_path(inspection_id)

    if not report_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Inspection not found.",
        )

    try:

        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError):

        raise HTTPException(
            status_code=500,
            detail="Inspection report could not be read.",
        )

    inspection_dir = report_path.parent

    pdf_path = inspection_dir / "inspection_report.pdf"

    created_at = datetime.fromtimestamp(
        report_path.stat().st_mtime,
        tz=timezone.utc,
    ).strftime("%Y-%m-%d %H:%M UTC")

    styles = getSampleStyleSheet()

    body_style = styles["BodyText"]

    def paragraph(value):
        return Paragraph(
            escape(str(value)),
            body_style,
        )

    details = [
        [
            paragraph("Inspection ID"),
            paragraph(report.get("inspection_id", inspection_id)),
        ],
        [
            paragraph("Date and time"),
            paragraph(created_at),
        ],
        [
            paragraph("Category"),
            paragraph(report.get("category", "Not available")),
        ],
        [
            paragraph("Model"),
            paragraph(report.get("model", "Not available")),
        ],
        [
            paragraph("AI screening status"),
            paragraph(report.get("quality_status", "Not available")),
        ],
        [
            paragraph("Anomaly score"),
            paragraph(report.get("anomaly_score", "Not available")),
        ],
        [
            paragraph("Defect area"),
            paragraph(
                f"{report.get('defect_area_percent_of_image', 'Not available')}%"
            ),
        ],
        [
            paragraph("Pixel threshold"),
            paragraph(report.get("pixel_threshold", "Not available")),
        ],
        [
            paragraph("Decision"),
            paragraph(report.get("decision", "Not available")),
        ],
        [
            paragraph("Threshold note"),
            paragraph(report.get("threshold_note", "Not available")),
        ],
        [
            paragraph("Human review"),
            paragraph(
                "Not submitted"
                if not report.get("human_review")
                else report["human_review"].get(
                    "final_decision", "Submitted"
                ).upper()
            ),
        ],
    ]

    details_table = Table(
        details,
        colWidths=[42 * mm, 125 * mm],
    )

    details_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.HexColor("#edf3f8"),
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.HexColor("#d7e0ea"),
            ),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 7),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
        ])
    )

    image_table = Table(
        [
            [
                paragraph("Original"),
                paragraph("Defect mask"),
            ],
            [
                report_image(inspection_dir / "original.png"),
                report_image(inspection_dir / "mask.png"),
            ],
            [
                paragraph("Relative anomaly heatmap"),
                paragraph("Overlay"),
            ],
            [
                report_image(inspection_dir / "heatmap.png"),
                report_image(inspection_dir / "overlay.png"),
            ],
        ],
        colWidths=[82 * mm, 82 * mm],
    )

    image_table.setStyle(
        TableStyle([
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.HexColor("#d7e0ea"),
            ),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )

    document = SimpleDocTemplate(
        str(pdf_path),
        pagesize=A4,
        rightMargin=18 * mm,
        leftMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title=f"VisionInspect Inspection {inspection_id}",
    )

    story = [
        Paragraph(
            "VisionInspect AI - Inspection Report",
            styles["Title"],
        ),
        Spacer(1, 5 * mm),
        Paragraph(
            "Prototype AI screening output. Human review is optional. "
            "This report is not a final production quality certification.",
            body_style,
        ),
        Spacer(1, 5 * mm),
        details_table,
        Spacer(1, 8 * mm),
        image_table,
    ]

    document.build(story)

    return FileResponse(
        pdf_path,
        media_type="application/pdf",
        filename=f"visioninspect_report_{inspection_id}.pdf",
    )


# ==========================================
# OPTIONAL HUMAN REVIEW API
# ==========================================

@app.post("/inspections/{inspection_id}/review")
def save_human_review(
    inspection_id: str,
    review: ReviewSubmission,
):

    report_path = get_report_path(inspection_id)

    if not report_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Inspection not found.",
        )

    reviewer_name = review.reviewer_name.strip()

    final_decision = review.final_decision.strip().lower()

    if not reviewer_name:

        raise HTTPException(
            status_code=400,
            detail="Reviewer name is required.",
        )

    if final_decision not in {"pass", "fail"}:

        raise HTTPException(
            status_code=400,
            detail="Final decision must be pass or fail.",
        )

    try:

        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError):

        raise HTTPException(
            status_code=500,
            detail="Inspection report could not be read.",
        )

    human_review = {
        "reviewer_name": reviewer_name,
        "final_decision": final_decision,
        "notes": review.notes.strip(),
        "reviewed_at": datetime.now(timezone.utc).isoformat(),
    }

    report["human_review"] = human_review
    report["decision"] = "human_reviewed"
    report["human_review_required"] = False
    report["human_review_optional"] = True

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    save_alert(
        inspection_id,
        "success" if final_decision == "pass" else "warning",
        (
            f"Human review completed by {reviewer_name}. "
            f"Final decision: {final_decision.upper()}."
        ),
    )

    return {
        "inspection_id": inspection_id,
        "human_review": human_review,
    }


# ==========================================
# HUMAN-REVIEWED PASS CERTIFICATE
# ==========================================

@app.get("/inspections/{inspection_id}/certificate.pdf")
def download_inspection_certificate(inspection_id: str):

    report_path = get_report_path(inspection_id)

    if not report_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Inspection not found.",
        )

    try:

        report = json.loads(
            report_path.read_text(encoding="utf-8")
        )

    except (OSError, json.JSONDecodeError):

        raise HTTPException(
            status_code=500,
            detail="Inspection report could not be read.",
        )

    human_review = report.get("human_review")

    if not human_review:

        raise HTTPException(
            status_code=409,
            detail="A human-confirmed PASS is needed for a certificate.",
        )

    if human_review.get("final_decision") != "pass":

        raise HTTPException(
            status_code=409,
            detail=(
                "A certificate is available only for "
                "a human-confirmed PASS."
            ),
        )

    reviewer_name = human_review.get(
        "reviewer_name",
        "Not recorded",
    )

    reviewed_at = human_review.get(
        "reviewed_at",
        "Not recorded",
    )

    review_notes = (
        human_review.get("notes")
        or "No review notes provided."
    )

    certificate_path = (
        report_path.parent / "inspection_certificate.pdf"
    )

    styles = getSampleStyleSheet()

    body_style = styles["BodyText"]

    def certificate_paragraph(value):

        return Paragraph(
            escape(str(value)),
            body_style,
        )

    details = [
        [
            certificate_paragraph("Inspection ID"),
            certificate_paragraph(
                report.get("inspection_id", inspection_id)
            ),
        ],
        [
            certificate_paragraph("Product category"),
            certificate_paragraph(
                report.get("category", "Not recorded")
            ),
        ],
        [
            certificate_paragraph("Model used"),
            certificate_paragraph(
                report.get("model", "Not recorded")
            ),
        ],
        [
            certificate_paragraph("Reviewer"),
            certificate_paragraph(reviewer_name),
        ],
        [
            certificate_paragraph("Human review decision"),
            certificate_paragraph("PASS"),
        ],
        [
            certificate_paragraph("Review date"),
            certificate_paragraph(reviewed_at),
        ],
        [
            certificate_paragraph("Review notes"),
            certificate_paragraph(review_notes),
        ],
    ]

    details_table = Table(
        details,
        colWidths=[48 * mm, 118 * mm],
    )

    details_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (0, -1),
                colors.HexColor("#edf3f8"),
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.HexColor("#d7e0ea"),
            ),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 9),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
        ])
    )

    document = SimpleDocTemplate(
        str(certificate_path),
        pagesize=A4,
        rightMargin=22 * mm,
        leftMargin=22 * mm,
        topMargin=25 * mm,
        bottomMargin=25 * mm,
        title=f"Inspection Certificate {inspection_id}",
    )

    story = [
        Paragraph(
            "VisionInspect AI",
            styles["Title"],
        ),
        Spacer(1, 8 * mm),
        Paragraph(
            "Inspection Certificate",
            styles["Heading1"],
        ),
        Spacer(1, 4 * mm),
        Paragraph(
            '<font color="#087f73"><b>HUMAN-REVIEWED PASS</b></font>',
            styles["Heading2"],
        ),
        Spacer(1, 8 * mm),
        details_table,
        Spacer(1, 10 * mm),
        Paragraph(
            "This certificate records a human reviewer's PASS "
            "decision for this inspection in the VisionInspect AI "
            "demonstration app.",
            body_style,
        ),
        Spacer(1, 4 * mm),
        Paragraph(
            "It is an application record and is not a regulatory "
            "or third-party quality certification.",
            body_style,
        ),
    ]

    document.build(story)

    return FileResponse(
        certificate_path,
        media_type="application/pdf",
        filename=f"visioninspect_certificate_{inspection_id}.pdf",
    )


# ==========================================
# INSPECTION ARTIFACT API
# ==========================================

@app.get(
    "/inspections/{inspection_id}/artifacts/{artifact_name}"
)
def get_artifact(
    inspection_id: str,
    artifact_name: str
):

    allowed = {
        "original": "original.png",
        "mask": "mask.png",
        "heatmap": "heatmap.png",
        "overlay": "overlay.png",
    }

    if artifact_name not in allowed:

        raise HTTPException(
            status_code=404,
            detail="Artifact not found.",
        )

    report_path = get_report_path(inspection_id)

    artifact_path = (
        report_path.parent / allowed[artifact_name]
    )

    if not artifact_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Inspection artifact not found.",
        )

    return FileResponse(artifact_path)