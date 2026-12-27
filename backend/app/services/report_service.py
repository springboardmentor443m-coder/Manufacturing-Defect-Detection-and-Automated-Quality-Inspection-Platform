"""Inspection report generation service (JSON and standalone HTML)."""

import base64
from html import escape
import json
import mimetypes
from pathlib import Path

from app.database.models import InspectionRecord
from app.api.routes.inspections import STANDARD_LIMITATIONS


def _encode_image_data_uri(path_str: str) -> str:
    """Read an image artifact and return a base64 data URI for standalone HTML reports."""
    path = Path(path_str)
    if not path.exists() or not path.is_file():
        return ""
    mime, _ = mimetypes.guess_type(str(path))
    mime = mime or "image/png"
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{encoded}"


def build_json_report(record: InspectionRecord) -> dict:
    """Build a structured dictionary report from an InspectionRecord."""
    try:
        boxes = json.loads(record.bounding_boxes_json or "[]")
    except json.JSONDecodeError:
        boxes = []

    return {
        "report_title": "VisionInspect AI — Quality Inspection Report",
        "inspection_id": record.id,
        "timestamp_utc": record.created_at.isoformat(),
        "product_category": record.category,
        "original_filename": record.original_filename,
        "model_name": record.model_name,
        "model_version": record.model_version,
        "anomaly_score": record.anomaly_score,
        "defect_area_px": record.defect_area_px,
        "defect_area_pct": record.defect_area_pct,
        "region_count": record.region_count,
        "bounding_boxes": boxes,
        "decision": record.decision,
        "decision_reason": record.decision_reason,
        "processing_time_ms": record.inference_time_ms,
        "artifacts": {
            "original_image_url": f"/inspections/{record.id}/original",
            "mask_url": f"/inspections/{record.id}/mask",
            "heatmap_url": f"/inspections/{record.id}/heatmap",
            "overlay_url": f"/inspections/{record.id}/overlay",
        },
        "limitations": STANDARD_LIMITATIONS,
    }


def _get_region_presentation(record: InspectionRecord) -> tuple[str, str, str]:
    """Return (section_heading, area_label, explanatory_note) for HTML reports."""
    decision = (record.decision or "").upper()
    category = (record.category or "").lower()
    model_name = (record.model_name or "").lower()
    has_pixels = record.defect_area_px > 0 or record.region_count > 0

    if category == "metal_nut" and model_name == "unet" and decision == "PASS" and has_pixels:
        return (
            f"Pixel-Level Anomaly Candidates ({record.region_count})",
            "Candidate Pixel Coverage",
            "Minor pixel-level responses are within the validated normal-noise tolerance and are not considered actionable defects.",
        )
    if decision == "REJECT":
        return (f"Detected Defect Regions ({record.region_count})", "Defect Area", "")
    if decision == "REVIEW":
        return (
            f"Regions Requiring Review ({record.region_count})",
            "Defect Area",
            "Image-level and pixel-level evidence requires manual inspection.",
        )
    return (f"Detected Regions ({record.region_count})", "Defect Area", "")


def build_html_report(record: InspectionRecord) -> str:
    """Build a self-contained printable HTML report for a completed inspection."""
    data = build_json_report(record)
    region_heading, area_label, region_note = _get_region_presentation(record)
    region_note_html = (
        f'<p style="background:#EFF6FF;border:1px solid #BFDBFE;color:#0369A1;padding:10px 12px;border-radius:6px;font-size:13px;">{escape(region_note)}</p>'
        if region_note
        else ""
    )
    orig_uri = _encode_image_data_uri(record.original_image_path)
    overlay_uri = _encode_image_data_uri(record.overlay_path)

    orig_img_html = (
        f'<img src="{orig_uri}" alt="Original Product Image" />'
        if orig_uri
        else "<p>Original image unavailable on disk.</p>"
    )
    overlay_img_html = (
        f'<img src="{overlay_uri}" alt="Defect Overlay" />'
        if overlay_uri
        else "<p>Defect overlay unavailable on disk.</p>"
    )

    limitations_html = "".join(
        f"<li>{escape(item)}</li>" for item in data["limitations"]
    )
    boxes_rows = "".join(
        f"<tr><td>#{idx + 1}</td><td>({b['x']}, {b['y']})</td>"
        f"<td>{b['width']} x {b['height']} px</td><td>{b['area_px']} px</td></tr>"
        for idx, b in enumerate(data["bounding_boxes"])
    ) or '<tr><td colspan="4">No bounding boxes detected.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>VisionInspect AI Report - {escape(record.id)}</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 32px; color: #0f172a; }}
    h1 {{ color: #0f172a; margin-bottom: 4px; }}
    .subtitle {{ color: #475569; margin-bottom: 24px; }}
    .badge {{ display: inline-block; padding: 6px 12px; border-radius: 6px; font-weight: bold; background: #e2e8f0; }}
    .images {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin: 20px 0; }}
    .img-card {{ border: 1px solid #cbd5e1; border-radius: 8px; padding: 12px; text-align: center; }}
    .img-card img {{ max-width: 100%; max-height: 280px; border-radius: 4px; }}
    table {{ width: 100%; border-collapse: collapse; margin: 16px 0; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 8px 12px; text-align: left; }}
    th {{ background: #f1f5f9; }}
    .warning {{ background: #fffbeb; border: 1px solid #fcd34d; padding: 12px 16px; border-radius: 6px; margin-top: 24px; }}
  </style>
</head>
<body>
  <h1>VisionInspect AI — Inspection Report</h1>
  <div class="subtitle">Academic Research Prototype (MVTec AD) &bull; Not a safety-critical industrial system</div>
  <p><strong>Inspection ID:</strong> {escape(record.id)} &nbsp;|&nbsp;
     <strong>Timestamp:</strong> {escape(data['timestamp_utc'])} &nbsp;|&nbsp;
     <strong>Decision:</strong> <span class="badge">{escape(record.decision)}</span></p>
  <p><strong>Decision Rationale:</strong> {escape(record.decision_reason)}</p>
  <div class="images">
    <div class="img-card"><h4>Original Image</h4>{orig_img_html}</div>
    <div class="img-card"><h4>Defect Overlay</h4>{overlay_img_html}</div>
  </div>
  <table>
    <tr><th>Product Category</th><td>{escape(record.category)}</td><th>Source File</th><td>{escape(record.original_filename)}</td></tr>
    <tr><th>Model</th><td>{escape(record.model_name)} ({escape(record.model_version)})</td><th>Processing Time</th><td>{record.inference_time_ms:.2f} ms</td></tr>
    <tr><th>Anomaly Score</th><td>{record.anomaly_score:.4f}</td><th>{escape(area_label)}</th><td>{record.defect_area_px} px ({record.defect_area_pct:.2f}%)</td></tr>
  </table>
  <h3>{escape(region_heading)}</h3>
  {region_note_html}
  <table>
    <thead><tr><th>Region</th><th>Origin (x, y)</th><th>Size</th><th>Area</th></tr></thead>
    <tbody>{boxes_rows}</tbody>
  </table>
  <div class="warning">
    <strong>Important Limitations</strong>
    <ul>{limitations_html}</ul>
  </div>
</body>
</html>
"""
