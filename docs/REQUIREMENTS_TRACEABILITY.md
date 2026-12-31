# Main PDF requirements traceability — 7 selected categories

| Requirement from the main project brief | Included implementation | Status / qualification |
|---|---|---|
| User accounts, authentication and roles | `api/auth.py`, `api/users.py`, `core/security.py`, dashboard auth and User Management | Implemented for prototype. First account bootstraps as admin; public registrations become engineers; admin can create users and change roles. |
| Product image acquisition and validation | `api/inspections.py`, dashboard upload form | Implemented for image upload and validation. |
| Camera integration simulation | Dashboard device capture / file-selection guidance | User can capture an image with a device and select it; no industrial camera SDK/hardware integration. |
| Batch image processing | Dashboard multi-file workflow | Implemented as sequential requests; not a distributed/asynchronous job queue. |
| Preprocessing, noise removal, enhancement and feature extraction | `services/inference.py` | Model-specific resize, normalization and pretrained feature extraction are included. Dedicated denoising/enhancement pipeline is not yet implemented; adding unvalidated denoising to pretrained model inputs could invalidate model behavior. |
| Defect identification, anomaly detection, object detection and localization | `services/inference.py`, `services/artifacts.py` | PatchCore/U-Net anomaly and segmentation adapters included. A YOLO/object-detection model is not supplied or integrated. Requires compatible real model artifacts; do not treat adapter presence as verified model operation. |
| Defect-type classification and categorization | `trained_models/classifier/` integration placeholder and model registry | Not complete until classifier checkpoint and label map are supplied/trained. No fabricated labels. |
| Severity score and levels | `services/quality.py` | Weighted prototype scoring; size is derived from mask, while location/type/confidence inputs need domain calibration. |
| QC pass/fail and recommendations | `services/quality.py` | Prototype pass/review/rework/reject logic included; factory thresholds require calibration. |
| Inspection reports | `api/reports.py` | PDF report endpoint included; verify with real inspection records. |
| Manufacturing analytics and trends | `api/analytics.py`, dashboard charts | Record-derived overview, category distribution and daily trend endpoints included. |
| PostgreSQL / Docker / deployment | `docker-compose.yml`, `backend/Dockerfile` | PostgreSQL and Docker configuration included. AWS/Azure deployment is not performed by this ZIP. |
| Testing and validation | `tests/`, validation checklist in README | Starter tests and explicit E2E checklist included; actual model E2E validation remains dependent on user's trained artifacts. |

## Category scope

Only `bottle`, `metal_nut`, `hazelnut`, `carpet`, `toothbrush`, `leather`, and `wood` are enabled in the application registry.
