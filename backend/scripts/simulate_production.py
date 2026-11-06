"""Simulate a few days of production-line history so trend monitoring and SPC have data.

Each simulated batch is a line-camera capture of real MVTec AD test parts (with lighting
and sensor noise), inspected by the real models (detection → classification → severity →
decision). Only the *timestamps* are back-dated to spread batches over past days, and the
defect mix per day is scripted — including one product line that slowly drifts worse so
the control-chart rules have something real to detect.

All simulated batches are named "SIM · …" so they are easy to tell apart (and delete).

    python scripts/simulate_production.py                       # 10 days, default lines
    python scripts/simulate_production.py --days 14 --frames 10
"""

import argparse
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.main import init_db  # noqa: E402
from app.ml import service as ml  # noqa: E402
from app.models import Batch, BatchStatus, ImageSource, InspectionImage, Role, User  # noqa: E402
from app.routers.dataset import _copy_mask, _simulate_frame  # noqa: E402
from app.services import inspection, mvtec  # noqa: E402
from app.services.ingest import ingest_image  # noqa: E402

# (category, station, base defect ratio, daily drift)
LINES = [
    ("bottle", "Line-1 / Cam-A", 0.15, 0.0),
    ("metal_nut", "Line-2 / Cam-A", 0.20, 0.0),
    ("screw", "Line-3 / Cam-B", 0.10, 0.06),  # drifting process: tooling wear
    ("hazelnut", "Line-4 / Cam-A", 0.12, 0.0),
    ("transistor", "Line-5 / Cam-C", 0.18, -0.01),  # slowly improving after a fix
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=10)
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    init_db()
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)

    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.role == Role.admin).limit(1))
        for cat, station, base, drift in LINES:
            if not ml.has_model(cat) or cat not in mvtec.list_categories():
                print(f"skip {cat}: no model/dataset")
                continue
            for day in range(args.days, 0, -1):
                ratio = min(0.9, max(0.0, base + drift * (args.days - day)))
                ts = now - timedelta(days=day, hours=rng.randint(0, 8))
                frames = mvtec.pick_camera_frames(cat, args.frames, ratio, rng)
                batch = Batch(name=f"SIM · {station} · {cat} · day -{day}", product_category=cat,
                              source=ImageSource.camera, status=BatchStatus.processing, created_by=user)
                db.add(batch)
                db.flush()
                for i, s in enumerate(frames, 1):
                    ingest_image(db, batch=batch, data=_simulate_frame(s.path, rng), filename=f"frame_{i:03d}.png",
                                 source=ImageSource.camera, user=user, ground_truth_label=s.label,
                                 ground_truth_mask_path=_copy_mask(s, batch.id))
                db.commit()
                summary = inspection.inspect_batch(batch.id)
                # Back-date the batch and everything in it
                b = db.get(Batch, batch.id)
                db.refresh(b)
                b.created_at = ts
                for k, img in enumerate(db.scalars(select(InspectionImage).where(InspectionImage.batch_id == b.id)).all()):
                    t = ts + timedelta(seconds=20 * k)
                    img.created_at = t
                    if img.prediction:
                        img.prediction.created_at = t
                    if img.assessment:
                        img.assessment.created_at = t
                db.commit()
                print(f"{cat:11} day -{day:2d}  defect ratio {ratio:.2f}  → inspected {summary['inspected']}, flagged {summary['defective']}", flush=True)


if __name__ == "__main__":
    main()
