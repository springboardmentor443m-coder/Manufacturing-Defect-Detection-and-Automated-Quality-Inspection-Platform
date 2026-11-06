"""Re-run detection + classification + severity + decision on every stored batch.

Use after retraining models or changing severity rules so existing results stay consistent.
Original timestamps are kept (predictions/assessments are updated in place).

    python scripts/reassess.py
"""

import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sqlalchemy import select  # noqa: E402

from app.db import SessionLocal  # noqa: E402
from app.main import init_db  # noqa: E402
from app.ml import service as ml  # noqa: E402
from app.models import Batch, QualityAssessment  # noqa: E402
from app.services.inspection import inspect_batch  # noqa: E402


def main() -> None:
    init_db()
    with SessionLocal() as db:
        batches = db.scalars(select(Batch).order_by(Batch.product_category, Batch.id)).all()
        todo = [(b.id, b.product_category) for b in batches if ml.has_model(b.product_category)]
    for i, (bid, cat) in enumerate(todo, 1):
        s = inspect_batch(bid, only_pending=False)
        print(f"[{i}/{len(todo)}] batch {bid} ({cat}): inspected {s.get('inspected')}, defective {s.get('defective')}", flush=True)
    with SessionLocal() as db:
        levels = Counter(a.severity_level for a in db.scalars(select(QualityAssessment)).all())
    print("severity levels after reassessment:", dict(levels))


if __name__ == "__main__":
    main()
