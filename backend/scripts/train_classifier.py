"""Train defect-type classifiers (needs the detector for each category to exist first).

    python scripts/train_classifier.py            # every category with a trained detector
    python scripts/train_classifier.py bottle     # selected categories
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.ml import service as ml  # noqa: E402
from app.services import mvtec  # noqa: E402


def main(argv: list[str]) -> None:
    cats = [a for a in argv if not a.startswith("--")] or [c for c in mvtec.list_categories() if ml.has_model(c)]
    rows = []
    for c in cats:
        m = ml.train_classifier(c)
        rows.append(m)
        print(f"[done] {c:11} classes={len(m['classes']):2d} n={m['n_samples']:3d}  CV accuracy {m['accuracy']:.3f}  "
              f"macro-F1 {m['macro_f1']:.3f}  confident={m['share_confident']:.2f} acc@conf={m['accuracy_when_confident']}  ({m['train_seconds']}s)",
              flush=True)
    if rows:
        n = sum(r["n_samples"] for r in rows)
        wacc = sum(r["accuracy"] * r["n_samples"] for r in rows) / n
        print(f"\nweighted CV accuracy over {n} defect images: {wacc:.3f}   mean macro-F1: {sum(r['macro_f1'] for r in rows) / len(rows):.3f}")
        out = get_settings().models_dir / "classifier_summary.json"
        out.write_text(json.dumps([{k: r[k] for k in ("category", "classes", "n_samples", "folds", "accuracy", "macro_f1",
                                                      "share_confident", "accuracy_when_confident")} for r in rows], indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
