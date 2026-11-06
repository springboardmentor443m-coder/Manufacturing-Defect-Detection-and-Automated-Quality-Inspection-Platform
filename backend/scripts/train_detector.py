"""Train PatchCore defect detectors on MVTec AD and write models/<category>/{model.pt,metrics.json}.

    python scripts/train_detector.py                 # every category found in the dataset
    python scripts/train_detector.py bottle screw    # selected categories
    python scripts/train_detector.py --skip-trained  # only categories without a model yet
"""

import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings  # noqa: E402
from app.ml import service as ml  # noqa: E402
from app.services import mvtec  # noqa: E402


def main(argv: list[str]) -> None:
    skip = "--skip-trained" in argv
    cats = [a for a in argv if not a.startswith("--")] or mvtec.list_categories()
    print(f"dataset: {get_settings().mvtec_root}\nmodels:  {get_settings().models_dir}\n")
    rows = []
    for c in cats:
        if skip and ml.has_model(c):
            m = ml.read_metrics(c)
            print(f"[skip] {c}: already trained (image AUROC {m and m['image_auroc']})")
            rows.append(m)
            continue
        t = time.perf_counter()
        last = [-1]

        def progress(f, msg, c=c):
            pct = int(f * 100)
            if pct // 10 != last[0]:
                last[0] = pct // 10
                print(f"  {c:11} {pct:3d}%  {msg}", flush=True)

        m = ml.train_category(c, progress)
        rows.append(m)
        print(f"[done] {c}: image AUROC {m['image_auroc']}  pixel AUROC {m['pixel_auroc']}  "
              f"F1 {m['f1']}  ({time.perf_counter() - t:.0f}s)\n", flush=True)
        gc.collect()

    rows = [r for r in rows if r]
    if rows:
        print(f"{'category':12} {'img AUROC':>9} {'pix AUROC':>9} {'AP':>6} {'F1':>6} {'prec':>6} {'recall':>6} {'ms/img':>7}")
        for r in rows:
            print(f"{r['category']:12} {r['image_auroc']:9.4f} {r['pixel_auroc']:9.4f} {r['average_precision']:6.3f} "
                  f"{r['f1']:6.3f} {r['precision']:6.3f} {r['recall']:6.3f} {r['ms_per_image']:7.1f}")
        mean = lambda k: sum(r[k] for r in rows) / len(rows)  # noqa: E731
        print(f"{'MEAN':12} {mean('image_auroc'):9.4f} {mean('pixel_auroc'):9.4f} {mean('average_precision'):6.3f} "
              f"{mean('f1'):6.3f} {mean('precision'):6.3f} {mean('recall'):6.3f} {mean('ms_per_image'):7.1f}")
        summary = get_settings().models_dir / "summary.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        keep = ("category", "image_auroc", "pixel_auroc", "average_precision", "f1", "precision", "recall",
                "accuracy", "ms_per_image", "train_seconds", "memory_bank", "n_train", "n_test")
        summary.write_text(json.dumps([{k: r[k] for k in keep} for r in rows], indent=2))


if __name__ == "__main__":
    main(sys.argv[1:])
