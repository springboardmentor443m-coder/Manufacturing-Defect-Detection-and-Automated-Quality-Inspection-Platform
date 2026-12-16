"""Count MVTec AD categories, normal images, defective images, and masks.

This script only reads the dataset. It does not copy, rename, or delete files.
It is written for Windows and also works on macOS and Linux.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def is_image(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def count_images(folder: Path) -> int:
    """Count image files in one folder. Subfolders are not included."""
    if not folder.is_dir():
        return 0
    return sum(1 for item in folder.iterdir() if is_image(item))


def count_images_recursive(folder: Path) -> int:
    """Count image files in a folder and every folder inside it."""
    if not folder.is_dir():
        return 0
    return sum(1 for item in folder.rglob("*") if is_image(item))


def looks_like_mvtec(path: Path) -> bool:
    """A MVTec category folder contains both a train folder and a test folder."""
    if not path.is_dir():
        return False
    try:
        children = [child for child in path.iterdir() if child.is_dir()]
    except OSError:
        return False
    return any((child / "train").is_dir() and (child / "test").is_dir() for child in children)


def paths_from_location_file(project_root: Path) -> list[Path]:
    location_file = project_root / "data" / "DATASET_LOCATION.txt"
    if not location_file.is_file():
        return []
    found: list[Path] = []
    for raw_line in location_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip().strip('"')
        if not line or line.startswith("#"):
            continue
        found.append(Path(line))
    return found


def candidate_paths(project_root: Path, explicit: str | None) -> list[Path]:
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))

    env_path = os.environ.get("VISIONINSPECT_DATASET", "").strip()
    if env_path:
        candidates.append(Path(env_path))

    candidates.extend(paths_from_location_file(project_root))
    candidates.extend(
        [
            project_root / "data" / "mvtec-ad",
            project_root / "data" / "archive",
            project_root / "dataset",
            project_root / "archive",
            Path.home() / "Desktop" / "archive",
            Path.home() / "Downloads" / "archive",
            Path.home() / "Downloads" / "mvtec-ad",
        ]
    )
    return candidates


def find_dataset(project_root: Path, explicit: str | None) -> Path:
    checked: list[str] = []
    for candidate in candidate_paths(project_root, explicit):
        resolved = candidate.expanduser()
        checked.append(str(resolved))
        if looks_like_mvtec(resolved):
            return resolved.resolve()

    print("Could not find a MVTec AD dataset.", file=sys.stderr)
    print("Looked in these places:", file=sys.stderr)
    for item in checked:
        print(f"  - {item}", file=sys.stderr)
    print(
        "Pass the folder with: python training\\audit_dataset.py --dataset \"C:\\path\\to\\archive\"",
        file=sys.stderr,
    )
    raise SystemExit(1)


def audit_category(category_dir: Path) -> dict[str, object]:
    train_dir = category_dir / "train"
    test_dir = category_dir / "test"
    mask_dir = category_dir / "ground_truth"

    normal_train = 0
    normal_test = 0
    defective = 0
    defect_types: list[str] = []

    if train_dir.is_dir():
        for split in sorted(item for item in train_dir.iterdir() if item.is_dir()):
            images = count_images(split)
            # The MVTec training split contains only normal products.
            normal_train += images

    if test_dir.is_dir():
        for split in sorted(item for item in test_dir.iterdir() if item.is_dir()):
            images = count_images(split)
            if split.name.lower() == "good":
                normal_test += images
            else:
                defective += images
                defect_types.append(f"{split.name} ({images})")

    masks = count_images_recursive(mask_dir)

    return {
        "name": category_dir.name,
        "normal_train": normal_train,
        "normal_test": normal_test,
        "normal_total": normal_train + normal_test,
        "defective": defective,
        "masks": masks,
        "defect_types": defect_types,
    }


def collect_categories(dataset_root: Path) -> list[dict[str, object]]:
    rows = []
    for child in sorted(dataset_root.iterdir(), key=lambda item: item.name.lower()):
        if child.is_dir() and (child / "train").is_dir() and (child / "test").is_dir():
            rows.append(audit_category(child))
    return rows


def build_report(dataset_root: Path, rows: list[dict[str, object]]) -> str:
    headers = ("Category", "Normal train", "Normal test", "Defective", "Masks")
    table_rows = [
        (
            str(row["name"]),
            str(row["normal_train"]),
            str(row["normal_test"]),
            str(row["defective"]),
            str(row["masks"]),
        )
        for row in rows
    ]
    totals = (
        "TOTAL",
        str(sum(int(row["normal_train"]) for row in rows)),
        str(sum(int(row["normal_test"]) for row in rows)),
        str(sum(int(row["defective"]) for row in rows)),
        str(sum(int(row["masks"]) for row in rows)),
    )
    all_rows = [headers, *table_rows, totals]
    widths = [max(len(row[col]) for row in all_rows) for col in range(len(headers))]

    def format_row(values: tuple[str, ...]) -> str:
        return "  ".join(value.ljust(widths[index]) for index, value in enumerate(values))

    lines = [
        "VisionInspect AI - MVTec AD dataset audit",
        f"Dataset folder: {dataset_root}",
        "Original files were only read. Nothing was copied, edited, or deleted.",
        "",
        f"Product categories: {len(rows)}",
        f"Normal images:      {sum(int(row['normal_total']) for row in rows)}",
        f"  training (good):  {totals[1]}",
        f"  testing (good):   {totals[2]}",
        f"Defective images:   {totals[3]}",
        f"Ground-truth masks: {totals[4]}",
        "",
        format_row(headers),
        format_row(tuple("-" * width for width in widths)),
    ]
    lines.extend(format_row(row) for row in table_rows)
    lines.append(format_row(tuple("-" * width for width in widths)))
    lines.append(format_row(totals))
    lines.append("")
    lines.append("Defect types by category")
    for row in rows:
        defect_types = row["defect_types"]
        detail = ", ".join(defect_types) if isinstance(defect_types, list) and defect_types else "(none)"
        lines.append(f"  {row['name']}: {detail}")

    mismatches = [
        str(row["name"])
        for row in rows
        if int(row["defective"]) != int(row["masks"])
    ]
    lines.append("")
    if mismatches:
        lines.append(
            "Mask count differs from defective image count for: " + ", ".join(mismatches)
        )
    else:
        lines.append("Each defective test image has one matching ground-truth mask.")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Count MVTec AD categories, normal images, defective images, and masks."
    )
    parser.add_argument(
        "--dataset",
        help="Folder that contains the product categories (bottle, cable, carpet, and so on).",
    )
    parser.add_argument(
        "--output",
        help="Optional text file for the same report. Defaults to results/dataset_audit.txt.",
    )
    return parser.parse_args()


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    args = parse_args()
    dataset_root = find_dataset(project_root, args.dataset)
    rows = collect_categories(dataset_root)
    if not rows:
        print(f"No product categories found in {dataset_root}", file=sys.stderr)
        raise SystemExit(1)

    report = build_report(dataset_root, rows)
    print(report)

    output_path = Path(args.output) if args.output else project_root / "results" / "dataset_audit.txt"
    if not output_path.is_absolute():
        output_path = project_root / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(report, encoding="utf-8")
    print(f"Saved a copy of this report to: {output_path}")


if __name__ == "__main__":
    main()
