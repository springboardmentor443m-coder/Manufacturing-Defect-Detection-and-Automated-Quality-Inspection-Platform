"""VisionInspect AI - Google Colab Tile U-Net Bundle Preparation Script.

Packages strictly the files required for Tile supervised U-Net GPU training in Colab:
- Required Python modules under src/ (unet, preprocessing, dataset; excludes patchcore)
- Derived category-filtered Protocol B train_manifest.json and val_manifest.json
  containing ONLY tile records (while preserving original manifests on disk unchanged
  and recording original source SHA-256 hashes + filtering metadata)
- ONLY Tile training/validation images and masks referenced by those records
- Verified cached ResNet18 pretrained checkpoint (resnet18-f37072fd.pth)
- Colab runtime dependency specification (requirements_colab.txt)
- Cryptographic bundle_manifest.json (relative paths, byte sizes, SHA-256 checksums)

Strictly excludes test_manifest.json, test split assets (via path/name and manifest checks
without ever reading test_manifest.json), bottle/metal_nut data, PatchCore, .git, .env, and secrets.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import torch

TARGET_CATEGORY = "tile"
EXPECTED_PROTOCOL = "protocol_b_supervised_unet"
RESNET18_CKPT_NAME = "resnet18-f37072fd.pth"
RESNET18_EXPECTED_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"

FORBIDDEN_SUBSTRINGS = (
    ".git/",
    "/.git",
    ".env",
    "__pycache__",
    ".pytest_cache",
    "patchcore",
    "test_manifest",
    "bottle",
    "metal_nut",
    ".secret",
    ".pem",
    ".key",
)

REQUIREMENTS_COLAB_TXT = """# Minimal runtime dependencies for VisionInspect AI Tile U-Net Colab GPU Training.
# Note: Google Colab GPU runtime already includes CUDA-enabled torch & torchvision.
# Do NOT upgrade or overwrite Colab's pre-installed torch/torchvision CUDA build.
numpy>=1.24.0
pillow>=10.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
"""


def compute_sha256(path: Path) -> str:
    """Computes lowercase hex SHA-256 checksum of a file on disk."""
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_required_src_files(project_root: Path) -> List[Tuple[Path, str]]:
    """Collects strictly required src/ Python modules without PatchCore or __pycache__."""
    entries: List[Tuple[Path, str]] = []
    src_targets = [
        project_root / "src" / "models" / "__init__.py",
        project_root / "src" / "models" / "unet",
        project_root / "src" / "preprocessing",
        project_root / "src" / "dataset",
    ]
    for target in src_targets:
        if target.is_file():
            entries.append((target, target.relative_to(project_root).as_posix()))
        elif target.is_dir():
            for p in sorted(target.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                entries.append((p, p.relative_to(project_root).as_posix()))
        else:
            raise FileNotFoundError(f"Required source path missing: {target}")
    return entries


def collect_tile_train_val_assets(
    project_root: Path,
) -> Tuple[List[Tuple[Path, str]], Dict[str, bytes], Dict[str, Any], Dict[str, int]]:
    """Reads ONLY Protocol B train/val manifests, builds derived tile-only manifests,
    and collects referenced tile train/val images and masks.
    """
    splits_dir = project_root / "data" / "splits" / EXPECTED_PROTOCOL
    dataset_root = project_root / "data" / "raw" / "mvtec_ad"

    manifest_files = [
        ("train", splits_dir / "train_manifest.json"),
        ("val", splits_dir / "val_manifest.json"),
    ]

    asset_entries: List[Tuple[Path, str]] = []
    derived_manifests: Dict[str, bytes] = {}
    filtering_summary: Dict[str, Any] = {}
    seen_archive_paths: Set[str] = set()
    counts: Dict[str, int] = {
        "train_images": 0,
        "train_good": 0,
        "train_defective": 0,
        "train_masks": 0,
        "val_images": 0,
        "val_good": 0,
        "val_defective": 0,
        "val_masks": 0,
    }

    for split_name, m_path in manifest_files:
        if not m_path.is_file():
            raise FileNotFoundError(f"Required Protocol B manifest missing: {m_path}")

        source_sha = compute_sha256(m_path)
        m_rel = m_path.relative_to(project_root).as_posix()
        data = json.loads(m_path.read_text(encoding="utf-8"))

        if data.get("protocol") != EXPECTED_PROTOCOL:
            raise ValueError(f"Unexpected protocol in {m_path}: {data.get('protocol')}")
        if data.get("split_name") != split_name:
            raise ValueError(f"Unexpected split_name in {m_path}: {data.get('split_name')}")

        raw_records = data.get("records", [])
        filtered_records: List[Dict[str, Any]] = []

        for rec in raw_records:
            if str(rec.get("category", "")).strip().lower() != TARGET_CATEGORY:
                continue

            img_rel_ds = rec["image_path"]
            img_abs = dataset_root / img_rel_ds
            if not img_abs.is_file():
                raise FileNotFoundError(f"Referenced Tile {split_name} image missing: {img_abs}")
            img_arc = img_abs.relative_to(project_root).as_posix()
            if img_arc not in seen_archive_paths:
                asset_entries.append((img_abs, img_arc))
                seen_archive_paths.add(img_arc)
            counts[f"{split_name}_images"] += 1

            mask_rel_ds = rec.get("mask_path")
            if rec.get("is_anomalous"):
                counts[f"{split_name}_defective"] += 1
                if not mask_rel_ds:
                    raise ValueError(f"Anomalous record missing mask_path: {img_rel_ds}")
                mask_abs = dataset_root / mask_rel_ds
                if not mask_abs.is_file():
                    raise FileNotFoundError(f"Referenced Tile {split_name} mask missing: {mask_abs}")
                mask_arc = mask_abs.relative_to(project_root).as_posix()
                if mask_arc not in seen_archive_paths:
                    asset_entries.append((mask_abs, mask_arc))
                    seen_archive_paths.add(mask_arc)
                counts[f"{split_name}_masks"] += 1
            else:
                counts[f"{split_name}_good"] += 1
                if mask_rel_ds is not None:
                    raise ValueError(f"Normal record unexpectedly has mask_path: {img_rel_ds}")

            filtered_records.append(rec)

        if not filtered_records:
            raise ValueError(f"Zero {TARGET_CATEGORY} records found in {m_path}")

        filter_meta = {
            "derived_manifest": True,
            "filtered_category": TARGET_CATEGORY,
            "source_manifest_path": m_rel,
            "source_manifest_sha256": source_sha,
            "source_total_records": len(raw_records),
            "filtered_records": len(filtered_records),
        }
        derived_payload = {
            "split_name": split_name,
            "protocol": EXPECTED_PROTOCOL,
            "seed": data.get("seed", 42),
            "total_records": len(filtered_records),
            "filtering_metadata": filter_meta,
            "records": filtered_records,
        }
        derived_bytes = json.dumps(derived_payload, indent=2).encode("utf-8")
        derived_manifests[m_rel] = derived_bytes
        filtering_summary[m_path.name] = {
            **filter_meta,
            "derived_manifest_sha256": hashlib.sha256(derived_bytes).hexdigest(),
        }

    return asset_entries, derived_manifests, filtering_summary, counts


def verify_archive_path_safe(arc_path: str) -> None:
    """Rejects forbidden paths by name/substring (test manifests, other categories, patchcore, secrets)."""
    lowered = arc_path.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in lowered:
            raise ValueError(f"Security/isolation violation: forbidden path '{arc_path}' matched '{bad}'")


def build_colab_tile_bundle(
    project_root: Path,
    output_zip: Path,
    checkpoint_path: Path | None = None,
) -> Path:
    """Creates the verified portable Tile Colab ZIP bundle atomically."""
    project_root = project_root.resolve()
    output_zip = output_zip.resolve()
    output_zip.parent.mkdir(parents=True, exist_ok=True)

    # 1. Verify ResNet18 checkpoint
    ckpt_p = checkpoint_path or (Path(torch.hub.get_dir()) / "checkpoints" / RESNET18_CKPT_NAME)
    if not ckpt_p.is_file():
        raise FileNotFoundError(f"Verified ResNet18 checkpoint not found at: {ckpt_p}")
    ckpt_sha = compute_sha256(ckpt_p)
    if ckpt_sha != RESNET18_EXPECTED_SHA256:
        raise ValueError(
            f"ResNet18 checkpoint SHA-256 mismatch! Expected {RESNET18_EXPECTED_SHA256}, got {ckpt_sha}"
        )

    # 2. Gather src modules + tile train/val assets + derived manifests
    src_entries = collect_required_src_files(project_root)
    data_entries, derived_manifests, filtering_summary, counts = collect_tile_train_val_assets(project_root)

    all_disk_entries: List[Tuple[Path, str]] = []
    all_disk_entries.extend(src_entries)
    all_disk_entries.extend(data_entries)
    all_disk_entries.append((ckpt_p, f"checkpoints/{RESNET18_CKPT_NAME}"))

    # 3. Validate exclusions & compute cryptographic file inventory
    file_records: List[Dict[str, Any]] = []
    total_payload_bytes = 0

    for disk_path, arc_path in all_disk_entries:
        verify_archive_path_safe(arc_path)
        size = disk_path.stat().st_size
        sha = compute_sha256(disk_path)
        total_payload_bytes += size
        file_records.append(
            {
                "path": arc_path,
                "size_bytes": size,
                "sha256": sha,
            }
        )

    in_memory_entries: Dict[str, bytes] = dict(derived_manifests)
    in_memory_entries["requirements_colab.txt"] = REQUIREMENTS_COLAB_TXT.encode("utf-8")

    for arc_path, raw_bytes in in_memory_entries.items():
        verify_archive_path_safe(arc_path)
        total_payload_bytes += len(raw_bytes)
        file_records.append(
            {
                "path": arc_path,
                "size_bytes": len(raw_bytes),
                "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            }
        )

    bundle_manifest = {
        "bundle_version": "1.0.0",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "category": TARGET_CATEGORY,
        "protocol": EXPECTED_PROTOCOL,
        "manifest_filtering": filtering_summary,
        "asset_counts": counts,
        "resnet18_checkpoint_path": f"checkpoints/{RESNET18_CKPT_NAME}",
        "resnet18_checkpoint_sha256": ckpt_sha,
        "total_files": len(file_records),
        "total_uncompressed_bytes": total_payload_bytes,
        "files": file_records,
    }
    manifest_bytes = json.dumps(bundle_manifest, indent=2).encode("utf-8")

    # 4. Atomic ZIP creation
    temp_zip = output_zip.with_suffix(output_zip.suffix + ".tmp")
    try:
        with zipfile.ZipFile(temp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for disk_path, arc_path in all_disk_entries:
                zf.write(disk_path, arcname=arc_path)
            for arc_path, raw_bytes in in_memory_entries.items():
                zf.writestr(arc_path, raw_bytes)
            zf.writestr("bundle_manifest.json", manifest_bytes)
        temp_zip.replace(output_zip)
    except Exception:
        if temp_zip.exists():
            temp_zip.unlink()
        raise

    return output_zip


def main() -> int:
    parser = argparse.ArgumentParser(description="Build VisionInspect AI Tile Colab ZIP bundle.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("colab_bundle/visioninspect_unet_tile_colab.zip"),
        help="Destination ZIP path.",
    )
    args = parser.parse_args()

    out_zip = build_colab_tile_bundle(args.project_root, args.output)
    zip_sha = compute_sha256(out_zip)
    zip_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Created Tile Colab bundle: {out_zip}")
    print(f"ZIP size: {zip_mb:.2f} MB ({out_zip.stat().st_size} bytes)")
    print(f"ZIP SHA-256: {zip_sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
