"""VisionInspect AI - Google Colab Bottle U-Net Bundle Preparation Script.

Packages strictly the files required for Bottle supervised U-Net GPU training in Colab:
- Required Python modules under src/ (unet, preprocessing, dataset; excludes patchcore)
- Protocol B train_manifest.json and val_manifest.json (unmodified)
- ONLY Bottle training/validation images and masks referenced by those manifests
- Verified cached ResNet18 pretrained checkpoint (resnet18-f37072fd.pth)
- Colab runtime dependency specification (requirements_colab.txt)
- Cryptographic bundle_manifest.json (relative paths, byte sizes, SHA-256 checksums)

Strictly excludes test_manifest.json, test images/masks, Metal Nut/Tile images,
PatchCore code/artifacts, .git, .env, secrets, venvs, and __pycache__.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import torch

TARGET_CATEGORY = "bottle"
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
    "metal_nut",
    "tile",
    ".secret",
    ".pem",
    ".key",
)

REQUIREMENTS_COLAB_TXT = """# Minimal runtime dependencies for VisionInspect AI U-Net Colab GPU Training.
# Note: Google Colab GPU runtime already includes CUDA-enabled torch & torchvision.
# Do NOT upgrade or overwrite Colab's pre-installed torch/torchvision CUDA build.
numpy>=1.24.0
pillow>=10.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
"""


def compute_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def collect_required_src_files(project_root: Path) -> List[Tuple[Path, str]]:
    """Collects strictly required src/ files without PatchCore or __pycache__."""
    entries: List[Tuple[Path, str]] = []
    src_subdirs = [
        project_root / "src" / "models" / "__init__.py",
        project_root / "src" / "models" / "unet",
        project_root / "src" / "preprocessing",
        project_root / "src" / "dataset",
    ]
    for target in src_subdirs:
        if target.is_file():
            rel = target.relative_to(project_root).as_posix()
            entries.append((target, rel))
        elif target.is_dir():
            for p in sorted(target.rglob("*.py")):
                if "__pycache__" in p.parts:
                    continue
                rel = p.relative_to(project_root).as_posix()
                entries.append((p, rel))
        else:
            raise FileNotFoundError(f"Required source path missing: {target}")
    return entries


def collect_bottle_train_val_assets(
    project_root: Path,
) -> Tuple[List[Tuple[Path, str]], Dict[str, str], Dict[str, int]]:
    """Reads ONLY Protocol B train/val manifests and collects Bottle images/masks."""
    splits_dir = project_root / "data" / "splits" / EXPECTED_PROTOCOL
    dataset_root = project_root / "data" / "raw" / "mvtec_ad"

    manifest_files = [
        ("train", splits_dir / "train_manifest.json"),
        ("val", splits_dir / "val_manifest.json"),
    ]

    entries: List[Tuple[Path, str]] = []
    seen_archive_paths: Set[str] = set()
    manifest_hashes: Dict[str, str] = {}
    counts: Dict[str, int] = {"train_images": 0, "train_masks": 0, "val_images": 0, "val_masks": 0}

    for split_name, m_path in manifest_files:
        if not m_path.is_file():
            raise FileNotFoundError(f"Required Protocol B manifest missing: {m_path}")

        manifest_hashes[m_path.name] = compute_sha256(m_path)
        m_rel = m_path.relative_to(project_root).as_posix()
        entries.append((m_path, m_rel))
        seen_archive_paths.add(m_rel)

        data = json.loads(m_path.read_text(encoding="utf-8"))
        if data.get("protocol") != EXPECTED_PROTOCOL:
            raise ValueError(f"Unexpected protocol in {m_path}: {data.get('protocol')}")
        if data.get("split_name") != split_name:
            raise ValueError(f"Unexpected split_name in {m_path}: {data.get('split_name')}")

        for rec in data.get("records", []):
            if str(rec.get("category", "")).strip().lower() != TARGET_CATEGORY:
                continue

            img_rel_ds = rec["image_path"]
            img_abs = dataset_root / img_rel_ds
            if not img_abs.is_file():
                raise FileNotFoundError(f"Referenced Bottle {split_name} image missing: {img_abs}")
            img_arc = img_abs.relative_to(project_root).as_posix()
            if img_arc not in seen_archive_paths:
                entries.append((img_abs, img_arc))
                seen_archive_paths.add(img_arc)
            counts[f"{split_name}_images"] += 1

            mask_rel_ds = rec.get("mask_path")
            if rec.get("is_anomalous"):
                if not mask_rel_ds:
                    raise ValueError(f"Anomalous record missing mask_path: {img_rel_ds}")
                mask_abs = dataset_root / mask_rel_ds
                if not mask_abs.is_file():
                    raise FileNotFoundError(f"Referenced Bottle {split_name} mask missing: {mask_abs}")
                mask_arc = mask_abs.relative_to(project_root).as_posix()
                if mask_arc not in seen_archive_paths:
                    entries.append((mask_abs, mask_arc))
                    seen_archive_paths.add(mask_arc)
                counts[f"{split_name}_masks"] += 1
            elif mask_rel_ds is not None:
                raise ValueError(f"Normal record unexpectedly has mask_path: {img_rel_ds}")

    return entries, manifest_hashes, counts


def verify_archive_path_safe(arc_path: str) -> None:
    """Rejects forbidden paths (test data, other categories, patchcore, secrets, caches)."""
    lowered = arc_path.lower()
    for bad in FORBIDDEN_SUBSTRINGS:
        if bad in lowered:
            raise ValueError(f"Security/isolation violation: forbidden path '{arc_path}' matched '{bad}'")


def build_colab_bundle(
    project_root: Path,
    output_zip: Path,
    checkpoint_path: Path | None = None,
) -> Path:
    """Creates the verified portable ZIP bundle atomically."""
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

    # 2. Gather files
    src_entries = collect_required_src_files(project_root)
    data_entries, manifest_hashes, counts = collect_bottle_train_val_assets(project_root)

    all_disk_entries: List[Tuple[Path, str]] = []
    all_disk_entries.extend(src_entries)
    all_disk_entries.extend(data_entries)
    all_disk_entries.append((ckpt_p, f"checkpoints/{RESNET18_CKPT_NAME}"))

    # 3. Validate exclusions & compute cryptographic file inventory
    file_records = []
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

    # Include requirements_colab.txt in manifest too
    req_bytes = REQUIREMENTS_COLAB_TXT.encode("utf-8")
    req_sha = hashlib.sha256(req_bytes).hexdigest()
    total_payload_bytes += len(req_bytes)
    file_records.append(
        {
            "path": "requirements_colab.txt",
            "size_bytes": len(req_bytes),
            "sha256": req_sha,
        }
    )

    bundle_manifest = {
        "bundle_version": "1.0.0",
        "created_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "category": TARGET_CATEGORY,
        "protocol": EXPECTED_PROTOCOL,
        "source_manifest_hashes": manifest_hashes,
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
            zf.writestr("requirements_colab.txt", req_bytes)
            zf.writestr("bundle_manifest.json", manifest_bytes)
        temp_zip.replace(output_zip)
    except Exception:
        if temp_zip.exists():
            temp_zip.unlink()
        raise

    return output_zip


def main() -> int:
    parser = argparse.ArgumentParser(description="Build VisionInspect AI Bottle Colab ZIP bundle.")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path("."),
        help="Repository root directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("colab_bundle/visioninspect_unet_colab.zip"),
        help="Destination ZIP path.",
    )
    args = parser.parse_args()

    out_zip = build_colab_bundle(args.project_root, args.output)
    zip_sha = compute_sha256(out_zip)
    zip_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Created Colab bundle: {out_zip}")
    print(f"ZIP size: {zip_mb:.2f} MB ({out_zip.stat().st_size} bytes)")
    print(f"ZIP SHA-256: {zip_sha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
