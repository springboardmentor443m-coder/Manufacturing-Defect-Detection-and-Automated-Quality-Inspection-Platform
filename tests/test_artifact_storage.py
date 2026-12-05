"""Focused tests for Phase 5D safe LocalFileArtifactStore."""

from __future__ import annotations

import hashlib
import os
import uuid
from pathlib import Path

import pytest

from src.storage import (
    ArtifactAlreadyExistsError,
    ArtifactNotFoundError,
    ArtifactType,
    InvalidStorageKeyError,
    LocalFileArtifactStore,
    StorageIntegrityError,
    StorageValidationError,
)


def test_store_retrieve_verify_and_lazy_dir_creation(tmp_path: Path) -> None:
    store_root = tmp_path / "artifact_store_lazy"
    store = LocalFileArtifactStore(store_root, max_size_bytes=1024 * 1024)
    # Must NOT create directories at initialization
    assert not store_root.exists()

    insp_id = uuid.uuid4()
    payload = b"\x89PNG\r\n\x1a\nsynthetic-png-payload"
    meta = store.store_bytes(
        inspection_id=insp_id,
        artifact_type=ArtifactType.ORIGINAL_IMAGE,
        data=payload,
        content_type="image/png",
    )

    assert store_root.is_dir()
    assert meta.artifact_type == ArtifactType.ORIGINAL_IMAGE
    assert meta.size_bytes == len(payload)
    assert meta.sha256 == hashlib.sha256(payload).hexdigest()
    assert meta.storage_key.startswith(f"{insp_id}/original_image/")
    assert meta.storage_key.endswith(".png")
    assert store.exists(meta.storage_key)

    loaded = store.retrieve_bytes(meta.storage_key, expected_sha256=meta.sha256)
    assert loaded == payload

    # Corrupt stored bytes and verify integrity check fails cleanly
    stored_path = store_root / meta.storage_key
    stored_path.write_bytes(b"corrupted-bytes")
    with pytest.raises(StorageIntegrityError):
        store.retrieve_bytes(meta.storage_key, expected_sha256=meta.sha256)

    # Explicit delete
    assert store.delete(meta.storage_key) is True
    assert store.delete(meta.storage_key) is False
    assert not store.exists(meta.storage_key)
    with pytest.raises(ArtifactNotFoundError):
        store.retrieve_bytes(meta.storage_key)


def test_overwrite_size_and_atomic_write_failure_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalFileArtifactStore(tmp_path / "store", max_size_bytes=64)
    insp_id = uuid.uuid4()

    # Empty & oversized data rejected
    with pytest.raises(StorageValidationError):
        store.store_bytes(
            inspection_id=insp_id,
            artifact_type=ArtifactType.UNET_BINARY_MASK,
            data=b"",
        )
    with pytest.raises(StorageValidationError):
        store.store_bytes(
            inspection_id=insp_id,
            artifact_type=ArtifactType.UNET_BINARY_MASK,
            data=b"x" * 65,
        )

    # No overwrite by default
    fixed_key = f"{insp_id}/unet_binary_mask/fixed.png"
    m1 = store.store_bytes(
        inspection_id=insp_id,
        artifact_type=ArtifactType.UNET_BINARY_MASK,
        data=b"abc",
        storage_key=fixed_key,
    )
    with pytest.raises(ArtifactAlreadyExistsError):
        store.store_bytes(
            inspection_id=insp_id,
            artifact_type=ArtifactType.UNET_BINARY_MASK,
            data=b"def",
            storage_key=fixed_key,
            overwrite=False,
        )

    # Explicit cleanup removes ONLY newly registered keys, preserving pre-existing file
    preexisting = tmp_path / "store" / f"{insp_id}/preexisting.png"
    preexisting.write_bytes(b"keep-me")
    removed = store.cleanup_created([m1.storage_key])
    assert removed == 1
    assert preexisting.is_file()

    # Simulated failure during os.replace must leave zero partial or temp files behind
    def _fail_replace(src, dst):
        raise OSError("disk full simulated")

    monkeypatch.setattr(os, "replace", _fail_replace)
    fail_key = f"{insp_id}/patchcore_heatmap/atomic_fail.png"
    with pytest.raises(Exception):
        store.store_bytes(
            inspection_id=insp_id,
            artifact_type=ArtifactType.PATCHCORE_HEATMAP,
            data=b"atomic-check",
            storage_key=fail_key,
        )

    heat_dir = tmp_path / "store" / str(insp_id) / "patchcore_heatmap"
    assert list(heat_dir.iterdir()) == []


def test_path_traversal_absolute_and_symlink_escape_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = LocalFileArtifactStore(tmp_path / "store")
    insp_id = uuid.uuid4()

    for bad_key in (
        "",
        "   ",
        "/etc/passwd",
        "C:\\Windows\\System32\\drivers\\etc\\hosts",
        "../outside.png",
        f"{insp_id}/../../escape.png",
        f"{insp_id}\\backslash.png",
        "a\x00b.png",
    ):
        with pytest.raises(InvalidStorageKeyError):
            store.exists(bad_key)
        with pytest.raises(InvalidStorageKeyError):
            store.store_bytes(
                inspection_id=insp_id,
                artifact_type=ArtifactType.ORIGINAL_IMAGE,
                data=b"abc",
                storage_key=bad_key,
            )

    # Symlink escape check
    target_outside = tmp_path / "outside.txt"
    target_outside.write_bytes(b"secret")
    store.root_dir.mkdir(parents=True, exist_ok=True)
    link_path = store.root_dir / "escape_link.png"

    try:
        os.symlink(target_outside, link_path)
    except OSError:
        orig_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape_link.png":
                return target_outside.resolve()
            return orig_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)

    with pytest.raises(InvalidStorageKeyError):
        store.retrieve_bytes("escape_link.png")
