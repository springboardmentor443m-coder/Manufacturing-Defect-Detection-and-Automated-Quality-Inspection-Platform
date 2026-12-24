"""VisionInspect AI - PatchCore Category-Isolated Memory Bank Module.

Manages nominal patch embeddings for unsupervised one-class anomaly detection.
Enforces strict category isolation (zero mixing between bottle, metal_nut, and tile),
rigorous dimension and value verification, and safe serialization with metadata validation.
"""

from __future__ import annotations

import copy
import datetime
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

logger = logging.getLogger(__name__)


class MemoryBankError(Exception):
    """Base exception for MemoryBank errors."""


class CategoryMismatchError(MemoryBankError):
    """Raised when an operation attempts to mix patch embeddings across different product categories."""


class EmptyMemoryBankError(MemoryBankError):
    """Raised when accessing embeddings or performing operations on an unpopulated memory bank."""


class InvalidMemoryBankDataError(MemoryBankError):
    """Raised when embeddings fail shape, dimension, or numerical integrity validation."""


class InvalidMemoryBankFileError(MemoryBankError):
    """Raised when loading a memory bank file with corrupted or mismatched metadata."""


@dataclass(frozen=True)
class MemoryBankMetadata:
    """Metadata container for PatchMemoryBank serialization and validation."""

    category: str
    feature_dim: int
    num_patches: int
    created_at_utc: str
    schema_version: str = "1.0.0"
    extra_info: Optional[Dict[str, Any]] = None


class PatchMemoryBank:
    """Category-isolated memory bank for storing nominal patch embeddings in PatchCore.

    Guarantees strict category boundary enforcement, rejecting any attempt to insert
    or merge embeddings from a different product category.
    """

    DEFAULT_FEATURE_DIM: int = 384
    SCHEMA_VERSION: str = "1.0.0"

    def __init__(
        self,
        category: str,
        feature_dim: int = DEFAULT_FEATURE_DIM,
        device: Optional[Union[str, torch.device]] = None,
    ) -> None:
        """Initializes an empty category-isolated PatchMemoryBank.

        Args:
            category: The product category name (e.g. 'bottle', 'metal_nut', 'tile').
            feature_dim: The expected patch feature dimension (default: 384).
            device: Optional torch device (defaults to CPU).

        Raises:
            ValueError: If category name is empty or invalid.
        """
        if not category or not isinstance(category, str) or not category.strip():
            raise ValueError("Category name must be a non-empty string.")

        if feature_dim <= 0:
            raise ValueError(f"feature_dim must be positive, got {feature_dim}")

        self._category: str = category.strip().lower()
        self._feature_dim: int = feature_dim
        self._device: torch.device = torch.device(device) if device is not None else torch.device("cpu")
        self._embeddings: Optional[torch.Tensor] = None
        self._created_at_utc: str = datetime.datetime.now(datetime.timezone.utc).isoformat()
        self._metadata_extra: Dict[str, Any] = {}

    @property
    def category(self) -> str:
        """Returns the assigned product category name."""
        return self._category

    @property
    def feature_dim(self) -> int:
        """Returns the expected feature dimension (384)."""
        return self._feature_dim

    @property
    def device(self) -> torch.device:
        """Returns the memory bank's tensor device."""
        return self._device

    @property
    def is_empty(self) -> bool:
        """Returns True if the memory bank contains zero embeddings."""
        return self._embeddings is None or self._embeddings.shape[0] == 0

    def __len__(self) -> int:
        """Returns the total number of patch vectors stored in the memory bank."""
        if self._embeddings is None:
            return 0
        return self._embeddings.shape[0]

    def get_embeddings(self, clone: bool = True) -> torch.Tensor:
        """Returns the stored patch embedding tensor of shape (N, feature_dim).

        Args:
            clone: If True (default), returns a defensive copy to prevent external
                in-place modifications from mutating internal memory bank state.
                If False, returns the internal tensor reference for internal
                performance-critical read operations.

        Raises:
            EmptyMemoryBankError: If the memory bank is empty.
        """
        if self.is_empty or self._embeddings is None:
            raise EmptyMemoryBankError(
                f"Memory bank for category '{self._category}' is empty. "
                "Embeddings cannot be accessed until nominal features are added."
            )
        if clone:
            return self._embeddings.clone()
        return self._embeddings

    @property
    def embeddings(self) -> torch.Tensor:
        """Returns a defensive copy of the stored patch embedding tensor of shape (N, feature_dim).

        To protect internal memory bank integrity, returns a cloned tensor so that
        external in-place modifications cannot corrupt the internal memory bank state.
        For internal performance-critical read operations where cloning is unnecessary,
        call `get_embeddings(clone=False)`.

        Raises:
            EmptyMemoryBankError: If the memory bank is empty.
        """
        return self.get_embeddings(clone=True)

    def _validate_embeddings(self, embeddings: torch.Tensor, category: str) -> torch.Tensor:
        """Validates incoming embedding tensors for dimension, category, and numerical integrity."""
        # 1. Strict Category Isolation Check
        normalized_cat = category.strip().lower() if category else ""
        if normalized_cat != self._category:
            raise CategoryMismatchError(
                f"Category mismatch! Memory bank is configured exclusively for category '{self._category}', "
                f"but received embeddings for category '{category}'."
            )

        # 2. Type Check
        if not isinstance(embeddings, torch.Tensor):
            raise InvalidMemoryBankDataError(
                f"Expected torch.Tensor, got {type(embeddings).__name__}"
            )

        # 3. Dimensionality Check: Support 2D (N, D) or 3D (B, P, D)
        if embeddings.dim() == 3:
            b, p, d = embeddings.shape
            embeddings = embeddings.reshape(b * p, d)
        elif embeddings.dim() != 2:
            raise InvalidMemoryBankDataError(
                f"Embeddings tensor must be 2D (N, {self._feature_dim}) or 3D (B, P, {self._feature_dim}), "
                f"got shape {tuple(embeddings.shape)}"
            )

        n, d = embeddings.shape
        if n == 0:
            raise InvalidMemoryBankDataError("Cannot add an empty tensor (0 patches) to memory bank.")

        if d != self._feature_dim:
            raise InvalidMemoryBankDataError(
                f"Feature dimension mismatch! Expected {self._feature_dim}, got {d} in shape {tuple(embeddings.shape)}"
            )

        # 4. Numerical Integrity Check (finite values, no NaN / Inf)
        if not embeddings.is_floating_point():
            raise InvalidMemoryBankDataError(
                f"Embedding tensor must be floating point, got {embeddings.dtype}"
            )

        if torch.isnan(embeddings).any():
            raise InvalidMemoryBankDataError(
                f"Embedding tensor contains NaN values for category '{self._category}'"
            )

        if torch.isinf(embeddings).any():
            raise InvalidMemoryBankDataError(
                f"Embedding tensor contains infinite (Inf) values for category '{self._category}'"
            )

        return embeddings.detach().to(self._device)

    def add(self, embeddings: torch.Tensor, category: str) -> int:
        """Appends nominal patch embeddings to this category's memory bank.

        Args:
            embeddings: Patch tensor of shape (N, feature_dim) or (B, P, feature_dim).
            category: Product category of the incoming embeddings (must match this bank's category).

        Returns:
            New total number of patches in the memory bank.

        Raises:
            CategoryMismatchError: If incoming category does not match bank's category.
            InvalidMemoryBankDataError: If embeddings fail dimensional or finite checks.
        """
        valid_emb = self._validate_embeddings(embeddings, category)

        if self._embeddings is None:
            self._embeddings = valid_emb
        else:
            self._embeddings = torch.cat([self._embeddings, valid_emb], dim=0)

        logger.info(
            "Added %d patches to '%s' memory bank (total: %d patches)",
            valid_emb.shape[0],
            self._category,
            self._embeddings.shape[0],
        )
        return self._embeddings.shape[0]

    def merge(self, other: PatchMemoryBank) -> int:
        """Merges another memory bank into this one, strictly requiring identical category identity.

        Args:
            other: Another PatchMemoryBank instance.

        Returns:
            New total number of patches.

        Raises:
            CategoryMismatchError: If the other memory bank has a different category.
            EmptyMemoryBankError: If the other memory bank is empty.
        """
        if not isinstance(other, PatchMemoryBank):
            raise TypeError(f"Expected PatchMemoryBank instance, got {type(other).__name__}")

        if other.category != self._category:
            raise CategoryMismatchError(
                f"Cannot merge memory bank of category '{other.category}' into bank for '{self._category}'."
            )

        if other.is_empty:
            raise EmptyMemoryBankError(
                f"Cannot merge empty memory bank for category '{other.category}'."
            )

        return self.add(other.get_embeddings(clone=False), category=other.category)

    def clear(self) -> None:
        """Clears all stored patch embeddings while preserving category identity."""
        self._embeddings = None
        logger.info("Cleared memory bank for category '%s'", self._category)

    def get_metadata(self) -> MemoryBankMetadata:
        """Returns metadata describing the memory bank state."""
        return MemoryBankMetadata(
            category=self._category,
            feature_dim=self._feature_dim,
            num_patches=len(self),
            created_at_utc=self._created_at_utc,
            schema_version=self.SCHEMA_VERSION,
            extra_info=copy.deepcopy(self._metadata_extra),
        )

    def set_metadata_extra(self, extra: Dict[str, Any]) -> None:
        """Sets the extra metadata dictionary for this memory bank."""
        if not isinstance(extra, dict):
            raise TypeError(f"Expected extra to be a dict, got {type(extra).__name__}")
        self._metadata_extra = copy.deepcopy(extra)

    def update_metadata_extra(self, extra: Dict[str, Any]) -> None:
        """Updates the extra metadata dictionary with new key-value pairs."""
        if not isinstance(extra, dict):
            raise TypeError(f"Expected extra to be a dict, got {type(extra).__name__}")
        self._metadata_extra.update(copy.deepcopy(extra))


    def save(self, filepath: Union[str, Path]) -> Path:
        """Serializes the memory bank and verified metadata to disk.

        Args:
            filepath: Destination path (typically .pt or .pth).

        Returns:
            Path object of the saved file.

        Raises:
            EmptyMemoryBankError: If attempting to serialize an empty memory bank.
        """
        if self.is_empty:
            raise EmptyMemoryBankError(
                f"Cannot save empty memory bank for category '{self._category}'."
            )

        dest_path = Path(filepath)
        dest_path.parent.mkdir(parents=True, exist_ok=True)

        metadata = self.get_metadata()
        payload = {
            "metadata": asdict(metadata),
            "embeddings": self._embeddings.cpu(),
        }

        # Atomic write pattern via temporary file to prevent corruption
        temp_path = dest_path.with_suffix(dest_path.suffix + ".tmp")
        try:
            torch.save(payload, temp_path)
            temp_path.replace(dest_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

        logger.info(
            "Saved '%s' memory bank (%d patches, %d-d) to %s",
            self._category,
            len(self),
            self._feature_dim,
            dest_path,
        )
        return dest_path

    @classmethod
    def load(
        cls,
        filepath: Union[str, Path],
        expected_category: Optional[str] = None,
        device: Optional[Union[str, torch.device]] = None,
    ) -> PatchMemoryBank:
        """Loads and verifies a serialized memory bank from disk.

        Args:
            filepath: Path to the serialized memory bank file.
            expected_category: Optional category constraint to verify upon loading.
            device: Target device for loaded embeddings.

        Returns:
            Instantiated and verified PatchMemoryBank.

        Raises:
            FileNotFoundError: If filepath does not exist.
            InvalidMemoryBankFileError: If payload or metadata is missing or corrupted.
            CategoryMismatchError: If expected_category is specified and does not match file metadata.
        """
        path = Path(filepath)
        if not path.is_file():
            raise FileNotFoundError(f"Memory bank file not found: {path}")

        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as e:
            raise InvalidMemoryBankFileError(f"Failed to securely load memory bank file '{path}': {e}") from e

        if not isinstance(payload, dict) or "metadata" not in payload or "embeddings" not in payload:
            raise InvalidMemoryBankFileError(
                f"File '{path}' is not a valid PatchMemoryBank serialization (missing metadata or embeddings)"
            )

        meta_dict = payload["metadata"]
        embeddings = payload["embeddings"]

        if not isinstance(meta_dict, dict):
            raise InvalidMemoryBankFileError(
                f"Corrupted metadata in '{path}': expected dictionary, got {type(meta_dict).__name__}"
            )

        # Validate required metadata fields
        required_keys = {"category", "feature_dim", "num_patches"}
        if not required_keys.issubset(meta_dict.keys()):
            raise InvalidMemoryBankFileError(
                f"Missing required metadata fields in '{path}': {required_keys - set(meta_dict.keys())}"
            )

        file_category = meta_dict["category"]
        file_feature_dim = meta_dict["feature_dim"]
        file_num_patches = meta_dict["num_patches"]

        if not isinstance(file_category, str) or not file_category.strip():
            raise InvalidMemoryBankFileError(f"Invalid category field in metadata of '{path}': {file_category}")
        if not isinstance(file_feature_dim, int) or file_feature_dim <= 0:
            raise InvalidMemoryBankFileError(f"Invalid feature_dim in metadata of '{path}': {file_feature_dim}")
        if not isinstance(file_num_patches, int) or file_num_patches < 0:
            raise InvalidMemoryBankFileError(f"Invalid num_patches in metadata of '{path}': {file_num_patches}")

        # Verify expected category constraint if supplied
        if expected_category is not None:
            norm_expected = expected_category.strip().lower()
            if file_category != norm_expected:
                raise CategoryMismatchError(
                    f"Category mismatch on load! Expected '{norm_expected}', but file '{path}' contains "
                    f"memory bank for category '{file_category}'."
                )

        # Validate embedding tensor type and shape against metadata
        if not isinstance(embeddings, torch.Tensor):
            raise InvalidMemoryBankFileError(
                f"Corrupted embeddings in '{path}': expected torch.Tensor, got {type(embeddings).__name__}"
            )

        if not embeddings.is_floating_point():
            raise InvalidMemoryBankFileError(
                f"Corrupted embeddings in '{path}': expected floating-point tensor, got {embeddings.dtype}"
            )

        if embeddings.shape != (file_num_patches, file_feature_dim):
            raise InvalidMemoryBankFileError(
                f"Corrupted embeddings shape in '{path}'! Metadata declares ({file_num_patches}, {file_feature_dim}) "
                f"but tensor shape is {tuple(embeddings.shape)}"
            )

        if torch.isnan(embeddings).any():
            raise InvalidMemoryBankFileError(
                f"Corrupted embeddings in '{path}': tensor contains NaN values"
            )

        if torch.isinf(embeddings).any():
            raise InvalidMemoryBankFileError(
                f"Corrupted embeddings in '{path}': tensor contains infinite (Inf) values"
            )

        bank = cls(
            category=file_category,
            feature_dim=file_feature_dim,
            device=device,
        )
        bank.add(embeddings, category=file_category)
        bank._created_at_utc = meta_dict.get("created_at_utc", bank._created_at_utc)
        bank._metadata_extra = meta_dict.get("extra_info", {}) or {}

        logger.info(
            "Successfully loaded '%s' memory bank (%d patches) from %s",
            file_category,
            len(bank),
            path,
        )
        return bank
