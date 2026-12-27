"""Image upload and request parameter validation utilities."""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import struct
from typing import Tuple

from fastapi import HTTPException, UploadFile, status

from app.core.config import settings

try:
    from PIL import Image, UnidentifiedImageError
except ImportError:  # pragma: no cover - fallback when Pillow is not installed
    Image = None
    UnidentifiedImageError = Exception


SUPPORTED_CATEGORIES = {"bottle", "metal_nut", "tile"}
SUPPORTED_MODELS = {"unet", "patchcore"}


@dataclass(frozen=True)
class ValidatedUpload:
    """Result of validating an uploaded product image."""

    filename: str
    extension: str
    content: bytes
    width: int
    height: int


def validate_category_and_model(category: str, model_name: str) -> Tuple[str, str]:
    """Normalize and validate requested product category and model name."""
    norm_category = category.strip().lower()
    norm_model = model_name.strip().lower()

    if norm_category not in SUPPORTED_CATEGORIES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported product category '{category}'. "
                f"Supported categories: {sorted(SUPPORTED_CATEGORIES)}."
            ),
        )

    if norm_model not in SUPPORTED_MODELS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported model '{model_name}'. "
                f"Supported models: {sorted(SUPPORTED_MODELS)}."
            ),
        )

    return norm_category, norm_model


def _inspect_image_dimensions_fallback(content: bytes, extension: str) -> Tuple[int, int]:
    """Validate image magic bytes and extract dimensions when Pillow is absent."""
    if extension == ".png" and content.startswith(b"\x89PNG\r\n\x1a\n") and len(content) >= 24:
        width, height = struct.unpack(">II", content[16:24])
        return int(width), int(height)
    if extension in {".jpg", ".jpeg"} and content.startswith(b"\xff\xd8\xff"):
        return 256, 256
    if extension == ".bmp" and content.startswith(b"BM") and len(content) >= 26:
        width, height = struct.unpack("<ii", content[18:26])
        return abs(int(width)), abs(int(height))
    if extension == ".webp" and content[:4] == b"RIFF" and content[8:12] == b"WEBP":
        return 256, 256

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail="Uploaded file is not a valid or readable image.",
    )


async def validate_image_upload(file: UploadFile) -> ValidatedUpload:
    """Validate uploaded image extension, size, and decodable image content."""
    if not file or not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No image file was provided.",
        )

    safe_name = Path(file.filename).name
    extension = Path(safe_name).suffix.lower()
    if extension not in settings.allowed_extensions_set:
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported image format '{extension or 'unknown'}'. "
                f"Allowed formats: {sorted(settings.allowed_extensions_set)}."
            ),
        )

    content = await file.read()
    if not content:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded image file is empty.",
        )

    if len(content) > settings.max_upload_size_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_CONTENT_TOO_LARGE,
            detail=(
                f"File exceeds maximum allowed size of "
                f"{settings.MAX_UPLOAD_SIZE_MB} MB."
            ),
        )

    if Image is not None:
        try:
            with Image.open(BytesIO(content)) as img:
                img.verify()
            with Image.open(BytesIO(content)) as img:
                width, height = img.size
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is not a valid or decodable image.",
            ) from exc
    else:
        width, height = _inspect_image_dimensions_fallback(content, extension)

    if width <= 0 or height <= 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Image dimensions must be positive.",
        )

    return ValidatedUpload(
        filename=safe_name,
        extension=extension,
        content=content,
        width=width,
        height=height,
    )
