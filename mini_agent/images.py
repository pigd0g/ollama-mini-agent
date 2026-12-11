"""Prepare images received from Telegram for the model."""

from __future__ import annotations

import io
import uuid
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

from .config import Config
from .fileio import atomic_write_bytes

_SMALL_PNG = 2_000_000


class ImageError(ValueError):
    pass


def prepare_image(raw: bytes, source_ext: str, cfg: Config) -> Path:
    """Convert, resize and store one image; return the saved path."""
    if not raw:
        raise ImageError("the file is empty")
    if len(raw) > cfg.image_max_bytes:
        raise ImageError(f"the image is larger than {cfg.image_max_bytes // (1024 * 1024)} MB")
    cfg.inbox_dir.mkdir(parents=True, exist_ok=True)

    try:
        image = Image.open(io.BytesIO(raw))
        image.load()
    except Exception as error:  # PIL raises several unrelated types
        raise ImageError(f"unsupported image ({type(error).__name__})") from error

    source_format = (image.format or source_ext.lstrip(".") or "").upper()
    image = ImageOps.exif_transpose(image)
    has_alpha = image.mode in {"RGBA", "LA"} or (
        image.mode == "P" and "transparency" in image.info
    )
    width, height = image.size
    resized = max(width, height) > cfg.image_max_side

    keep_png = (
        source_format == "PNG"
        and not has_alpha
        and not resized
        and len(raw) <= _SMALL_PNG
    )

    if keep_png:
        data = raw
        extension = "png"
    else:
        if has_alpha:
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, (255, 255, 255))
            background.paste(rgba, mask=rgba.split()[-1])
            image = background
        else:
            image = image.convert("RGB")
        if resized:
            image.thumbnail((cfg.image_max_side, cfg.image_max_side), Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=88, optimize=True)
        data = buffer.getvalue()
        extension = "jpg"

    name = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:8]}.{extension}"
    path = cfg.inbox_dir / name
    atomic_write_bytes(path, data)
    return path
