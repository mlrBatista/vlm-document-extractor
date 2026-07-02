"""Image and PDF operations: rasterization, downscale, data URL, crop, cleanup."""

from __future__ import annotations

import base64
import io

import cv2
import fitz  # PyMuPDF
import numpy as np
from PIL import Image

from docextract.models import ImageRef, TooManyPagesError, UnsupportedMediaTypeError

_PDF_MAGIC = b"%PDF-"
_IMAGE_MIMES = {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/tiff", "image/bmp"}
_MAX_SKEW_DEG = 15.0
_MIN_EMBEDDED_IMAGE_PX = 400
_BORN_DIGITAL_MAX_TEXT_CHARS = 1000


def downscale(image: Image.Image, max_side: int) -> Image.Image:
    """Shrink the image so its longest side is <= max_side (cost lever)."""
    longest = max(image.width, image.height)
    if max_side <= 0 or longest <= max_side:
        return image
    scale = max_side / longest
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def to_data_url(image: Image.Image, *, max_side: int | None = None) -> ImageRef:
    """Convert a PIL image into an ImageRef (base64 PNG data URL)."""
    prepared = downscale(image, max_side) if max_side else image
    buffer = io.BytesIO()
    prepared.convert("RGB").save(buffer, format="PNG")
    b64 = base64.b64encode(buffer.getvalue()).decode("ascii")
    return ImageRef(f"data:image/png;base64,{b64}", prepared.width, prepared.height)


def crop_normalized(image: Image.Image, bbox: tuple[float, float, float, float]) -> Image.Image:
    """Crop the image from a normalized bbox (x0,y0,x1,y1 in 0..1)."""
    x0, y0, x1, y1 = bbox
    w, h = image.width, image.height
    left, top = max(0, round(x0 * w)), max(0, round(y0 * h))
    right, bottom = min(w, round(x1 * w)), min(h, round(y1 * h))
    return image.crop((left, top, max(left + 1, right), max(top + 1, bottom)))


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate the skew (degrees) via minAreaRect of the foreground text."""
    inverted = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = cv2.findNonZero(inverted)
    if coords is None or len(coords) < 20:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    return float(90 + angle if angle < -45 else angle)


def deskew(image: np.ndarray) -> np.ndarray:
    """Correct the skew by rotating by the inverse of the estimated angle."""
    angle = estimate_skew_angle(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY))
    if abs(angle) < 0.1 or abs(angle) > _MAX_SKEW_DEG:
        return image
    h, w = image.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_REPLICATE)


def normalize_contrast(image: np.ndarray) -> np.ndarray:
    """Normalize contrast with CLAHE on the luminance channel (LAB)."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    luminance, a, b = cv2.split(lab)
    luminance = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(luminance)
    return cv2.cvtColor(cv2.merge((luminance, a, b)), cv2.COLOR_LAB2RGB)


def detect_kind(data: bytes, content_type: str | None) -> str:
    """Determine whether the bytes are 'pdf' or 'image' (raises if unsupported)."""
    if data[:5] == _PDF_MAGIC or (content_type or "").lower() == "application/pdf":
        return "pdf"
    if (content_type or "").lower().split(";")[0].strip() in _IMAGE_MIMES:
        return "image"
    try:  # some clients don't send the correct content-type
        with Image.open(io.BytesIO(data)) as probe:
            probe.verify()
        return "image"
    except Exception as exc:
        raise UnsupportedMediaTypeError(
            "Unsupported file type (expected PDF or image).",
            detail=f"content_type={content_type!r}",
        ) from exc


def _embedded_images(doc: fitz.Document, page: fitz.Page) -> list[Image.Image]:
    """Large raster images embedded in the page, in reading order."""
    placed: list[tuple[float, Image.Image]] = []
    for info in page.get_images(full=True):
        xref = info[0]
        rects = page.get_image_rects(xref)
        if not rects:
            continue
        pix = fitz.Pixmap(doc, xref)
        if pix.n != 3 or pix.alpha:
            pix = fitz.Pixmap(fitz.csRGB, pix)
        img = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
        if max(img.width, img.height) >= _MIN_EMBEDDED_IMAGE_PX:
            placed.append((min(r.y0 for r in rects), img))
    placed.sort(key=lambda item: item[0])
    return [img for _, img in placed]


def load_pdf_pages(data: bytes, *, dpi: int, max_pages: int) -> list[Image.Image]:
    """Load the PDF pages as PIL images (RGB)."""
    images: list[Image.Image] = []
    matrix = fitz.Matrix(dpi / 72.0, dpi / 72.0)
    with fitz.open(stream=data, filetype="pdf") as doc:
        if doc.page_count > max_pages:
            raise TooManyPagesError(f"PDF has {doc.page_count} pages; the maximum is {max_pages}.")
        for page in doc:
            embedded = (
                _embedded_images(doc, page)
                if len(page.get_text("text").strip()) < _BORN_DIGITAL_MAX_TEXT_CHARS
                else []
            )
            if embedded:
                images.extend(embedded)
            else:
                pix = page.get_pixmap(matrix=matrix, alpha=False)
                images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
    return images
