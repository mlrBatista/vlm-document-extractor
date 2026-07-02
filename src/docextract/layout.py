"""Layout detection (stage 1): PP-DocLayoutV3 native (PaddleX, CPU, in-process).

The app's OCR engine (PaddleOCR-VL) is a specialized *recognizer*: it transcribes a page's
content, ignores the prompt and does NOT emit regions/bbox. The full PaddleOCR-VL pipeline has an
earlier stage — PP-DocLayoutV3 — that detects the regions (text/figure/chart/table…) and the
reading order. This module recovers that stage, feeding the adaptive router with real
`LayoutBlock`s: it is what allows escalating figures, charts and tables to the larger VLM (Qwen)
on demand.

Runs in the project venv (pure paddle, CPU) — opt-in via the `layout` extra. If paddle is not
installed, `load_layout_detector` returns None and the pipeline degrades to the router's
text-sparsity safety net.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Protocol

import numpy as np
from PIL import Image

from docextract.config import Settings
from docextract.models import BlockType, LayoutBlock

logger = logging.getLogger("docextract")

# PP-DocLayoutV3 label → BlockType (any label outside this map falls back to TEXT).
# Visual/interpretable: chart/image/seal (→ figure/chart) and table (→ table).
_LABEL_TO_BLOCK: dict[str, BlockType] = {
    "chart": BlockType.CHART,
    "image": BlockType.FIGURE,
    "header_image": BlockType.FIGURE,
    "footer_image": BlockType.FIGURE,
    "seal": BlockType.FIGURE,
    "table": BlockType.TABLE,
}


class LayoutDetector(Protocol):
    def detect(self, image: Image.Image) -> list[LayoutBlock]: ...
    def close(self) -> None: ...


class PaddleLayoutDetector:
    """Loads PP-DocLayoutV3 on demand; thread-safe (predict serialized by a lock)."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: Any | None = None
        self._lock = threading.Lock()

    def _ensure_model(self) -> Any:
        if self._model is None:
            # Skip PaddleX's connectivity check (use the already-cached weights).
            os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
            from paddleocr import LayoutDetection

            logger.info(
                "layout detector init model=%s (PaddleX, CPU)",
                self._settings.layout_model_name,
            )
            self._model = LayoutDetection(model_name=self._settings.layout_model_name)
        return self._model

    def detect(self, image: Image.Image) -> list[LayoutBlock]:
        """Detect layout blocks. bbox normalized 0..1 over the given image's dims."""
        model = self._ensure_model()
        width, height = image.width, image.height
        # PaddleX consumes an ndarray in cv2 format (BGR, HWC).
        arr = np.asarray(image.convert("RGB"))[:, :, ::-1]
        with self._lock:
            results = model.predict(arr, batch_size=1)

        blocks: list[LayoutBlock] = []
        for result in results:
            for box in result["boxes"]:
                if box["score"] < self._settings.layout_score_threshold:
                    continue
                x0, y0, x1, y1 = box["coordinate"]
                blocks.append(
                    LayoutBlock(
                        type=_LABEL_TO_BLOCK.get(box["label"], BlockType.TEXT),
                        bbox=(x0 / width, y0 / height, x1 / width, y1 / height),
                        text=box["label"],
                    )
                )
        return blocks

    def close(self) -> None:
        self._model = None


def load_layout_detector(settings: Settings) -> LayoutDetector | None:
    """Instantiate the detector if enabled and paddle is available; otherwise None."""
    if not settings.enable_layout_detection:
        logger.info("layout detection disabled (enable_layout_detection=False)")
        return None
    try:
        import paddleocr  # noqa: F401  (only to fail early if the `layout` extra is missing)
    except ImportError:
        logger.warning(
            "paddle unavailable (install the `layout` extra); continuing without a detector — "
            "the router uses only the text-sparsity safety net."
        )
        return None
    return PaddleLayoutDetector(settings)
