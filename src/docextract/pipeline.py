"""End-to-end orchestrated pipeline.

ingestion → (per page, in parallel) preprocessing → OCR engine → router →
on-demand fallback → consolidation → free-form extraction (hierarchical JSON, no schema).
"""

from __future__ import annotations

import asyncio
import io
import logging
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Any

import numpy as np
from PIL import Image

from docextract import imaging
from docextract.clients import (
    CHART_SYSTEM,
    CHART_USER,
    FREEFORM_SYSTEM,
    FREEFORM_VISION_USER,
    TABLE_SYSTEM,
    TABLE_USER,
    DocumentParser,
    VLMClient,
    build_freeform_user,
    enforce_schema,
)
from docextract.config import Settings
from docextract.layout import LayoutDetector
from docextract.models import (
    BlockType,
    ConsolidatedDocument,
    DocExtractError,
    EnforceResult,
    ExtractionResult,
    ImageRef,
    LayoutBlock,
    PageImage,
    PageResult,
    PageType,
    RouterDecision,
    SchemaEnforcementError,
    UnsupportedMediaTypeError,
)

logger = logging.getLogger("docextract")


@dataclass
class ClientBundle:
    engine_parser: DocumentParser
    fallback: VLMClient  # larger VLM (figures + vision)
    mapper: VLMClient  # text mapper (llama.cpp)
    layout_detector: LayoutDetector | None = None  # stage 1 (PP-DocLayoutV3); optional

    async def aclose(self) -> None:
        for client in {id(c): c for c in (self.engine_parser, self.fallback, self.mapper)}.values():
            await client.aclose()
        if self.layout_detector is not None:
            self.layout_detector.close()


def ingest(data: bytes, content_type: str | None, *, dpi: int, max_pages: int) -> list[PageImage]:
    """Load a PDF/image and return its pages as PageImage (RGB)."""
    if not data:
        raise UnsupportedMediaTypeError("Empty file.")
    kind = imaging.detect_kind(data, content_type)
    if kind == "pdf":
        pages = imaging.load_pdf_pages(data, dpi=dpi, max_pages=max_pages)
    else:
        with Image.open(io.BytesIO(data)) as opened:
            pages = [opened.convert("RGB")]
    logger.info(
        "ingestion kind=%s bytes=%d pages=%d dpi=%d", kind, len(data), len(pages), dpi
    )
    return [PageImage(index=i, image=img) for i, img in enumerate(pages)]


# CPU-bound → run in a thread (asyncio.to_thread at the caller).
def preprocess(page: PageImage, settings: Settings) -> PageImage:
    """Apply deskew + contrast + downscale and return a new PageImage."""
    arr = np.asarray(page.image.convert("RGB"))
    if settings.deskew_enabled:
        arr = imaging.deskew(arr)
    if settings.contrast_enabled:
        arr = imaging.normalize_contrast(arr)
    logger.debug(
        "preprocessing page=%d deskew=%s contrast=%s max_px=%d",
        page.index, settings.deskew_enabled, settings.contrast_enabled, settings.max_image_px,
    )
    return page.with_image(imaging.downscale(Image.fromarray(arr), settings.max_image_px))


# Formatted identifiers typical of dense-field documents (CNH/RG/bills).
_PATTERNS = (
    re.compile(r"\d{3}\.\d{3}\.\d{3}-\d{2}"),  # CPF
    re.compile(r"\b\d{2}/\d{2}/\d{4}\b"),  # date
    re.compile(r"\b\d{9,}\b"),  # registration / long number
)
_SHORT_LINE_MAX_CHARS = 40
# Raw PP-DocLayoutV3 labels (kept in LayoutBlock.text) that are pure decoration — header/footer
# letterhead/logo and stamp/seal. They NEVER carry data, so it isn't worth spending a larger-VLM
# call interpreting them. `chart`, `table` and a generic `image` are NOT listed here: chart/table
# are data, and an `image` may be a mislabeled table — so they are preserved.
_DECORATIVE_LABELS = frozenset({"seal", "header_image", "footer_image"})


def _is_decorative(block: LayoutBlock) -> bool:
    return block.text in _DECORATIVE_LABELS


def _looks_like_dense_fields(text: str, settings: Settings) -> bool:
    """Dense label/value region? (short lines OR many identifiers)."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    short_lines = sum(1 for line in lines if len(line) <= _SHORT_LINE_MAX_CHARS)
    pattern_kinds = sum(1 for pattern in _PATTERNS if pattern.search(text))
    pattern_count = sum(len(pattern.findall(text)) for pattern in _PATTERNS)
    # Require a variety of formatted identifiers (≥ min_patterns TYPES) to rule out prose that
    # merely cites a few dates. Given that, it's a dense page if the labels/values are in short
    # lines OR the engine linearized everything into tables (few short lines but many
    # occurrences) — the typical case for bills/invoices in PaddleOCR-VL.
    if pattern_kinds < settings.vision_mapping_min_patterns:
        return False
    return (
        short_lines >= settings.vision_mapping_min_short_lines
        or pattern_count >= settings.vision_mapping_min_identifiers
    )


def _looks_degenerate(text: str, settings: Settings) -> bool:
    """Did the OCR fall into a repetition loop? (text dominated by 1 repeated line).

    CNHs/RGs have security strips with a single printed number repeated (e.g. '000000000') and QR
    codes; PaddleOCR-VL sometimes gets stuck reading that pattern and spits the same line dozens of
    times, never reaching the real fields. The text ends up LONG (so it doesn't trip the sparsity
    net) but is garbage. We detect it by the dominance of one line and escalate to VISION — which
    reads the pixels and ignores the loop. Without this, the CNH stayed stuck in the degenerate
    text and came out all null."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if len(lines) < settings.degenerate_min_lines:
        return False
    most_common = max(Counter(lines).values())
    return most_common / len(lines) >= settings.degenerate_repeat_ratio


def _infer_page_type(blocks: list[LayoutBlock]) -> PageType:
    categories = {b.type for b in blocks}
    if categories & {BlockType.FIGURE, BlockType.CHART}:
        return PageType.FIGURE if len(categories) <= 2 else PageType.MIXED
    if BlockType.TABLE in categories:
        return PageType.TABLE
    if BlockType.FORM in categories:
        return PageType.FORM
    return PageType.TEXT


def decide_route(page: PageResult, settings: Settings) -> RouterDecision:
    """Combine layout signals (figure/chart/table) + confidence + field density."""
    # Decoration (letterhead/logo/seal) doesn't go to the VLM: wastes a call and yields no data.
    figure_blocks = [b for b in page.layout if b.is_visual and not _is_decorative(b)]
    table_blocks = [b for b in page.layout if b.type == BlockType.TABLE]
    # Regions sent to the larger VLM (crop → Qwen): figures/charts always; tables if
    # `route_tables_to_vision` (PaddleOCR-VL linearizes tables and shuffles them).
    interpret_regions = list(figure_blocks)
    if settings.route_tables_to_vision:
        interpret_regions += table_blocks

    confidence = page.engine_confidence
    low_confidence = confidence is not None and confidence < settings.router_chart_threshold
    degenerate = _looks_degenerate(page.markdown, settings)
    needs_vision = settings.enable_vision_mapping and (
        _looks_like_dense_fields(page.markdown, settings) or degenerate
    )

    # Dense-field pages (CNH/RG/bills) go through vision mapping: the larger VLM reads the WHOLE
    # page and extracts the schema straight from the pixels. Interpreting figures/tables from that
    # same page (photo, signature, seals…) would be redundant and costly, so the semantic fallback
    # is suppressed here.
    if needs_vision:
        interpret_regions = []

    # Safety net: layout returned no block (detector absent or blind on this page) AND the text is
    # sparse → probably a missed visual page. Send the whole page to the larger VLM (bbox=None →
    # `interpret_regions` uses the full image). Doesn't apply to dense-field docs, which already go
    # through vision mapping above.
    sparse_fallback = (
        not page.layout
        and not needs_vision
        and len(page.markdown.strip()) < settings.router_sparse_text_chars
    )
    if sparse_fallback:
        interpret_regions = [LayoutBlock(type=BlockType.FIGURE, bbox=None, text="sparse-page")]

    needs_fallback = (
        settings.enable_fallback
        and not needs_vision  # vision mapping supersedes the semantic fallback
        and (bool(interpret_regions) or low_confidence)
    )

    reasons = []
    if needs_vision:
        reasons.append(
            "degenerate OCR (loop) → vision VLM" if degenerate
            else "dense region → larger VLM by vision"
        )
    elif figure_blocks:
        reasons.append(f"{len(figure_blocks)} figure(s)")
    if not needs_vision and settings.route_tables_to_vision and table_blocks:
        reasons.append(f"{len(table_blocks)} table(s)")
    if sparse_fallback:
        reasons.append(f"sparse text ({len(page.markdown.strip())} chars) → page to VLM")
    if low_confidence:
        reasons.append(f"low confidence ({confidence:.2f})")
    decision = RouterDecision(
        page_index=page.page_index,
        page_type=_infer_page_type(page.layout),
        needs_fallback=needs_fallback,
        fallback_regions=interpret_regions,
        needs_vision_mapping=needs_vision,
        reason="; ".join(reasons) or "no signals",
    )
    logger.info(
        "adaptive routing page=%d type=%s fallback=%s vision=%s reason=%s",
        decision.page_index, decision.page_type.value, needs_fallback, needs_vision,
        decision.reason,
    )
    return decision


async def interpret_regions(
    page: PageImage, regions: list[LayoutBlock], *, fallback: VLMClient, settings: Settings
) -> dict[int, str]:
    """Interpret the page's figure regions.

    Dispatches the regions concurrently, but the larger VLM is a single instance on the MLX
    server: the calls serialize there. The real gain comes from `region_max_image_px`
    (visual tokens ∝ pixels²), not from the gather.
    """

    async def one(region: LayoutBlock) -> str:
        crop = imaging.crop_normalized(page.image, region.bbox) if region.bbox else page.image
        is_table = region.type == BlockType.TABLE
        return await fallback.chat(
            user_text=TABLE_USER if is_table else CHART_USER,
            system=TABLE_SYSTEM if is_table else CHART_SYSTEM,
            images=[imaging.to_data_url(crop, max_side=settings.region_max_image_px)],
            max_tokens=settings.region_max_tokens,
            temperature=settings.temperature,
            seed=settings.seed,
        )

    results = await asyncio.gather(*(one(r) for r in regions))
    return {i: text.strip() for i, text in enumerate(results)}


def consolidate(pages: list[PageResult]) -> ConsolidatedDocument:
    """Concatenate the page results in the correct order into a single Markdown."""
    ordered = sorted(pages, key=lambda p: p.page_index)
    rendered = []
    for page in ordered:
        parts = [f"<!-- page {page.page_index + 1} -->", page.markdown.strip()]
        for idx in sorted(page.chart_interpretations):
            text = page.chart_interpretations[idx].strip()
            if text:
                parts.append(f"\n<!-- region {idx + 1} (interpreted via VLM) -->\n{text}")
        if page.error:
            parts.append(f"\n<!-- error on this page: {page.error} -->")
        if page.fallback_error:
            parts.append(f"\n<!-- fallback unavailable: {page.fallback_error} -->")
        rendered.append("\n".join(p for p in parts if p))
    return ConsolidatedDocument(
        markdown="\n\n---\n\n".join(rendered), page_count=len(ordered), pages=ordered
    )


# Permissive schema: only requires the output to be a JSON object (fields unrestricted).
_FREEFORM_SCHEMA: dict[str, Any] = {"type": "object"}
_SCHEMA_KEYWORDS = frozenset({
    "type", "properties", "items", "required", "additionalProperties",
    "$schema", "$ref", "$defs", "definitions", "enum", "format", "title",
})


def _require_object(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise ValueError("The free-form extraction output must be a JSON object.")
    # An empty object is always a failed extraction (the /auto route must capture ALL fields).
    # Without this check, a model's `{}` would pass and the response would come out with data={}
    # without triggering the repair retry — which is exactly what we need to fire here.
    if not data:
        raise ValueError(
            "The output cannot be an empty object: extract all the document's fields."
        )
    # A schema echo (e.g. {"type": "object"}) is not extraction — trigger retry/degradation.
    if set(data) <= _SCHEMA_KEYWORDS:
        raise ValueError(
            "The output looks like the echoed JSON Schema, not data: extract the document's fields."
        )

_CHARS_PER_TOKEN = 3


def _fit_text_to_context(markdown: str, settings: Settings) -> str:
    """Truncate the markdown to fit the text mapper's context (llama.cpp).

    The prompt + the output (`freeform_max_tokens`) must fit in `n_ctx`; above that llama.cpp
    aborts. Long documents (e.g. articles) overflow this limit, so we cut the excess — the FULL
    markdown still comes back in the response; only the JSON extraction sees the doc's beginning.
    """
    budget_tokens = (
        settings.llamacpp_n_ctx - settings.freeform_max_tokens - settings.llamacpp_prompt_margin_tokens
    )
    max_chars = max(0, budget_tokens) * _CHARS_PER_TOKEN
    if len(markdown) <= max_chars:
        return markdown
    logger.warning(
        "markdown (%d chars) exceeds the text mapper's context; truncating to %d chars",
        len(markdown), max_chars,
    )
    return markdown[:max_chars]


async def _freeform_via_text(
    document: ConsolidatedDocument, clients: ClientBundle, settings: Settings
) -> EnforceResult:
    """Text mapper (llama.cpp, GBNF grammar) over the consolidated markdown: valid JSON by
    construction, fast and deterministic. Ideal for docs whose markdown already came out rich."""
    markdown = _fit_text_to_context(document.markdown, settings)
    logger.info("free-form extraction via=text chars=%d", len(markdown))
    return await enforce_schema(
        clients.mapper, schema=_FREEFORM_SCHEMA, system=FREEFORM_SYSTEM,
        user_text=build_freeform_user(markdown), validator=_require_object,
        max_retries=settings.schema_max_retries, max_tokens=settings.freeform_max_tokens,
        temperature=settings.temperature, seed=settings.seed,
    )


async def _freeform_via_vision(
    pages: list[PageImage], clients: ClientBundle, settings: Settings, *, primary: bool
) -> EnforceResult:
    """The larger VLM reads the page PIXELS. Faithful on dense-field documents (CNH/RG), whose OCR
    linearizes and shuffles the layout. As primary, full budget; as a safety net, constrained
    (few retries/tokens) so it doesn't become the minutes-long bottleneck on a dense page."""
    images = [
        imaging.to_data_url(p.image, max_side=settings.max_image_px)
        for p in pages[: settings.freeform_max_vision_pages]
    ]
    logger.info("free-form extraction via=vision images=%d primary=%s", len(images), primary)
    return await enforce_schema(
        clients.fallback, schema=_FREEFORM_SCHEMA, system=FREEFORM_SYSTEM,
        user_text=FREEFORM_VISION_USER, validator=_require_object, images=images,
        max_retries=settings.schema_max_retries if primary else settings.freeform_vision_max_retries,
        max_tokens=settings.freeform_max_tokens if primary else settings.max_tokens,
        temperature=settings.temperature, seed=settings.seed,
    )


async def freeform_extract(
    *, pages: list[PageImage], document: ConsolidatedDocument,
    clients: ClientBundle, settings: Settings, prefer_vision: bool = False,
) -> EnforceResult:
    """Extract everything as free-form JSON (no schema), routing by the document's DENSITY.

    Dense fields (CNH/RG — `prefer_vision`): the OCR linearizes and shuffles the field grid, so the
    text mapper produces garbage (merges cells, invents an MRZ from loose numbers). Reading the
    PIXELS by vision is faithful — hence vision first, text as degradation.

    Other docs (bill, article): the consolidated markdown already comes rich (tables interpreted in
    the fallback), and the text mapper with grammar is fast and deterministic — text first, vision
    only as a safety net (poor markdown / image-only doc), with a constrained budget.
    """
    vision_ok = clients.fallback.capabilities.supports_vision and bool(pages)

    if prefer_vision and vision_ok:
        try:
            return await _freeform_via_vision(pages, clients, settings, primary=True)
        except DocExtractError as exc:
            logger.warning(
                "free-form extraction by vision failed, degrading to text: %s", exc.message
            )
        return await _freeform_via_text(document, clients, settings)

    try:
        return await _freeform_via_text(document, clients, settings)
    except DocExtractError as exc:
        logger.warning(
            "free-form extraction by text failed, trying vision: %s", exc.message
        )
    if vision_ok:
        return await _freeform_via_vision(pages, clients, settings, primary=False)
    raise SchemaEnforcementError(
        "Free-form extraction did not produce valid JSON (text and vision unavailable/failed)."
    )


async def _handle_page(
    page: PageImage, *, clients: ClientBundle, settings: Settings
) -> tuple[PageResult, ImageRef | None]:
    """Process one page; return (result, image if flagged for vision)."""
    page_start = time.perf_counter()
    logger.debug("page start page=%d", page.index)
    try:
        prepared = await asyncio.to_thread(preprocess, page, settings)
        result = await clients.engine_parser.parse(prepared, settings=settings)
    except DocExtractError as exc:
        if settings.fail_open_pages:
            logger.warning("page failed (fail-open) page=%d: %s", page.index, exc.message)
            return PageResult(page_index=page.index, error=exc.message), None
        logger.error("page failed page=%d: %s", page.index, exc.message)
        raise

    # Stage 1 (optional): layout detection → regions for the router to decide on.
    if clients.layout_detector is not None:
        try:
            result.layout = await asyncio.to_thread(
                clients.layout_detector.detect, prepared.image
            )
            logger.info(
                "layout page=%d blocks=%d", page.index, len(result.layout)
            )
        except Exception as exc:  # the detector is supplementary: never take down the page
            logger.warning("layout detection failed page=%d: %s", page.index, exc)

    decision = decide_route(result, settings)
    vision_image = (
        imaging.to_data_url(prepared.image, max_side=settings.max_image_px)
        if decision.needs_vision_mapping
        else None
    )
    if decision.needs_fallback and decision.fallback_regions:
        logger.info(
            "fallback (semantic interpretation) page=%d regions=%d",
            page.index, len(decision.fallback_regions),
        )
        try:
            result.chart_interpretations = await interpret_regions(
                prepared, decision.fallback_regions, fallback=clients.fallback, settings=settings
            )
            result.used_fallback = True
        except DocExtractError as exc:
            # The fallback is supplementary: if it fails, we keep the engine's text.
            logger.warning("fallback failed page=%d: %s", page.index, exc.message)
            result.fallback_error = exc.message

    logger.info(
        "page done page=%d fallback=%s vision=%s elapsed_ms=%.1f",
        page.index, result.used_fallback, vision_image is not None,
        (time.perf_counter() - page_start) * 1000.0,
    )
    return result, vision_image


async def run_pipeline(
    *, data: bytes, content_type: str | None, clients: ClientBundle, settings: Settings,
) -> ExtractionResult:
    """Run the free-form extraction end to end."""
    start = time.perf_counter()
    logger.info(
        "pipeline start (orchestrated architecture) bytes=%d content_type=%s",
        len(data), content_type or "?",
    )
    pages = await asyncio.to_thread(
        ingest, data, content_type, dpi=settings.render_dpi, max_pages=settings.max_pages
    )

    semaphore = asyncio.Semaphore(max(1, settings.max_page_concurrency))

    async def guarded(page: PageImage) -> tuple[PageResult, ImageRef | None]:
        async with semaphore:
            return await _handle_page(page, clients=clients, settings=settings)

    page_results: list[PageResult] = []
    vision_images: list[ImageRef] = []
    for result, vision_image in await asyncio.gather(*(guarded(p) for p in pages)):
        page_results.append(result)
        if vision_image is not None:
            vision_images.append(vision_image)

    document = consolidate(page_results)
    failed = sum(1 for p in page_results if p.error)
    logger.info(
        "consolidation pages=%d failures=%d vision_pending=%d chars=%d",
        document.page_count, failed, len(vision_images), len(document.markdown),
    )

    # Dense-field pages (CNH/RG) were flagged for vision by the router (they populate
    # `vision_images`). On those docs the OCR shuffles the layout → vision is more faithful than
    # text.
    extraction = await freeform_extract(
        pages=pages, document=document, clients=clients, settings=settings,
        prefer_vision=bool(vision_images),
    )
    data_out, tier, attempts = extraction.data, extraction.tier, extraction.attempts
    logger.info(
        "free-form extraction done tier=%s attempts=%d fields=%d",
        tier.value if tier else "—", attempts, len(data_out),
    )

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "end-to-end pipeline done elapsed_ms=%.1f pages=%d failures=%d tier=%s",
        elapsed_ms, document.page_count, failed, tier.value if tier else "—",
    )
    return ExtractionResult(
        data=data_out,
        consolidated=document,
        tier=tier,
        attempts=attempts,
        elapsed_ms=elapsed_ms,
    )
