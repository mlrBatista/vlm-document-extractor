"""Pipeline tests: router, consolidation, preprocessing, ingestion and orchestration."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image
from tests.conftest import FakeEngineParser, FakeVLMClient, make_pdf_bytes, make_png_bytes

from docextract.config import Settings
from docextract.imaging import downscale, estimate_skew_angle, normalize_contrast
from docextract.models import (
    BlockType,
    ConsolidatedDocument,
    LayoutBlock,
    PageImage,
    PageResult,
    PageType,
    UnsupportedMediaTypeError,
    VLMUpstreamError,
)
from docextract.pipeline import (
    ClientBundle,
    _handle_page,
    consolidate,
    decide_route,
    freeform_extract,
    ingest,
    preprocess,
    run_pipeline,
)

_CNH_MARKDOWN = (
    "NOME E SOBRENOME\nMARIA LUIZA RIBEIRO BATISTA\n"
    "DATA, LOCAL E UF DE NASCIMENTO\n09/02/2006, SAO BENTO DO SAPUCAI, SP\n"
    "4d CPF\n520.851.438-90\n5 N° REGISTRO\n08771507621\n"
)


def test_figure_block_triggers_fallback() -> None:
    page = PageResult(page_index=0, layout=[LayoutBlock(type=BlockType.CHART)], engine_confidence=0.99)
    decision = decide_route(page, Settings())
    assert decision.needs_fallback is True
    assert decision.page_type in (PageType.FIGURE, PageType.MIXED)
    assert len(decision.fallback_regions) == 1


def test_low_confidence_triggers_fallback() -> None:
    page = PageResult(page_index=0, layout=[LayoutBlock(type=BlockType.TEXT)], engine_confidence=0.2)
    assert decide_route(page, Settings()).needs_fallback is True


def test_no_signals_no_fallback() -> None:
    page = PageResult(page_index=0, layout=[LayoutBlock(type=BlockType.TEXT)], engine_confidence=0.95)
    decision = decide_route(page, Settings())
    assert decision.needs_fallback is False
    assert decision.page_type == PageType.TEXT


def test_fallback_disabled_overrides() -> None:
    page = PageResult(page_index=0, layout=[LayoutBlock(type=BlockType.CHART)], engine_confidence=0.1)
    assert decide_route(page, Settings(enable_fallback=False)).needs_fallback is False


def test_degenerate_ocr_routes_to_vision() -> None:
    # OCR stuck in a loop (CNH security strip/QR): dozens of repeated "000000000". The text is LONG
    # (doesn't trip the sparsity net) but garbage → should escalate to VISION, not stay stuck in the
    # text (which would come out all null).
    garbage = "PROIBIDO PLASTIFICAR\n" + "\n".join(["000000000"] * 80)
    page = PageResult(page_index=0, markdown=garbage, engine_confidence=1.0)
    decision = decide_route(page, Settings())
    assert decision.needs_vision_mapping is True
    assert "degenerate" in decision.reason


def test_normal_text_is_not_flagged_degenerate() -> None:
    # Normal varied text is not a degenerate loop → doesn't escalate for that reason.
    page = PageResult(
        page_index=0,
        markdown="Cliente: JOÃO\nEndereço: Rua X\nTotal: 100\nVencimento: 10/07/2025\nUC: 123",
        engine_confidence=0.99,
    )
    assert decide_route(page, Settings()).needs_vision_mapping is False


def test_table_block_routes_to_vlm_by_default() -> None:
    page = PageResult(page_index=0, layout=[LayoutBlock(type=BlockType.TABLE)], engine_confidence=0.99)
    decision = decide_route(page, Settings())
    assert decision.needs_fallback is True
    assert decision.fallback_regions[0].type == BlockType.TABLE


def test_decorative_figures_are_not_sent_to_vlm() -> None:
    # Letterhead/logo/seal (raw labels header_image/footer_image/seal) yield no data: they must not
    # spend a VLM call. A chart and a table on the SAME page are kept.
    page = PageResult(
        page_index=0,
        layout=[
            LayoutBlock(type=BlockType.FIGURE, bbox=(0, 0, 0.2, 0.1), text="header_image"),
            LayoutBlock(type=BlockType.FIGURE, bbox=(0, 0.9, 0.2, 1.0), text="seal"),
            LayoutBlock(type=BlockType.CHART, bbox=(0.3, 0.3, 0.6, 0.6), text="chart"),
            LayoutBlock(type=BlockType.TABLE, bbox=(0.3, 0.7, 0.9, 0.9), text="table"),
        ],
        engine_confidence=0.99,
    )
    decision = decide_route(page, Settings())
    kept = {b.type for b in decision.fallback_regions}
    assert kept == {BlockType.CHART, BlockType.TABLE}  # decoration out; data kept
    assert len(decision.fallback_regions) == 2


def test_generic_image_is_kept_may_be_mislabeled_table() -> None:
    # A generic `image` may be a mislabeled table → preserved (never dropped).
    page = PageResult(
        page_index=0,
        layout=[LayoutBlock(type=BlockType.FIGURE, bbox=(0, 0, 0.5, 0.5), text="image")],
        engine_confidence=0.99,
    )
    assert len(decide_route(page, Settings()).fallback_regions) == 1


def test_table_not_routed_when_disabled() -> None:
    page = PageResult(page_index=0, layout=[LayoutBlock(type=BlockType.TABLE)], engine_confidence=0.99)
    assert decide_route(page, Settings(route_tables_to_vision=False)).needs_fallback is False


def test_sparse_empty_layout_page_triggers_fallback() -> None:
    # A visual page the OCR engine linearized into little text and the layout didn't catch.
    page = PageResult(page_index=0, layout=[], markdown="Figure 3\n", engine_confidence=0.99)
    decision = decide_route(page, Settings())
    assert decision.needs_fallback is True
    assert decision.fallback_regions[0].bbox is None  # whole page to the VLM


def test_sparse_net_skips_when_layout_present() -> None:
    # If the layout found blocks (even text only), we trust it: no escalation.
    page = PageResult(page_index=0, layout=[LayoutBlock(type=BlockType.TEXT)], markdown="oi\n",
                      engine_confidence=0.99)
    assert decide_route(page, Settings()).needs_fallback is False


def test_dense_fields_route_to_vision_mapping() -> None:
    page = PageResult(page_index=0, markdown=_CNH_MARKDOWN, engine_confidence=0.96)
    decision = decide_route(page, Settings())
    assert decision.needs_vision_mapping is True
    assert decision.needs_fallback is False


def test_vision_mapping_suppresses_semantic_fallback() -> None:
    # CNH: the layout detects figures (photo/signature/seal), but the page is dense-field
    # → it goes to vision mapping (whole page). The semantic fallback would be redundant.
    page = PageResult(
        page_index=0,
        markdown=_CNH_MARKDOWN,
        layout=[LayoutBlock(type=BlockType.FIGURE), LayoutBlock(type=BlockType.FIGURE)],
        engine_confidence=0.96,
    )
    decision = decide_route(page, Settings())
    assert decision.needs_vision_mapping is True
    assert decision.needs_fallback is False
    assert decision.fallback_regions == []


def test_prose_does_not_route_to_vision_mapping() -> None:
    prose = "Este é um parágrafo de texto corrido, sem campos estruturados, com linhas longas.\n"
    assert decide_route(PageResult(page_index=0, markdown=prose), Settings()).needs_vision_mapping is False


def test_prose_with_dates_does_not_route_to_vision_mapping() -> None:
    # Prose with several dates has a single identifier TYPE → not dense fields (guard).
    prose = "No dia 10/01/2020, em 11/02/2021 e ainda em 12/03/2022 houve longas reuniões."
    assert decide_route(PageResult(page_index=0, markdown=prose), Settings()).needs_vision_mapping is False


def test_table_linearized_bill_routes_to_vision_mapping() -> None:
    # A bill as PaddleOCR-VL usually returns it: everything linearized into long table lines (zero
    # short lines), but full of formatted identifiers (CPF, dates, account/meter numbers). It used
    # to fall into the semantic fallback + text mapper and hallucinate; it should go by vision
    # (whole page → larger VLM).
    bill = (
        "| Cliente | MARIA JOSÉ DA SILVA | CPF | 123.456.789-10 | Conta Contrato | 1234567890 |\n"
        "| Vencimento | 10/07/2014 | Próxima leitura | 25/07/2014 | Total a pagar | 63,72 |\n"
        "| Medidor 1234567890 | Anterior 27/05/2014 | Atual 26/06/2014 | Consumo 160,00 kWh |"
    )
    decision = decide_route(PageResult(page_index=0, markdown=bill), Settings())
    assert decision.needs_vision_mapping is True
    assert decision.needs_fallback is False


def test_vision_mapping_can_be_disabled() -> None:
    page = PageResult(page_index=0, markdown=_CNH_MARKDOWN, engine_confidence=0.96)
    assert decide_route(page, Settings(enable_vision_mapping=False)).needs_vision_mapping is False


def test_consolidate_orders_pages() -> None:
    pages = [PageResult(page_index=i, markdown=m) for i, m in
             [(2, "third"), (0, "first"), (1, "second")]]
    md = consolidate(pages).markdown
    assert md.index("first") < md.index("second") < md.index("third")


def test_consolidate_injects_chart_interpretations() -> None:
    page = PageResult(page_index=0, markdown="content", chart_interpretations={0: "rising trend"})
    md = consolidate([page]).markdown
    assert "rising trend" in md and "interpreted" in md


def test_consolidate_notes_page_error() -> None:
    assert "error on this page" in consolidate([PageResult(page_index=0, error="failed")]).markdown


def test_downscale_caps_longest_side() -> None:
    out = downscale(Image.new("RGB", (4000, 2000), "white"), 2048)
    assert max(out.width, out.height) == 2048


def test_downscale_noop_when_small() -> None:
    assert downscale(Image.new("RGB", (100, 50), "white"), 2048).size == (100, 50)


def test_estimate_skew_near_zero_for_aligned() -> None:
    assert abs(estimate_skew_angle(np.full((200, 300), 255, dtype=np.uint8))) < 1.0


def test_normalize_contrast_preserves_shape() -> None:
    arr = np.full((120, 160, 3), 128, dtype=np.uint8)
    out = normalize_contrast(arr)
    assert out.shape == arr.shape and out.dtype == np.uint8


def test_preprocess_disabled_only_downscales() -> None:
    rng = np.random.default_rng(0)
    arr = rng.integers(40, 210, size=(120, 160, 3), dtype=np.uint8)
    page = PageImage(index=0, image=Image.fromarray(arr))
    settings = Settings(deskew_enabled=False, contrast_enabled=False)
    out = preprocess(page, settings)
    expected = np.asarray(downscale(page.image, settings.max_image_px))
    assert np.array_equal(np.asarray(out.image), expected)


def test_ingest_pdf_single_page() -> None:
    pages = ingest(make_pdf_bytes(), "application/pdf", dpi=150, max_pages=10)
    assert len(pages) == 1 and pages[0].image.width > 0


def test_ingest_image() -> None:
    assert len(ingest(make_png_bytes(), "image/png", dpi=150, max_pages=10)) == 1


def test_ingest_rejects_unknown() -> None:
    with pytest.raises(UnsupportedMediaTypeError):
        ingest(b"not a document", "application/octet-stream", dpi=150, max_pages=10)


def test_fit_text_to_context_truncates_oversized_markdown() -> None:
    from docextract.pipeline import _CHARS_PER_TOKEN, _fit_text_to_context

    settings = Settings(llamacpp_n_ctx=8192, freeform_max_tokens=4096, llamacpp_prompt_margin_tokens=512)
    max_chars = (8192 - 4096 - 512) * _CHARS_PER_TOKEN
    huge = "x" * (max_chars + 5000)
    fitted = _fit_text_to_context(huge, settings)
    assert len(fitted) == max_chars


def test_fit_text_to_context_keeps_small_markdown() -> None:
    from docextract.pipeline import _fit_text_to_context

    small = "Cliente: JOÃO\nCPF: 123.456.789-00"
    assert _fit_text_to_context(small, Settings()) == small


def _page_image() -> PageImage:
    return PageImage(index=0, image=Image.new("RGB", (400, 300), "white"))


class _EngineWithFigure:
    async def parse(self, page: PageImage, *, settings: Settings) -> PageResult:
        return PageResult(
            page_index=page.index,
            markdown="NOME LINCE DA SILVA\nCPF: 891.340.011-75",
            layout=[LayoutBlock(type=BlockType.FIGURE, bbox=(0.1, 0.1, 0.4, 0.4))],
            engine_confidence=0.95,
        )

    async def aclose(self) -> None:
        return None


class _FailingClient:
    capabilities = type("Caps", (), {"supports_vision": True, "supports_grammar": False})()

    async def chat(self, **_: object) -> str:
        raise VLMUpstreamError("Provider error.", detail="boom")

    async def aclose(self) -> None:
        return None


async def test_fallback_failure_preserves_engine_text() -> None:
    bundle = ClientBundle(engine_parser=_EngineWithFigure(), fallback=_FailingClient(),
                          mapper=_FailingClient())
    result, vision_image = await _handle_page(_page_image(), clients=bundle,
                                              settings=Settings(enable_fallback=True))
    assert vision_image is None
    assert "LINCE DA SILVA" in result.markdown
    assert result.error is None
    assert result.fallback_error is not None
    assert result.used_fallback is False


def _doc() -> ConsolidatedDocument:
    return ConsolidatedDocument(markdown="CPF 520.851.438-90", page_count=1)


async def test_freeform_extract_prefers_text() -> None:
    # No schema: TEXT first (grammar mapper, fast/deterministic over the already-enriched markdown)
    # — it doesn't dump the dense page into the VLM by vision.
    fallback, mapper = FakeVLMClient(), FakeVLMClient()
    bundle = ClientBundle(engine_parser=FakeEngineParser(), fallback=fallback, mapper=mapper)
    pages = [PageImage(index=0, image=Image.new("RGB", (64, 64), "white"))]
    result = await freeform_extract(
        pages=pages, document=_doc(), clients=bundle, settings=Settings(),
    )
    assert isinstance(result.data, dict) and result.data
    assert len(mapper.calls) == 1 and mapper.calls[0]["schema"] == {"type": "object"}
    assert fallback.calls == []  # vision is not triggered when text resolves


async def test_freeform_prefers_vision_for_dense_docs() -> None:
    # Dense fields (CNH/RG): prefer_vision=True → reads the PIXELS by vision (faithful), NOT the
    # text (the OCR shuffles the field grid). Text only if vision fails.
    fallback, mapper = FakeVLMClient(), FakeVLMClient()
    bundle = ClientBundle(engine_parser=FakeEngineParser(), fallback=fallback, mapper=mapper)
    pages = [PageImage(index=0, image=Image.new("RGB", (64, 64), "white"))]
    result = await freeform_extract(
        pages=pages, document=_doc(), clients=bundle, settings=Settings(), prefer_vision=True,
    )
    assert isinstance(result.data, dict) and result.data
    assert len(fallback.calls) == 1  # vision first
    assert mapper.calls == []  # text is not triggered when vision resolves


async def test_freeform_falls_back_to_vision_when_text_fails() -> None:
    # Text mapper down (poor markdown / error) → vision safety net.
    fallback = FakeVLMClient()
    bundle = ClientBundle(engine_parser=FakeEngineParser(), fallback=fallback, mapper=_FailingClient())
    pages = [PageImage(index=0, image=Image.new("RGB", (64, 64), "white"))]
    result = await freeform_extract(
        pages=pages, document=_doc(), clients=bundle, settings=Settings(),
    )
    assert isinstance(result.data, dict) and result.data
    assert len(fallback.calls) == 1


class _EmptyObjectClient:
    """Always returns `{}` — reproduces the model that 'delivered empty' on the /auto route."""

    capabilities = type("Caps", (), {"supports_vision": True, "supports_grammar": False})()

    def __init__(self) -> None:
        self.calls = 0

    async def chat(self, **_: object) -> str:
        self.calls += 1
        return "{}"

    async def aclose(self) -> None:
        return None


async def test_freeform_rejects_empty_object_and_retries() -> None:
    # Regression: `{}` must not pass as a valid extraction — it should trigger the repair retry
    # (before, an empty object was accepted and the response came out with data={} without retrying).
    from docextract.models import DocExtractError

    empty = _EmptyObjectClient()
    bundle = ClientBundle(engine_parser=FakeEngineParser(), fallback=empty, mapper=empty)
    pages = [PageImage(index=0, image=Image.new("RGB", (64, 64), "white"))]
    settings = Settings(schema_max_retries=2)
    with pytest.raises(DocExtractError):
        await freeform_extract(pages=pages, document=_doc(), clients=bundle, settings=settings)
    # Retried instead of accepting the empty: vision (retries) + degradation to text (retries).
    assert empty.calls > 1


def test_require_object_rejects_schema_echo() -> None:
    # Regression: a weak model echoed the schema `{"type": "object"}` and it was being ACCEPTED as
    # if it were extracted data (data={"type":"object"}). It must be rejected.
    from docextract.pipeline import _require_object

    with pytest.raises(ValueError, match="echoed"):
        _require_object({"type": "object"})
    with pytest.raises(ValueError, match="echoed"):
        _require_object({"type": "object", "properties": {}})
    # Real data with a field named "type" + other fields is NOT an echo (not only keywords).
    _require_object({"tipo_documento": "CNH", "nome": "MARIA"})


async def test_pipeline_returns_data_and_markdown(
    fake_bundle: ClientBundle, png_bytes: bytes
) -> None:
    result = await run_pipeline(
        data=png_bytes, content_type="image/png", clients=fake_bundle, settings=Settings(),
    )
    assert isinstance(result.data, dict)
    assert result.tier is not None
    assert result.consolidated.markdown
