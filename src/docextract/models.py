"""Domain types, enums and exceptions shared by the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import StrEnum

from PIL import Image
from pydantic import BaseModel, Field


# Exceptions: each carries its HTTP status; translated into HTTP responses in main.py.
class DocExtractError(Exception):
    """Base application error."""

    status_code = 500
    code = "internal_error"

    def __init__(self, message: str, *, detail: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.detail = detail


class UnsupportedMediaTypeError(DocExtractError):
    status_code = 415
    code = "unsupported_media_type"


class TooManyPagesError(DocExtractError):
    status_code = 413
    code = "too_many_pages"


class SchemaEnforcementError(DocExtractError):
    status_code = 422
    code = "schema_enforcement_failed"


class VLMUpstreamError(DocExtractError):
    status_code = 502
    code = "vlm_upstream_error"


class BlockType(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    CHART = "chart"
    FORM = "form"


class PageType(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FORM = "form"
    FIGURE = "figure"
    MIXED = "mixed"


class EnforcementTier(StrEnum):
    """How the final JSON was guaranteed."""

    GRAMMAR = "grammar"  # llama.cpp GBNF, valid by construction
    PYDANTIC_RETRY = "pydantic_retry"  # validation + repair retry


# Images that flow through the pipeline (not serializable).
@dataclass(frozen=True)
class ImageRef:
    """Image already encoded as a base64 data URL for the VLM."""

    data_url: str
    width: int
    height: int


@dataclass
class PageImage:
    """A rasterized page, ready for preprocessing and inference."""

    index: int
    image: Image.Image

    def with_image(self, image: Image.Image) -> PageImage:
        return replace(self, image=image)


@dataclass
class EndpointCapabilities:
    """What the client supports (defines the constrained-decoding tier)."""

    supports_vision: bool = False
    supports_grammar: bool = False


# Results: plain pydantic, easy to validate, log and serialize.
class LayoutBlock(BaseModel):
    type: BlockType
    bbox: tuple[float, float, float, float] | None = None  # x0,y0,x1,y1 normalized
    text: str | None = None

    @property
    def is_visual(self) -> bool:
        return self.type in (BlockType.FIGURE, BlockType.CHART)


class RouterDecision(BaseModel):
    page_index: int
    page_type: PageType
    needs_fallback: bool
    fallback_regions: list[LayoutBlock] = Field(default_factory=list)
    needs_vision_mapping: bool = False
    reason: str = ""


class PageResult(BaseModel):
    page_index: int
    markdown: str = ""
    layout: list[LayoutBlock] = Field(default_factory=list)
    chart_interpretations: dict[int, str] = Field(default_factory=dict)
    engine_confidence: float | None = None
    used_fallback: bool = False
    error: str | None = None
    fallback_error: str | None = None


class ConsolidatedDocument(BaseModel):
    markdown: str
    page_count: int
    pages: list[PageResult] = Field(default_factory=list)


class EnforceResult(BaseModel):
    data: dict = Field(default_factory=dict)
    tier: EnforcementTier
    attempts: int


class ExtractionResult(BaseModel):
    data: dict = Field(default_factory=dict)
    consolidated: ConsolidatedDocument
    tier: EnforcementTier | None = None
    attempts: int = 0
    elapsed_ms: float = 0.0
