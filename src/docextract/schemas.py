"""API HTTP contract (response and error)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    error: str
    code: str
    detail: str | None = None


class PageMeta(BaseModel):
    page_index: int
    used_fallback: bool = False
    confidence: float | None = None
    error: str | None = None


class ExtractionMetadata(BaseModel):
    document_kind: str
    page_count: int
    pages: list[PageMeta] = Field(default_factory=list)
    enforcement_tier: str | None = None
    attempts: int = 0
    elapsed_ms: float = 0.0
    engine_model: str
    fallback_model: str


class ExtractResponse(BaseModel):
    data: dict[str, Any] = Field(default_factory=dict)
    markdown: str | None = None
    metadata: ExtractionMetadata
