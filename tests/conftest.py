"""Test fixtures: fake clients (zero cost, no network) and document helpers."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from typing import Any

import fitz
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from docextract.config import Settings
from docextract.main import create_app, get_clients, get_settings_dep
from docextract.models import EndpointCapabilities, PageImage, PageResult
from docextract.pipeline import ClientBundle


def _fake_value(prop: dict[str, Any]) -> Any:
    kind = prop.get("type")
    if kind in ("number", "integer"):
        return 0
    if kind == "boolean":
        return False
    if kind == "array":
        return []
    if kind == "object":
        return {n: _fake_value(s) for n, s in prop.get("properties", {}).items()}
    return "value"


class FakeVLMClient:
    """Fake VLMClient: deterministic responses, no network."""

    def __init__(self, *, supports_grammar: bool = False) -> None:
        self.capabilities = EndpointCapabilities(supports_vision=True, supports_grammar=supports_grammar)
        self.calls: list[dict[str, Any]] = []

    async def chat(self, *, user_text: str, response_schema: dict[str, Any] | None = None,
                   **_: Any) -> str:
        self.calls.append({"user_text": user_text, "schema": response_schema})
        if response_schema is None:
            return "Chart: rising trend. <table><tr><td>jan</td><td>10</td></tr></table>"
        props = response_schema.get("properties", {})
        # Free-form schema (/auto route): with no `properties`, the real model returns the fields
        # it found in the document — never `{}`. Emulate that with a canonical non-empty object to
        # respect the free-form non-empty invariant (_require_object).
        if not props:
            return json.dumps({"customer": "JOÃO DA SILVA", "cpf": "123.456.789-00"},
                              ensure_ascii=False)
        return json.dumps({n: _fake_value(s) for n, s in props.items()}, ensure_ascii=False)

    async def aclose(self) -> None:
        return None


class FakeEngineParser:
    """Fake engine: returns a canonical page, no network."""

    async def parse(self, page: PageImage, *, settings: Settings) -> PageResult:
        return PageResult(
            page_index=page.index,
            markdown="# Documento de Teste\nCliente: JOÃO DA SILVA\nCPF: 123.456.789-00",
            engine_confidence=0.95,
        )

    async def aclose(self) -> None:
        return None


@pytest.fixture
def fake_bundle() -> ClientBundle:
    client = FakeVLMClient()
    return ClientBundle(engine_parser=FakeEngineParser(), fallback=client, mapper=client)


def make_png_bytes(text: str = "Cliente: JOAO DA SILVA") -> bytes:
    img = Image.new("RGB", (480, 240), "white")
    ImageDraw.Draw(img).text((20, 100), text, fill="black")
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


def make_pdf_bytes(text: str = "Documento de Teste\nCliente: JOAO") -> bytes:
    doc = fitz.open()
    doc.new_page().insert_text((72, 72), text)
    data: bytes = doc.tobytes()
    doc.close()
    return data


@pytest.fixture
def png_bytes() -> bytes:
    return make_png_bytes()


@pytest.fixture
def pdf_bytes() -> bytes:
    return make_pdf_bytes()


@pytest.fixture
def client() -> Iterator[TestClient]:
    """App with fake clients injected (without triggering the lifespan/network)."""
    app = create_app()
    fake = FakeVLMClient()
    bundle = ClientBundle(engine_parser=FakeEngineParser(), fallback=fake, mapper=fake)
    settings = Settings()
    app.dependency_overrides[get_clients] = lambda: bundle
    app.dependency_overrides[get_settings_dep] = lambda: settings
    yield TestClient(app)
    app.dependency_overrides.clear()
