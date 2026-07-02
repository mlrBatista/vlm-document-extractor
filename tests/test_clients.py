"""Tests for the local clients and the schema enforcer (HTTP/llama.cpp mocked)."""

from __future__ import annotations

import json
import sys
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image

from docextract.clients import (
    LlamaCppClient,
    MlxOcrEngine,
    MlxVlmClient,
    enforce_schema,
    extract_json,
)
from docextract.config import Settings
from docextract.models import (
    EndpointCapabilities,
    EnforcementTier,
    ImageRef,
    PageImage,
    SchemaEnforcementError,
    VLMUpstreamError,
)

_SCHEMA = {"type": "object", "properties": {"n": {"type": "string"}}, "required": ["n"]}


def _validator(data: dict[str, Any]) -> None:
    if "n" not in data:
        raise ValueError("required field 'n' missing")


def _http_response(content: str) -> MagicMock:
    body = json.dumps({"choices": [{"message": {"content": content}}]})
    resp = MagicMock()
    resp.read.return_value = body.encode("utf-8")
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_extract_json_strips_code_fence() -> None:
    assert extract_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_extract_json_handles_surrounding_text() -> None:
    assert extract_json('Here it is: {"a": 1, "b": "x"} end.') == {"a": 1, "b": "x"}


def test_extract_json_raises_without_object() -> None:
    with pytest.raises(ValueError, match="JSON"):
        extract_json("sem json aqui")


class _Scripted:
    def __init__(self, texts: list[str], *, supports_grammar: bool = False) -> None:
        self._texts = texts
        self._i = 0
        self.capabilities = EndpointCapabilities(supports_grammar=supports_grammar)

    async def chat(self, **_: Any) -> str:
        text = self._texts[min(self._i, len(self._texts) - 1)]
        self._i += 1
        return text

    async def aclose(self) -> None:
        return None


async def test_enforce_happy_path_first_try() -> None:
    result = await enforce_schema(_Scripted(['{"n": "ok"}']), schema=_SCHEMA, system="s",
                                  user_text="u", validator=_validator)
    assert result.data == {"n": "ok"}
    assert result.attempts == 1
    assert result.tier == EnforcementTier.PYDANTIC_RETRY


async def test_enforce_grammar_tier() -> None:
    result = await enforce_schema(_Scripted(['{"n": "ok"}'], supports_grammar=True),
                                  schema=_SCHEMA, system="s", user_text="u", validator=_validator)
    assert result.tier == EnforcementTier.GRAMMAR


async def test_enforce_repairs_then_succeeds() -> None:
    result = await enforce_schema(_Scripted(["invalid json", '{"n": "corrected"}']),
                                  schema=_SCHEMA, system="s", user_text="u",
                                  validator=_validator, max_retries=2)
    assert result.data == {"n": "corrected"}
    assert result.attempts == 2
    assert result.tier == EnforcementTier.PYDANTIC_RETRY


async def test_enforce_raises_after_exhausting() -> None:
    with pytest.raises(SchemaEnforcementError):
        await enforce_schema(_Scripted(["nothing"]), schema=_SCHEMA, system="s",
                             user_text="u", validator=_validator, max_retries=2)


def _page() -> PageImage:
    return PageImage(index=0, image=Image.new("RGB", (320, 200), "white"))


async def test_mlx_ocr_returns_markdown() -> None:
    parser = MlxOcrEngine(Settings())
    markdown = "4d CPF\n520.851.438-90"
    with patch("urllib.request.urlopen", return_value=_http_response(markdown)):
        result = await parser.parse(_page(), settings=Settings())
    assert "520.851.438-90" in result.markdown
    assert result.error is None


async def test_mlx_ocr_raises_when_server_down() -> None:
    import urllib.error

    parser = MlxOcrEngine(Settings())
    with (
        patch("urllib.request.urlopen", side_effect=urllib.error.URLError("refused")),
        pytest.raises(VLMUpstreamError, match="mlx-vlm"),
    ):
        await parser.parse(_page(), settings=Settings())


async def test_mlx_vlm_sends_image_and_returns_text() -> None:
    client = MlxVlmClient(Settings())
    assert client.capabilities.supports_vision is True
    assert client.capabilities.supports_grammar is False
    img = ImageRef(data_url="data:image/png;base64,AA==", width=10, height=10)
    captured: dict[str, Any] = {}

    def fake_urlopen(req: Any, timeout: Any = None) -> MagicMock:
        captured["payload"] = json.loads(req.data.decode("utf-8"))
        return _http_response('{"name": "JOÃO"}')

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        text = await client.chat(user_text="read", system="s", images=[img])
    assert text == '{"name": "JOÃO"}'
    content = captured["payload"]["messages"][-1]["content"]
    assert any(part.get("type") == "image_url" for part in content)


@patch("docextract.clients.resolve_gguf_path")
async def test_llamacpp_uses_grammar_from_schema(mock_resolve: MagicMock) -> None:
    from pathlib import Path

    mock_resolve.return_value = Path("/tmp/fake.gguf")
    mock_llama = MagicMock()
    mock_llama.create_chat_completion.return_value = {
        "choices": [{"message": {"content": '{"name":"x"}'}}]
    }
    mock_grammar = MagicMock()
    mock_module = MagicMock()
    mock_module.Llama.return_value = mock_llama
    mock_module.LlamaGrammar.from_json_schema.return_value = mock_grammar

    with patch.dict(sys.modules, {"llama_cpp": mock_module}):
        client = LlamaCppClient(Settings())
        text = await client.chat(user_text="extract", system="s", response_schema=_SCHEMA)

    assert text == '{"name":"x"}'
    mock_module.LlamaGrammar.from_json_schema.assert_called_once()
    assert mock_llama.create_chat_completion.call_args.kwargs.get("grammar") is mock_grammar
