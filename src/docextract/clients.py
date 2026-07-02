"""Local inference clients + "JSON conforming to the schema" guarantee.

Three roles, all local (no paid inference):
  * `MlxOcrEngine`  — "smaller" OCR engine (PaddleOCR-VL native on Metal, local HTTP).
  * `MlxVlmClient`  — "larger" VLM (Qwen2.5-VL native): figures + vision mapping.
  * `LlamaCppClient` — text->JSON mapper (Qwen2.5 GGUF) with in-process GBNF grammar.

`enforce_schema` is the universal floor: it extracts the JSON from the response, validates it
and, on failure, re-prompts with the error until it validates (or raises 422).
"""

from __future__ import annotations

import asyncio
import json
import logging
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Protocol

from docextract.config import Settings
from docextract.models import (
    DocExtractError,
    EndpointCapabilities,
    EnforcementTier,
    EnforceResult,
    ImageRef,
    PageResult,
    SchemaEnforcementError,
    VLMUpstreamError,
)

logger = logging.getLogger("docextract")
Validator = Callable[[dict[str, Any]], None]


# Contracts: the pipeline depends on these, not on the implementations.
class DocumentParser(Protocol):
    async def parse(self, page: Any, *, settings: Settings) -> PageResult: ...
    async def aclose(self) -> None: ...


class VLMClient(Protocol):
    @property
    def capabilities(self) -> EndpointCapabilities: ...
    async def chat(
        self,
        *,
        user_text: str,
        system: str | None = None,
        images: Sequence[ImageRef] = (),
        response_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        seed: int | None = 42,
    ) -> str: ...
    async def aclose(self) -> None: ...


CHART_SYSTEM = (
    "You are a vision expert that interprets charts, plots, diagrams and figures from "
    "documents. Preserve the original language of any labels (do not translate)."
)
CHART_USER = (
    "Interpret this figure/chart region. If it is a chart, reconstruct the underlying "
    "data as an HTML table and add a one-line takeaway describing the trend. If it is a "
    "diagram or photo, describe its content and any text it contains. Be concise and factual."
)
TABLE_SYSTEM = (
    "You are a vision expert that transcribes tables from documents with perfect fidelity. "
    "Preserve the original language of every cell (do not translate)."
)
TABLE_USER = (
    "Transcribe this table region exactly as a GitHub-flavored Markdown table. Preserve "
    "every row, column and cell value, including the header row and any empty cells "
    "(use an empty cell, do not drop columns). Do not summarize, merge or reorder data. "
    "Output only the Markdown table."
)
FREEFORM_SYSTEM = (
    "You read a document and return ALL of its information as a single JSON object that "
    "mirrors the document's own hierarchy — there is no fixed schema.\n"
    "KEYS:\n"
    "- Derive every key from the field's LABEL (the printed caption), as a concise English "
    "snake_case name (e.g. 'Data de emissão' → issue_date, 'Nº REGISTRO' → registration_number).\n"
    "- A key is a NAME, never a value. Never use a number, code, date or identifier as a key. "
    "If a value has no visible label, put it under a descriptive key (e.g. a stray serial "
    "number → document_serial) — do not turn the value itself into a key.\n"
    "STRUCTURE:\n"
    "- Group related fields into nested objects that follow the document's sections "
    "(e.g. holder, filiation/parents, issuer, license, security/signature). "
    "Do not return one flat bag of keys when the layout has clear sections.\n"
    "- A table becomes an array of row objects with consistent keys; a list of like items "
    "(e.g. license categories with their own dates) becomes an array of objects, never merged.\n"
    "- Keep DISTINCT labeled fields as distinct keys. Never merge different fields into one "
    "array just because the values look similar (e.g. issue date and expiry date are two "
    "separate keys, not a list of dates).\n"
    "MACHINE-READABLE ZONE (MRZ): if the document has an MRZ / machine-readable strip "
    "(rows of UPPERCASE letters, digits and '<' fillers), include the raw lines AND a decoded "
    "object (document_number, birth_date, sex, expiry_date, nationality, name) parsed from it.\n"
    "VALUES: transcribe digits, dates and identifiers character by character. Convert dates to "
    "ISO 8601 (YYYY-MM-DD). Preserve the original language of textual values. Extract VALUES "
    "only (no label prefix). Use null for fields that are present but empty. Do not invent "
    "values. Output a single JSON object only."
)
FREEFORM_VISION_USER = (
    "Extract every field and value from the attached document image(s) into one hierarchical "
    "JSON object. Mirror the document's sections as nested objects, derive each key from its "
    "printed label (never use a value as a key), keep distinct fields separate, and decode any "
    "machine-readable zone (MRZ). Return only the JSON object."
)


def build_freeform_user(markdown: str) -> str:
    return (
        "Extract every field and value from the document content below into one hierarchical "
        "JSON object. Mirror the document's sections as nested objects, derive each key from "
        "its printed label (never use a value as a key), keep distinct fields separate, and "
        "decode any machine-readable zone (MRZ).\n\n"
        f"Document content (consolidated Markdown):\n```markdown\n{markdown}\n```\n\n"
        "Return only the JSON object."
    )


def extract_json(text: str) -> dict[str, Any]:
    """Extract the first JSON object from a response (even when wrapped in text/```)."""
    t = text.strip()
    if t.startswith("```"):
        t = t[t.find("\n") + 1 :] if "\n" in t else t
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end < start:
        raise ValueError("No JSON object found in the model's response.")
    return json.loads(t[start : end + 1])


async def enforce_schema(
    client: VLMClient,
    *,
    schema: dict[str, Any],
    system: str,
    user_text: str,
    validator: Validator,
    images: Sequence[ImageRef] = (),
    max_retries: int = 3,
    max_tokens: int = 2048,
    temperature: float = 0.0,
    seed: int | None = 42,
) -> EnforceResult:
    """Guarantee a valid JSON output conforming to `schema`, with a repair retry."""
    base = (
        EnforcementTier.GRAMMAR
        if client.capabilities.supports_grammar
        else EnforcementTier.PYDANTIC_RETRY
    )
    last_error = ""
    prompt = user_text
    for attempt in range(1, max_retries + 2):
        text = await client.chat(
            user_text=prompt,
            system=system,
            images=images,
            response_schema=schema,
            max_tokens=max_tokens,
            temperature=temperature,
            seed=seed,
        )
        try:
            data = extract_json(text)
            validator(data)
        except Exception as exc:
            last_error = str(exc)
            # Permissive schema (free-form, no `properties`): do NOT echo the schema in the repair
            # — a weak model copies `{"type":"object"}` as its answer. Use a generic instruction.
            schema_hint = (
                json.dumps(schema, ensure_ascii=False)
                if schema.get("properties")
                else "a single non-empty JSON object whose keys are the document's field labels "
                "(do NOT output the words 'type' or 'object' — output the extracted data)"
            )
            prompt = (
                f"{user_text}\n\nYour previous answer was not valid. "
                f"Validation error: {last_error}\nReturn ONLY a corrected JSON object: "
                f"{schema_hint}"
            )
            continue
        tier = base if attempt == 1 else EnforcementTier.PYDANTIC_RETRY
        return EnforceResult(data=data, tier=tier, attempts=attempt)

    raise SchemaEnforcementError(
        "The model did not produce valid JSON conforming to the schema after the retries.",
        detail=last_error or "output without JSON.",
    )


# HTTP helper for the mlx-vlm servers (OpenAI-compatible).
def _post_chat(url: str, payload: dict[str, Any], timeout: float, *, label: str) -> str:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
    except urllib.error.URLError as exc:
        raise VLMUpstreamError(
            f"mlx-vlm server ({label}) unavailable.", detail=f"{url} — {exc}"
        ) from exc
    choices = body.get("choices") or []
    if not choices:
        raise VLMUpstreamError(f"mlx-vlm server ({label}) returned no content.")
    return str(choices[0].get("message", {}).get("content", "") or "")


class MlxOcrEngine:
    """Read a page on the OCR mlx-vlm server and return the Markdown."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._url = settings.mlx_ocr_server_url.rstrip("/") + "/v1/chat/completions"

    async def parse(self, page: Any, *, settings: Settings) -> PageResult:
        from docextract.imaging import to_data_url

        data_url = to_data_url(page.image, max_side=settings.max_image_px).data_url
        payload = {
            "model": settings.mlx_ocr_model,
            "max_tokens": settings.max_tokens,
            "temperature": settings.temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": settings.mlx_ocr_prompt},
                        {"type": "image_url", "image_url": {"url": data_url}},
                    ],
                }
            ],
        }
        text = await asyncio.to_thread(
            _post_chat, self._url, payload, settings.mlx_ocr_timeout_s, label="OCR engine"
        )
        markdown = text.strip() or "(page with no recognized text)"
        logger.info(
            "parsing engine page=%d model=%s chars=%d",
            page.index, settings.mlx_ocr_model, len(markdown),
        )
        return PageResult(page_index=page.index, markdown=markdown, engine_confidence=1.0)

    async def aclose(self) -> None:
        return None


class MlxVlmClient:
    """Vision client; no native grammar → conformance handled by the enforcer."""

    capabilities = EndpointCapabilities(supports_vision=True, supports_grammar=False)

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._url = settings.mlx_vlm_server_url.rstrip("/") + "/v1/chat/completions"

    async def chat(
        self,
        *,
        user_text: str,
        system: str | None = None,
        images: Sequence[ImageRef] = (),
        response_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        seed: int | None = 42,
    ) -> str:
        content: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
        content += [{"type": "image_url", "image_url": {"url": i.data_url}} for i in images]
        messages: list[dict[str, Any]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": content})
        payload = {
            "model": self._settings.mlx_vlm_model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": messages,
        }
        return (
            await asyncio.to_thread(
                _post_chat, self._url, payload, self._settings.mlx_vlm_timeout_s, label="larger VLM"
            )
        ).strip()

    async def aclose(self) -> None:
        return None


def resolve_gguf_path(settings: Settings, *, token: str | None) -> Path:
    """Resolve the GGUF path (local or downloaded from the HuggingFace Hub)."""
    if settings.llamacpp_model_path:
        path = Path(settings.llamacpp_model_path)
        if not path.is_file():
            raise DocExtractError("GGUF file not found.", detail=str(path))
        return path
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(repo_id=settings.llamacpp_repo_id, filename=settings.llamacpp_filename,
                        token=token)
    )


class LlamaCppClient:
    """Text-only mapper: compiles the JSON Schema into a GBNF grammar (JSON by construction)."""

    capabilities = EndpointCapabilities(supports_vision=False, supports_grammar=True)

    def __init__(self, settings: Settings, *, token: str | None = None) -> None:
        self._settings = settings
        self._token = token
        self._llama: Any | None = None

    def _ensure_llama(self) -> Any:
        if self._llama is None:
            from llama_cpp import Llama

            path = resolve_gguf_path(self._settings, token=self._token)
            logger.info("llamacpp init model=%s", path.name)
            self._llama = Llama(
                model_path=str(path),
                n_ctx=self._settings.llamacpp_n_ctx,
                n_gpu_layers=self._settings.llamacpp_n_gpu_layers,
                verbose=False,
            )
        return self._llama

    async def warmup(self) -> None:
        """Load the GGUF on Metal off the request path (init is expensive)."""
        await asyncio.to_thread(self._ensure_llama)

    async def chat(
        self,
        *,
        user_text: str,
        system: str | None = None,
        images: Sequence[ImageRef] = (),
        response_schema: dict[str, Any] | None = None,
        max_tokens: int = 2048,
        temperature: float = 0.0,
        seed: int | None = 42,
    ) -> str:
        if images:
            raise DocExtractError("LlamaCppClient does not support images (use the larger VLM).")
        llama = self._ensure_llama()
        kwargs: dict[str, Any] = {
            "messages": (
                ([{"role": "system", "content": system}] if system else [])
                + [{"role": "user", "content": user_text}]
            ),
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if response_schema is not None:
            from llama_cpp import LlamaGrammar

            kwargs["grammar"] = LlamaGrammar.from_json_schema(json.dumps(response_schema))

        try:
            out = await asyncio.to_thread(lambda: llama.create_chat_completion(**kwargs))
        except ValueError as exc:
            # llama.cpp aborts (e.g. prompt larger than n_ctx) with a raw ValueError. Translate it
            # to a domain error so we don't leak a 500 — and so free-form can degrade text→vision.
            raise VLMUpstreamError(
                "Text mapper (llama.cpp) could not generate the response.", detail=str(exc)
            ) from exc
        return str(out["choices"][0].get("message", {}).get("content", "") or "")

    async def aclose(self) -> None:
        self._llama = None
