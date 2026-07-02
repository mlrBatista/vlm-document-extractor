"""FastAPI application: routes, dependencies, errors and lifecycle.

uvicorn target: ``docextract.main:app``.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated, Any, ClassVar

from fastapi import Depends, FastAPI, File, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from docextract import __version__
from docextract.clients import LlamaCppClient, MlxOcrEngine, MlxVlmClient
from docextract.config import Settings, get_settings
from docextract.layout import load_layout_detector
from docextract.models import DocExtractError
from docextract.pipeline import ClientBundle, run_pipeline
from docextract.schemas import (
    ErrorResponse,
    ExtractionMetadata,
    ExtractResponse,
    PageMeta,
)

logger = logging.getLogger("docextract")


class _ColorFormatter(logging.Formatter):
    """Color the line by log level (terminal only; clean output to file/pipe)."""

    _RESET = "\033[0m"
    _LEVEL: ClassVar[dict[int, str]] = {logging.WARNING: "\033[33m", logging.ERROR: "\033[1;31m",
                                        logging.CRITICAL: "\033[1;31m"}

    def __init__(self, *, color: bool) -> None:
        super().__init__(
            "%(asctime)s %(levelname)s %(name)s "
            "[%(filename)s:%(lineno)d %(funcName)s] %(message)s"
        )
        self._color = color

    def format(self, record: logging.LogRecord) -> str:
        text = super().format(record)
        if not self._color:
            return text
        color = self._LEVEL.get(record.levelno)
        return f"{color}{text}{self._RESET}" if color else text


def _configure_logging(level: str) -> None:
    """Install the colored handler as root (replaces any previous config)."""
    # Enable color only on a TTY and when NO_COLOR is unset (no-color.org convention).
    use_color = sys.stderr.isatty() and not os.environ.get("NO_COLOR")
    handler = logging.StreamHandler()
    handler.setFormatter(_ColorFormatter(color=use_color))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        handlers=[handler],
        force=True,
    )


# Lifecycle: build the clients once, at startup.
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    _configure_logging(settings.log_level)
    token = settings.token()
    app.state.settings = settings
    app.state.clients = ClientBundle(
        engine_parser=MlxOcrEngine(settings),
        fallback=MlxVlmClient(settings),
        mapper=LlamaCppClient(settings, token=token),
        layout_detector=load_layout_detector(settings),
    )
    logger.info(
        "startup engine=%s vlm=%s layout=%s",
        settings.mlx_ocr_model, settings.mlx_vlm_model,
        settings.layout_model_name if settings.enable_layout_detection else "off",
    )
    # Warm the text mapper at startup (trades RAM for lower first-request latency).
    # Lazy by default — see `warmup_mapper` in config.py.
    warmup = getattr(app.state.clients.mapper, "warmup", None)
    if settings.warmup_mapper and warmup is not None:
        try:
            await warmup()
            logger.info("startup warmup mapper=ok")
        except Exception as exc:  # warmup is best-effort: never take down the boot
            logger.warning("startup warmup mapper failed: %s", exc)
    else:
        logger.info("startup warmup mapper=lazy (loads on demand)")
    try:
        yield
    finally:
        await app.state.clients.aclose()


def get_settings_dep(request: Request) -> Settings:
    return getattr(request.app.state, "settings", None) or get_settings()


def get_clients(request: Request) -> ClientBundle:
    return request.app.state.clients


SettingsT = Annotated[Settings, Depends(get_settings_dep)]
ClientsT = Annotated[ClientBundle, Depends(get_clients)]
UploadT = Annotated[UploadFile, File(..., description="Document (PDF or image).")]


async def run_extraction(
    upload: UploadFile, *, settings: Settings, clients: ClientBundle
) -> ExtractResponse:
    """Read the upload, run the pipeline (free-form extraction) and build the response + telemetry."""
    result = await run_pipeline(
        data=await upload.read(), content_type=upload.content_type,
        clients=clients, settings=settings,
    )
    metadata = ExtractionMetadata(
        document_kind="auto",
        page_count=result.consolidated.page_count,
        pages=[
            PageMeta(page_index=p.page_index, used_fallback=p.used_fallback,
                     confidence=p.engine_confidence, error=p.error)
            for p in result.consolidated.pages
        ],
        enforcement_tier=result.tier.value if result.tier else None,
        attempts=result.attempts,
        elapsed_ms=round(result.elapsed_ms, 2),
        engine_model=settings.mlx_ocr_model,
        fallback_model=settings.mlx_vlm_model,
    )
    return ExtractResponse(
        data=result.data, markdown=result.consolidated.markdown, metadata=metadata
    )


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(
        title=settings.app_name,
        version=__version__,
        description="Document data extraction: OCR engine → router → larger VLM "
        "(figures/vision) → free-form hierarchical JSON + consolidated Markdown.",
        lifespan=lifespan,
    )
    if settings.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=settings.cors_origins,
                           allow_methods=["*"], allow_headers=["*"])
    _register_errors(app)
    _register_routes(app)
    return app


def _register_errors(app: FastAPI) -> None:
    @app.exception_handler(DocExtractError)
    async def _domain(request: Request, exc: DocExtractError) -> JSONResponse:
        logger.warning("error %s: %s", exc.code, exc.message)
        return JSONResponse(
            status_code=exc.status_code,
            content=ErrorResponse(error=exc.message, code=exc.code, detail=exc.detail).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content=ErrorResponse(error="Request validation error.",
                                  code="request_validation_error", detail=str(exc.errors())).model_dump(),
        )

    @app.exception_handler(Exception)
    async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
        logger.error("unexpected error: %s", exc)
        return JSONResponse(
            status_code=500,
            content=ErrorResponse(error="Internal server error.", code="internal_error").model_dump(),
        )


def _register_routes(app: FastAPI) -> None:
    @app.get("/health", tags=["health"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/health/ready", tags=["health"])
    async def ready(request: Request) -> dict[str, Any]:
        clients = getattr(request.app.state, "clients", None)
        return {"status": "ready" if clients is not None else "starting"}

    @app.post("/v1/extract", response_model=ExtractResponse, tags=["extraction"],
              summary="Extract everything from any document (no schema): free-form JSON + Markdown")
    async def extract(
        file: UploadT, settings: SettingsT, clients: ClientsT
    ) -> ExtractResponse:
        # No schema and no classification: the pipeline reads the document as-is and structures
        # every field into free-form JSON, also returning the consolidated Markdown.
        return await run_extraction(file, settings=settings, clients=clients)


app = create_app()
