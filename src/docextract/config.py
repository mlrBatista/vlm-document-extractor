"""Application configuration (environment variables prefixed with DOCEXTRACT_)."""

from __future__ import annotations

from functools import lru_cache

from pydantic import AliasChoices, Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings, loaded from `.env` and the environment."""

    model_config = SettingsConfigDict(
        env_file=".env", env_prefix="DOCEXTRACT_", extra="ignore", case_sensitive=False
    )

    app_name: str = "Document Data Extraction API"
    log_level: str = "INFO"
    cors_origins: list[str] = Field(default_factory=list)

    # HuggingFace Hub token (optional; only to download the text mapper GGUF).
    hf_token: SecretStr | None = Field(
        default=None, validation_alias=AliasChoices("DOCEXTRACT_HF_TOKEN", "HF_TOKEN")
    )

    # OCR engine ("smaller"): PaddleOCR-VL native on Metal (mlx-vlm server, local HTTP).
    mlx_ocr_server_url: str = "http://127.0.0.1:8111"
    mlx_ocr_model: str = "mlx-community/PaddleOCR-VL-4bit"
    mlx_ocr_prompt: str = "OCR:"
    mlx_ocr_timeout_s: float = 120.0

    # VLM ("larger"): Qwen2.5-VL native on Metal (figures + vision mapping).
    mlx_vlm_server_url: str = "http://127.0.0.1:8112"
    mlx_vlm_model: str = "mlx-community/Qwen2.5-VL-3B-Instruct-4bit"
    mlx_vlm_timeout_s: float = 180.0

    # Text->JSON mapper: Qwen2.5 GGUF via in-process llama.cpp (GBNF grammar).
    llamacpp_repo_id: str = "Qwen/Qwen2.5-3B-Instruct-GGUF"
    llamacpp_filename: str = "qwen2.5-3b-instruct-q4_k_m.gguf"
    llamacpp_model_path: str | None = None
    llamacpp_n_ctx: int = 8192
    llamacpp_n_gpu_layers: int = -1
    # Headroom left in n_ctx for the system/template so prompt + output fit; oversized
    # markdown is truncated before the mapper (the full markdown still comes back).
    llamacpp_prompt_margin_tokens: int = 512
    # Warm the GGUF at boot: trades ~2 GB of resident RAM for lower first-request latency.
    # Lazy by default — dense docs (CNH/RG) go through vision and never load the mapper.
    warmup_mapper: bool = False

    # Rendering / preprocessing.
    render_dpi: int = 200
    max_image_px: int = 2048  # main cost lever (visual tokens ∝ pixels)
    # Region crop for the semantic fallback: an isolated figure/table, not the whole page,
    # so a lower resolution suffices and cuts visual tokens ~3-4x (∝ pixels²). 896px keeps
    # enough detail for a dense table; raise it on a Mac with more RAM/GPU.
    region_max_image_px: int = 896
    region_max_tokens: int = 768  # describing a chart/table doesn't need 2048
    max_tokens: int = 2048
    # Free-form extraction dumps every field into one JSON; dense bills overflow 2048 and
    # the JSON comes back truncated/invalid. A higher cap avoids truncation on the text path
    # (llama.cpp grammar; n_ctx=8192 fits the prompt + this output).
    freeform_max_tokens: int = 4096
    # Vision in free-form is only a safety net (text failed / poor markdown). Few retries so
    # it doesn't repeat the minutes-long bottleneck the 3B VLM causes on a dense page.
    freeform_vision_max_retries: int = 1
    temperature: float = 0.0
    seed: int = 42
    deskew_enabled: bool = True
    contrast_enabled: bool = True

    # Layout detection (stage 1): PP-DocLayoutV3 native (PaddleX, CPU, in-process).
    # Recovers the stage standalone PaddleOCR-VL skips (it only recognizes text, emits no
    # regions). Opt-in via the `layout` extra; degrades gracefully if absent.
    enable_layout_detection: bool = True
    layout_model_name: str = "PP-DocLayoutV3"
    layout_score_threshold: float = 0.5

    # Routing / pipeline.
    router_chart_threshold: float = 0.5
    enable_fallback: bool = True
    enable_vision_mapping: bool = True
    vision_mapping_min_short_lines: int = 6
    vision_mapping_min_patterns: int = 2
    # Alternate path for dense fields the engine linearizes into tables (few short lines):
    # with at least `min_patterns` types of formatted identifiers and this many total
    # occurrences (dates, CPF, long numbers), route to vision. Recovers bills/invoices.
    vision_mapping_min_identifiers: int = 6
    # Tables also escalate to the larger VLM (crop → Qwen), not just figures/charts.
    route_tables_to_vision: bool = True
    # Safety net: page with empty layout AND text below this threshold → whole page to the
    # VLM. Catches visual pages the layout detector may miss.
    router_sparse_text_chars: int = 350
    # Degenerate OCR: CNH/RG have a security strip with a repeated number + QR code; the OCR
    # sometimes loops and spits the same line dozens of times. If ≥ this fraction of the
    # lines is a single repeated line (with at least `min_lines`), escalate to vision.
    degenerate_repeat_ratio: float = 0.5
    degenerate_min_lines: int = 8
    # Free-form (/auto route): max pages sent to the VLM by vision (cost ∝ pages). Beyond
    # that, degrade to the text mapper over the markdown.
    freeform_max_vision_pages: int = 4
    max_page_concurrency: int = 4
    max_pages: int = 50
    schema_max_retries: int = 3
    fail_open_pages: bool = True

    def token(self) -> str | None:
        return self.hf_token.get_secret_value() if self.hf_token else None


@lru_cache
def get_settings() -> Settings:
    return Settings()
