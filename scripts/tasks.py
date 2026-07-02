"""Development tasks (Poetry entrypoints; replace the Makefile)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

_TASKS: list[tuple[str, str]] = [
    ("help", "Show this help"),
    ("install", "Install dependencies (incl. dev) and pre-commit hooks"),
    ("run", "Start the API (production mode)"),
    ("dev", "Start the API with auto-reload"),
    ("test", "Run the tests with coverage (zero cost, VLM mocked)"),
    ("lint", "Lint (ruff)"),
    ("format", "Format the code (ruff)"),
    ("type", "Static type checking (mypy)"),
    ("check", "Run the full gate (CI parity)"),
    ("install-local", "Install the local extra (llama-cpp-python) for the text mapper"),
    ("install-layout", "Install the layout extra (paddleocr/paddle) for PP-DocLayoutV3"),
    ("setup-ocr", "Create the isolated venv for the native engines (Metal) and install mlx-vlm"),
    ("serve-ocr", "Start the 'smaller' engine (PaddleOCR-VL) NATIVE on Metal, isolated"),
    ("serve-vlm", "Start the 'larger' VLM (Qwen2.5-VL) NATIVE on Metal, isolated"),
    ("clean", "Remove caches and artifacts"),
]


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, cwd=ROOT, check=True)


def help_main() -> None:
    for name, description in _TASKS:
        print(f"  {name:<22} {description}")
    print("\nUsage: poetry run <task>")
    print("E.g.: poetry run dev")


def install() -> None:
    _run(["poetry", "install", "--with", "dev"])
    subprocess.run(["poetry", "run", "pre-commit", "install"], cwd=ROOT, check=False)


def run_api() -> None:
    _run(["uvicorn", "docextract.main:app", "--host", "0.0.0.0", "--port", "8000"])


def dev() -> None:
    _run(["uvicorn", "docextract.main:app", "--reload", "--port", "8000"])


def test() -> None:
    _run(["pytest", "--cov=docextract", "--cov-report=term-missing"])


def lint() -> None:
    _run(["ruff", "check", "src", "tests", "scripts"])


def format_code() -> None:
    _run(["ruff", "format", "src", "tests", "scripts"])
    _run(["ruff", "check", "--fix", "src", "tests", "scripts"])


def type_check() -> None:
    _run(["mypy"])


def check() -> None:
    steps: list[Callable[[], None]] = [lint, type_check, test]
    for step in steps:
        step()


def clean() -> None:
    for name in (
        "dist",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        "htmlcov",
        ".coverage",
        ".cache",
    ):
        path = ROOT / name
        if not path.exists():
            continue
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()


def install_local() -> None:
    _run(["poetry", "install", "--extras", "local"])
    print("\n`local` extra installed (llama-cpp-python) — text mapper.\n")


def install_layout() -> None:
    _run(["poetry", "install", "--extras", "layout"])
    print("\n`layout` extra installed (paddleocr/paddle) — PP-DocLayoutV3 detector (stage 1).\n")


# The native engines (PaddleOCR-VL / Qwen2.5-VL) run on Metal in an isolated venv, because the
# newer mlx-vlm requires huggingface-hub>=1.0 and would break the app's deps.
_MLX_OCR_VENV = ROOT / ".mlx-ocr-venv"


def _mlx_ocr_python() -> Path:
    return _MLX_OCR_VENV / "bin" / "python"


def setup_ocr() -> None:
    """Create the isolated venv for the native OCR engine (Metal) and install mlx-vlm."""
    py = _mlx_ocr_python()
    if not py.exists():
        _run([sys.executable, "-m", "venv", str(_MLX_OCR_VENV)])
    _run([str(py), "-m", "pip", "install", "-q", "-U", "pip"])
    _run([str(py), "-m", "pip", "install", "-q", "mlx-vlm>=0.4,<0.7"])
    print(f"\nIsolated OCR environment ready at {_MLX_OCR_VENV} (native Metal).")


def _serve_mlx(model: str, url: str) -> None:
    """Start an mlx-vlm server (Metal) in the isolated venv, on the port derived from `url`."""
    if not _mlx_ocr_python().exists():
        setup_ocr()
    port = url.rstrip("/").rsplit(":", 1)[-1].split("/")[0]
    print(f"Serving {model} native (Metal) at {url}  (Ctrl+C to stop)")
    _run(
        [
            str(_mlx_ocr_python()),
            "-m",
            "mlx_vlm.server",
            "--model",
            model,
            "--host",
            "127.0.0.1",
            "--port",
            port,
        ]
    )


def serve_ocr() -> None:
    """Start the gateway's 'smaller' engine (PaddleOCR-VL) NATIVE on Metal, isolated.

    Reads model and port from `DOCEXTRACT_MLX_OCR_*` (.env); creates the isolated venv if missing.
    """
    from docextract.config import Settings

    settings = Settings()
    _serve_mlx(settings.mlx_ocr_model, settings.mlx_ocr_server_url)


def serve_vlm() -> None:
    """Start the gateway's 'larger' VLM (Qwen2.5-VL) NATIVE on Metal, isolated.

    Reads model and port from `DOCEXTRACT_MLX_VLM_*` (.env); creates the isolated venv if missing.
    Run it in parallel with `serve-ocr` (different ports).
    """
    from docextract.config import Settings

    settings = Settings()
    _serve_mlx(settings.mlx_vlm_model, settings.mlx_vlm_server_url)


if __name__ == "__main__":
    help_main()
    sys.exit(0)
