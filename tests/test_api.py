"""HTTP endpoint tests (app with fake clients)."""

from __future__ import annotations

from fastapi.testclient import TestClient
from tests.conftest import make_png_bytes


def test_health_ok(client: TestClient) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_ready(client: TestClient) -> None:
    assert client.get("/health/ready").status_code == 200


def test_extract_returns_data_and_markdown(client: TestClient) -> None:
    files = {"file": ("doc.png", make_png_bytes(), "image/png")}
    response = client.post("/v1/extract", files=files)
    assert response.status_code == 200
    body = response.json()
    assert body["metadata"]["document_kind"] == "auto"
    assert isinstance(body["data"], dict)  # free-form JSON (no fixed schema)
    assert body["markdown"]  # the consolidated markdown always comes along
