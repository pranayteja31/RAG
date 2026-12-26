import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def client(monkeypatch, tmp_path):
    monkeypatch.setenv("INGEST_KEY", "test-key")
    monkeypatch.setattr(api, "DATA_DIR", tmp_path)
    api.hits.clear()
    return TestClient(api.app)  # no "with", so the real models are never loaded


def upload(client, name, content=b"hello", key="test-key"):
    return client.post("/ingest", files={"file": (name, content)}, headers={"x-api-key": key})


def test_rejects_bad_requests(client):
    assert client.post("/query", json={"question": ""}).status_code == 422
    assert upload(client, "a.txt", key="wrong").status_code == 401
    assert upload(client, "a.exe").status_code == 400
    assert upload(client, "a.txt", b"x" * (api.MAX_BYTES + 1)).status_code == 413


def test_rate_limit(client):
    codes = [upload(client, "a.exe").status_code for _ in range(api.RATE_PER_MINUTE + 1)]
    assert codes[-1] == 429