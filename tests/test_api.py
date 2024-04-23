import importlib

from fastapi.testclient import TestClient


def test_health_endpoint(monkeypatch):
    # don't actually instantiate chroma during import
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    main = importlib.import_module("src.api.main")
    client = TestClient(main.app)
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}
