from fastapi.testclient import TestClient

from main import app
from ml_engine import llm_engine


def test_app_loads_model_during_startup(monkeypatch):
    calls = []

    def fake_load_model():
        calls.append("loaded")

    monkeypatch.setattr(llm_engine, "load_model", fake_load_model)

    with TestClient(app) as client:
        assert client.get("/").status_code == 200

    assert calls == ["loaded"]
