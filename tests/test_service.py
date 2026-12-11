"""Тесты Flask-сервиса: форма, API предсказания, логирование и дашборд."""

import pytest

import app as service_app
import db as storage

TOKEN = next(iter(service_app.tokens))
VALID_PAYLOAD = {"area": 60, "rooms": 2, "total_floors": 12, "floor": 5}


def auth_headers():
    return {"Authorization": f"Bearer {TOKEN}"}


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """Клиент Flask с временной SQLite-базой (реальная база не затрагивается)."""
    monkeypatch.setenv("PREDICTION_DB", str(tmp_path / "predictions_test.db"))
    service_app.app.config["TESTING"] = True
    with service_app.app.test_client() as test_client:
        yield test_client


def test_index_page(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "Введите параметры квартиры" in response.get_data(as_text=True)


def test_api_requires_token(client):
    response = client.post("/api/numbers", json=VALID_PAYLOAD)
    assert response.status_code == 401


def test_api_returns_prediction(client):
    response = client.post("/api/numbers", json=VALID_PAYLOAD, headers=auth_headers())
    body = response.get_json()

    assert response.status_code == 200
    assert body["status"] == "success"
    assert body["data"] > 0


def test_api_rejects_broken_payload(client):
    response = client.post("/api/numbers", json={"area": "abc"}, headers=auth_headers())
    body = response.get_json()

    assert response.status_code == 400
    assert body["status"] == "error"


def test_api_rejects_floor_outside_building(client):
    payload = {**VALID_PAYLOAD, "floor": 30}
    response = client.post("/api/numbers", json=payload, headers=auth_headers())

    assert response.status_code == 400


def test_dashboard_renders(client):
    response = client.get("/dashboard")
    text = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Мониторинг сервиса" in text
    assert "Всего запросов" in text


def test_successful_request_is_logged(client):
    client.post("/api/numbers", json=VALID_PAYLOAD, headers=auth_headers())

    rows = storage.recent(10)
    assert len(rows) == 1
    assert rows[0]["status"] == "success"
    assert rows[0]["model"] == service_app.app.config["model_name"]
    assert rows[0]["total_meters"] == 60
    assert rows[0]["latency_ms"] >= 0


def test_failed_request_is_logged(client):
    client.post("/api/numbers", json={"area": "abc"}, headers=auth_headers())

    rows = storage.recent(10)
    assert len(rows) == 1
    assert rows[0]["status"] == "error"
    assert rows[0]["error"]


def test_stats_after_requests(client):
    client.post("/api/numbers", json=VALID_PAYLOAD, headers=auth_headers())
    client.post("/api/numbers", json={"area": "abc"}, headers=auth_headers())

    stats = storage.stats()
    assert stats["total"] == 2
    assert stats["errors"] == 1
    assert stats["error_rate"] == 50.0
    assert len(storage.per_model()) == 1


def test_chat_page_renders(client):
    response = client.get("/chat")
    text = response.get_data(as_text=True)

    assert response.status_code == 200
    assert "Чат по объявлениям" in text


def test_chat_requires_token(client):
    response = client.post("/api/chat", json={"question": "двушка с ремонтом"})
    assert response.status_code == 401


def test_chat_rejects_empty_question(client):
    response = client.post("/api/chat", json={"question": "  "}, headers=auth_headers())

    assert response.status_code == 400
    assert response.get_json()["status"] == "error"


def test_chat_reports_backend_problem(client):
    """Без запущенного Ollama (или без haystack) сервис отвечает 503 и текстом ошибки."""
    response = client.post(
        "/api/chat", json={"question": "двушка с ремонтом"}, headers=auth_headers()
    )

    assert response.status_code in (200, 503)
    body = response.get_json()
    assert body["status"] in ("success", "error")
    if response.status_code == 503:
        assert body["data"]
