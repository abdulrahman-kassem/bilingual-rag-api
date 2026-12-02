import dataclasses

import pytest
from fastapi.testclient import TestClient

import app.main as main_module
from app.main import app


@pytest.fixture()
def client():
    with TestClient(app) as test_client:
        yield test_client


def test_health_reports_loaded_documents(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["documents"] >= 4
    assert body["chunks"] >= 4


def test_documents_endpoint_lists_arabic_and_english(client):
    response = client.get("/documents")
    assert response.status_code == 200
    docs = response.json()
    languages = {doc["lang"] for doc in docs}
    assert "ar" in languages and "en" in languages
    assert all(doc["chunks"] >= 1 for doc in docs)


def test_ask_arabic_question_returns_arabic_source(client):
    response = client.post("/ask", json={"question": "ما هي مواعيد عمل العيادة؟"})
    assert response.status_code == 200
    body = response.json()
    assert body["answer_found"] is True
    assert body["mode"] == "extractive"
    assert body["citations"][0]["doc_id"] == "appointments_ar"
    assert body["latency_ms"] >= 0


def test_ask_english_question_returns_english_source(client):
    body = client.post(
        "/ask", json={"question": "How long are medical records kept?"}
    ).json()
    assert body["answer_found"] is True
    assert body["citations"][0]["doc_id"] == "records_en"
    assert "five years" in body["answer"].lower()


def test_unanswerable_question_is_reported_honestly(client):
    body = client.post("/ask", json={"question": "ما هي أسعار تذاكر الطيران إلى طوكيو؟"}).json()
    assert body["answer_found"] is False
    assert body["citations"] == []
    assert body["answer"].startswith("لا تحتوي")


def test_ingest_then_ask_finds_the_new_document(client):
    payload = {
        "title": "Parking",
        "text": "Parking is available in the basement garage for two hours free of charge with a validated ticket.",
        "doc_id": "parking-test",
    }
    created = client.post("/ingest", json=payload)
    assert created.status_code == 201
    assert created.json()["doc"]["doc_id"] == "parking-test"

    body = client.post("/ask", json={"question": "Is there free parking?"}).json()
    assert body["answer_found"] is True
    assert body["citations"][0]["doc_id"] == "parking-test"


def test_llm_mode_without_key_returns_400(client, monkeypatch):
    monkeypatch.setattr(main_module, "settings", dataclasses.replace(main_module.settings, llm_api_key=""))
    response = client.post("/ask", json={"question": "مواعيد العيادة", "mode": "llm"})
    assert response.status_code == 400
    assert "LLM_API_KEY" in response.json()["detail"]


def test_empty_question_is_rejected(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422


def test_top_k_is_validated(client):
    assert client.post("/ask", json={"question": "hours", "top_k": 99}).status_code == 422
