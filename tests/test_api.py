"""Day 9：用 TestClient 测 API，覆盖启动加载、正常请求、参数校验。"""

import pytest
from fastapi.testclient import TestClient

from compliance.api.app import app
from compliance.api.app import state as app_state


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_reports_model_and_index_loaded(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_health_returns_503_when_classifier_is_broken(client, monkeypatch):
    """健康检查必须**能失败**，否则它没有存在意义。

    原实现只查 `"classifier" in state`，lifespan 跑完这个 key 必然在，
    所以永远返回 ok —— K8s liveness probe 挂在上面永远不会重启坏掉的 pod。
    这条测试钉死"探针真的会做一次推理，坏了就报 503"。
    """
    class BrokenClassifier:
        def predict(self, text):
            raise RuntimeError("模型文件损坏")

    monkeypatch.setitem(app_state, "classifier", BrokenClassifier())

    r = client.get("/health")
    assert r.status_code == 503


def test_classify_returns_valid_label(client):
    r = client.post("/classify", json={"text": "This Agreement shall be governed by the laws of Delaware."})
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["label"], str) and body["label"]
    assert isinstance(body["label_id"], int)


def test_classify_rejects_empty_text(client):
    r = client.post("/classify", json={"text": ""})
    assert r.status_code == 422


def test_classify_rejects_missing_field(client):
    r = client.post("/classify", json={})
    assert r.status_code == 422


def test_audit_returns_full_bundle(client):
    r = client.post("/audit", json={"text": "The parties agree to keep this Agreement confidential.", "top_k": 2})
    assert r.status_code == 200
    body = r.json()
    assert "label" in body
    assert "guardrails_passed" in body
    assert isinstance(body["guardrails_violations"], list)
    assert isinstance(body["supporting_clauses"], list)
    assert len(body["supporting_clauses"]) <= 2


def test_audit_flags_sensitive_content(client):
    r = client.post("/audit", json={"text": "We guarantee returns of 20% with this investment."})
    assert r.status_code == 200
    body = r.json()
    assert body["guardrails_passed"] is False
    assert body["guardrails_risk_level"] == "critical"


def test_audit_top_k_bounds(client):
    r = client.post("/audit", json={"text": "some clause text here", "top_k": 0})
    assert r.status_code == 422


def test_explain_returns_label_and_contributions(client):
    r = client.post(
        "/explain",
        json={"text": "This Agreement shall be governed by the laws of Delaware.", "top_k": 5},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == "Governing Laws"
    assert isinstance(body["contributions"], list)
    assert len(body["contributions"]) <= 5
    assert all("feature" in c and "weight" in c for c in body["contributions"])


def test_explain_rejects_empty_text(client):
    r = client.post("/explain", json={"text": ""})
    assert r.status_code == 422
