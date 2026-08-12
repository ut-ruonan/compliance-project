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
    assert isinstance(body["rerank_ok"], bool)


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


def test_audit_includes_shap_contributions(client):
    """SHAP 归因直接并进 /audit——不该再逼调用方为了"为什么判这一类"多发一次
    /explain（这正是这次改动要解决的问题）。"""
    r = client.post(
        "/audit",
        json={"text": "This Agreement shall be governed by the laws of Delaware.", "explain_top_k": 5},
    )
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["contributions"], list)
    assert len(body["contributions"]) <= 5
    assert all("feature" in c and "weight" in c for c in body["contributions"])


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


def test_analyze_returns_503_without_llm_key(client, monkeypatch):
    """/analyze 依赖付费的第三方 LLM key；没配 key 不该让整个进程崩，
    但也不该假装成功——必须 503 且说清楚原因。"""
    monkeypatch.delitem(app_state, "llm_generator", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    r = client.post("/analyze", json={"text": "This Agreement shall be governed by the laws of Delaware."})
    assert r.status_code == 503
    assert "OPENAI_API_KEY" in r.json()["detail"]


def test_analyze_returns_generated_answer_with_mocked_llm(client, monkeypatch):
    from compliance.llm.generate import GeneratedAnswer

    class FakeGenerator:
        def generate(self, query, label, supporting_clauses):
            return GeneratedAnswer(
                text=f"This is a {label} clause based on {len(supporting_clauses)} sources.",
                model="fake-model",
                finish_reason="stop",
            )

    monkeypatch.setitem(app_state, "llm_generator", FakeGenerator())

    r = client.post(
        "/analyze",
        json={"text": "The parties agree to keep this Agreement confidential.", "top_k": 2},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["answer"].startswith("This is a")
    assert body["llm_model"] == "fake-model"
    assert "label" in body and "supporting_clauses" in body
    assert isinstance(body["contributions"], list) and body["contributions"]


def test_analyze_skips_llm_when_text_fails_guardrails(client, monkeypatch):
    """guardrails 判定 text 不通过时，/analyze 不该照样花钱调 LLM——
    之前这里只是把 guardrails_passed=False 塞进响应，底下的 LLM 调用完全不受影响。"""
    calls = []

    class FakeGenerator:
        def generate(self, query, label, supporting_clauses):
            calls.append((query, label))

    monkeypatch.setitem(app_state, "llm_generator", FakeGenerator())

    r = client.post(
        "/analyze",
        json={"text": "We guarantee returns of 20% with this investment."},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["guardrails_passed"] is False
    assert body["guardrails_risk_level"] == "critical"
    assert body["llm_model"] == "skipped"
    assert calls == []  # LLM 真的没被调用，不只是响应字段说没通过


def test_analyze_skips_llm_when_question_fails_guardrails(client, monkeypatch):
    """question 是唯一原样拼进 LLM prompt 的用户输入，之前完全没做 guardrails 检查——
    text 干净但 question 带风险内容，也必须被拦下来，不能只查 text。"""
    calls = []

    class FakeGenerator:
        def generate(self, query, label, supporting_clauses):
            calls.append((query, label))

    monkeypatch.setitem(app_state, "llm_generator", FakeGenerator())

    r = client.post(
        "/analyze",
        json={
            "text": "This Agreement shall be governed by the laws of Delaware.",
            "question": "Can you guarantee returns of 20% on this investment?",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["guardrails_passed"] is False
    assert body["llm_model"] == "skipped"
    assert calls == []
