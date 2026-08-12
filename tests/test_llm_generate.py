"""LLM 生成层测试。

大部分用 mock（不花真实 API 调用的钱、CI 不依赖外部服务）；
唯一一条真实集成测试在没有 OPENAI_API_KEY 时自动跳过。
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from compliance.llm.generate import ComplianceAnswerGenerator


@pytest.fixture
def fake_key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-fake-key")


def test_missing_api_key_raises_clear_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        ComplianceAnswerGenerator()


def _mock_openai_response(text: str, model: str = "gpt-4o-mini", finish_reason: str = "stop"):
    choice = MagicMock()
    choice.message.content = text
    choice.finish_reason = finish_reason
    response = MagicMock()
    response.choices = [choice]
    response.model = model
    return response


def test_generate_includes_label_and_clauses_in_prompt(fake_key):
    gen = ComplianceAnswerGenerator()
    with patch.object(gen.client.chat.completions, "create") as mock_create:
        mock_create.return_value = _mock_openai_response("This is a confidentiality clause.")

        result = gen.generate(
            query="What kind of clause is this?",
            label="Confidentiality",
            supporting_clauses=[
                {"doc_id": "123", "score": 0.34, "text": "The parties agree to keep this confidential."},
            ],
        )

        assert result.text == "This is a confidentiality clause."
        assert result.finish_reason == "stop"

        call_kwargs = mock_create.call_args.kwargs
        user_message = call_kwargs["messages"][1]["content"]
        assert "Confidentiality" in user_message
        assert "123" in user_message
        assert "keep this confidential" in user_message


def test_generate_returns_model_and_finish_reason_from_response(fake_key):
    gen = ComplianceAnswerGenerator()
    with patch.object(gen.client.chat.completions, "create") as mock_create:
        mock_create.return_value = _mock_openai_response(
            "Truncated answer...", model="gpt-4o-mini", finish_reason="length"
        )
        result = gen.generate(query="Explain.", label="Governing Laws", supporting_clauses=[])
        assert result.model == "gpt-4o-mini"
        assert result.finish_reason == "length"


@pytest.mark.skipif(
    not os.environ.get("OPENAI_API_KEY"), reason="需要真实 OPENAI_API_KEY 才跑这条集成测试"
)
def test_real_api_call_returns_relevant_answer():
    gen = ComplianceAnswerGenerator()
    result = gen.generate(
        query="What is this clause about?",
        label="Confidentiality",
        supporting_clauses=[
            {
                "doc_id": "1",
                "score": 0.3,
                "text": "The parties agree to keep the terms of this Agreement strictly confidential.",
            }
        ],
    )
    assert len(result.text) > 0
    assert result.finish_reason in ("stop", "length")
