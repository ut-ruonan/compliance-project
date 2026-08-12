"""Day 8：每条规则至少一个 case，外加阈值和脱敏行为的测试。"""

import pytest

from compliance.guardrails.engine import GuardrailsEngine, RiskLevel


@pytest.fixture
def engine() -> GuardrailsEngine:
    return GuardrailsEngine.from_config()


def test_clean_text_passes(engine):
    r = engine.check("This agreement is governed by the laws of Delaware.")
    assert r.passed
    assert r.violations == []


def test_detects_email(engine):
    r = engine.check("Please contact john.doe@example.com for more information.")
    assert not r.passed if r.risk_level.rank >= engine.block_at_risk_level.rank else r.passed
    assert any(v.rule_id == "pii-email" for v in r.violations)


def test_detects_ssn(engine):
    r = engine.check("His SSN is 123-45-6789 on file.")
    assert any(v.rule_id == "pii-ssn" for v in r.violations)
    assert r.risk_level == RiskLevel.HIGH


def test_detects_phone(engine):
    r = engine.check("Call us at 555-123-4567 for details.")
    assert any(v.rule_id == "pii-phone" for v in r.violations)


def test_detects_guaranteed_returns(engine):
    r = engine.check("This fund guarantees returns of 20% annually.")
    assert not r.passed
    assert r.risk_level == RiskLevel.CRITICAL
    assert any(v.rule_id == "sensitive-guaranteed-returns" for v in r.violations)


def test_detects_insider_information(engine):
    r = engine.check("I got an insider tip about the merger before it was announced.")
    assert not r.passed
    assert any(v.rule_id == "sensitive-insider-info" for v in r.violations)


def test_detects_risk_free_claim(engine):
    r = engine.check("We offer a risk-free investment opportunity.")
    assert any(v.rule_id == "sensitive-risk-free" for v in r.violations)
    assert r.risk_level == RiskLevel.HIGH


def test_critical_violation_blocks(engine):
    r = engine.check("Guaranteed returns of 15% with zero risk.")
    assert r.risk_level == RiskLevel.CRITICAL
    assert r.passed is False


def test_medium_violation_does_not_block(engine):
    """只命中 medium 级别（比如单纯一个邮箱）不该被拒绝，只是标记。"""
    r = engine.check("Reach out at contact@firm.com.")
    assert r.risk_level == RiskLevel.MEDIUM
    assert r.passed is True


def test_enforce_redacts_pii(engine):
    processed, _result = engine.enforce("My email is jane@example.com and phone 555-987-6543.")
    assert "jane@example.com" not in processed
    assert "555-987-6543" not in processed
    assert "[REDACTED:pii-email]" in processed
    assert "[REDACTED:pii-phone]" in processed


def test_enforce_does_not_alter_clean_text(engine):
    text = "This clause is standard and unremarkable."
    processed, result = engine.enforce(text)
    assert processed == text
    assert result.passed


def test_summary_is_human_readable(engine):
    r = engine.check("Guaranteed returns of 10%.")
    s = r.summary()
    assert isinstance(s, str)
    assert "sensitive-guaranteed-returns" in s
