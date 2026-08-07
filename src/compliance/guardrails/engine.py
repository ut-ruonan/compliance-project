"""Day 8：规则引擎版 Guardrails —— 可配置规则 + 单测覆盖每条规则。

原版 777 行掺杂了大量重复的 if/else 分支判断；这里统一成
"规则 = 正则 + 风险等级"，加一条规则只需要改 YAML，不用碰代码。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml

_RANK = {"low": 0, "medium": 1, "high": 2, "critical": 3}


class RiskLevel(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

    @property
    def rank(self) -> int:
        return _RANK[self.value]


@dataclass(frozen=True)
class Rule:
    id: str
    type: str
    pattern: re.Pattern
    risk_level: RiskLevel
    description: str


@dataclass(frozen=True)
class Violation:
    rule_id: str
    type: str
    risk_level: RiskLevel
    description: str
    matched_text: str


@dataclass(frozen=True)
class GuardrailResult:
    passed: bool
    risk_level: RiskLevel
    violations: list[Violation]

    def summary(self) -> str:
        if not self.violations:
            return "通过：未检测到违规内容"
        head = "拒绝" if not self.passed else "通过（有标记）"
        lines = [f"{head}：最高风险等级 = {self.risk_level.value}"]
        for v in self.violations:
            lines.append(f"  [{v.risk_level.value}] {v.rule_id}: {v.description}（命中 {v.matched_text!r}）")
        return "\n".join(lines)


def load_rules(path: str | Path = "configs/guardrails.yaml") -> tuple[list[Rule], RiskLevel]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"guardrails 配置不存在：{path}")

    raw = yaml.safe_load(path.read_text())
    rules = [
        Rule(
            id=r["id"],
            type=r["type"],
            pattern=re.compile(r["pattern"]),
            risk_level=RiskLevel(r["risk_level"]),
            description=r["description"],
        )
        for r in raw["rules"]
    ]
    block_at = RiskLevel(raw["thresholds"]["block_at_risk_level"])
    return rules, block_at


class GuardrailsEngine:
    def __init__(self, rules: list[Rule], block_at_risk_level: RiskLevel) -> None:
        self.rules = rules
        self.block_at_risk_level = block_at_risk_level

    @classmethod
    def from_config(cls, path: str | Path = "configs/guardrails.yaml") -> "GuardrailsEngine":
        rules, block_at = load_rules(path)
        return cls(rules, block_at)

    def check(self, text: str) -> GuardrailResult:
        violations = [
            Violation(
                rule_id=rule.id,
                type=rule.type,
                risk_level=rule.risk_level,
                description=rule.description,
                matched_text=match.group(0),
            )
            for rule in self.rules
            if (match := rule.pattern.search(text)) is not None
        ]

        if not violations:
            return GuardrailResult(passed=True, risk_level=RiskLevel.LOW, violations=[])

        worst = max(violations, key=lambda v: v.risk_level.rank)
        passed = worst.risk_level.rank < self.block_at_risk_level.rank
        return GuardrailResult(passed=passed, risk_level=worst.risk_level, violations=violations)

    def redact_pii(self, text: str) -> str:
        redacted = text
        for rule in self.rules:
            if rule.type == "pii":
                redacted = rule.pattern.sub(f"[REDACTED:{rule.id}]", redacted)
        return redacted

    def enforce(self, text: str) -> tuple[str, GuardrailResult]:
        """PII 一律脱敏；risk_level 达到阈值则 passed=False，但脱敏后的文本仍然返回。"""
        result = self.check(text)
        has_pii = any(v.type == "pii" for v in result.violations)
        processed = self.redact_pii(text) if has_pii else text
        return processed, result
