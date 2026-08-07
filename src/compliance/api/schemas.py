"""Pydantic 请求/响应模型。"""

from __future__ import annotations

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)


class ClassifyResponse(BaseModel):
    label: str
    label_id: int


class AuditRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(default=3, ge=1, le=10)


class SupportingClause(BaseModel):
    doc_id: str
    text: str
    score: float


class GuardrailFinding(BaseModel):
    rule_id: str
    risk_level: str
    description: str


class AuditResponse(BaseModel):
    label: str
    label_id: int
    guardrails_passed: bool
    guardrails_risk_level: str
    guardrails_violations: list[GuardrailFinding]
    supporting_clauses: list[SupportingClause]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    index_loaded: bool


class ExplainRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=5000)
    top_k: int = Field(default=10, ge=1, le=30)


class FeatureContributionOut(BaseModel):
    feature: str
    weight: float


class ExplainResponse(BaseModel):
    label: str
    label_id: int
    contributions: list[FeatureContributionOut]
