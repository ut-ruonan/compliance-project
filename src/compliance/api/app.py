"""FastAPI 服务层 —— Day 9。

/classify：条款分类（LEDGAR 100 类）。
/audit：分类 + guardrails 输入安全检查 + RAG 检索支持性条款（I-13 产品设计）。
/explain：SHAP 归因，说明分类器"为什么"判成这一类——合规场景的硬需求。

启动时就把模型/索引加载好、加载失败当场炸——不做原版那种
"缺依赖就返回 mock 数据"的静默降级（IMPROVEMENTS I-05）。
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status

logger = logging.getLogger(__name__)

from compliance.api.schemas import (
    AuditRequest,
    AuditResponse,
    ClassifyRequest,
    ClassifyResponse,
    ExplainRequest,
    ExplainResponse,
    FeatureContributionOut,
    GuardrailFinding,
    HealthResponse,
    SupportingClause,
)
from compliance.guardrails.engine import GuardrailsEngine
from compliance.ml.explain import ClauseExplainer
from compliance.ml.inference import ClauseClassifier
from compliance.rag.index import DocumentIndex

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["classifier"] = ClauseClassifier.load()
    state["explainer"] = ClauseExplainer.load()
    state["guardrails"] = GuardrailsEngine.from_config()
    try:
        state["index"] = DocumentIndex.load("artifacts/rag_index")
    except FileNotFoundError:
        state["index"] = None
    yield
    state.clear()


app = FastAPI(title="Compliance Clause Classifier", lifespan=lifespan)


HEALTH_PROBE_TEXT = "This Agreement shall be governed by the laws of the State of New York."


@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """真做一次推理再回答。

    之前的写法是 `model_loaded="classifier" in state` —— lifespan 跑完这个 key
    必然存在，所以它永远返回 ok，哪怕模型已经坏了。挂在这种探针上的 K8s
    liveness probe 永远不会重启坏掉的 pod。**不会失败的检查等于没有检查。**
    """
    model_ok = False
    try:
        classifier: ClauseClassifier = state["classifier"]
        classifier.predict(HEALTH_PROBE_TEXT)
        model_ok = True
    except Exception:
        logger.exception("health check: 分类器冒烟推理失败")

    index_ok = False
    index = state.get("index")
    if index is not None:
        try:
            index.search(HEALTH_PROBE_TEXT, top_k=1)
            index_ok = True
        except Exception:
            logger.exception("health check: 检索索引查询失败")

    if not model_ok:
        # 503 而不是 200 —— 编排器靠状态码决定要不要摘流量、要不要重启
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="classifier unavailable",
        )

    return HealthResponse(status="ok", model_loaded=model_ok, index_loaded=index_ok)


@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest) -> ClassifyResponse:
    pred = state["classifier"].predict(req.text)
    return ClassifyResponse(label=pred.label, label_id=pred.label_id)


@app.post("/explain", response_model=ExplainResponse)
async def explain(req: ExplainRequest) -> ExplainResponse:
    explainer: ClauseExplainer = state["explainer"]
    result = explainer.explain(req.text, top_k=req.top_k)
    return ExplainResponse(
        label=result.label,
        label_id=result.label_id,
        contributions=[
            FeatureContributionOut(feature=c.feature, weight=c.weight)
            for c in result.contributions
        ],
    )


@app.post("/audit", response_model=AuditResponse)
async def audit(req: AuditRequest) -> AuditResponse:
    classifier: ClauseClassifier = state["classifier"]
    guardrails: GuardrailsEngine = state["guardrails"]
    index: DocumentIndex | None = state["index"]

    pred = classifier.predict(req.text)
    _, gr_result = guardrails.enforce(req.text)

    supporting = []
    if index is not None:
        supporting = [
            SupportingClause(doc_id=r.chunk.doc_id, text=r.chunk.text, score=r.score)
            for r in index.search(req.text, top_k=req.top_k)
        ]

    return AuditResponse(
        label=pred.label,
        label_id=pred.label_id,
        guardrails_passed=gr_result.passed,
        guardrails_risk_level=gr_result.risk_level.value,
        guardrails_violations=[
            GuardrailFinding(
                rule_id=v.rule_id, risk_level=v.risk_level.value, description=v.description
            )
            for v in gr_result.violations
        ],
        supporting_clauses=supporting,
    )
