"""FastAPI 服务层 —— Day 9。

/classify：条款分类（LEDGAR 100 类）。
/audit：分类 + guardrails 输入安全检查 + RAG 检索支持性条款 + SHAP 归因
    （I-13 产品设计；SHAP 直接并进 /audit，不用再单独调一次 /explain）。
/explain：SHAP 归因单独端点，只想要这一项、不想付分类+guardrails+检索
    的开销时用。
/analyze：/audit 的全套结果 + LLM 生成带来源的分析（Day 6-7 缺的最后一环）。
/metrics：Prometheus 抓取端点（Day 11-13 监控）。

启动时就把模型/索引加载好、加载失败当场炸——不做原版那种
"缺依赖就返回 mock 数据"的静默降级（IMPROVEMENTS I-05）。
LLM 生成器是例外：它依赖一个要花钱的第三方 key，不应该因为没配 key
就让整个 API 起不来——懒加载，真正调用 /analyze 时才检查，缺了直接 503。
"""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from compliance.monitoring.logging_config import configure_logging
from compliance.monitoring.metrics import MODEL_CONFIDENCE, REQUEST_COUNT, REQUEST_LATENCY

configure_logging()
logger = logging.getLogger(__name__)

from compliance.api.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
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
from compliance.llm.generate import ComplianceAnswerGenerator
from compliance.ml.explain import ClauseExplainer
from compliance.ml.inference import ClauseClassifier
from compliance.privacy.hashing import hash_id
from compliance.rag.index import DocumentIndex

state: dict = {}

HEALTH_PROBE_TEXT = "This Agreement shall be governed by the laws of the State of New York."


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["classifier"] = ClauseClassifier.load()
    state["explainer"] = ClauseExplainer.load()
    state["guardrails"] = GuardrailsEngine.from_config()
    try:
        state["index"] = DocumentIndex.load("artifacts/rag_index")
    except FileNotFoundError:
        state["index"] = None

    if state["index"] is not None:
        # 提前把 cross-encoder 加载好、真做一次重排——I-25 那个 NaN bug
        # 不报错不崩溃，只有真跑一次校验分数才能发现。放这里跑，问题在
        # 启动时就暴露，不会等到某个用户的第一次请求才发现（reranking 是
        # 增强项不是硬依赖，这里只记日志，不会让整个服务起不来）。
        try:
            state["index"].search(HEALTH_PROBE_TEXT, top_k=1, rerank=True)
        except Exception:
            logger.exception("启动时 reranker 冒烟测试失败，/audit 和 /analyze 会自动降级为不重排")

    yield
    state.clear()


app = FastAPI(title="Compliance Clause Classifier", lifespan=lifespan)


@app.middleware("http")
async def observability_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration = time.perf_counter() - start

    path = request.url.path
    REQUEST_LATENCY.labels(request.method, path).observe(duration)
    REQUEST_COUNT.labels(request.method, path, response.status_code).inc()
    logger.info(
        "request",
        extra={
            "extra_fields": {
                "method": request.method,
                "path": path,
                "status_code": response.status_code,
                "latency_ms": round(duration * 1000, 2),
            }
        },
    )
    return response


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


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
    rerank_ok = False
    index = state.get("index")
    if index is not None:
        try:
            index.search(HEALTH_PROBE_TEXT, top_k=1)
            index_ok = True
        except Exception:
            logger.exception("health check: 检索索引查询失败")
        try:
            index.search(HEALTH_PROBE_TEXT, top_k=1, rerank=True)
            rerank_ok = True
        except Exception:
            # 不影响整体健康状态——_retrieve() 已经会在这种情况下自动降级为
            # 不重排的检索结果（I-25），这里只是让运维能观察到"重排正在降级"。
            logger.exception("health check: reranker 冒烟测试失败，服务会自动降级为不重排")

    if not model_ok:
        # 503 而不是 200 —— 编排器靠状态码决定要不要摘流量、要不要重启
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="classifier unavailable",
        )

    return HealthResponse(
        status="ok", model_loaded=model_ok, index_loaded=index_ok, rerank_ok=rerank_ok
    )


def _classify(classifier: ClauseClassifier, text: str):
    pred = classifier.predict(text)
    MODEL_CONFIDENCE.observe(pred.confidence)
    return pred


def _explain(explainer: ClauseExplainer, text: str, top_k: int) -> list[FeatureContributionOut]:
    result = explainer.explain(text, top_k=top_k)
    return [FeatureContributionOut(feature=c.feature, weight=c.weight) for c in result.contributions]


@app.post("/classify", response_model=ClassifyResponse)
async def classify(req: ClassifyRequest) -> ClassifyResponse:
    pred = _classify(state["classifier"], req.text)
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


def _to_findings(violations) -> list[GuardrailFinding]:
    return [
        GuardrailFinding(rule_id=v.rule_id, risk_level=v.risk_level.value, description=v.description)
        for v in violations
    ]


def _retrieve(index: DocumentIndex | None, text: str, top_k: int) -> list[SupportingClause]:
    """检索并组装成对外响应。

    doc_id 在这里做哈希——内部 Chunk 里存的是 LEDGAR 的原始行号，
    原样透出去等于把数据集内部结构（行数、顺序）暴露给调用方；
    哈希后的 id 仍然确定性（同一条 chunk 每次查询返回同一个 id，
    调用方能正常引用/对比），但推不出原始行号（IMPROVEMENTS I-19）。

    默认走 cross-encoder 重排（I-25：recall@5 同类别 80%→85%，MRR 0.237→0.379，
    是目前唯一真正带来综合提升的改动）。reranker 在某些环境上出过静默 NaN 的
    问题（I-25），search() 内部会对此直接抛错——这里接住那个错误，降级成不
    重排的检索结果，而不是让分类、guardrails 这些跟排序无关的功能也一起 500。
    """
    if index is None:
        return []
    try:
        results = index.search(text, top_k=top_k, rerank=True)
    except RuntimeError:
        logger.exception("reranking 失败，本次请求降级为不重排的检索结果")
        results = index.search(text, top_k=top_k, rerank=False)
    return [
        SupportingClause(doc_id=hash_id(r.chunk.doc_id), text=r.chunk.text, score=r.score)
        for r in results
    ]


@app.post("/audit", response_model=AuditResponse)
async def audit(req: AuditRequest) -> AuditResponse:
    classifier: ClauseClassifier = state["classifier"]
    guardrails: GuardrailsEngine = state["guardrails"]
    explainer: ClauseExplainer = state["explainer"]

    pred = _classify(classifier, req.text)
    _, gr_result = guardrails.enforce(req.text)

    return AuditResponse(
        label=pred.label,
        label_id=pred.label_id,
        guardrails_passed=gr_result.passed,
        guardrails_risk_level=gr_result.risk_level.value,
        guardrails_violations=_to_findings(gr_result.violations),
        supporting_clauses=_retrieve(state["index"], req.text, req.top_k),
        contributions=_explain(explainer, req.text, req.explain_top_k),
    )


def _worse(a, b):
    return a if a.risk_level.rank >= b.risk_level.rank else b


@app.post("/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
    classifier: ClauseClassifier = state["classifier"]
    guardrails: GuardrailsEngine = state["guardrails"]
    explainer: ClauseExplainer = state["explainer"]

    pred = _classify(classifier, req.text)
    _, gr_result = guardrails.enforce(req.text)
    # question 是唯一原样拼进 LLM prompt 的用户输入（generate.py 里
    # f"...Question: {query}"）——只检查 text 不检查 question，等于
    # 真正喂给 LLM 的那句话完全没做安全校验，guardrails 形同虚设。
    _, question_gr_result = guardrails.enforce(req.question)
    combined_result = _worse(gr_result, question_gr_result)
    all_violations = gr_result.violations + question_gr_result.violations
    supporting = _retrieve(state["index"], req.text, req.top_k)
    contributions = _explain(explainer, req.text, req.explain_top_k)

    if not combined_result.passed:
        # enforce() 判定不通过就该真的拦下来——不能算出 guardrails_passed=False
        # 之后还是照常花钱调 LLM，那样这个判定就只是摆设（呼应 I-05：
        # 检查如果不影响任何行为，就等于没做检查）。
        return AnalyzeResponse(
            label=pred.label,
            label_id=pred.label_id,
            guardrails_passed=False,
            guardrails_risk_level=combined_result.risk_level.value,
            guardrails_violations=_to_findings(all_violations),
            supporting_clauses=supporting,
            contributions=contributions,
            answer="输入未通过安全检查，已跳过 LLM 生成——不会把标记为风险内容的文本发给第三方模型。",
            llm_model="skipped",
        )

    if "llm_generator" not in state:
        try:
            state["llm_generator"] = ComplianceAnswerGenerator()
        except RuntimeError as e:
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(e))
    generator: ComplianceAnswerGenerator = state["llm_generator"]

    result = generator.generate(
        query=req.question,
        label=pred.label,
        supporting_clauses=[c.model_dump() for c in supporting],
    )

    return AnalyzeResponse(
        label=pred.label,
        label_id=pred.label_id,
        guardrails_passed=combined_result.passed,
        guardrails_risk_level=combined_result.risk_level.value,
        guardrails_violations=_to_findings(all_violations),
        supporting_clauses=supporting,
        contributions=contributions,
        answer=result.text,
        llm_model=result.model,
    )
