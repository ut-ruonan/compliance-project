"""Prometheus 指标 —— latency、QPS(由 counter 对时间求 rate 得到)、
错误率(按 status_code 分组)、模型置信度分布。"""

from __future__ import annotations

from prometheus_client import Counter, Histogram

REQUEST_COUNT = Counter(
    "http_requests_total",
    "Total HTTP requests",
    ["method", "path", "status_code"],
)

REQUEST_LATENCY = Histogram(
    "http_request_duration_seconds",
    "HTTP request latency in seconds",
    ["method", "path"],
)

# LinearSVC 没有 predict_proba，这里存的是预测类别的 decision_function margin，
# 不是校准过的概率——但分布本身就是监控信号：margin 普遍走低通常意味着
# 线上输入和训练分布出现了漂移。
MODEL_CONFIDENCE = Histogram(
    "model_confidence",
    "Decision margin of the predicted label (not a calibrated probability)",
    buckets=(-2, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, 5),
)
