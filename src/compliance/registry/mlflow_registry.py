"""MLflow Model Registry —— 训练产物从"本地 joblib 文件"升级成
带版本号、带 metrics、可查询、可回滚的数据库记录（Day 11-13）。

对应 IMPROVEMENTS I-06 的后半段：save_model.py 只把模型存成本地文件，
版本信息全靠文件名/时间戳人工管理；`models:/<name>/<version>` 这个 URI
本身就是可复现的部署依据，不用再猜"当前 artifacts/ 目录里到底是哪次训练的"。
"""

from __future__ import annotations

import os
from typing import Any

import mlflow
import mlflow.sklearn

DEFAULT_TRACKING_URI = "http://127.0.0.1:5001"
MODEL_NAME = "ledgar-linear-svc"


def register(pipeline: Any, metadata: dict, tracking_uri: str | None = None) -> mlflow.models.model.ModelInfo:
    """把一个已经 fit 好的 sklearn pipeline 注册进 Model Registry。

    metadata 用 save_model.py 落盘的那份 metadata.json 结构：
    label_names/n_classes/trained_at/train_time_seconds/validation_micro_f1/validation_macro_f1。
    """
    tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(MODEL_NAME)

    with mlflow.start_run() as run:
        mlflow.log_params({
            "model": "TfidfVectorizer+LinearSVC",
            "n_classes": metadata["n_classes"],
            "trained_at": metadata["trained_at"],
        })
        mlflow.log_metrics({
            "validation_micro_f1": metadata["validation_micro_f1"],
            "validation_macro_f1": metadata["validation_macro_f1"],
            "train_time_seconds": metadata["train_time_seconds"],
        })
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name="model",
            registered_model_name=MODEL_NAME,
        )
        print(f"run_id={run.info.run_id}")
        print(f"registered {MODEL_NAME} version={model_info.registered_model_version}")
        return model_info


def load_latest(tracking_uri: str | None = None):
    """加载 Registry 里最新版本的模型，返回可直接 .predict() 的对象。"""
    tracking_uri = tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI)
    mlflow.set_tracking_uri(tracking_uri)
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{MODEL_NAME}'")
    latest = max(versions, key=lambda v: int(v.version))
    return mlflow.sklearn.load_model(f"models:/{MODEL_NAME}/{latest.version}")
