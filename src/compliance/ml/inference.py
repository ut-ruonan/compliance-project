"""推理封装 —— 加载落盘的 LinearSVC 管线，给 API 层用。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib

ARTIFACT_DIR = Path("artifacts/linear_svc")


@dataclass(frozen=True)
class Prediction:
    label: str
    label_id: int
    confidence: float


class ClauseClassifier:
    def __init__(self, pipeline, label_names: list[str], metadata: dict) -> None:
        self.pipeline = pipeline
        self.label_names = label_names
        self.metadata = metadata

    @classmethod
    def load(cls, artifact_dir: str | Path = ARTIFACT_DIR) -> ClauseClassifier:
        artifact_dir = Path(artifact_dir)
        pipeline_path = artifact_dir / "pipeline.joblib"
        metadata_path = artifact_dir / "metadata.json"
        if not pipeline_path.exists():
            raise FileNotFoundError(
                f"模型文件不存在：{pipeline_path}。先跑 `python scripts/save_model.py`。"
            )
        pipeline = joblib.load(pipeline_path)
        metadata = json.loads(metadata_path.read_text())
        return cls(pipeline, metadata["label_names"], metadata)

    def predict(self, text: str) -> Prediction:
        # decision_function 一次调用同时给出分类结果（argmax）和置信度代理值
        # （LinearSVC 多分类默认 ovr，sklearn 内部 predict() 本身就是对
        # decision_function 取 argmax，这里直接复用不用跑两遍管线）。
        # 这不是概率——LinearSVC 没有 predict_proba；分类margin 对监控置信度
        # 分布、发现模型退化（分数普遍走低）已经够用。
        scores = self.pipeline.decision_function([text])[0]
        label_id = int(scores.argmax())
        confidence = float(scores[label_id])
        return Prediction(label=self.label_names[label_id], label_id=label_id, confidence=confidence)
