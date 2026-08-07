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


class ClauseClassifier:
    def __init__(self, pipeline, label_names: list[str], metadata: dict) -> None:
        self.pipeline = pipeline
        self.label_names = label_names
        self.metadata = metadata

    @classmethod
    def load(cls, artifact_dir: str | Path = ARTIFACT_DIR) -> "ClauseClassifier":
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
        label_id = int(self.pipeline.predict([text])[0])
        return Prediction(label=self.label_names[label_id], label_id=label_id)
