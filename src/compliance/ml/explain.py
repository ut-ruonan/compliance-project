"""SHAP 可解释性 —— 对已部署的 LinearSVC 做逐词特征归因。

LinearSVC 是 100 类 one-vs-rest 线性模型，coef_ 形状是 (n_classes, n_features)。
每次只解释"预测到的那一类"：把该类的 (coef_, intercept_) 单独取出来，
喂给 shap.LinearExplainer，得到精确、飞快（<10ms）的归因——不需要
TreeExplainer/DeepExplainer 那种近似采样。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
import shap

ARTIFACT_DIR = Path("artifacts/linear_svc")


@dataclass(frozen=True)
class FeatureContribution:
    feature: str
    weight: float


@dataclass(frozen=True)
class Explanation:
    label: str
    label_id: int
    contributions: list[FeatureContribution]  # 按 |weight| 从大到小排序


class ClauseExplainer:
    def __init__(self, pipeline, background, label_names: list[str]) -> None:
        self.vectorizer = pipeline.named_steps["tfidfvectorizer"]
        self.model = pipeline.named_steps["linearsvc"]
        self.background = background
        self.label_names = label_names
        self.feature_names = self.vectorizer.get_feature_names_out()

    @classmethod
    def load(cls, artifact_dir: str | Path = ARTIFACT_DIR) -> "ClauseExplainer":
        artifact_dir = Path(artifact_dir)
        pipeline = joblib.load(artifact_dir / "pipeline.joblib")
        background = joblib.load(artifact_dir / "shap_background.joblib")
        metadata = json.loads((artifact_dir / "metadata.json").read_text())
        return cls(pipeline, background, metadata["label_names"])

    def explain(self, text: str, top_k: int = 10) -> Explanation:
        x = self.vectorizer.transform([text])
        label_id = int(self.model.predict(x)[0])

        # 只解释预测到的这一类：把多分类系数矩阵切成一个二分类线性模型
        explainer = shap.LinearExplainer(
            (self.model.coef_[label_id], self.model.intercept_[label_id]),
            self.background,
        )
        shap_values = explainer.shap_values(x)[0]

        # 只看这段文本里真正出现过的词/词组（其余维度权重必然是0，没有解释意义）
        present = x.nonzero()[1]
        contributions = sorted(
            (FeatureContribution(self.feature_names[i], float(shap_values[i])) for i in present),
            key=lambda c: -abs(c.weight),
        )[:top_k]

        return Explanation(
            label=self.label_names[label_id],
            label_id=label_id,
            contributions=contributions,
        )
