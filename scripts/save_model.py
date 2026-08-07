#!/usr/bin/env python3
"""把 Day 3 表现最好的 LinearSVC 管线落盘，供 API 服务加载。

对应 IMPROVEMENTS I-06：不用裸 pickle，用 joblib + 记录 metrics/label_names，
这样模型产物自带"什么时候训的、在 validation 上表现如何"这些信息。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from compliance.ingestion.datasets import load_ledgar
from compliance.ml.metrics import evaluate

ARTIFACT_DIR = Path("artifacts/linear_svc")


def main() -> int:
    data = load_ledgar()
    tr, va = data.train, data.validation

    pipeline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LinearSVC(C=1.0),
    )

    t0 = time.time()
    pipeline.fit(tr.text.tolist(), tr.label.tolist())
    train_time = time.time() - t0

    y_pred = pipeline.predict(va.text.tolist())
    m = evaluate(va.label.to_numpy(), y_pred, data.n_classes)

    # SHAP LinearExplainer 需要一份背景样本作基线；存成 TF-IDF 向量，
    # 这样 API 启动时不用重新加载整个 LEDGAR 数据集。
    background_texts = tr.text.sample(n=50, random_state=42).tolist()
    background_vec = pipeline.named_steps["tfidfvectorizer"].transform(background_texts)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_DIR / "pipeline.joblib")
    joblib.dump(background_vec, ARTIFACT_DIR / "shap_background.joblib")
    (ARTIFACT_DIR / "metadata.json").write_text(json.dumps({
        "label_names": data.label_names,
        "n_classes": data.n_classes,
        "trained_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "train_time_seconds": round(train_time, 1),
        "validation_micro_f1": round(m.micro_f1, 4),
        "validation_macro_f1": round(m.macro_f1, 4),
    }, ensure_ascii=False, indent=2))

    print(f"模型已保存到 {ARTIFACT_DIR}")
    print(f"validation micro-F1={m.micro_f1:.4f}  macro-F1={m.macro_f1:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
