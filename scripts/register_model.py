#!/usr/bin/env python3
"""把已经落盘的 LinearSVC 管线注册进 MLflow Model Registry（Day 11-13）。

用法：
    docker compose up -d mlflow   # Registry 依赖数据库后端的 tracking server
    python scripts/register_model.py
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from compliance.registry.mlflow_registry import register

ARTIFACT_DIR = Path("artifacts/linear_svc")


def main() -> int:
    pipeline = joblib.load(ARTIFACT_DIR / "pipeline.joblib")
    metadata = json.loads((ARTIFACT_DIR / "metadata.json").read_text())

    model_info = register(pipeline, metadata)
    print(f"model_uri={model_info.model_uri}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
