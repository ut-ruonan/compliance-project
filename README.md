# Regulatory Compliance Analyzer

> 从零重写的合规文档分类 + RAG 检索系统。
> 参考了一份教学用 sample code，但**没有复用它的任何代码**——所有实现由我重写，
> 并修复了原版的数据泄漏、残缺文件、依赖管理和部署配置问题。
> 改进清单见 [`notes/IMPROVEMENTS.md`](notes/IMPROVEMENTS.md)。

**状态：进行中（Day 0）**　计划见 [`LEARNING_PLAN.md`](LEARNING_PLAN.md)

---

## 快速开始

```bash
make setup                      # 建 venv + pip install -e ".[dev]"
python scripts/day0_setup.py    # 勘察参考代码（只需跑一次）
python scripts/eda_leakage.py   # Day 1 第一课
make test
```

分阶段安装依赖，别一次装全（torch 很重）：

```bash
make setup       # Day 0-2：pandas / sklearn / pytest
make setup-ml    # Day 3-5：xgboost / shap / mlflow
make setup-rag   # Day 6-7：sentence-transformers / faiss / torch
make setup-api   # Day 9-10：fastapi / streamlit
```

---

## 数据集

**主线：LEDGAR**（LexGLUE 子任务，Chalkidis et al., ACL 2022）
8 万条来自 SEC EDGAR 公开备案的真实合同条款，100 类主题分类，官方 60k/10k/10k 分割。

选它的理由是**可对标**——LexGLUE 有公开 leaderboard，我的数字能被第三方复核：

| 模型 | μ-F1 | macro-F1 |
|---|---|---|
| TF-IDF + SVM | 87.0 | 81.4 |
| BERT | 87.6 | 81.8 |
| Legal-BERT | 88.2 | 83.0 |
| CaseLaw-BERT（best） | 88.3 | 83.0 |
| **本项目：TF-IDF + XGBoost** | *(进行中)* | *(进行中)* |

## 数据质量门禁

项目最初附带的合成数据集经体检发现严重问题：

| 指标 | 数值 |
|---|---|
| 唯一文本数 | 119 / 1000（重复率 88.1%） |
| 标签自相矛盾的文本 | 107 / 119（89.9%） |
| 随机切分下的测试集泄漏率 | 100% |

该数据集**未被丢弃，而是降级为回归用例**（`tests/fixtures/bad_dataset.csv`）：
`assert_usable()` 必须能拒收它。数据质量检查因此成为 pipeline 的常驻组件，
而非一次性的探索性分析。切分层同时保留 `make_group_split`（按文本分组，泄漏率 0）
与 `make_random_split`（复现错误做法）作对照。


## 架构

```
CSV ─┬─ 分类链路：clean → TF-IDF → XGBoost → SHAP ──┐
     │                                              ├─ FastAPI ─ Streamlit
     └─ 检索链路：chunk → embed → FAISS ─ LLM ─ guardrails ┘
                                     │
              MLflow（实验/模型注册）· 结构化日志 · Prometheus 指标
                                     │
                          Docker · docker-compose · Kubernetes
```

## 目录

```
src/compliance/     实现（ingestion / preprocessing / ml / rag / guardrails / api / monitoring / registry）
tests/              pytest
scripts/            一次性脚本（Day 0 勘察、EDA）
notes/              三遍法笔记 + IMPROVEMENTS.md ← 面试素材都在这
configs/            YAML 配置
docker/  k8s/  .github/workflows/
_reference/         参考代码（gitignore，只读不抄）
```

## 技术栈

Python 3.11 · scikit-learn · XGBoost · SHAP · sentence-transformers · FAISS ·
FastAPI · Streamlit · MLflow · pytest · Docker · Kubernetes · GitHub Actions

## 声明

数据集为合成数据，本项目为学习与工程实践目的构建，非生产系统。
