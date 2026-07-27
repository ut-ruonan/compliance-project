# 重写 Goldman Compliance Analyzer —— 14 天全职计划（目标岗位：ML Engineer / MLOps）

## 0. 先说结论：怎么"写一遍"才有效

**不要逐行抄。** 抄完你会觉得懂了，但面试一问就塌。用**三遍法**，每个模块都走一次：

1. **读 + 画接口**（20 分钟）
   打开原文件，只回答三个问题，写进 `notes/<模块名>.md`：输入是什么、输出是什么、对外暴露哪几个函数/类。然后**关掉原文件**。
2. **从零实现**（主要时间）
   先写 pytest 测试（哪怕只有一个 case），再照着自己写的接口签名实现。卡住先自己想 15 分钟，超时才回去翻原码，翻完再关掉。
3. **diff + 批注**（20 分钟）
   `diff` 自己的实现和原版。原版做得好的地方 → 吸收；原版做得差的地方 → 记进 `notes/IMPROVEMENTS.md`。

**第 3 步的 `IMPROVEMENTS.md` 是这个项目里最值钱的东西。** 简历上"我复现了一个 RAG 系统"没人在意，"我发现原实现的评估有数据泄漏，重做了分组切分，准确率从 0.9x 修正到真实的 0.6x"——这是 ML Engineer 的面试题答案。

---

## 1. 这份 sample code 的真实情况（我已经替你扫过了）

6022 行 Python，模块结构是对的，但**它是教学 demo，不是生产代码**。以下问题你在重写时必须修掉，每一条都是面试素材：

### 致命问题：训练数据有严重泄漏
`data/raw/regulatory_data.csv` 有 1000 行，但：

- **只有 119 条唯一 text，881 行是重复的**
- **119 条里有 107 条同一段文字既标 1 又标 0**（标签和文本几乎无关）
- 原码用 `train_test_split` 随机切分 → 同一段文字同时出现在训练集和测试集

结论：原版报出来的 accuracy 是假的（模型在背重复样本）。**你的第一件事就是复现这个 bug，然后修它**：改成按 text 分组切分（`GroupShuffleSplit`），跑出真实基线，写进 README。这一条足够撑起一轮面试。

### 工程问题（按修复优先级）
| 问题 | 原状 | 你要怎么做 |
|---|---|---|
| 文件后缀被强行加 `.py` | `Dockerfile.py`、`llm_config.yaml.py`、`deployment.yaml.py` | 改回正确后缀，配置真正被 YAML 解析器读 |
| 扁平 import | `from llm_model import LLMModel`，靠 sys.path 侥幸 | 做成正规 package，`pyproject.toml` + `pip install -e .` |
| 万能 try/except ImportError | 依赖装没装都"成功"，错误被吞掉 | 明确必需依赖；可选依赖走 extras |
| pickle 存模型 | 无版本、无 schema、无指标 | joblib + MLflow model registry，记录 params/metrics/artifact |
| 测试形同虚设 | 4 个文件共 116 行 | 每个模块至少 3 个 case，接上 pytest-cov |
| 无 CI | 无 | GitHub Actions：lint + test + build 镜像 |
| K8s 清单是模板占位 | `image: your-dockerhub-username/...` | 真跑一次 kind/minikube，加 liveness/readiness probe、resource limits |

---

## 2. 14 天日程

### Day 0（半天）先让原版跑起来
不改一行逻辑，只做：改回文件后缀、装依赖、修 import、启动 FastAPI + Streamlit、发一次请求。
**目的是建立地图，不是理解细节。** 截图存好，作为 "before"。

### Day 1　数据质量（✅ 已完成）
- 泄漏 EDA、`make_group_split` / `make_random_split`、分组切分测试
- 结论：119 唯一文本 / 107 标签冲突 / 随机切分泄漏率 100% / 多数类基线 0.681

### Day 2　换真实数据 + 分块（当前）
**上午：LEDGAR 接入**
- `make setup-data && make ledgar` 拉数据（约 100MB）
- 实现 `ingestion/datasets.py` 的 `download_ledgar` / `load_ledgar`
- 校验官方 split 行数 60000/10000/10000，对不上就报错

**下午：数据质量门禁 + 分块**
- 实现 `ingestion/loader.py` 的 `profile()` / `load_raw()` / `assert_usable()`
  → `tests/test_profile.py` 全绿（假数据必须被拒收）
- 实现 `preprocessing/chunking.py` → `tests/test_chunking.py` 全绿（11 条，含 3 个坑）
- **拿 LEDGAR 跑一次 profile()**：真实数据的重复率是多少？会不会也被自己的门禁拒收？
  （会发生什么值得先猜一下，答案写进 notes）

### Day 3–5　ML 层（重头戏，MLE 岗的核心）
重写 `data_preprocessor.py`（721 行）+ `ml_classifier.py`（796 行，原版是残缺的）。

**目标很明确：进 LexGLUE leaderboard 的 TF-IDF+SVM 区间（μ-F1 87.0）。**

- TF-IDF → XGBoost，100 类多分类
- 指标用 micro-F1 / macro-F1（对标口径），accuracy 只作参考
- 基线阶梯：多数类 → LogisticRegression → LinearSVC（复现 87.0）→ XGBoost
- SHAP 解释（`shap_explainer.py`）
- **MLflow 从第一次实验就接上**，每次 run 都 log

产出：`experiments.md` 实验表 + README 对标表填数。
若 μ-F1 落在 0.85–0.88，就可以主张"以约 1/100 推理成本达到 BERT 级效果"——
而且这句话可被 leaderboard 验证。

**加分项**：LexGLUE 官方 README 明确征集 XGBoost 结果（"report back the results.
We are curious!"）。跑出来去他们 repo 开 discussion 提交，简历上就是
"贡献结果至公开法律 NLP 基准榜单"。

### Day 6–7　RAG（`faiss_search.py` / `rag_pipeline.py` / `llm_model.py`）
- 检索 → 组装 prompt → 调 LLM → 返回带来源的答案
- 自己加一个检索评估：手写 20 条 query + 期望文档，算 recall@5
- LLM 用 OpenAI 或本地小模型都行，**关键是接口要能换**

### Day 8　Guardrails（777 行）
输入校验、PII/敏感词、输出后处理。写成可配置规则 + 单测覆盖每条规则。

### Day 9–10　服务层（FastAPI + Streamlit）
- Pydantic 校验、依赖注入、鉴权、异常处理、`/health`、请求日志、latency 中间件
- Streamlit 只做薄 UI，所有逻辑走 API
- 用 `pytest` + `TestClient` 写 API 测试

### Day 11–13　MLOps（这三天决定你的简历定位）
- **Docker**：多阶段构建，镜像瘦身（原版 `COPY . .` 会把 data 和 pyc 全打进去）
- **docker-compose**：api + ui + mlflow 三个服务
- **CI**：GitHub Actions，push 就跑 lint + pytest + docker build
- **监控**：结构化日志 + Prometheus 指标（latency、QPS、错误率、模型置信度分布）
- **模型注册与版本**：重写 `model_versioning.py`，或直接用 MLflow Model Registry
- **K8s**：真在 kind 上部署一次，probe + resource limits + HPA

### Day 14　收尾
- README（架构图 + 一条命令启动 + 评估结果表 + "我改进了什么"）
- 3 分钟 demo 录屏
- 写简历 bullet（见下）

---

## 3. 简历怎么写（等你做完再填数字）

不要写"学习了 RAG 和 XGBoost"。写成果和数字：

> **Legal/Compliance Document Classifier & Retrieval System** — Python, XGBoost, FAISS, FastAPI, MLflow, Docker, K8s
> - 在 LEDGAR（LexGLUE，8 万条 SEC 合同条款，100 类）上构建 TF-IDF + XGBoost 分类器，测试集 micro-F1 **XX**，对比官方 leaderboard 的 BERT 基线 87.6，以约 1/100 推理成本达到同级效果
> - 发现所继承数据集存在严重泄漏（1000 样本仅 119 条唯一文本、107 条标签冲突，随机切分泄漏率 100%），改用分组切分并将该数据集固化为**数据质量门禁的回归用例**，使质量检查成为 pipeline 常驻组件
> - SHAP 输出条款级特征归因，满足金融合规场景的可解释性要求
> - 实现 FAISS + sentence-transformers 检索链路，自建 20 条评估集，recall@5 达 XX；分类判决可回溯至相似条款作为依据
> - MLflow 实验追踪与模型注册，GitHub Actions CI 覆盖 lint/测试/镜像构建，测试覆盖率 XX%
> - Docker 多阶段构建将镜像从 XX GB 压到 XX GB，K8s 部署含健康探针与资源限额

**诚实原则**：面试时直说"这是我基于一份教学代码重写并加固的项目，中途把合成数据换成了公开基准"。
然后讲你修的两个东西——数据泄漏、和把烂数据变成门禁。**大部分候选人讲不出这种细节。**
用公开基准的好处是：你说的每个数字对方都能自己去 leaderboard 核对，不需要相信你。

---

## 4. 目录约定

在 `compliance-project/` 下自己从零建：

```
compliance-project/
├── pyproject.toml
├── README.md
├── notes/              ← 三遍法的笔记 + IMPROVEMENTS.md（别跳过）
├── src/compliance/     ← 你的实现
├── tests/
├── notebooks/
├── configs/            ← 真正的 .yaml
├── docker/  k8s/  .github/workflows/
```

参考代码留在 `goldman_compliance (1)/` 原地，**不要复制进来**——物理隔离才逼得动自己写。

---

## 5. 每天的自检

收工前回答（写在 `notes/daily.md`）：

1. 今天这个模块，不看代码我能画出它的数据流吗？
2. 我做了什么原版没做的事？
3. 明天第一件事是什么？
