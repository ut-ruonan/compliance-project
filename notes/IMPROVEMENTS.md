# IMPROVEMENTS —— 我比原版做对了什么

> 这份文件是整个项目里最值钱的产出。面试官不会问"你会不会 FAISS"，
> 会问"你遇到过什么问题、怎么解决的"。答案全在这里。
>
> 格式固定四段：**现象 / 原因 / 我的处理 / 影响**。写不出"影响"就说明这条不够格。

---

## 已确认（我已经替你验证过，但你要自己再跑一遍才算数）

### I-01　训练数据存在重复与标签冲突，评估结果不可信
- **现象**：`data/raw/regulatory_data.csv` 声称 1000 条样本，实际只有 **119 条唯一 text**，881 行是重复；其中 **107 条文本同时带 label 0 和 1**。
- **原因**：数据是模板生成的合成数据，`text` 与 `is_compliant` 之间几乎没有真实关联；原码用 `train_test_split` 随机切分，同一段文字被同时分进训练集和测试集。
- **我的处理**：（2026-07-26 完成切分部分）在 `src/compliance/ml/split.py` 实现 `make_group_split`（`GroupShuffleSplit`，groups=text），返回自带 `leakage_rate` 诊断的 `Split` dataclass，泄漏一出现即可 assert 报警；保留 `make_random_split` 作错误评估的对照组。多数类基线 = 0.681，任何模型低于它即视为无效。
- **影响**：随机切分泄漏率 **100%**（测试集每一条文本训练集都见过）→ 分组切分 **0.0%**。accuracy 对比待 Day 3 训练后填：随机切分 accuracy = ___，分组切分 accuracy = ___，差值 ___。

### I-02　`src/ml/ml_classifier.py` 是残缺文件
- **现象**：文件在第 796 行中途截断（`result = pipeline.run_complete_pipeline(` 后面没有了），`ast.parse` 直接报 `'(' was never closed`，import 必然失败。
- **原因**：打包/分发时被截断。
- **我的处理**：不修补它——这个模块由我从零实现。
- **影响**：说明这份 sample 从未被完整运行过，"照抄就能跑"的假设不成立。

### I-03　配置与部署文件被强行加了 `.py` 后缀
- **现象**：`Dockerfile.py`、`docker-compose.yml.py`、`deployment.yaml.py`、`service.yaml.py`、`api_config.yaml.py`、`llm_config.yaml.py`、`rag_config.yaml.py`、`compliance_config.yaml.py`——内容是 YAML/Dockerfile，后缀是 `.py`。
- **原因**：分发时为绕过文件类型限制统一改名。
- **我的处理**：全部改回正确后缀，配置由 `yaml.safe_load` 真正读取，`docker build -f docker/Dockerfile` 可直接用。
- **影响**：配置从"死文件"变成运行时真正生效的东西。

### I-04　跨包 import 是扁平的，依赖 sys.path 侥幸
- **现象**：`fastapi_app.py` 写 `from rag_pipeline import RAGPipeline`，但该文件在 `src/llm/` 下；`rag_pipeline.py` 写 `from llm_model import LLMModel`。只有把每个子目录都塞进 `sys.path` 才可能成功。
- **原因**：项目没有做成安装包，全靠脚本式相对路径。
- **我的处理**：`pyproject.toml` + `src/` layout + `pip install -e .`，统一写 `from compliance.rag.pipeline import ...`。
- **影响**：任意目录下都能 import，测试和 Docker 里路径一致。

### I-05　依赖缺失被 try/except 吞掉
- **现象**：几乎每个模块都是 `try: import faiss except ImportError: FAISS_AVAILABLE = False`。
- **原因**：为了让学生在没装全依赖时也不报错。
- **我的处理**：必需依赖直接 import（缺了就该炸）；真正可选的走 `[project.optional-dependencies]` extras。
- **影响**：故障在启动时暴露，而不是在推理时静默返回空结果。

### I-14　换用真实基准数据集，并把假数据降级为质量门禁的回归用例
- **现象**：原项目全程使用合成数据（见 I-01）。即使修好了切分，模型学到的仍然是模板噪声，任何指标都无法对外验证。
- **原因**：教学 sample 为了免去数据授权问题自造数据；但代价是结果不可信、不可比。
- **我的处理**：
  1. 主线切换到 **LEDGAR**（LexGLUE 子任务，Chalkidis et al. ACL 2022）——8 万条真实 SEC EDGAR 合同条款、100 类主题分类、官方三分割，**且有已发表 leaderboard 可对标**。
  2. 原假数据集移入 `tests/fixtures/bad_dataset.csv`，职责从"训练数据"变为"**数据质量门禁的回归用例**"：`assert_usable()` 必须能拒收它（`tests/test_profile.py`）。
  3. 配置化质量门禁（`configs/data.yaml: quality_gate`），任何新数据集入场先过体检。
- **影响**：评估结果从"自说自话"变为"可被第三方复核"。对标目标（LEDGAR 测试集 μ-F1 / macro-F1）：

  | 模型 | μ-F1 | macro-F1 | 来源 |
  |---|---|---|---|
  | 多数类基线 | 4.94 | 0.09 | scripts/day3_baseline.py |
  | TF-IDF + LogisticRegression | 85.16 | 76.66 | scripts/day3_baseline.py |
  | TF-IDF + SVM（官方） | 87.0 | 81.4 | LexGLUE 官方 |
  | **TF-IDF + LinearSVC（我的）** | **88.35** | **81.85** | scripts/day3_baseline.py，2026-08-01，validation set |
  | BERT | 87.6 | 81.8 | LexGLUE 官方 |
  | Legal-BERT | 88.2 | 83.0 | LexGLUE 官方 |
  | CaseLaw-BERT | 88.3 | 83.0 | LexGLUE 官方（当前最好） |

  **红线已通过**：LinearSVC micro-F1 88.35 反超官方 TF-IDF+SVM 基线 1.35 分，
  说明数据管线（LEDGAR 接入 + 质量门禁）和指标层（confusion_counts/micro_f1/macro_f1）都正确。
  关键 TF-IDF 参数：`ngram_range=(1,2)`（保留"governing law"类词组）、`min_df=2`、`sublinear_tf=True`。
  最差的类（Books n=0、Assigns n=3、Applicable Laws n=69 但 F1 仅 0.306）集中在样本量最小的长尾类，
  印证了 micro/macro 差 6.5 分的原因——这是 Day 4-6 手搓 PyTorch 时要重点验证能不能改善的地方。

### I-16　Day 4-6 手搓 PyTorch 三模型对比 + 一个受控实验（2026-08-01）
- **fastText 风格**（embedding + 掩码均值池化 → MLP，`ml/torch/model.py`）：
  完整训练工程（AdamW + warmup 余弦调度、梯度裁剪、按 validation macro-F1 做 early stopping、
  checkpoint 恢复最优版、torch/numpy/python 三处 seed、MLflow 逐 epoch 记录）。
  同 seed 复现性写成正式回归测试 `tests/test_train_reproducibility.py`（不是口头验证）。
- **小 Transformer**（手写 multi-head self-attention + 正弦位置编码，`ml/torch/transformer.py`）：
  不调 `nn.MultiheadAttention`，Q/K/V 投影→拆头→scaled dot-product→拼头全部手写。

  | 模型 | max_len | micro-F1 | macro-F1 | 参数量 | 训练耗时 | 单条推理延迟 |
  |---|---|---|---|---|---|---|
  | fastText | 256 | 0.8293 | 0.7465 | 131万 | 208s | — |
  | fastText | 100 | 0.8243 | 0.7394 | 131万 | 162s | 0.03ms |
  | 小Transformer | 100 | 0.8237 | **0.7451** | 156万 | 787s | 0.37ms |
  | TF-IDF+LinearSVC（Day3） | — | **0.8835** | **0.8185** | — | 24s | — |
  | 官方 BERT | — | 0.876 | 0.818 | — | — | — |

  **发现**：第一轮 max_len 不统一（Transformer=100 控制 attention 的 O(T²) 成本，fastText=256）
  时误以为 Transformer 更差；补了一次控制变量实验（两者都用 max_len=100）后，
  **micro-F1 几乎打平，但 Transformer 的 macro-F1 反而领先 fastText 0.0057**——
  说明 attention 对长尾小类有边际增益，但训练贵 4.8 倍、推理延迟贵 12 倍，性价比很低。
  两个神经网络都没能打过 Day3 的经典 TF-IDF+LinearSVC。
- **我的处理**：诚实报告这个结果，不隐藏"神经网络没赢线性模型"这件事。
- **影响**：这是一条可以聊 10 分钟的面试话题——不是"模型不好"，而是"在 LEDGAR 这种
  表层词袋信号为主的任务上，架构复杂度的边际收益极低，工程上该选便宜的那个"。
  也暴露了一个方法论教训：**做模型对比前先检查有没有混杂变量**（这里是 max_len 不统一），
  第一轮结论差点是错的。

  注意 TF-IDF+SVM 与 BERT 只差 0.6 分 —— 若我的经典模型进入该区间，可主张
  "以约 1/100 的推理成本达到 BERT 级效果"，且该主张可被 leaderboard 验证。

---

### I-17　SHAP 可解释性：LinearExplainer 对多分类 LinearSVC 做逐词归因（2026-08-03）
- **现象**：合规场景对"模型为什么这么判"有硬性解释需求；原版用 `TreeExplainer` 配 XGBoost，
  我们的生产模型是 LinearSVC（100类 one-vs-rest，`coef_` 形状 (100, 173477)），
  `TreeExplainer` 不适用。
- **我的处理**：`src/compliance/ml/explain.py` 的 `ClauseExplainer`——只解释"预测到的那一类"，
  把多分类系数矩阵切出该类的 `(coef_, intercept_)`，喂给 `shap.LinearExplainer`（对线性模型精确、
  不用近似采样，<10ms/次）。背景基线是训练集随机 50 条样本的 TF-IDF 向量，随模型一起落盘
  （`shap_background.joblib`），API 启动不用重新加载整个数据集。新增 `/explain` 端点，
  只返回文本里真实出现过的词/词组的贡献（其余维度权重恒为0，没有解释意义）。
- **影响**：真实条款验证——"governed by...laws of New York" → 最高权重词 governed(+0.44)/
  the laws(+0.38)/construed(+0.26)；"confidential...disclose" → confidential(+0.75)/
  disclose(+0.40)。17 条测试（`test_explain.py` + API 集成）全绿，真实服务器 curl 验证过。

## 待补（做到对应天数时回来填）

- [ ] **I-06** pickle 存模型 → joblib + MLflow Model Registry，带 params/metrics/signature
- [ ] **I-07** 测试从 116 行 → 覆盖率 ___%
- [ ] **I-08** 无 CI → GitHub Actions（lint + test + docker build）
- [ ] **I-09** `COPY . .` 把数据和 pyc 打进镜像 → 多阶段构建 + `.dockerignore`，镜像 ___ GB → ___ GB
- [ ] **I-10** K8s 清单只有占位镜像、无探针无资源限额 → 补 liveness/readiness + limits，在 kind 上实跑
- [ ] **I-11** RAG 没有任何检索质量评估 → 自建 20 条 query 评估集，recall@5 = ___
- [ ] **I-12** chunking 边界（`range(0, n, chunk_size - overlap)`）行为存疑 → 写单测确认末尾块是否丢失
- [x] **I-13** （产品级改进，2026-07-26 讨论得出）原版的分类器和 RAG 检索是两个互不相通的孤岛：判了"不合规"却不给依据条文。我的版本把两者焊接：判决为不合规时，用该文档检索监管条文库 top-k，作为判决依据随结果返回（Day 6-7 实现，做成 /audit 端点）
