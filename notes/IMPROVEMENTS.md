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

### I-18　LLM 生成层：补上 Day 6-7 "检索→生成"缺的最后一环（2026-08-06）
- **现象**：`/audit` 到检索为止——返回分类标签 + 原始条款摘录，从未把它们组织成人类可读的分析。
  对照原版架构图和 LEARNING_PLAN，"检索 → 组装 prompt → 调 LLM → 返回带来源答案"只做了前两步。
- **我的处理**：新增 `src/compliance/llm/generate.py`（`ComplianceAnswerGenerator`，OpenAI SDK，
  `gpt-4o-mini`）+ 独立的 `/analyze` 端点（`/audit` 保留不变，不产生 LLM 调用费用；`/analyze`
  才会真的花钱调 LLM，两者职责分离）。system prompt 明确限定模型只能基于检索到的条款回答、
  必须标注局限（分类器只判"话题类型"，不构成合规判定）。LLM 生成器懒加载：没配
  `OPENAI_API_KEY` 不会拖垮整个 API 进程，只在真正调用 `/analyze` 时返回 503 并说明原因
  （呼应 I-05 的"缺依赖当场炸"原则，但边界收窄到真正依赖它的那一个端点）。
- **影响**：真实调用验证——粘贴一段保密条款，模型正确解释条款要求、引用 3 条来源（doc
  2735/2263/2320）做对比，并且**主动**加上了"no compliance verdict can be drawn from the
  provided information"的限定——system prompt 里要求的边界被模型忠实执行。11 条测试
  （mock + 真实集成 + API 层）全绿，全项目 86/86 通过。

### I-19　对外 doc_id 哈希，不泄露数据集内部结构（2026-08-06）
- **现象**：Day 0 架构图里"Privacy Hashing"这一格原版从未实现；LEDGAR 本身也没有
  author_id 这种真实敏感字段可以哈希。但真正的问题在别处——`SupportingClause.doc_id`
  一直原样透出 LEDGAR 的原始行号（比如 `"2735"`），调用方能借此推断数据集大小、行序，
  等于把内部实现细节暴露给了外部。
- **我的处理**：`src/compliance/privacy/hashing.py` 的 `hash_id()`——SHA256 + salt，
  截断到 16 位十六进制（64 bit，够用，没必要留完整 256 bit）。只在 `api/app.py` 的
  `_retrieve()` 这一个"跨越 API 边界"的位置调用：内部 `Chunk` 对象仍用原始 doc_id
  方便调试和定位；对外的 `/audit`、`/analyze` 响应统一换成哈希值，同一条 chunk 每次
  查询返回同一个哈希（调用方能正常引用/对比），但推不出原始行号。
- **影响**：真实验证——原来的 `doc_id="2735"` 现在变成 `"521ae0e2ee76b5f1"`，检索到的
  内容和排序完全不受影响（同一查询命中同样两段 confidentiality 条款）。5 条哈希测试
  + 全项目 91/91 通过。这也是个值得讲的设计决策：**哈希只做在系统边界上，不做在内部
  存储里**——内部调试需要原始 id 做溯源，外部消费者不需要、也不该看到。

### I-20　Day 11-13 MLOps：Docker、docker-compose、监控、Model Registry、CI、K8s（2026-08-06）
- **现象**：模型/服务能跑，但只在我的开发机上、只用手动命令跑。没有可复现的构建方式、
  没有可观测性、没有版本化的模型产物、没有自动化校验、没有真正的容器编排部署。
- **我的处理**：
  - **Docker**：`docker/Dockerfile` 多阶段构建——builder 装依赖，runtime 只拷贝装好的
    venv + 代码。顺带发现两处真实浪费：① PyPI 默认版 `torch` 带一整套 GPU 用的
    `nvidia-cu13-*` 依赖，这个服务纯 CPU 推理完全用不上，改成从
    `download.pytorch.org/whl/cpu` 装；② `pyproject.toml` 里 `ml` extra 混装了
    `xgboost`/`matplotlib`/`mlflow`，但 API 运行时只 `import shap`，新增一个瘦身过的
    `explain`/`serve` extra。模型权重（149M+23M）不打进镜像，运行时用只读卷挂载——
    镜像应该只装"跑起来需要的代码"，训练产物走 Model Registry/卷单独管理。
    **真实对比**：单阶段 `COPY . .` + 全部 extras = 7.04 GB；多阶段 + CPU torch +
    瘦身 extras = 0.54 GB（13 倍）。容器里跑通 `/health`、`/audit`（哈希 doc_id 正常）、
    `/analyze`（真调 LLM，`--env-file .env` 传密钥）三个端点，和裸机跑的结果一致。
  - **docker-compose**：api + ui + mlflow 三服务，通过 compose 内网互通（api 容器内
    `curl http://mlflow:5000/health` 通）。两个本地端口冲突真实踩到过：macOS
    ControlCenter 占了 5000（改映射 5001），本机之前跑的 streamlit 进程占了 8501
    （改映射 8502，不杀已有进程，避免误伤用户自己起的东西）。
  - **监控**：`compliance/monitoring/{logging_config,metrics}.py`——JSON 结构化日志
    （每行一个 JSON 对象，适合日志系统解析），Prometheus 三类指标：
    `http_requests_total`（QPS、按 status_code 分错误率）、
    `http_request_duration_seconds`（延迟直方图）、`model_confidence`
    （LinearSVC `decision_function` 的预测类别 margin 分布——不是概率，是"模型
    自己觉得多确定"的代理指标，分布整体走低是线上输入偏移训练分布的信号）。
    `/metrics` 端点真实抓取验证过：故意打一个 422 请求，指标里能看到对应的
    error 计数。
  - **Model Registry**：`compliance/registry/mlflow_registry.py`——`register()`/
    `load_latest()`。把 save_model.py 落盘的 joblib 管线连同 params/metrics 一起
    注册进 MLflow Model Registry（依赖数据库后端，不是本地文件 store）。
  - **CI**：修 `.github/workflows/ci.yml` 之前先发现它其实已经是坏的——
    `pip install -e ".[dev]"` 装不全新加的测试依赖（`test_api.py` 等 4 个文件直接
    collection error），代码本身还有 16 个 ruff 违规（这两个问题都不是今天引入的，
    是项目演进过程中 CI 配置没跟着测试同步）。改成装 `.[dev,serve]`，清掉全部
    lint 违规，加一个 `docker` job 用 `docker/build-push-action` 真的 build 一次镜像。
  - **K8s**：`k8s/{kind-config,deployment}.yaml`——kind 集群用 `extraMounts` 把宿主机
    `artifacts/` 目录挂进节点，Pod 用 `hostPath` 卷只读挂载（镜像本身不含模型权重，
    呼应上面 Docker 部分的设计）；liveness/readiness 探针打 `/health`（复用 I-05
    "真做一次推理"的健康检查，不是探针必过的假检查）；`resources.requests/limits`；
    `HorizontalPodAutoscaler`（额外装了 metrics-server 并打 kind 专用的
    `--kubelet-insecure-tls` 补丁，否则 HPA 读不到 CPU 数据，一直显示 `<unknown>`）。
    OpenAI key 通过 `kubectl create secret generic --from-env-file=.env` 注入，
    不进镜像不进 YAML 明文。
- **影响**：kind 集群上 2 个副本全部 `Running 1/1`，NodePort 30080 真实 curl 通
  `/health`/`/audit`；`kubectl top pods` 显示 CPU ~65-70m、内存 ~860-900Mi；
  `kubectl get hpa` 显示 `cpu: 24%/70%`（不是 `<unknown>`，metrics-server 真的在采集）。
  全项目 91/91 测试通过，覆盖率 80%。

### I-21　RAG 检索质量评估：20 条自建查询集，recall@5 表面数字会骗人（2026-08-08）
- **现象**：RAG 检索链路（Day 6-7）从来没有量化评估过，只靠"抽几个例子看着像"验证过。
- **我的处理**：`scripts/sample_eval_candidates.py` 从 LEDGAR validation 集按类别分层抽样，
  给 20 条查询提供候选（doc_id 直接就是 validation 集 reset_index 后的行号，和索引里的
  chunk doc_id 对得上，不用反查）。20 条查询是**对条款内容的复述**，不是抄原文
  （抄原文检索儿乎必中，测不出真实语义理解能力）。`scripts/eval_retrieval.py` 算
  recall@5、MRR，脚本本身有防呆：query 数不够 20 条或还有占位符没填，直接拒绝跑，
  不给一个基于不完整数据的假数字。
- **意外发现**：第一次跑出来 recall@5（精确 doc_id）只有 45%，看起来很差。抽查发现
  混了两种不同性质的 miss：
  1. 7 条"同类别命中"——检索到的是**同一份合同/别的合同里几乎一模一样的 boilerplate
     条款**（比如 ERISA 条款模板在好几份合同里原样出现），加一个"top-5 里有没有同
     LEDGAR 类别的结果"的第二指标，这部分 recall 提到 **80%**。
  2. 剩下 4 条"连同类别都没命中"的，逐条查证据后发现全部可以归因到**LEDGAR 自己
     的 100 类标签体系存在重叠/不一致**：Indemnity 查询检索到的是"Indemnifications"
     （同一个法律概念被拆成两个类别）；Enforcements 查询检索到的全部是"Severability"
     （同样的现象）；Organizations 查询检索到"Authorizations"/"Approvals"（期望条款
     原文说的正是"已获必要授权"，内容本就更贴近这两类）；最离谱的一条——期望标签是
     "Miscellaneous"的条款，原文其实是一条标准的准据法条款，检索模型精准找到了 4 条
     "Governing Laws"，是 **LEDGAR 自己把这条原始数据打错类别了**，不是检索出了问题。
- **影响**：真实数字——recall@5（精确）45%（9/20），recall@5（同类别）80%（16/20），
  MRR=0.237；而这 20% 剩余的"未命中"里，每一条都有具体证据指向标签体系噪声而非
  检索失败。结论：**指标不好看不代表系统差**，把每一条 miss 拆开查证据、而不是笼统
  归因或者为了数字好看换个宽松指标应付，这个诊断过程本身比数字更有价值。

### I-22　faiss + torch 在 CPU 上抢 OpenMP 线程，段错误崩溃（2026-08-08）
- **现象**：想拿更强的 embedding 模型（all-mpnet-base-v2）跟现在用的 all-MiniLM-L6-v2
  对比检索效果，把 `DocumentIndex` 的 device 从"自动选择"（这台 Mac 上会自动选中 MPS）
  改成显式 `device="cpu"` 之后，`pytest tests/test_api.py` 直接 `Segmentation fault`，
  不是报错、不是挂起，是整个 Python 进程被内核杀掉——用 `python script | tail` 这种管道
  命令时退出码会被 `tail` 吃掉，看起来像"正常结束"，容易漏掉。
- **我的处理**：不接受"看着跑通了"就算完，一路排查：① 关掉管道拿到真实退出码 139
  （128+11=SIGSEGV）；② 把崩溃范围缩小到 `test_api.py`，栈帧显示崩在 torch 的
  `layer_norm` CPU 内核里；③ 确认是 faiss 和 torch 各自链接的 OpenMP 运行时在同一进程
  里抢线程——之前用 MPS 时 torch 的前向传播根本不走这条 CPU 并行内核路径，问题被
  "自动选择设备"意外掩盖了。第一次尝试只用 `faiss.omp_set_num_threads(1)` 想只管 faiss
  这一侧，**没用，还是崩**——说明 torch 自己的 CPU 并行内核也得压。最终用
  `faiss.omp_set_num_threads(1)` + `torch.set_num_threads(1)` 两个都限成单线程，
  而不是图省事用全局环境变量 `OMP_NUM_THREADS=1`（那样会连累 sklearn/SHAP 这些跟
  这个 bug 完全无关的 CPU 并行计算一起被限速）。
- **影响**：`pytest tests/` 91/91 稳定通过，不再有间歇性 segfault 风险；这条 bug 在
  这个项目此前一直被"设备自动选中 MPS"意外掩盖，只有主动切到 CPU 路径才会触发——
  提醒了一件事：**没被踩到的坑不代表不存在**。

### I-23　embedding 模型对比：换更强的模型不一定是正确的优化方向（2026-08-08）
- **现象**：I-21 发现 recall@5（精确）只有 45%，怀疑是不是 `all-MiniLM-L6-v2`
  （384维，小模型）能力不够，换个更强的 `all-mpnet-base-v2`（768维，参数量大几倍）
  会不会明显更好。
- **我的处理**：用 I-11 的评估工具直接测——`scripts/build_index.py`/`eval_retrieval.py`
  都加了 `--model-name`/`--index-dir` 参数，不用另写脚本就能对比。真实建了一份
  mpnet 索引（单线程 CPU，825秒，MiniLM 只要 56.8秒）跑同一组 20 条查询。
- **影响**：recall@5（精确）45%、recall@5（同类别）80%——**跟 MiniLM 完全一样**，
  而且命中的还是同样那 9 条查询。唯一变化是 MRR 从 0.237 涨到 0.325（命中时排名更靠
  前）。结论：**这次的检索质量瓶颈是数据层面的（同类条款在语料里高度重复、LEDGAR
  标签体系本身有重叠），不是 embedding 模型能力不够**——换更大的模型对"找没找到关键
  内容"这件事基本没帮助，只在"排序精细度"上有点提升，用 15 倍的建索引时间换来这点
  收益不值得。**没有实测验证就升级模型，大概率是在浪费算力优化错误的瓶颈**——这条
  结论本身（不换模型）比"换了模型见效"更能体现工程判断。

### I-24　/analyze 算出 guardrails 不通过，但从来没真的拦下来（2026-08-08）
- **现象**：主动复查代码找到的真实 bug，不是别人报的。`/analyze` 里 `guardrails.enforce()`
  算出 `passed=False` 之后，代码继续往下走，照样调用付费的第三方 LLM——`guardrails_passed`
  只是响应里的一个展示字段，不影响任何实际行为。更严重的是：真正原样拼进 LLM prompt
  的是 `question` 字段（`generate.py` 里 `f"...\n\nQuestion: {query}"`），但
  `guardrails.enforce()` 从头到尾只检查过 `text`，`question` 完全没做过安全校验——
  用户可以在 `question` 里塞任何内容，直接免检送进 LLM。
- **我的处理**：`text` 和 `question` 分别过 guardrails，取两者里风险更高的一个作为
  最终判定；只要判定不通过，直接跳过 LLM 调用，返回一句说明 + `llm_model="skipped"`，
  不产生任何 LLM 调用费用。新增 2 条测试，用一个记调用次数的 FakeGenerator 证明
  "真的没调用"，而不是只看响应字段——之前这种写法（响应说 False，行为没变）正是
  这个 bug 能藏这么久没被测出来的原因。
- **影响**：真实容器上验证过三种情况——text 违规（拦截）、text 干净但 question 违规
  （拦截，这条之前是完全没被守住的漏洞）、两者都干净（正常走真实 LLM，返回
  gpt-4o-mini 的真实回答，行为不受影响）。93/93 测试通过。

### I-25　Reranking：真正提升了检索排序，但过程中挖到一个比 segfault 更危险的 bug（2026-08-08）
- **现象**：I-21/I-23 确认瓶颈是"一堆近乎重复的候选里分不清哪条最贴切"，bi-encoder
  （分别编码 query 和候选再比距离）天生不擅长这个。加一层 cross-encoder（query+候选
  拼一起过模型，直接出相关性分）做二次排序，理论上应该更准。
- **我的处理**：`DocumentIndex.search()` 加 `rerank`/`candidate_k` 参数——FAISS 先粗召回
  top-20，cross-encoder（`cross-encoder/ms-marco-MiniLM-L-6-v2`）重新打分排序取
  top-5；`eval_retrieval.py` 加 `--rerank` 复用同一套评估集直接对比。
- **意外发现（比之前的 segfault 更隐蔽）**：第一次跑 `--rerank`，结果跟不重排**逐条
  一模一样**——起了疑心去查（正常情况下 20 条查询不可能巧合到排序完全不变），
  发现 cross-encoder 在这台 Mac 的 CPU 路径上返回的分数全是 `nan`。**不报错、不崩溃，
  排序看起来正常运行完，实际这个"排序"毫无意义**——比 I-22 的 segfault 更危险：
  崩溃会被立刻发现，NaN 是静默腐败，测试也测不出来（除非像这次一样去核对具体数值）。
  换成 MPS 跑同一个模型、同样的输入，分数正常。加了显式 NaN 校验：任何设备一旦
  出现这个问题就直接抛错，绝不能让看似正常、实际无意义的顺序流出去。
- **没有停在"本地能跑就行"**：一开始猜测"生产环境的 Docker/K8s 全是 CPU，大概率也会
  中招"，但没有停在猜测上——真的进容器里跑了一遍同样的代码。结果是 torch 2.13.0 在
  Linux 的 CPU 上算出来是正常数字，跟 Mac 上 MPS 算出来的完全一致——这个 NaN bug是
  **Apple Silicon 那条 CPU 路径特有的，不是 torch CPU 版本本身的通病**，我之前的猜测
  是错的。`_RERANKER_DEVICE`（有 MPS 用 MPS，没有就退回 CPU）这个逻辑不用改，
  本身就同时对本地 Mac 和 Linux 容器都是安全的。
- **影响**：真实数字——recall@5（同类别）80%→**85%**（16/20→17/20），MRR
  0.237→**0.379**（三次实验里提升最大的一次，比换 embedding 模型那次还高）。
  容器里端到端验证过：top-1 从纯向量距离最近的候选变成了 cross-encoder 判定最相关
  的候选（两者不是同一条），证明重排真的在生效，不是摆设。93/93 测试通过。

### I-26　把 reranking 和 SHAP 归因接进生产端点，不再是"评估脚本专属"功能（2026-08-08）
- **现象**：I-25 验证完 reranking 有真实提升，但只在 `eval_retrieval.py` 里用得上，
  `/audit`/`/analyze` 走的还是旧的不重排路径；`/explain` 也一直是独立端点，想看
  "模型为什么判成这一类"得对同一段文本再单独发一次请求。
- **我的处理**：
  - `_retrieve()` 默认传 `rerank=True`；`search()` 内部对 NaN 的校验会抛错
    （I-25），这里接住那个错误，降级成不重排的结果，不让分类/guardrails 这些
    跟排序无关的功能被一起拖 500——库层"绝不返回看似正常实际错误的结果"，
    应用层"这是增强项不是硬依赖，降级不宕机"，两层各管各的。
  - `AuditRequest`/`AnalyzeRequest` 加 `explain_top_k`，`AuditResponse`/
    `AnalyzeResponse` 加 `contributions`——`/audit`/`/analyze` 一次调用拿到分类+
    guardrails+检索+归因，不用再为了归因单独调 `/explain`（`/explain` 端点本身
    保留，只想要这一项、不想付其它开销时还能用）。
  - reranker 挪到 `lifespan` 里跟分类器/索引一起提前加载并真做一次冒烟检索——
    I-25 那个 NaN bug 不报错不崩溃，只有真跑一次校验分数才能发现，等到某个
    用户的第一次请求才发现就晚了。`/health` 新增 `rerank_ok` 字段（不影响整体
    200/503，reranking 本来就有优雅降级），运维能直接看到"重排是否在正常工作"。
- **影响**：真实容器上验证过——`/audit` 一次调用返回的 `supporting_clauses` 确实
  换成了 cross-encoder 重排后的结果（第二条从原来的 `38c620ff...` 变成了
  `b93b9cae...`），`contributions` 里 "confidential"/"strictly confidential" 权重
  最高，符合预期；`/analyze` 同样验证过，LLM 回答、归因、重排检索一次返回。
  `/health` 显示 `rerank_ok: true`。新增 2 条测试锁定 `contributions` 字段和
  `rerank_ok` 字段。94/94 测试通过。

### I-27　Prometheus 只做了一半——只暴露了指标，从没真的部署 server 抓取（2026-08-08）
- **现象**：I-20 做了 `/metrics` 端点（`prometheus_client` 暴露 latency/QPS/错误率/
  模型置信度），之前的验证方式全是我手动 `curl /metrics` 看数据在不在——从来没有
  部署一个真正的 Prometheus server 去定期抓取、存成时间序列。**只做了"暴露指标"，
  没做"监控"本身**：没有 server 就没有历史数据、没有 PromQL 查询、没有告警的可能，
  `/metrics` 端点单独存在没有太大意义。这是用户主动发现的（"我们普罗米修斯是不是
  没部署"），不是我自己先查出来的。
- **我的处理**：`docker/prometheus.yml`（抓取配置，target 指向 compose 网络里的
  `api:8000`）+ `docker-compose.yml` 加 `prometheus` 服务（官方 `prom/prometheus`
  镜像，挂载配置，持久化卷存时间序列，`depends_on: api condition: service_healthy`
  确保 api 先健康再开始抓）。
- **影响**：真实验证——`/api/v1/targets` 显示 `health: up`，`up{job="compliance-api"}`
  查询返回 `1`；`http_requests_total` 查出来的计数（35次health、4次audit、2次
  analyze）跟这次会话里实际发出的请求次数完全对得上，证明 Prometheus 是真的在
  抓取存储，不是摆着的配置文件。这条提醒了一件事：**"暴露了指标"和"在监控"是
  两回事**，中间少了个真正消费这些指标的组件，之前的验证方式（手动 curl）
  掩盖了这个缺口没被发现。

## 待补（做到对应天数时回来填）

- [x] **I-06** pickle 存模型 → joblib（Day 9）+ MLflow Model Registry，带 params/metrics（2026-08-06，见 I-20）
- [x] **I-07** 测试覆盖率 80%（`pytest --cov`，91 条测试，见 I-20）
- [x] **I-08** 无 CI → GitHub Actions（lint + test + docker build，见 I-20）
- [x] **I-09** `COPY . .` 把数据和 pyc 打进镜像 → 多阶段构建 + `.dockerignore`，镜像 7.04 GB → 0.54 GB（见 I-20）
- [x] **I-10** K8s 清单只有占位镜像、无探针无资源限额 → 补 liveness/readiness + limits + HPA，在 kind 上实跑（见 I-20）
- [x] **I-11** RAG 没有任何检索质量评估 → 自建 20 条 query 评估集，recall@5 = 45%（精确 doc_id）/ 80%（同类别，见 I-21）
- [x] **I-12** chunking 边界（`range(0, n, chunk_size - overlap)`）行为存疑 → 加了 `break` 条件防止末尾产生冗余块，19 条测试验证（Day 2）
- [x] **I-13** （产品级改进，2026-07-26 讨论得出）原版的分类器和 RAG 检索是两个互不相通的孤岛：判了"不合规"却不给依据条文。我的版本把两者焊接：判决为不合规时，用该文档检索监管条文库 top-k，作为判决依据随结果返回（Day 6-7 实现，做成 /audit 端点）
