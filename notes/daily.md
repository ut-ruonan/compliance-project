# 每日自检

收工前回答三题，每天一节。不许跳过——这是你两周后写简历时唯一的素材来源。

模板：
```
## Day N — YYYY-MM-DD
1. 今天这个模块，不看代码我能画出数据流吗？（能 / 不能，不能就是明天第一件事）
2. 我做了什么原版没做的事？（对应 IMPROVEMENTS 编号）
3. 明天第一件事：
```

---

## Day 1 — 2026-07-26
1. 能。csv(1000 行) → EDA 发现 119 唯一文本 / 107 标签冲突 → 随机切分泄漏 100% vs 分组切分 0% → `make_group_split` 返回带 leakage_rate 诊断的 Split。
2. 原版没做的：算了多数类基线 0.681；量化了泄漏率并做成函数自带的诊断字段；给切分写了 3 个 pytest（含 n_groups 断言）。对应 I-01。
3. 明天第一件事：数据层——文档 chunking（先写测试验证 I-12 的边界 bug）。

今天修过的错，防再犯清单：函数忘写 return（返回 None）；参数收了却写死默认值（group_col）；测试没断言的字段 = 没保护（绿灯 ≠ 正确）。

## Day 2 — 2026-07-26
1. 能。loader.py（profile 体检 + load_raw 契约校验 + assert_usable 门禁）→ chunking.py（步长切块 + 防尾块冗余 + 参数校验拦截静默失败）→ datasets.py（LEDGAR 下载/缓存/行数核对）。三条线怎么接都能画出来。
2. 原版没做的：chunk_size/overlap 非法值会 raise 而不是静默返回空列表或死循环（对照过原版 range(0,n,chunk_size-overlap) 的坑）；数据质量门禁可配置化，且用假数据集做回归测试验证门禁真的拦得住脏数据。
3. 明天第一件事：Day 3 指标层 —— metrics.py 的 confusion_counts()，向量化实现（不能写 for 循环过 6 万行）。

今天的教训：summary() 里 `return` 单独一行、后面的值悬空未被返回——Python 不会自动把跨行的语句接起来；改动阈值默认值（min_rows）让测试通过后，要回头补"为什么选这个数"的推理，不然就是凑数字。

## Day 3（上午）— 2026-08-01
1. 能。confusion_counts（np.bincount：tp=猜对的类别计数，fp=pred_counts-tp，fn=true_counts-tp）→ micro_f1（先加总所有类再算一次，分母恒等于样本数，天然不会 0/0）→ macro_f1（每类分开算 P/R/F1 再平均，需要 np.divide(out=, where=) 防 0/0 和 RuntimeWarning）→ evaluate() 组装成 ClassificationMetrics → worst_classes() 排序取最差的类。
2. 原版没做的：完整手写 micro/macro-F1 并用 sklearn 交叉验证；发现并验证了"micro-F1 恒等于 accuracy"这个数学恒等式的原因；安全除法逻辑抽成 `_per_class_precision_recall_f1()` 复用，没有在 macro_f1 和 evaluate 里各写一遍。
3. 明天/下一步：跑 scripts/day3_baseline.py，实现多数类基线 + TF-IDF/LogisticRegression/LinearSVC。红线：LinearSVC 摸不到 0.870±0.02 就不能进 Day 4 PyTorch。

今天的常见 bug：把独立函数当成方法调用（写成 self.xxx()，但模块级函数没有 self）；变量名手滑用横杠代替下划线（Python 会解析成减法，报语法错误）；把 micro 的"先求和"逻辑复制到 macro 上，忘了 macro 要保持每类数组分开算。

## Day 3（下午）+ Day 4-5 — 2026-08-01
1. 能。day3_baseline.py（多数类→TF-IDF+LogReg→TF-IDF+LinearSVC，红线通过：LinearSVC micro-F1 0.8835 反超官方 0.870）→ ml/torch/{vocab,dataset,model}.py（词表构建、变长序列padding+长度掩码、embedding+掩码均值池化→MLP）→ Day4冒烟测试（1000条过拟合到loss 0.014，验证模型接线对）→ train.py 完整训练工程（AdamW+warmup余弦调度、梯度裁剪、按validation macro-F1做early stopping、checkpoint保存恢复最优版、torch/numpy/python三处seed、MLflow逐epoch记录）。
2. 原版没做的：红线纪律（基线复现不到官方数字就不许往下走）；early stopping 用 macro-F1 不用 loss（loss 低不代表长尾类学得好）；同 seed 复现性写成正式回归测试（tests/test_train_reproducibility.py），而不是口头说说。
3. 下一步：Day 6，手写 multi-head attention 替换池化层，和 fastText、LinearSVC、BERT 官方基线拉一张四方对比表。

结果对比表（validation set）：
| 模型 | micro-F1 | macro-F1 |
|---|---|---|
| 多数类基线 | 0.049 | 0.001 |
| TF-IDF+LogReg | 0.852 | 0.767 |
| TF-IDF+LinearSVC | **0.884** | **0.819** |
| 官方 TF-IDF+SVM | 0.870 | 0.814 |
| 手搓 fastText(PyTorch) | 0.829 | 0.747 |

预期内的结论：手搓模型没赢过经典线性模型——LEDGAR 信号表层，词袋吃得很好；这是分析结论不是失败，面试话题比"准确率0.99"可信。

## Day 6-8 — 2026-08-01（同一天，分层推进：AI写骨架，关键结果一起看）
1. 能。Day6：手写 multi-head self-attention（Q/K/V投影→拆头→scaled dot-product→拼头）+ 正弦位置编码，训练中（max_len从256降到100控制O(T²)成本后可行）。Day7：chunk_dataframe_column实装（LEDGAR无重复问题，不用管I-01那套去重顾虑）→ sentence-transformers+FAISS IndexFlatL2建索引（10505个chunk，56.8s）→ 语义检索验证通过（confidentiality/termination/indemnification查询都命中对应条款）。Day8：guardrails改成规则引擎（YAML配置正则+风险等级，PII检测+脱敏、敏感金融话术检测、按阈值拒绝），12条测试全绿。
2. 原版没做的：训练脚本支持任意模型注入（model_fn参数），加模型不用复制训练循环；attention成本敏感度分析（O(T²)导致max_len要单独调，fastText的均值池化对此不敏感）；guardrails规则从硬编码if/else变成YAML配置+正则，加规则不改代码。
3. 下一步：Day6 Transformer训练结果出来后填四方对比表；Day9-10 FastAPI服务层——这部分按承诺要真实启动服务、发请求验证，不能只看import通过。

全项目测试：65 passed。

## Day 9-10 — 2026-08-01
1. 能。save_model.py（LinearSVC管线+metadata落盘joblib，对应I-06）→ ml/inference.py（加载封装）→ api/schemas.py（Pydantic请求/响应模型）→ api/app.py（lifespan启动时加载模型/guardrails/RAG索引，加载失败当场炸；/health /classify /audit三个端点）→ api/ui.py（Streamlit薄UI，所有逻辑走/audit）。
2. 原版没做的：/audit把分类+guardrails安全检查+RAG支持性条款检索三件事拼成一个端点（对应最初提的I-13产品设想）；用TestClient写了7条API测试（含参数校验422、guardrails拦截敏感话术）；真实启动服务用curl测了全部端点；用户在真实浏览器里操作确认了完整链路（我自己没有chromium-cli/playwright，这一步做不到，如实说明后由用户验证）。
3. 下一步：Day 11-13 MLOps（Docker多阶段构建、docker-compose、CI、监控、模型注册）。

验证记录：用户在浏览器里粘贴"confidentiality"条款 → 分类结果 Confidentiality，风险等级 low 通过，检索到 doc 2735/2263/2320 三条支持性条款——和 curl 测试结果的 doc_id、分数完全一致，证明前后端链路真实打通。

全项目测试：72 passed。

## Day 补充 — 2026-08-03（SHAP 可解释性）
1. 能。多分类 LinearSVC（100类 one-vs-rest，coef_形状100×173477）→ 只解释预测到的那一类，切出该类的(coef_,intercept_)当二分类线性模型 → shap.LinearExplainer + 50条背景样本 → 逐词/词组归因，<10ms。新增 `/explain` API端点。
2. 原版没做的：原版是TreeExplainer配XGBoost，我们的生产模型是线性模型，选了精确、快、无近似采样的LinearExplainer而不是硬凑TreeExplainer；背景样本随模型一起落盘，API启动不用重新加载整个LEDGAR。
3. 收获：真实条款验证归因方向完全合理（governed/laws→Governing Laws；confidential/disclose→Confidentiality），17条测试+真实curl验证全过。

全项目测试：78 passed。
