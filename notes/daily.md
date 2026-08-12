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

## Day 补充 — 2026-08-06（LLM 生成层，补齐 RAG 最后一环）
1. 能。/audit止步于检索（分类+guardrails+原始条款摘录）→ 新增独立/analyze端点：分类+guardrails+RAG检索 + LLM（OpenAI gpt-4o-mini）把检索结果组织成带来源的分析。/audit和/analyze职责分离，前者免费确定性，后者才花LLM调用的钱。
2. 原版没做的：原版架构图画了"RAG→LLM"这一环但我们之前一直没接；system prompt明确限定"只能基于提供的条款回答、必须声明这是话题分类不是合规判定"；LLM生成器懒加载，没配key不拖垮整个API，只在真正调/analyze时503。
3. 收获：真实调用验证——模型不仅正确引用了3条来源做对比，还主动加上了"无法从这些信息得出合规判定"的限定，system prompt里要的边界被忠实执行了。这比"能跑通"更重要——证明了prompt设计本身在起作用。11条新测试+全项目86/86通过。

安全教训：IDE的"文件已修改"系统通知会把.env明文差异直接推进对话上下文——即使按最佳实践把key放进.env而不是聊天里贴，这条自动通知还是让key进了对话记录。测完之后要提醒去源头轮换key。

## Day 补充2 — 2026-08-06（Privacy Hashing，补齐Day0架构图最后一格）
1. 能。Day0架构图的Privacy Hashing原版从没实现，LEDGAR也没有author_id这种真实敏感字段——真正该哈希的是我们自己造的doc_id（一直原样透出LEDGAR原始行号，等于把数据集内部结构泄露给外部）。hash_id()（SHA256+salt，截断16位hex）只在API边界（_retrieve()）调用，内部Chunk仍存原始id方便调试。
2. 原版没做的：原设想是"哈希敏感字段"，我们判断出真正该保护的是"内部标识符不要泄露数据集结构"这个不同但相关的问题，没有生搬硬套原设想。
3. 收获：哈希只做在系统边界、不做在内部存储——这个设计取舍本身就是面试话题。5条测试+全项目91/91通过，真实curl验证过（doc_id从"2735"变成"521ae0e2ee76b5f1"，检索内容不受影响）。

## Day 11-13 — 2026-08-06（MLOps：Docker/compose/监控/Registry/CI/K8s）
1. 能。docker/Dockerfile（builder装依赖→runtime只拷贝venv+代码，模型权重不打进镜像走挂载）→ docker-compose.yml（api+ui+mlflow三服务内网互通）→ compliance/monitoring/（结构化日志+Prometheus三类指标）→ compliance/registry/mlflow_registry.py（注册+加载）→ CI（先发现现有配置已经装不全依赖，修复）→ k8s/（kind集群+hostPath挂载模型+探针+资源限额+HPA）。六块怎么接都能画出来：镜像只装代码，模型权重独立于代码版本演进，这条线贯穿docker挂载卷和k8s hostPath两处。
2. 原版没做的：真实数字对比而不是空谈"瘦身"——单阶段+全部extras是7.04GB，多阶段+CPU-only torch+瘦身extras是0.54GB，13倍；发现PyPI默认torch会带一整套用不上的GPU依赖，这个坑很容易被忽略；CI其实一直是坏的（装不全依赖+16个lint错误），顺手修掉而不是绕过；HPA不只是声明YAML，装了metrics-server+kind专用补丁让它显示真实CPU%而不是`<unknown>`。
3. 下一步：I-11 RAG 20条查询评估集（需要我自己的领域判断，之前一直搁置）；Day 14收尾——README架构图+一条命令启动+评估结果表。

踩的坑：macOS ControlCenter占了5000端口（mlflow改映射5001）；本机之前跑的streamlit进程占了8501（改映射8502，没有杀掉别人的进程）；MLflow Model Registry第一次配置`default-artifact-root`给了容器内本地路径，客户端在宿主机上直接报`OSError: Read-only file system`——要用`mlflow-artifacts:`这个特殊scheme走tracking server代理，而不是让客户端直连服务器容器的文件系统。

全项目测试：91 passed，覆盖率80%。

## Day 14前置 — 2026-08-08（I-11 RAG检索质量评估）
1. 能。sample_eval_candidates.py（按类别分层抽样给候选）→ 自己挑20条、复述成人话查询而不是抄原文→ eval_retrieval.py算recall@5+MRR。整条链路怎么接都能画：doc_id就是LEDGAR validation集reset_index后的行号，索引里的chunk doc_id和这个直接对得上，不用反查。
2. 原版没做的：原版根本没有检索质量评估这一步。我们不但做了，还发现"精确doc_id"这个评估方法本身对LEDGAR这种重复boilerplate很多的数据集偏严格，加了"同类别即算命中"的第二指标，两个数字一起看才是完整故事。
3. 收获：45%（精确）vs 80%（同类别）——但不能止步于此就下结论，得把剩下20%"连同类别都没中"的也逐条查证据。查完发现全部指向LEDGAR自己的100类标签体系有重叠/不一致（Indemnity/Indemnifications、Enforcements/Severability是同一概念拆两类；Organizations查询命中的Authorizations其实内容上更贴切；最离谱一条是期望条款本身被LEDGAR标错了类别，检索模型是对的）。这是这个项目目前最好的一条"诊断能力"面试故事：指标不好看，先怀疑评估方法，但也不能为了让自己心安就笼统归因——每一条miss都要有具体证据，不是猜的。

全项目测试：91 passed，覆盖率80%。

## Day 14前置2 — 2026-08-08（试换embedding模型，顺手挖出一个真实segfault）
1. 能。想验证recall@5低是不是MiniLM模型能力不够，换all-mpnet-base-v2对比——中途把device从"自动选择"改成显式"cpu"，pytest直接段错误崩溃，不是报错是整个进程被杀。一路排查：先去掉管道拿到真实退出码139(SIGSEGV)，缩小到test_api.py，栈帧显示崩在torch的layer_norm CPU内核——是faiss和torch各自的OpenMP线程池在同一进程里抢线程，MPS路径下这个问题被"自动选中GPU"意外掩盖了。
2. 原版没做的：第一次猜的修法(只压faiss线程)验证后发现没用，还是崩，逼着往下查才发现torch自己的CPU并行内核也要压——没有停在"看起来修好了"就走，一路验证到真的稳定通过。最后用`faiss.omp_set_num_threads(1)`+`torch.set_num_threads(1)`而不是图省事的全局环境变量，不连累sklearn/SHAP。
3. 收获：真正的实验结果——mpnet和MiniLM的recall@5(精确/同类别)完全一样(45%/80%)，命中的还是同样那9条查询，只有MRR从0.237涨到0.325。结论：这次瓶颈是数据层面的(语料重复+标签体系重叠)，不是模型能力不够，换15倍建索引时间的大模型基本没用在刀刃上。"实测验证后决定不换模型"本身就是工程判断的证据，不是偷懒。

全项目测试：91 passed，覆盖率80%。

## Day 14前置3 — 2026-08-08（主动查bug，找到/analyze的guardrails没真拦）
1. 能。/analyze算出guardrails_passed=False之后代码继续往下走，照样调用付费LLM——这个字段只是摆设，不影响行为。更严重的是真正拼进LLM prompt的是question字段，但guardrails.enforce()从头到尾只查过text，question完全免检。
2. 原版没做的：这是主动代码审查挖出来的，不是被动测出来的。之前的测试只测了/audit（纯报告端点，没有下游动作，这么写没问题），没人测过/analyze这条真正有后果的路径——测试覆盖的盲区正好对应bug藏身的地方。修复后加了2条测试，用FakeGenerator记调用次数来证明"真的没调用"，不是只看响应字段说了什么。
3. 收获：真实容器上三种场景都curl验证过——text违规拦截、question违规拦截(之前的漏洞)、都干净时正常走真实LLM不受影响。这提醒了一个通用教训：**一个检查如果算出了结果但没有代码依赖这个结果做分支判断，这个检查就是摆设**——review的时候要主动搜"这个bool值之后被谁用了"，而不是看到有检查就默认它在生效。

全项目测试：93 passed，覆盖率77%（mlflow_registry.py 没测试覆盖——只有真起 tracking server 才能测，本地跑的时候没连，先记一笔）。

## Day 14前置4 — 2026-08-08（Reranking，顺手挖到比segfault更隐蔽的bug）
1. 能。DocumentIndex.search()加rerank/candidate_k参数——FAISS粗召回top-20，cross-encoder重新打分排序取top-5。eval_retrieval.py加--rerank复用同一套评估集直接对比。
2. 原版没做的：第一次跑--rerank，结果跟不重排逐条一模一样——正常情况下20条查询不可能巧合到排序完全不变，起了疑心去查，发现cross-encoder在这台Mac的CPU上返回的分数全是nan。不报错不崩溃，排序看起来正常跑完，实际毫无意义——比segfault更危险，崩溃会被立刻发现，NaN是静默腐败。换MPS跑同一个模型就正常，加了显式NaN校验。
3. 收获：两点。第一，没有停在"本地能跑就行"——猜测生产环境的Docker/K8s全是CPU大概率也会中招，但真的进容器里跑了一遍验证，结果发现torch在Linux CPU上是正常的，这个bug是Apple Silicon那条CPU路径特有的，猜测是错的，靠实测才知道。第二，真实效果：recall@5(同类别)80%→85%，MRR 0.237→0.379，是三次实验里提升最大的一次，比换embedding模型还好——回头看，猜哪个方向有效和实际测出来的排名不完全一致（一开始以为换模型更有希望），这也是坚持"每个方案都要实测"的价值所在。

全项目测试：93 passed，覆盖率77%。

## Day 14前置5 — 2026-08-08（reranking+SHAP接进/audit和/analyze）
1. 能。_retrieve()默认rerank=True，接住NaN报错降级为不重排；AuditRequest/AnalyzeRequest加explain_top_k，响应加contributions，一次调用拿到分类+guardrails+检索+归因，不用再为归因单独调/explain。reranker挪进lifespan跟分类器一起提前加载+冒烟检索，/health加rerank_ok字段。
2. 原版没做的：库层（search()对NaN直接抛错）和应用层（_retrieve()接住错误优雅降级）分工清楚，不是一股脑try/except糊住；reranker启动时就冒烟测试，不等用户第一次请求才发现问题。
3. 收获：真实容器验证过——/audit的supporting_clauses确实换成了重排后的结果（第二条内容变了），contributions权重符合预期，/health显示rerank_ok:true。这次没有新发现的bug，纯粹是把已经验证过收益的两个功能（I-24前置的SHAP、I-25的reranking）真正接进用户会调用的路径——之前测试和评估脚本测出来的结论，不接进生产端点就只是纸面结论。

全项目测试：94 passed。

## Day 14前置6 — 2026-08-08（Prometheus其实没部署，用户主动发现的）
1. 能。docker/prometheus.yml抓取配置+docker-compose.yml加prometheus服务，target指向compose网络里的api:8000。
2. 原版没做的：这次不是我先查出来的，是用户直接问"我们普罗米修斯是不是没部署"——查了才发现确实只做了一半，/metrics端点是真的，但从来没有server去抓取存储，之前的"验证"全是手动curl看数据在不在，不是Prometheus真的在监控。
3. 收获：暴露指标和真正在监控是两回事，中间少了个消费者组件。真实验证：/api/v1/targets显示health:up，http_requests_total查出来的计数(35次health、4次audit、2次analyze)跟实际发出的请求次数完全对得上。这次提醒了一个更大的教训：手动curl这种验证方式看着"真实"，其实会掩盖"没有持续运行的组件在消费这些数据"这种缺口，得靠别人换个角度问一句才发现。

全项目测试：94 passed（本次改动是纯 infra，src/ 没变）。
