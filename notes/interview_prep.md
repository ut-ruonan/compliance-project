# 面试准备笔记

原始笔记很跳跃（LLM架构、RAG、MLOps、行为面试混在一起），按主题拆开、逐条补充解释。
标了 `❓` 的地方是我看不懂原始笔记意图的地方，需要你确认。

---

## 1. LLM 模型架构与推理

### 1.1 GPT = decoder-only Transformer，自回归生成

参考 [minGPT](https://github.com/karpathy/minGPT/)（Karpathy 写的教学版，代码量小，适合真读一遍）。

核心流程：

```
输入 token 序列 → token embedding + 位置编码
    → N 层 decoder block（每层：causal self-attention → 残差+LayerNorm → FFN → 残差+LayerNorm）
    → 最后一层输出 → 线性层（通常和输入 embedding 共享权重）→ softmax
    → 词表上的概率分布 → 按某种解码策略选一个 token
    → 把新 token 接到序列末尾，重复
```

**为什么叫 "causal"**：第 i 个位置的输出只能看到 ≤i 位置的输入（用一个上三角 mask 把未来位置的 attention score 设成 -inf，softmax 后就是 0）。这保证了训练时可以并行算所有位置（teacher forcing），推理时天然符合"只能看过去"的生成逻辑。

### 1.2 KV Cache——推理加速的核心技巧

**问题**：自回归生成时，每吐一个新 token，理论上要把"新 token + 之前所有 token"重新过一遍 attention。如果不做任何优化，生成第 n 个 token 要重新计算前 n-1 个 token 的 K、V——序列越长，重复计算越多，总复杂度 O(n²)。

**解法**：K、V 在给定输入下是确定的、不随后续生成变化的（只有 Q 每步都是新的）。所以把每一步算出来的 K、V 缓存住，下一步只需要：
1. 算新 token 自己的 Q、K、V（新 K、V 追加进缓存）
2. 新 token 的 Q 和"缓存里全部 K、V"做 attention

这样每步只需要 O(1) 的新计算量（不是 O(n)），总的生成复杂度从 O(n²) 降到 O(n)。代价是要用显存/内存存这份 KV 缓存，序列越长、层数越多、head 越多，缓存越大——这也是为什么长上下文推理对显存要求高，以及为什么会有 Multi-Query Attention / Grouped-Query Attention 这类"减少 KV 头数"的架构优化（省缓存）。

**如果面试官要求手写代码**：核心是维护一个 `past_key_values`（每层一个 `(K, V)` 元组），每次 forward 只传入新 token，把新算出的 K、V 和缓存 concat 起来再做 attention，然后更新缓存。PyTorch 里可以用一个简化的单层 causal self-attention 类来演示：不带 cache 版本每步重算全部 K、V，带 cache 版本只算新 token 的 K、V 并 concat——面试考察点通常是你能不能清楚写出"concat 在哪一步、attention mask 怎么处理增量输入"，而不是要写一个完整可训练的 GPT。

### 1.3 解码策略（生成 token 时怎么从概率分布里选）

| 策略 | 做法 | 特点 |
|---|---|---|
| Greedy | 每步选概率最大的 token | 确定性，容易重复/枯燥 |
| Temperature | 采样前把 logits 除以 T 再 softmax | T<1 让分布更尖锐（更确定），T>1 更平滑（更随机）；T→0 等价于 greedy |
| Top-k | 只在概率最高的 k 个 token 里重新归一化采样 | 固定候选集大小，简单但不自适应 |
| Top-p（nucleus，笔记里写的 90%） | 只在"累积概率达到 p"的最小 token 集合里采样 | 候选集大小随分布形状自适应——模型很确定时候选少，不确定时候选多，比 top-k 更常用 |
| Beam search | 同时维护 beam width 条候选序列，每步扩展保留得分最高的几条 | 常见于翻译等有明确"最优解"的任务；开放式聊天场景容易生成平淡、重复的文本，且比采样贵 |

### 1.4 生产环境的 LLM 选型考量

- **Price / velocity / quality 三角权衡**：模型越大越准但越贵越慢，选型要看具体场景对哪个维度最敏感。
- **自建 vs 调 API**：自己用 Ollama 这类工具跑开源模型（Qwen、Kimi 等）——好处是成本可控、数据不出内网；代价是要自己管 GPU 资源，模型能力通常落后前沿闭源模型一截。
- **推理时的具体配置项**：上下文长度限制（超了要做截断/分块策略，不是简单粗暴切掉）、temperature、解码方法、最大输出 token 数、system prompt 设计。

### 1.5 Reasoning 和 Grounding（笔记里 AI 追问的两个点）

- **Grounding（落地/接地）**：让模型的输出基于给定的、可验证的事实来源，而不是纯靠参数里记的东西编——RAG 就是最常见的 grounding 手段：先检索真实资料，再让模型"只能基于这些资料回答"。**你在 compliance-project 里做的 `/analyze` 端点就是一个真实的 grounding 案例**：system prompt 明确要求"只能基于提供的分类结果和检索到的条款回答"，而且真实验证过模型会照做（甚至主动加免责声明）——这是一个可以直接拿去面试讲的例子。
- **Reasoning（推理）**：让模型把复杂问题拆解成步骤再回答，常见手法是 chain-of-thought（"一步步想"提示词）、任务分解、self-consistency（多次采样推理路径再投票选多数答案）、工具调用（模型算数学题不准，就让它调计算器/代码执行）。

---

## 2. RAG 基础设施

对应你笔记里的 "Implementation; path; retrieval quality; embedding retrieval; train embedding"。

**标准链路**：
```
文档 → 切块(chunking) → embedding → 向量索引(FAISS等) → 检索(topK) → [可选:rerank] → 组装 context → LLM 生成
```

**检索质量的两个不同维度**（笔记里写的"recall & don't introduce wrong info"其实是两件事）：
1. **检索召回率（recall）**：真正相关的文档有没有被找出来。你们项目里 I-11/I-21 做的 20 条查询评估集、recall@5、MRR 都是在测这个。
2. **生成忠实度（faithfulness/不要编造）**：LLM 拿到检索结果后，回答有没有超出这些资料瞎编。这个不是检索指标能测的，要么靠人工评估，要么靠"让另一个 LLM 当裁判"（LLM-as-judge）去对比回答和检索资料是否一致。

**Embedding retrieval vs Train embedding**：
- Embedding retrieval：用现成的预训练模型（比如你们项目里的 `all-MiniLM-L6-v2`）直接做检索——你们项目做的是这个。
- Train embedding：针对specific领域做 embedding 模型微调，通常用对比学习（contrastive learning），构造 `(query, 正例文档, 负例文档)` 三元组去训练，让同领域的相关文档在向量空间里更贴近——**这个你们项目没做过**，如果面试问到"如果通用 embedding 效果不够怎么办"，微调 embedding 是比"换更大的现成模型"更进一步的答案（你们项目正好验证过"换更大现成模型"效果有限，这个对比本身就是很好的面试素材）。

---

## 3. MLOps 体系

### 3.1 SLA / SLO / SLI 三个概念区分（笔记只写了 SLA/SLO，补一个 SLI）

- **SLI**（Indicator，指标）：实际测量的值，比如"过去5分钟 P99 延迟"。
- **SLO**（Objective，目标）：内部定的目标，比如"P99 延迟 < 200ms"。
- **SLA**（Agreement，协议）：对外承诺的、通常带违约赔偿条款的版本，比如"可用性 99.9%，达不到退费"。
三者关系：先有 SLI（能测到什么），再定 SLO（内部目标该是多少），SLA 通常比 SLO 更宽松（留缓冲）。

### 3.2 监控要覆盖的层面

**Offline（训练侧）**：
- 训练数据新鲜度、健康度（这跟你们项目 I-01 的数据质量门禁是一回事——重复率、标签冲突率这些检查）
- 模型调优/训练任务有没有"卡住"（stuck job 检测）

**Online（服务侧）**：
- 延迟、吞吐、资源占用（你们项目 I-20 的 Prometheus 指标——`http_request_duration_seconds`、QPS、CPU/内存）
- 具体到 embedding/LLM 场景：embedding 计算延迟、OOM（大 batch 或长文本容易触发）

**Quality ops（质量侧）**：
- 数据质量：数据量是否异常、分布是否漂移
- 模型质量：训练/eval 结果要不要"gate"上线（对应你们项目 Day 3 的"红线"纪律——LinearSVC 摸不到官方基准就不能进下一步，本质就是一个 eval gating 的例子）

### 3.3 Serving/logging → dashboard/alert 的链路

结构化日志（每条请求一行 JSON，机器可解析）→ 日志系统聚合 → 关键指标画进 dashboard → 超过阈值触发 alert。你们项目的 `compliance/monitoring/logging_config.py` + Prometheus 指标 + （现在部署了的）Prometheus server，就是这条链路里"日志"和"指标+dashboard雏形"这两段的真实实现，缺的是告警规则（Prometheus Alertmanager 或类似组件）——**这是一个你可以诚实地说"做到了指标采集，告警规则还没配"的边界，比不懂装懂强**。

---

## 4. Project STAR（行为面试）

Situation - Task - Action - Result。你们这个项目里已经攒了好几个可以直接套这个格式的真实案例，不是编的：

**案例 1：静默失败比崩溃更危险的 bug（cross-encoder NaN）**
- S：给 RAG 检索加 cross-encoder 重排，第一次跑评估脚本
- T：验证重排是否真的提升了排序质量
- A：发现重排前后结果逐条一致，没有直接相信"跑通了就是对的"，去查具体数值，发现分数全是 NaN；排查后发现是特定硬件（Apple Silicon）上某个模型的 CPU 路径问题，加了运行时数值校验，出问题时优雅降级而不是返回错误排序
- R：修复后验证 MRR 从 0.237 提升到 0.379；这个校验机制本身也成了防止同类问题的通用护栏

**案例 2：检查算出结果但没接入实际逻辑（guardrails bug）**
- S：主动代码审查（不是被报告的）
- T：确认安全检查是否真的在拦截风险内容
- A：发现 `guardrails_passed=False` 只是响应里的展示字段，没有任何代码分支依赖它去拦截 LLM 调用；同时发现真正拼进 LLM prompt 的字段完全没做过安全检查
- R：修复后用一个"记录调用次数"的 mock 验证"真的没调用"而不是只看响应字段，新增测试锁定行为

**案例 3：表面指标差，深挖后发现是方法论问题（recall@5 45%）**
- S：RAG 检索评估出来 recall@5 只有 45%，看起来很差
- T：判断这是系统真的检索能力不行，还是评估方法本身有问题
- A：逐条排查 miss 的案例，发现相当一部分是数据集本身近似重复内容 + 标签体系重叠导致的"假阴性"，不是系统真的没找到相关内容
- R：加了一个"同类别命中"辅助指标澄清真相（85%），同时诚实拒绝了把这个当借口去合并可能站不住脚的"同义类别"

要不要我帮你把这几条润色成更适合面试现场脱口而出的版本（控制在1-2分钟讲完的长度）？

---

## ❓ 需要你确认的地方

1. **"YT mock"**——不确定指什么，是"下一轮面试"的简称，还是具体某个平台/公司的 mock 面试？
2. **"OLLMama"**——我理解成 Ollama（本地跑开源 LLM 的工具），如果不是这个请告诉我实际指什么。
3. **"LLM Agent -> ML Ops"**这条笔记比较简略，是想说"LLM Agent 系统的运维关注点"这个话题，还是别的意思？要不要单独展开？
4. 想不想让我针对"KV cache 手写代码"这条，直接出一道你可以拿来练习的具体编程题（PyTorch，不含答案，你先自己写，写完我们对答案）？
