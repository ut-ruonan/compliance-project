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
