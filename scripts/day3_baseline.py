#!/usr/bin/env python3
"""
Day 3 下午：建立参照系

在写任何一行 PyTorch 之前，先拿到四个数字。它们是你后面 3 天的坐标轴：

    ① 随机猜        约 0.01    （1/100）
    ② 多数类        ?          跑出来才知道
    ③ LogisticReg   ?          线性模型能做到哪
    ④ LinearSVC     目标 0.870 ← LexGLUE 官方报的 TF-IDF+SVM

如果 ④ 复现不出 0.87 附近，**说明你的数据管线或指标有问题，不是模型问题**。
先修管线，别急着往下走 —— 带着一个坏管线去手搓神经网络，你会调三天调不动，
而且永远不知道问题出在哪。

跑完把结果贴进 notes/day03_metrics.md 和 README 的对标表。

    python scripts/day3_baseline.py            # 全跑（LinearSVC 约 2-5 分钟）
    python scripts/day3_baseline.py --fast     # 只用 10% 训练数据，快速验证管线
"""

from __future__ import annotations

import argparse
import time

import numpy as np

from compliance.ingestion.datasets import PUBLISHED_BASELINES, load_ledgar
from compliance.ml.metrics import evaluate, worst_classes


def fit_predict_majority(Xtr_text, ytr, Xte_text) -> np.ndarray:
    """基线 ②：不看文本，一律预测训练集里最多的那个类。

    TODO(Day 3): 一行搞定。np.bincount(ytr).argmax()，然后 np.full。
    任何模型跑不赢它 = 白干。
    """
    raise NotImplementedError


def fit_predict_linear(Xtr_text, ytr, Xte_text, kind: str) -> np.ndarray:
    """基线 ③④：TF-IDF + 线性分类器。

    kind: "logreg" | "svc"

    TODO(Day 3):
      用 sklearn.pipeline.make_pipeline 串 TfidfVectorizer + 分类器。

      TfidfVectorizer 的参数决定你能不能摸到 0.87，这几个最关键：
        · ngram_range   —— 只用 unigram 还是加 bigram？合同条款的
                           "governing law" 是个词组，拆开信息就没了
        · min_df        —— 出现少于几次的词直接扔掉（控制维度）
        · sublinear_tf  —— 用 1+log(tf) 代替原始词频。长文本任务几乎总是该开
        · lowercase / stop_words —— 法律文本里 "shall" 是停用词吗？想清楚再删

      分类器：
        logreg → LogisticRegression(max_iter=1000)
        svc    → LinearSVC(C=?)    ← C 值自己在 validation 上调，别在 test 上调

    ⚠️ 纪律：**test 集只在最后碰一次**。所有调参用 validation。
       在 test 上调参 = 你自己制造了一次数据泄漏，跟 I-01 是同一种错误。
    """
    raise NotImplementedError


def report(name: str, y_true, y_pred, n_classes: int, elapsed: float, label_names) -> None:
    m = evaluate(y_true, y_pred, n_classes)
    print(f"\n{'─' * 62}")
    print(f"{name}   ({elapsed:.1f}s)")
    print(f"  micro-F1 (= accuracy)  {m.micro_f1:.4f}")
    print(f"  macro-F1               {m.macro_f1:.4f}")
    print(f"  macro-P / macro-R      {m.macro_precision:.4f} / {m.macro_recall:.4f}")

    ref = PUBLISHED_BASELINES["TFIDF+SVM"]
    print(f"  vs LexGLUE TFIDF+SVM   micro {m.micro_f1 - ref['micro_f1']:+.4f}   "
          f"macro {m.macro_f1 - ref['macro_f1']:+.4f}")

    worst = worst_classes(m, k=5)
    print("  最差的 5 个类：")
    for cid, f1, sup in worst:
        print(f"    {label_names[cid]:<32} F1={f1:.3f}  n={sup}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true", help="只用 10% 训练数据")
    args = ap.parse_args()

    data = load_ledgar()
    tr, va = data.train, data.validation
    if args.fast:
        tr = tr.sample(frac=0.1, random_state=42)
        print(f"[--fast] 训练集降到 {len(tr)} 行")

    Xtr, ytr = tr.text.to_numpy(), tr.label.to_numpy()
    Xva, yva = va.text.to_numpy(), va.label.to_numpy()
    n = data.n_classes

    print(f"train={len(Xtr)}  validation={len(Xva)}  classes={n}")
    print(f"随机猜基线 accuracy ≈ {1 / n:.4f}")

    for name, fn in [
        ("② 多数类", lambda: fit_predict_majority(Xtr, ytr, Xva)),
        ("③ TF-IDF + LogisticRegression", lambda: fit_predict_linear(Xtr, ytr, Xva, "logreg")),
        ("④ TF-IDF + LinearSVC", lambda: fit_predict_linear(Xtr, ytr, Xva, "svc")),
    ]:
        t0 = time.time()
        try:
            pred = fn()
        except NotImplementedError:
            print(f"\n⬜ {name}: 还没实现")
            continue
        report(name, yva, pred, n, time.time() - t0, data.label_names)

    print(f"""
{'═' * 62}
拿到数字之后，回答三个问题（写进 notes/day03_metrics.md）：

  1. LinearSVC 的 micro-F1 离 0.870 有多远？差超过 0.02 就先查管线，
     别往下走。（常见原因：ngram_range 只有 unigram、min_df 设太大、
     或者你用了 validation 之外的数据调参。）

  2. micro 和 macro 差了多少？这个差值就是"长尾类有多难"的量化。
     BERT 在 LEDGAR 上差 5.8 分，你的呢？

  3. 最差的 5 个类，是样本太少，还是语义本身就重叠？
     （去 label_names 里看看它们是什么 —— "Terms" 和 "Definitions"
       这种，人类标注员都未必分得清。）

第 3 题的答案会直接决定你手搓 PyTorch 时该往哪使劲。
{'═' * 62}""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
