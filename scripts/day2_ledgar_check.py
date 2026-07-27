#!/usr/bin/env python3
"""
Day 2 第二课：给真实数据做体检

============================= 先猜后跑 =============================
运行前，先把你的猜测写进 notes/day02_ledgar.md：

  Q1. LEDGAR train 的重复文本率是多少？   我猜 ____%
  Q2. 有多少条文本标签自相矛盾？          我猜 ____ 条
  Q3. 官方 split 之间会不会泄漏？         我猜 会 / 不会
  Q4. 100 类里最大类占多少？最小类呢？    我猜 ____% / ____%
  Q5. LEDGAR 能通过你自己定的 5% 门禁吗？ 我猜 能 / 不能

猜完再运行。**猜错的地方才是你真正学到的地方。**
====================================================================

这一课的意义：你昨天在假数据上定了 max_duplicate_rate=5%。
那个数是拍脑袋定的。今天用真实数据检验它 ——
如果连公开基准数据集都过不了你的门禁，那门禁定错了，不是数据错了。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd

CACHE = Path(__file__).resolve().parent.parent / "data" / "raw" / "ledgar"


def load():
    if not (CACHE / "train.parquet").exists():
        raise SystemExit(f"❌ 找不到 {CACHE}，先跑 `make ledgar`")
    splits = {s: pd.read_parquet(CACHE / f"{s}.parquet") for s in ("train", "validation", "test")}
    names = json.loads((CACHE / "label_names.json").read_text())
    return splits, names


def main() -> int:
    splits, names = load()
    tr, va, te = splits["train"], splits["validation"], splits["test"]

    print("=" * 68)
    print(f"LEDGAR  |  {len(tr)}/{len(va)}/{len(te)}  |  {len(names)} 类")
    print("=" * 68)

    # ── Q1 / Q2：每个 split 内部的重复与标签冲突 ──────────────
    print("\n【split 内部体检】")
    print(f"{'split':<12}{'rows':>8}{'unique':>9}{'dup_rate':>11}{'冲突文本数':>12}")
    for name, df in splits.items():
        u = df.text.nunique()
        conflicting = int((df.groupby("text").label.nunique() > 1).sum())
        print(f"{name:<12}{len(df):>8}{u:>9}{1 - u / len(df):>10.2%}{conflicting:>12}")

    # ── Q3：官方 split 之间泄漏吗 ────────────────────────────
    print("\n【跨 split 泄漏】（官方 split 到底干不干净）")
    for src, dst, sn, dn in [(tr, va, "train", "validation"), (tr, te, "train", "test"),
                             (va, te, "validation", "test")]:
        rate = dst.text.isin(set(src.text)).mean()
        flag = "  ⚠️" if rate > 0.01 else ""
        print(f"  {dn:<12} 中出现在 {sn:<12} 的比例：{rate:>7.3%}{flag}")

    # ── Q4：类别不平衡 ──────────────────────────────────────
    print("\n【类别分布】（决定你该看 micro 还是 macro F1）")
    counts = Counter(tr.label)
    ordered = counts.most_common()
    print(f"  最大类  {names[ordered[0][0]]:<28} {ordered[0][1]:>6} 条  {ordered[0][1] / len(tr):>7.2%}")
    print(f"  最小类  {names[ordered[-1][0]]:<28} {ordered[-1][1]:>6} 条  {ordered[-1][1] / len(tr):>7.2%}")
    print(f"  不平衡比（max/min）：{ordered[0][1] / ordered[-1][1]:.1f}x")
    print(f"  多数类基线 accuracy：{ordered[0][1] / len(tr):.4f}   ← 你的模型必须远超它")
    print(f"  随机猜基线 accuracy：{1 / len(names):.4f}")

    print("\n  类别数量前 5 / 后 5：")
    for i, (lab, c) in enumerate(ordered[:5]):
        print(f"    {i + 1:>3}. {names[lab]:<30} {c:>6}")
    print("    ...")
    for i, (lab, c) in enumerate(ordered[-5:], start=len(ordered) - 4):
        print(f"    {i:>3}. {names[lab]:<30} {c:>6}")

    # ── 文本长度（决定 TF-IDF 参数和 chunking 要不要用）──────
    lens = tr.text.str.split().str.len()
    print("\n【文本长度（词）】")
    print(f"  中位数 {lens.median():.0f}  |  均值 {lens.mean():.0f}  |  "
          f"p95 {lens.quantile(0.95):.0f}  |  最长 {lens.max()}")
    print("  → 这个分布告诉你：分类任务需不需要 chunking？TF-IDF 的 max_features 该设多大？")

    # ── Q5：过得了自己的门禁吗 ──────────────────────────────
    print("\n【门禁检验】")
    dup = 1 - tr.text.nunique() / len(tr)
    print(f"  configs/data.yaml 里 max_duplicate_rate = 0.05")
    print(f"  LEDGAR train 实际重复率  = {dup:.2%}")
    print(f"  → {'通过' if dup <= 0.05 else '❌ 不通过'}")
    print("""
  不管结果是哪个，去 notes/day02_ledgar.md 回答：
    · 我这个 5% 的阈值，是拍脑袋还是有依据？现在有依据了吗？
    · 如果真实基准数据集都过不了，该改阈值还是该改门禁的语义？
      （提示：想想"重复"在不同任务里是不是同一回事 ——
        合同条款里 "Governing Laws" 条款本来就大量雷同，这算脏数据吗？）
    · 我最终把阈值定成多少，理由是什么？

  这一段就是面试时"你怎么定这个数的"的标准答案。
""")

    print("=" * 68)
    print("下一步：用你自己的 profile() 跑一遍 LEDGAR，看和上面的数字对不对得上：")
    print("  from compliance.ingestion.loader import profile")
    print("  profile(tr, text_col='text', label_col='label')")
    print("（注意 label 列名不是 is_compliant —— 你的 profile() 签名扛得住换数据集吗？）")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
