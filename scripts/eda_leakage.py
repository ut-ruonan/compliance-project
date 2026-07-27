#!/usr/bin/env python3
"""
Day 1 第一课：亲手把数据泄漏挖出来

=============================== 读我 ===============================
下面有 5 个 TODO。**每个 TODO 只需要写 1-3 行**。
写完运行 `python scripts/eda_leakage.py`，脚本会自动核对你的答案。
全绿了再往下做 Day 1 的其他部分。

不要看答案。卡满 15 分钟再说。答案在文件最底部（先别翻）。
====================================================================

为什么第一课是这个：
ML Engineer 面试里最常见的淘汰点不是"你会不会调模型"，
而是"你会不会先怀疑数据"。原版代码直接 train_test_split 就开训，
报出一个漂亮的 accuracy —— 那个数字是假的。你要证明它是假的。
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

# 这份数据已在 Day 2 降级为「测试夹具」：它不再是训练数据，
# 而是数据质量门禁的回归用例。见 tests/test_profile.py 与 IMPROVEMENTS I-14。
DATA = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "bad_dataset.csv"

# 已知的正确答案，用来核对你的实现（不要改这些数）
EXPECTED = {
    "n_rows": 1000,
    "n_unique_text": 119,
    "n_conflicting": 107,
}


def load() -> pd.DataFrame:
    if not DATA.exists():
        sys.exit(f"❌ 找不到 {DATA}\n   该文件应在 tests/fixtures/ 下")
    return pd.read_csv(DATA)


# ─────────────────────────────────────────────────────────────────────
# TODO 1 —— 这份数据到底有多少条"真正不同"的样本？
#
# 提示：DataFrame 有一列叫 text。想想 nunique() 和 len() 的差别。
# ─────────────────────────────────────────────────────────────────────
def count_unique_texts(df: pd.DataFrame) -> int:
    """返回 text 列中唯一取值的数量。"""

    return df["text"].nunique()

# ─────────────────────────────────────────────────────────────────────
# TODO 2 —— 有多少段文字，既被标成"合规"又被标成"不合规"？
#
# 这是全场最关键的一问。如果同一段话两种标签都有，
# 那模型根本无法从文本学到标签 —— 它只能靠背。
#
# 提示：按 text 分组，看每组里 is_compliant 有几种取值。
#       groupby(...).nunique() 会给你一个 Series。
# ─────────────────────────────────────────────────────────────────────
def count_conflicting_labels(df: pd.DataFrame) -> int:
    """返回「同一 text 对应多于一种 is_compliant」的 text 个数。"""
    per_text = df.groupby("text")["is_compliant"].nunique()
    return int((per_text > 1).sum())


# ─────────────────────────────────────────────────────────────────────
# TODO 3 —— 随机切分之后，测试集里有多少比例的 text 在训练集里出现过？
#
# 这个比例就是泄漏率。理想值是 0，你会看到一个吓人的数字。
#
# 提示：用 sklearn.model_selection.train_test_split 切 df（random_state=42,
#       test_size=0.2），然后看 test 的 text 有多少落在 set(train.text) 里。
# ─────────────────────────────────────────────────────────────────────
def leakage_rate_random_split(df: pd.DataFrame) -> float:
    """返回 0~1 之间的泄漏比例。"""
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(df, test_size=0.2, random_state=42)
    seen = set(train["text"])
    return test["text"].isin(seen).mean()


# ─────────────────────────────────────────────────────────────────────
# TODO 4 —— 换成分组切分，泄漏率应该降到 0
#
# 提示：sklearn.model_selection.GroupShuffleSplit，groups 传 df["text"]。
#       用法：gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
#             train_idx, test_idx = next(gss.split(df, groups=df["text"]))
# ─────────────────────────────────────────────────────────────────────
def leakage_rate_group_split(df: pd.DataFrame) -> float:
    """返回 0~1 之间的泄漏比例。分组切分下应该正好是 0.0。"""
    from sklearn.model_selection import GroupShuffleSplit

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(df, groups=df["text"]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    return test["text"].isin(set(train["text"])).mean()


# ─────────────────────────────────────────────────────────────────────
# TODO 5 —— 基线：如果什么都不学，只猜多数类，准确率是多少？
#
# 任何模型跑不赢这个数，就等于没用。原版代码从来没算过这个。
#
# 提示：多数类的占比就是答案。
# ─────────────────────────────────────────────────────────────────────
def majority_class_baseline(df: pd.DataFrame) -> float:
    """返回多数类基线准确率。"""
    return df["is_compliant"].value_counts(normalize=True).max()


# ══════════════════════════ 自动核对 ══════════════════════════

def check(name: str, fn, validate) -> bool:
    try:
        got = fn()
    except NotImplementedError as e:
        print(f"  ⬜ {name}: 还没做（{e}）")
        return False
    except Exception as e:
        print(f"  ❌ {name}: 报错 {type(e).__name__}: {e}")
        return False
    ok, msg = validate(got)
    print(f"  {'✅' if ok else '❌'} {name}: {msg}")
    return ok


def main() -> int:
    df = load()
    print(f"\n数据：{DATA.name}  shape={df.shape}  列={list(df.columns)}\n")

    results = [
        check("TODO 1 唯一文本数", lambda: count_unique_texts(df),
              lambda v: (v == EXPECTED["n_unique_text"],
                         f"{v}（期望 {EXPECTED['n_unique_text']}）"
                         + (f" → {EXPECTED['n_rows']} 行里只有 {v} 条不同，重复率 "
                            f"{1 - v / EXPECTED['n_rows']:.1%}" if v == EXPECTED["n_unique_text"] else "")),
              ),
        check("TODO 2 标签冲突文本数", lambda: count_conflicting_labels(df),
              lambda v: (v == EXPECTED["n_conflicting"],
                         f"{v}（期望 {EXPECTED['n_conflicting']}）"
                         + (f" → 119 条里 {v} 条自相矛盾，占 {v / 119:.0%}"
                            if v == EXPECTED["n_conflicting"] else "")),
              ),
        check("TODO 3 随机切分泄漏率", lambda: leakage_rate_random_split(df),
              lambda v: (v > 0.9, f"{v:.1%}" + ("  ← 测试集几乎全是训练集见过的文字" if v > 0.9 else "")),
              ),
        check("TODO 4 分组切分泄漏率", lambda: leakage_rate_group_split(df),
              lambda v: (abs(v) < 1e-9, f"{v:.1%}" + ("  ← 干净了" if abs(v) < 1e-9 else "")),
              ),
        check("TODO 5 多数类基线", lambda: majority_class_baseline(df),
              lambda v: (abs(v - 0.681) < 0.005, f"{v:.3f}" + ("  ← 任何模型跑不赢 0.681 就是废的"
                                                              if abs(v - 0.681) < 0.005 else "")),
              ),
    ]

    done = sum(results)
    print(f"\n{'─' * 60}\n进度：{done}/5")
    if done == 5:
        print("""
🎉 全对。现在去 notes/IMPROVEMENTS.md 把 I-01 的「影响」一节填掉，
   并把这几个数字记进 notes/day01_data.md。

   下一步（Day 1 剩下的部分）：
   1. 在 src/compliance/ml/split.py 里实现 make_group_split()，把 TODO 3/4
      的逻辑变成可复用函数，配 tests/test_split.py
   2. 在 src/compliance/ingestion/ 实现文档加载与 chunking
   3. 记住这个结论：Day 3 训模型时，你会先跑随机切分复现原版的假高分，
      再跑分组切分给出真实数字 —— 那张对比表就是简历第一条 bullet
""")
    else:
        print("继续。卡满 15 分钟才准翻文件底部的答案。\n")
    return 0 if done == 5 else 1


if __name__ == "__main__":
    raise SystemExit(main())


# ══════════════════════════════════════════════════════════════════
#
#
#                        ↓ 答案区（真的卡住了再看）↓
#
#
# ══════════════════════════════════════════════════════════════════
#
# TODO 1:
#     return df["text"].nunique()
#
# TODO 2:
#     per_text = df.groupby("text")["is_compliant"].nunique()
#     return int((per_text > 1).sum())
#
# TODO 3:
#     from sklearn.model_selection import train_test_split
#     train, test = train_test_split(df, test_size=0.2, random_state=42)
#     seen = set(train["text"])
#     return test["text"].isin(seen).mean()
#
# TODO 4:
#     from sklearn.model_selection import GroupShuffleSplit
#     gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
#     train_idx, test_idx = next(gss.split(df, groups=df["text"]))
#     train, test = df.iloc[train_idx], df.iloc[test_idx]
#     return test["text"].isin(set(train["text"])).mean()
#
# TODO 5:
#     return df["is_compliant"].value_counts(normalize=True).max()
#
# ══════════════════════════════════════════════════════════════════
