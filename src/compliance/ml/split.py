from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from sklearn.model_selection import train_test_split, GroupShuffleSplit

@dataclass(frozen=True)
class Split:
    """一次切分的结果。带上诊断信息，让泄漏无处可藏。"""

    train: pd.DataFrame
    test: pd.DataFrame
    leakage_rate: float          # 测试集中文本在训练集出现过的比例
    n_train_groups: int
    n_test_groups: int


def make_group_split(
    df: pd.DataFrame,
    group_col: str = "text",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Split:
    """按 group_col 分组切分，保证同一组不跨越 train/test。
    """

    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(df, groups=df[group_col]))
    train, test = df.iloc[train_idx], df.iloc[test_idx]
    rate = test[group_col].isin(set(train[group_col])).mean()

    group_split = Split(train, test, rate, train[group_col].nunique(), test[group_col].nunique())
    return group_split

def make_random_split(
    df: pd.DataFrame,
    group_col: str = "text",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Split:
    """随机切分 —— 故意保留，用来复现原版的错误评估做对照。

    TODO(Day 1): 用 train_test_split 实现，同样计算 leakage_rate。
    """
    train, test = train_test_split(df, test_size=test_size, random_state=random_state)
    rate  = test[group_col].isin(set(train[group_col])).mean()

    group_split = Split(train, test, rate, train[group_col].nunique(), test[group_col].nunique())
    return group_split