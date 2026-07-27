"""
数据加载 —— Day 1 收尾。

原版：`_reference/src/ingestion/ingest_documents.py`，硬编码路径、没有任何校验、
读完直接 pickle。你的版本要做到"数据不对就当场炸，而不是让下游算出垃圾"。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml


@dataclass(frozen=True)
class DataProfile:
    """一次加载的体检报告。每次加载都产出，写进日志。"""

    n_rows: int
    n_unique_texts: int
    duplicate_rate: float
    n_conflicting_labels: int
    label_distribution: dict[int, float]

    def summary(self) -> str:
        top = sorted(self.label_distribution.items(), key=lambda kv: -kv[1])[:5]
        return "\n".join([
            f"rows={self.n_rows}  unique_texts={self.n_unique_texts}  dup_rate={self.duplicate_rate:.1%}",
            f"conflicting_labels={self.n_conflicting_labels}",
            f"top labels: " + ", ".join(f"{k}={v:.1%}" for k, v in top),
        ])

def load_config(path: str | Path = "configs/data.yaml") -> dict:
    """读 YAML 配置。

    TODO: yaml.safe_load（不是 yaml.load —— 想清楚为什么，这是个安全问题，
          面试也爱问）。文件不存在时给出清楚的报错。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File does not exist：{path}")
    return yaml.safe_load(path.read_text())


def load_raw(path: str | Path, required_columns: list[str]) -> pd.DataFrame:
    """读 CSV 并做契约校验。

    TODO: 缺列 → ValueError 且指出缺了哪几列；空文件 → ValueError。
          不要用 assert（-O 模式下会被优化掉）。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"数据文件不存在：{path}（当前目录：{Path.cwd()}）")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("df is empty")
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"missing columns {missing}")
    
    return df 

def profile(df: pd.DataFrame, text_col: str = "text", label_col: str = "is_compliant") -> DataProfile:
    """把 Day 1 上午手算的那几个数字，固化成每次都自动跑的体检。

    TODO: 复用 scripts/eda_leakage.py 里你写过的逻辑。
          这一步的意义：下次换一份数据集，你 5 秒钟就知道它能不能用。
    """
    n_rows = len(df)
    n_unique = df[text_col].nunique()
    dup_rate = 1 - n_unique / n_rows

    conflicts = df.groupby(text_col)[label_col].nunique()
    n_conflicts = int((conflicts > 1).sum())

    dist = df[label_col].value_counts(normalize=True).to_dict()
    
    return DataProfile(n_rows, n_unique, dup_rate, n_conflicts, dist)


class DataQualityError(Exception):
    """数据没通过质量门禁。"""


def assert_usable(
    p: DataProfile,
    max_duplicate_rate: float = 0.05,
    max_conflicting_label_rate: float = 0.0,
    min_rows: int = 100,
) -> None:
    """质量门禁：不达标就抛 DataQualityError，训练流程当场停。

    这是本项目区别于原版的核心设计之一（IMPROVEMENTS I-14）。
    原版拿到什么数据就训什么，出了问题在指标上看不出来。
    """
    if p.n_rows < min_rows:
        raise DataQualityError(f"row number {p.n_rows} < min request {min_rows}")
    if p.duplicate_rate > max_duplicate_rate:
        raise DataQualityError(f"duplicate rate {p.duplicate_rate:.1%} exceeds the max rate {max_duplicate_rate:.1%}")
    conflict_rate = p.n_conflicting_labels / p.n_unique_texts
    if conflict_rate > max_conflicting_label_rate:
        raise DataQualityError(f"conplicting rate {conflict_rate:.1%} exceeds the max rate {max_conflicting_label_rate:.1%}")

