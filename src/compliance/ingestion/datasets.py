"""
LEDGAR 数据集接入 —— Day 2。

LEDGAR（LexGLUE 的一个子任务）：8 万条来自 SEC EDGAR 公开备案的真实合同条款，
按 100 个主题分类（"Confidentiality" / "Governing Laws" / "Indemnifications" ...）。
论文：Chalkidis et al., LexGLUE, ACL 2022.

为什么选它：**它有已发表的基线，你的数字可被第三方验证。**

    LEDGAR 测试集（LexGLUE 官方 leaderboard，μ-F1 / macro-F1）
    ┌────────────────────┬──────────────┐
    │ TF-IDF + SVM       │ 87.0 / 81.4  │  ← 经典模型，无需 GPU
    │ BERT               │ 87.6 / 81.8  │
    │ Legal-BERT         │ 88.2 / 83.0  │
    │ CaseLaw-BERT       │ 88.3 / 83.0  │  ← 当前最好
    └────────────────────┴──────────────┘

看出来了吗：**TF-IDF+SVM 只比 BERT 差 0.6 分。**
你的 TF-IDF + XGBoost 在一台笔记本上就能进这个区间。
"用 1/100 的推理成本达到 BERT 级效果"——这是你的第二条简历 bullet，而且可验证。

（LexGLUE 官方 README 明确邀请提交 XGBoost 结果："report back the results. We are curious!"
  跑出来之后你可以去他们 repo 开一个 discussion 提交。真提交成功，简历上就是
  "贡献结果至公开法律 NLP 基准榜单"。）
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

HF_DATASET = "coastalcph/lex_glue"
HF_CONFIG = "ledgar"

SPLITS = ("train", "validation", "test")
# 官方 split 行数；对不上说明数据集版本变了，此时和 leaderboard 对比无意义
EXPECTED_SIZES = {"train": 60_000, "validation": 10_000, "test": 10_000}

# LexGLUE 官方报告的 LEDGAR 测试集分数，用于对标。别改。
PUBLISHED_BASELINES = {
    "TFIDF+SVM": {"micro_f1": 0.870, "macro_f1": 0.814},
    "BERT": {"micro_f1": 0.876, "macro_f1": 0.818},
    "Legal-BERT": {"micro_f1": 0.882, "macro_f1": 0.830},
    "CaseLaw-BERT": {"micro_f1": 0.883, "macro_f1": 0.830},
}


@dataclass(frozen=True)
class LedgarData:
    """LEDGAR 官方三分割。**不要自己重新切分** —— 用官方 split 才能和 leaderboard 比。"""

    train: pd.DataFrame       # columns: text, label
    validation: pd.DataFrame
    test: pd.DataFrame
    label_names: list[str]    # 100 个类别名，index 即 label 值

    @property
    def n_classes(self) -> int:
        return len(self.label_names)


def _cache_files(cache_dir: Path) -> dict[str, Path]:
    files = {split: cache_dir / f"{split}.parquet" for split in SPLITS}
    files["label_names"] = cache_dir / "label_names.json"
    return files


def download_ledgar(cache_dir: str | Path = "data/raw/ledgar") -> LedgarData:
    """从 HuggingFace 拉取 LEDGAR，转成 DataFrame 并落盘 parquet。

    已下载过则直接读本地缓存；行数与官方 split 不符时报错终止。
    """
    cache_dir = Path(cache_dir)
    if all(p.exists() for p in _cache_files(cache_dir).values()):
        print(f"已有本地缓存 {cache_dir}，跳过下载")
        return load_ledgar(cache_dir)

    from datasets import load_dataset

    print(f"从 HuggingFace 拉取 {HF_DATASET}/{HF_CONFIG}（首次约 100MB）...")
    ds = load_dataset(HF_DATASET, HF_CONFIG)
    label_names = list(ds["train"].features["label"].names)

    frames: dict[str, pd.DataFrame] = {}
    for split in SPLITS:
        df = ds[split].to_pandas()[["text", "label"]]
        print(f"  {split}: {len(df)} 行")
        if len(df) != EXPECTED_SIZES[split]:
            raise ValueError(
                f"LEDGAR {split} split 有 {len(df)} 行，期望 {EXPECTED_SIZES[split]}。"
                "数据集版本可能已变化，停止落盘 —— 与 leaderboard 的对比不再成立。"
            )
        frames[split] = df

    cache_dir.mkdir(parents=True, exist_ok=True)
    files = _cache_files(cache_dir)
    for split in SPLITS:
        frames[split].to_parquet(files[split], index=False)
    files["label_names"].write_text(json.dumps(label_names, ensure_ascii=False))
    print(f"已落盘到 {cache_dir}")

    return LedgarData(
        train=frames["train"],
        validation=frames["validation"],
        test=frames["test"],
        label_names=label_names,
    )


def load_ledgar(cache_dir: str | Path = "data/raw/ledgar") -> LedgarData:
    """从本地 parquet 读回。不存在时提示先跑 download_ledgar()。"""
    cache_dir = Path(cache_dir)
    files = _cache_files(cache_dir)
    missing = [p.name for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(
            f"{cache_dir} 下缺少 {missing}。先跑 `make ledgar` 下载数据。"
        )
    return LedgarData(
        train=pd.read_parquet(files["train"]),
        validation=pd.read_parquet(files["validation"]),
        test=pd.read_parquet(files["test"]),
        label_names=json.loads(files["label_names"].read_text()),
    )


def to_binary_compliance_task(data: LedgarData, positive_labels: list[str]) -> LedgarData:
    """可选：把 100 类压成二分类，贴近原项目的"是否合规"语义。

    TODO(Day 2，做完主线再回来):
      比如把 "Compliance With Laws" / "Anti-Corruption Laws" / "Sanctions" /
      "Applicable Laws" / "Governing Laws" 归为「合规条款」，其余为「非合规条款」。

    ⚠️ 想清楚再做：压成二分类之后你就**没法和 leaderboard 对标了**。
       建议主线保持 100 类（可对标），二分类只作为 API demo 的一个视图。
       这个取舍写进 notes —— "为什么保留 100 类" 是个能聊 5 分钟的设计决策。
    """
    raise NotImplementedError
