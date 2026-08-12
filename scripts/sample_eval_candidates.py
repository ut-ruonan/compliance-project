#!/usr/bin/env python3
"""Day 11-13 收尾（I-11）：给 20 条检索评估查询挑候选条款。

RAG 索引（scripts/build_index.py）是拿 LEDGAR validation 集切块建的，
chunk 的 doc_id 就是该条款在 validation 集里 reset_index 之后的行号
（见 chunk_dataframe_column：`doc_id = str(row.name)`）。所以只要从
validation 集本身按 label 分组抽样，抽出来的行号就是能直接拿去当
eval 查询"标准答案"的 doc_id——不用反查索引。

跑起来会打印每个类别的 1-2 条候选（doc_id + label + 原文前 200 字）。
挑 20 条你觉得有代表性、你自己看得懂"该搜到它"的，为每条写一句
真实场景下有人会打的查询（不要直接抄条款原文——那样太简单，检索
质量的信号会被稀释），填进 data/eval/retrieval_queries.yaml。
"""

from __future__ import annotations

import pandas as pd

from compliance.ingestion.datasets import load_ledgar


def main() -> int:
    data = load_ledgar()
    df = data.validation.reset_index(drop=True)

    # 100 个类别，每类抽 2 条会有 200 行输出，挑不过来。
    # 先抽 25 个类别（覆盖面够写 20 条了），每类抽 1 条候选。
    labels = df["label"].drop_duplicates().sample(n=25, random_state=42)
    rows = [df[df["label"] == lbl].sample(n=1, random_state=42) for lbl in labels]
    sample = pd.concat(rows).sort_index()

    for doc_id, row in sample.iterrows():
        preview = row["text"][:200].replace("\n", " ")
        label_name = data.label_names[row["label"]]
        print(f"doc_id={doc_id}  label={label_name}")
        print(f"  {preview}...")
        print()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
