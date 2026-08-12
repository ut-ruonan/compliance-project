#!/usr/bin/env python3
"""Day 6-7：把 LEDGAR validation 集切块、编码、建 FAISS 索引，落盘供 RAG 查询用。

--model-name/--output-dir 是 I-21 加的——评估出 recall@5 之后想换个 embedding
模型对比效果，不用复制一份脚本，参数化一下就能复用。
"""

from __future__ import annotations

import argparse
import time

from compliance.ingestion.datasets import load_ledgar
from compliance.preprocessing.chunking import chunk_dataframe_column
from compliance.rag.index import DEFAULT_MODEL, DocumentIndex

INDEX_DIR = "artifacts/rag_index"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-name", default=DEFAULT_MODEL)
    parser.add_argument("--output-dir", default=INDEX_DIR)
    args = parser.parse_args()

    data = load_ledgar()
    df = data.validation.reset_index(drop=True)
    print(f"文档数 = {len(df)}")

    t0 = time.time()
    chunks = chunk_dataframe_column(df, text_col="text", id_col=None)
    print(f"切块：{len(chunks)} 个 chunk，耗时 {time.time()-t0:.1f}s")

    t0 = time.time()
    index = DocumentIndex.build(chunks, model_name=args.model_name)
    print(f"建索引耗时 {time.time()-t0:.1f}s（model={args.model_name}）")

    index.save(args.output_dir)
    print(f"已落盘到 {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
