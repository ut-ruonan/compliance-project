#!/usr/bin/env python3
"""Day 6-7：把 LEDGAR validation 集切块、编码、建 FAISS 索引，落盘供 RAG 查询用。"""

from __future__ import annotations

import time

from compliance.ingestion.datasets import load_ledgar
from compliance.preprocessing.chunking import chunk_dataframe_column
from compliance.rag.index import DocumentIndex

INDEX_DIR = "artifacts/rag_index"


def main() -> int:
    data = load_ledgar()
    df = data.validation.reset_index(drop=True)
    print(f"文档数 = {len(df)}")

    t0 = time.time()
    chunks = chunk_dataframe_column(df, text_col="text", id_col=None)
    print(f"切块：{len(chunks)} 个 chunk，耗时 {time.time()-t0:.1f}s")

    t0 = time.time()
    index = DocumentIndex.build(chunks)
    print(f"建索引耗时 {time.time()-t0:.1f}s")

    index.save(INDEX_DIR)
    print(f"已落盘到 {INDEX_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
