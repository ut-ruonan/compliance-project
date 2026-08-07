"""检索链路：sentence-transformers 生成 embedding → FAISS IndexFlatL2。

按 LEARNING_PLAN 的产品设计（I-13）：判定结果附带来源条文，
所以每个 Chunk 的 doc_id/index/start_word 必须原样保留到检索结果里。
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from compliance.preprocessing.chunking import Chunk

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float   # L2 距离，越小越相似


class DocumentIndex:
    def __init__(self, index: faiss.Index, chunks: list[Chunk], model: SentenceTransformer) -> None:
        self.index = index
        self.chunks = chunks
        self.model = model

    @classmethod
    def build(
        cls, chunks: list[Chunk], model_name: str = DEFAULT_MODEL, batch_size: int = 64
    ) -> "DocumentIndex":
        if not chunks:
            raise ValueError("chunks 不能为空，索引至少要有一条内容")

        model = SentenceTransformer(model_name)
        embeddings = model.encode(
            [c.text for c in chunks],
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype("float32")

        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        return cls(index, chunks, model)

    def search(self, query: str, top_k: int = 5) -> list[SearchResult]:
        q_emb = self.model.encode([query], convert_to_numpy=True).astype("float32")
        distances, idxs = self.index.search(q_emb, top_k)
        return [
            SearchResult(chunk=self.chunks[i], score=float(d))
            for d, i in zip(distances[0], idxs[0])
            if i != -1
        ]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(cls, path: str | Path, model_name: str = DEFAULT_MODEL) -> "DocumentIndex":
        path = Path(path)
        index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "chunks.pkl", "rb") as f:
            chunks = pickle.load(f)
        model = SentenceTransformer(model_name)
        return cls(index, chunks, model)
