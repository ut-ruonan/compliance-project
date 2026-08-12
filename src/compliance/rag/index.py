"""检索链路：sentence-transformers 生成 embedding → FAISS IndexFlatL2。

按 LEARNING_PLAN 的产品设计（I-13）：判定结果附带来源条文，
所以每个 Chunk 的 doc_id/index/start_word 必须原样保留到检索结果里。
"""

from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from pathlib import Path

import faiss
import torch
from sentence_transformers import CrossEncoder, SentenceTransformer

# faiss 和 torch 在 CPU 上各自起一套 OpenMP 线程池，同一进程里两边都跑
# 起来时会抢线程——在这台机器上实测会直接把进程带崩（segfault，不是卡住），
# 复现方式是把 SentenceTransformer 的 device 从 MPS 换成显式 CPU 之后。
# 试过只压 faiss 这一侧（faiss.omp_set_num_threads(1)），没用，还是崩——
# 说明真正冲突的是 torch 自己的 CPU 并行内核（崩溃点在 torch 的
# layer_norm），必须两边都压到单线程。用 torch.set_num_threads() 而不是
# 全局 OMP_NUM_THREADS 环境变量，这样不会连累 sklearn/SHAP 用到的
# BLAS 并行。
faiss.omp_set_num_threads(1)
torch.set_num_threads(1)

from compliance.preprocessing.chunking import Chunk

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# bi-encoder（上面那个）分别编码 query 和候选、比向量距离，天然不擅长
# "一堆近乎重复的候选里哪个才是最贴切的那个"（I-21/I-23 发现的真实瓶颈）。
# cross-encoder 把 query 和候选拼一起过模型，直接输出相关性分数，这类
# 精细排序任务上通常明显更准，但每条候选都要单独跑一次模型，只能对粗召回
# 出来的一小撮候选做，不能对全量语料做。
DEFAULT_RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# 实测在这台机器上 torch 2.13.0 跑这个 cross-encoder 的 CPU 路径会静默产出
# 全 NaN 的分数——不报错、不崩溃，排序看起来"正常"，实际完全没变。比上面
# bi-encoder 那个 MPS segfault 更危险：崩溃至少能立刻发现，NaN 是静默腐败。
# 同一个模型在 MPS 上跑是正常的（原因不明，可能是这个 torch 版本 CPU 端某个
# op 有 bug），所以这里反过来——bi-encoder 默认 CPU（MPS 会崩），
# cross-encoder 默认 MPS（CPU 会出 NaN）。两边都不能无条件信任"能跑完不报错
# 就是对的"，所以 search() 里加了显式 NaN 校验，任何设备只要出现这个问题就
# 直接报错，不能让错误的排序悄悄流出去。
_RERANKER_DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass(frozen=True)
class SearchResult:
    chunk: Chunk
    score: float   # L2 距离，越小越相似——rerank=True 时这个字段仍是原始距离，
                    # 不是 cross-encoder 分数，只是结果顺序会被 cross-encoder 重排


class DocumentIndex:
    def __init__(
        self,
        index: faiss.Index,
        chunks: list[Chunk],
        model: SentenceTransformer,
        reranker: CrossEncoder | None = None,
    ) -> None:
        self.index = index
        self.chunks = chunks
        self.model = model
        self._reranker = reranker  # 懒加载，不用 rerank 的调用方不用付这个模型的加载成本

    @classmethod
    def build(
        cls,
        chunks: list[Chunk],
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 64,
        device: str | None = "cpu",
    ) -> DocumentIndex:
        if not chunks:
            raise ValueError("chunks 不能为空，索引至少要有一条内容")

        # 默认强制 CPU，不让 sentence-transformers 自动挑 MPS——实测
        # all-mpnet-base-v2 在这台 Mac 的 MPS 后端上直接段错误崩溃
        # （all-MiniLM-L6-v2 没事，可能是某些算子在 MPS 上对这个模型的
        # 结构不稳定）。device=None 可以显式打开自动选择。
        model = SentenceTransformer(model_name, device=device)
        embeddings = model.encode(
            [c.text for c in chunks],
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype("float32")

        index = faiss.IndexFlatL2(embeddings.shape[1])
        index.add(embeddings)
        return cls(index, chunks, model)

    def search(
        self, query: str, top_k: int = 5, rerank: bool = False, candidate_k: int = 20
    ) -> list[SearchResult]:
        k = max(top_k, candidate_k) if rerank else top_k
        q_emb = self.model.encode([query], convert_to_numpy=True).astype("float32")
        distances, idxs = self.index.search(q_emb, k)
        results = [
            SearchResult(chunk=self.chunks[i], score=float(d))
            for d, i in zip(distances[0], idxs[0])
            if i != -1
        ]

        if not rerank or not results:
            return results[:top_k]

        if self._reranker is None:
            self._reranker = CrossEncoder(DEFAULT_RERANKER, device=_RERANKER_DEVICE)
        ce_scores = self._reranker.predict([(query, r.chunk.text) for r in results])
        if any(math.isnan(s) for s in ce_scores):
            raise RuntimeError(
                f"cross-encoder（{DEFAULT_RERANKER}，device={_RERANKER_DEVICE}）返回了 NaN 分数——"
                "这台机器上曾经复现过 CPU 路径静默出 NaN 的问题（I-25）。宁可让调用方明确失败，"
                "也不能用一份看似正常、实际没意义的顺序去重排结果。"
            )
        reordered = [r for _, r in sorted(zip(ce_scores, results), key=lambda x: x[0], reverse=True)]
        return reordered[:top_k]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "chunks.pkl", "wb") as f:
            pickle.dump(self.chunks, f)

    @classmethod
    def load(
        cls, path: str | Path, model_name: str = DEFAULT_MODEL, device: str | None = "cpu"
    ) -> DocumentIndex:
        path = Path(path)
        index = faiss.read_index(str(path / "index.faiss"))
        with open(path / "chunks.pkl", "rb") as f:
            chunks = pickle.load(f)
        model = SentenceTransformer(model_name, device=device)
        return cls(index, chunks, model)
