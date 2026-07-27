"""
文本分块 —— Day 1 后半场由你实现。

RAG 链路的第一环。原版实现见 _reference/src/ingestion/ingest_documents.py 的
clean_and_chunk()，它有个边界问题（IMPROVEMENTS I-12），你要在测试里把它钉死。

顺序照旧：先看 tests/test_chunking.py 想清楚要什么行为，再回来写实现。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    """一个文本块。带上来源信息，否则 RAG 没法做来源引用。"""

    text: str
    doc_id: str
    index: int          # 这是该文档的第几块
    start_word: int     # 在原文中的起始词位置，用于回溯定位


def chunk_words(
    text: str,
    doc_id: str = "unknown",
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[Chunk]:
    """按词切块，相邻块重叠 overlap 个词。

    要求（测试会逐条验证）：
      1. 拼回去不能丢词 —— 所有块并集覆盖原文全部词
      2. 相邻块的重叠部分确实是 overlap 个词
      3. overlap >= chunk_size 时抛 ValueError（原版会死循环或步长为负）
      4. 空字符串 / 纯空白 → 返回空列表，不是 [Chunk("")]
      5. 短于 chunk_size 的文本 → 恰好 1 块

    TODO(Day 1): 实现它。
    提示：step = chunk_size - overlap；注意最后一块别产生重复的尾巴。
    """
    raise NotImplementedError


def chunk_dataframe_column(
    df,
    text_col: str = "text",
    id_col: str | None = None,
    chunk_size: int = 300,
    overlap: int = 50,
) -> list[Chunk]:
    """对 DataFrame 的一列批量分块。

    TODO(Day 1): 实现它。
    注意一件事：这份数据有 88% 重复文本（I-01）。如果你原样分块，
    FAISS 索引里会塞满同样的向量，检索结果全是重复的。
    想清楚：这里要不要去重？去重之后来源信息怎么保留？
    把你的决定写进 notes/day01_data.md —— 这是个设计选择，没有标准答案，
    但面试时被问到"你怎么处理重复文档"，你得答得出来。
    """
    raise NotImplementedError
