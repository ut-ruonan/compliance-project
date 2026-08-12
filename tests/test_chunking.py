"""Day 1 后半场：分块的测试。

这次测试我写全了 —— 你的任务是让它们全绿。
先读一遍测试，你就知道 chunk_words 该长什么样，然后再去写实现。
（这就是三遍法第二遍的正确姿势：接口先于实现。）
"""

from itertools import pairwise

import pytest

from compliance.preprocessing.chunking import Chunk, chunk_words


def words(n: int) -> str:
    return " ".join(f"w{i}" for i in range(n))


# ── 基本行为 ────────────────────────────────────────────────

def test_short_text_yields_single_chunk():
    chunks = chunk_words(words(10), doc_id="d1", chunk_size=300, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].text == words(10)
    assert chunks[0].doc_id == "d1"
    assert chunks[0].index == 0
    assert chunks[0].start_word == 0


def test_returns_chunk_objects():
    chunks = chunk_words(words(500), chunk_size=100, overlap=20)
    assert all(isinstance(c, Chunk) for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))


# ── 不丢词（最重要的一条）────────────────────────────────────

@pytest.mark.parametrize("n_words", [1, 99, 100, 101, 250, 1000])
def test_no_words_are_lost(n_words):
    """所有块拼起来必须覆盖原文每一个词。丢词 = RAG 检索永远查不到那段。"""
    original = words(n_words)
    chunks = chunk_words(original, chunk_size=100, overlap=20)

    covered = set()
    for c in chunks:
        covered.update(c.text.split())

    assert covered == set(original.split()), f"丢了：{set(original.split()) - covered}"


# ── 重叠确实存在 ────────────────────────────────────────────

def test_adjacent_chunks_overlap_by_exactly_overlap_words():
    chunks = chunk_words(words(500), chunk_size=100, overlap=20)
    assert len(chunks) > 1

    for prev, nxt in pairwise(chunks):
        tail = prev.text.split()[-20:]
        head = nxt.text.split()[:20]
        assert tail == head, f"块 {prev.index}/{nxt.index} 之间重叠不对"


def test_start_word_is_consistent_with_step():
    chunks = chunk_words(words(500), chunk_size=100, overlap=20)
    step = 100 - 20
    assert [c.start_word for c in chunks] == [i * step for i in range(len(chunks))]


# ── 边界与异常 ──────────────────────────────────────────────

@pytest.mark.parametrize("text", ["", "   ", "\n\t  \n"])
def test_empty_text_yields_no_chunks(text):
    assert chunk_words(text) == []


@pytest.mark.parametrize("chunk_size,overlap", [(100, 100), (100, 150), (50, 50)])
def test_overlap_not_smaller_than_chunk_size_raises(chunk_size, overlap):
    """原版写的是 range(0, n, chunk_size - overlap)：
    步长 <= 0 会 ValueError 或死循环。我们提前拦住，并给出能看懂的报错。"""
    with pytest.raises(ValueError):
        chunk_words(words(500), chunk_size=chunk_size, overlap=overlap)


@pytest.mark.parametrize("bad", [0, -1])
def test_non_positive_chunk_size_raises(bad):
    with pytest.raises(ValueError):
        chunk_words(words(100), chunk_size=bad, overlap=0)


def test_no_duplicate_trailing_chunk():
    """陷阱：最后一步很容易多吐一个和上一块内容重复的尾巴。
    500 词、size=100、step=80 → 应该是 ceil((500-100)/80)+1 = 6 块，不是 7 块。"""
    chunks = chunk_words(words(500), chunk_size=100, overlap=20)
    texts = [c.text for c in chunks]
    assert len(texts) == len(set(texts)), "出现了内容完全重复的块"
    assert len(chunks) == 6, f"期望 6 块，得到 {len(chunks)}"
