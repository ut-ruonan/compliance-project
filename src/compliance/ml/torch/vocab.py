"""词表 —— 从训练集构建 token -> id 的映射。

<pad> 用于把变长序列补齐到相同长度（id=0，配合 embedding 的 padding_idx）。
<unk> 用于处理词表里没见过的词（验证/测试集里的生词，或者被 min_freq 过滤掉的低频词）。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"


def default_tokenizer(text: str) -> list[str]:
    return text.lower().split()


@dataclass
class Vocab:
    token_to_id: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}

    def __len__(self) -> int:
        return len(self.token_to_id)

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    def encode(self, tokens: Sequence[str]) -> list[int]:
        unk = self.unk_id
        return [self.token_to_id.get(t, unk) for t in tokens]

    @classmethod
    def build(
        cls,
        texts: Iterable[str],
        min_freq: int = 2,
        tokenizer=default_tokenizer,
    ) -> "Vocab":
        counts: Counter[str] = Counter()
        for text in texts:
            counts.update(tokenizer(text))

        token_to_id = {PAD_TOKEN: 0, UNK_TOKEN: 1}
        for token, freq in counts.most_common():
            if freq >= min_freq:
                token_to_id[token] = len(token_to_id)

        return cls(token_to_id)
