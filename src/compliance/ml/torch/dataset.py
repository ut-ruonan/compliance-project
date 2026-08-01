"""PyTorch Dataset —— 文本转 token id，变长序列在 collate_fn 里 padding。"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from compliance.ml.torch.vocab import Vocab, default_tokenizer


class LedgarDataset(Dataset):
    def __init__(
        self,
        texts,
        labels,
        vocab: Vocab,
        tokenizer=default_tokenizer,
        max_len: int = 256,
    ) -> None:
        self.texts = list(texts)
        self.labels = list(labels)
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        tokens = self.tokenizer(self.texts[idx])[: self.max_len]
        ids = self.vocab.encode(tokens) or [self.vocab.unk_id]  # 空文本兜底，避免长度为0的序列
        return torch.tensor(ids, dtype=torch.long), self.labels[idx]


def collate_fn(
    batch: list[tuple[torch.Tensor, int]], pad_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """把一个 batch 的变长序列 padding 到同一长度，并返回真实长度用于掩码均值池化。"""
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)

    max_len = int(lengths.max())
    padded = torch.full((len(sequences), max_len), pad_id, dtype=torch.long)
    for i, seq in enumerate(sequences):
        padded[i, : len(seq)] = seq

    return padded, lengths, torch.tensor(labels, dtype=torch.long)
