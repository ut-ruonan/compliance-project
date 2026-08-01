"""fastText 风格分类器 —— embedding + 掩码均值池化 → MLP → n_classes。

不用 RNN/attention，只是把一段变长文本的词向量取平均当作句向量。
足够简单，训练飞快，是手搓训练工程时应该先跑通的第一个模型。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class FastTextClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        pad_id: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_classes),
        )

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(token_ids)              # (B, T, D)
        mask = (token_ids != self.embedding.padding_idx).unsqueeze(-1)  # (B, T, 1)
        summed = (embedded * mask).sum(dim=1)              # (B, D)
        pooled = summed / lengths.clamp(min=1).unsqueeze(-1).to(embedded.dtype)
        return self.classifier(pooled)                     # (B, n_classes)
