"""手写小 Transformer —— Day 6，替换 fastText 的均值池化层。

手搓的边界：nn.Linear/nn.LayerNorm/autograd 直接用，
不手推反向传播；但 multi-head attention 本身、positional encoding
不调 nn.MultiheadAttention / nn.TransformerEncoder，自己拼。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """标准正弦位置编码：给每个位置一个和词向量维度相同的固定向量，加到 embedding 上。"""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[: x.size(1)]


class MultiHeadSelfAttention(nn.Module):
    """手写多头自注意力：Q/K/V 投影 → 拆头 → scaled dot-product → 拼头 → 输出投影。"""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.d_head

        q = self.q_proj(x).view(B, T, H, Dh).transpose(1, 2)   # (B, H, T, Dh)
        k = self.k_proj(x).view(B, T, H, Dh).transpose(1, 2)
        v = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2)

        scores = q @ k.transpose(-2, -1) / math.sqrt(Dh)        # (B, H, T, T)
        if key_padding_mask is not None:
            # key_padding_mask: (B, T)，True 表示该位置是 padding，不该被关注
            mask = key_padding_mask[:, None, None, :]
            scores = scores.masked_fill(mask, float("-inf"))

        attn = torch.softmax(scores, dim=-1)
        out = attn @ v                                          # (B, H, T, Dh)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    """一层 encoder block：self-attention + FFN，各带残差连接和 LayerNorm（post-norm）。"""

    def __init__(self, d_model: int, n_heads: int, ff_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, n_heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim), nn.ReLU(), nn.Linear(ff_dim, d_model)
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor | None = None) -> torch.Tensor:
        x = self.norm1(x + self.dropout(self.attn(x, key_padding_mask)))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x


class SmallTransformerClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        n_classes: int,
        d_model: int = 128,
        n_heads: int = 4,
        ff_dim: int = 256,
        n_layers: int = 2,
        pad_id: int = 0,
        max_len: int = 300,
    ) -> None:
        super().__init__()
        self.pad_id = pad_id
        self.embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos_encoding = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, ff_dim) for _ in range(n_layers)]
        )
        self.classifier = nn.Linear(d_model, n_classes)

    def forward(self, token_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        pad_mask = token_ids == self.pad_id                      # (B, T) True=padding

        x = self.embedding(token_ids)
        x = self.pos_encoding(x)
        for block in self.blocks:
            x = block(x, key_padding_mask=pad_mask)

        valid = (~pad_mask).unsqueeze(-1).to(x.dtype)
        summed = (x * valid).sum(dim=1)
        pooled = summed / lengths.clamp(min=1).unsqueeze(-1).to(x.dtype)
        return self.classifier(pooled)
