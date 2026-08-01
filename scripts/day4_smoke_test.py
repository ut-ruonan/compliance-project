#!/usr/bin/env python3
"""
Day 4 冒烟测试：在 1000 条数据上，模型必须能过拟合到 loss≈0。

这不是追求泛化能力——目的是验证模型接线、标签对应关系是不是对的。
如果连 1000 条数据都学不到 loss≈0，说明 embedding/pooling/classifier
某个环节接错了，或者标签搬运时被打乱了顺序，根子上有 bug。
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from compliance.ingestion.datasets import load_ledgar
from compliance.ml.torch.dataset import LedgarDataset, collate_fn
from compliance.ml.torch.model import FastTextClassifier
from compliance.ml.torch.vocab import Vocab


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> int:
    torch.manual_seed(42)
    dev = device()
    print(f"device = {dev}")

    data = load_ledgar()
    sample = data.train.sample(n=1000, random_state=42)
    texts, labels = sample.text.tolist(), sample.label.tolist()

    vocab = Vocab.build(texts, min_freq=1)
    print(f"vocab size = {len(vocab)}")

    ds = LedgarDataset(texts, labels, vocab)
    loader = DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate_fn)

    model = FastTextClassifier(vocab_size=len(vocab), n_classes=data.n_classes).to(dev)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(1, 101):
        total_loss, n_batches = 0.0, 0
        for token_ids, lengths, y in loader:
            token_ids, lengths, y = token_ids.to(dev), lengths.to(dev), y.to(dev)

            optimizer.zero_grad()
            logits = model(token_ids, lengths)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            n_batches += 1

        avg_loss = total_loss / n_batches
        if epoch % 10 == 0 or epoch == 1:
            print(f"epoch {epoch:2d}  loss = {avg_loss:.4f}")

    print(f"\n{'冒烟测试通过：过拟合到 loss≈0' if avg_loss < 0.1 else '⚠️ loss 没降到 0.1 以下，模型接线可能有问题'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
