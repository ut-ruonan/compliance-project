#!/usr/bin/env python3
"""Day 6：手写小 Transformer vs fastText vs LinearSVC vs 官方 BERT，四方对比。"""

from __future__ import annotations

import argparse
import time

import torch

from compliance.ingestion.datasets import PUBLISHED_BASELINES, load_ledgar
from compliance.ml.torch.train import TrainConfig, pick_device, train
from compliance.ml.torch.transformer import SmallTransformerClassifier


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--max-len", type=int, default=100)
    args = ap.parse_args()

    data = load_ledgar()
    tr, va = data.train, data.validation
    print(f"train={len(tr)}  validation={len(va)}  classes={data.n_classes}  max_len={args.max_len}")

    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=128,
        checkpoint_path="artifacts/torch_transformer_best.pt",
    )

    t0 = time.time()
    result = train(
        tr.text.tolist(), tr.label.tolist(),
        va.text.tolist(), va.label.tolist(),
        n_classes=data.n_classes,
        cfg=cfg,
        model_fn=lambda vs, nc: SmallTransformerClassifier(vs, nc, max_len=args.max_len),
        max_len=args.max_len,
    )
    elapsed = time.time() - t0

    device = pick_device()
    model = SmallTransformerClassifier(vocab_size=10000, n_classes=data.n_classes, max_len=args.max_len).to(device)
    n_params = count_params(model)

    ref = PUBLISHED_BASELINES["TFIDF+SVM"]
    bert = PUBLISHED_BASELINES["BERT"]

    print(f"\n{'═'*70}")
    print("小 Transformer 结果")
    print(f"  参数量（约）        {n_params:,}")
    print(f"  训练耗时            {elapsed:.1f}s（最优 epoch = {result['best_epoch']}）")
    print(f"  {result['summary']}")
    print(
        f"  vs 官方 TFIDF+SVM   micro {result['micro_f1']-ref['micro_f1']:+.4f}   "
        f"macro {result['macro_f1']-ref['macro_f1']:+.4f}"
    )

    print(f"\n{'─'*70}")
    print("四方对比表（validation set，micro/macro-F1）")
    print(f"  {'模型':<28}{'micro-F1':>10}{'macro-F1':>10}")
    print(f"  {'官方 TF-IDF+SVM':<28}{ref['micro_f1']:>10.4f}{ref['macro_f1']:>10.4f}")
    print(f"  {'官方 BERT':<28}{bert['micro_f1']:>10.4f}{bert['macro_f1']:>10.4f}")
    print(f"  {'我的 手搓小Transformer':<28}{result['micro_f1']:>10.4f}{result['macro_f1']:>10.4f}")
    print(f"{'═'*70}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
