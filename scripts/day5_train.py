#!/usr/bin/env python3
"""Day 5：完整训练一次 fastText 风格模型，对比 Day 3 的 LinearSVC 基线。"""

from __future__ import annotations

import argparse
import time

from compliance.ingestion.datasets import PUBLISHED_BASELINES, load_ledgar
from compliance.ml.torch.train import TrainConfig, train


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=0, help="只用前 N 条训练数据（调试用）")
    ap.add_argument("--epochs", type=int, default=15)
    args = ap.parse_args()

    data = load_ledgar()
    tr, va = data.train, data.validation
    if args.sample:
        tr = tr.sample(n=args.sample, random_state=42)

    print(f"train={len(tr)}  validation={len(va)}  classes={data.n_classes}")

    cfg = TrainConfig(epochs=args.epochs)
    t0 = time.time()
    result = train(
        tr.text.tolist(), tr.label.tolist(),
        va.text.tolist(), va.label.tolist(),
        n_classes=data.n_classes,
        cfg=cfg,
    )
    elapsed = time.time() - t0

    ref = PUBLISHED_BASELINES["TFIDF+SVM"]
    print(f"\n{'─'*62}")
    print(f"最优 epoch = {result['best_epoch']}  耗时 {elapsed:.1f}s")
    print(result["summary"])
    print(
        f"vs LexGLUE TFIDF+SVM   micro {result['micro_f1']-ref['micro_f1']:+.4f}   "
        f"macro {result['macro_f1']-ref['macro_f1']:+.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
