"""训练工程 —— Day 5 重头戏。

optimizer/scheduler、梯度裁剪、按 validation macro-F1 做 early stopping、
checkpoint 保存恢复、随机种子复现性、设备自动选择、MLflow 逐 epoch 记录。
"""

from __future__ import annotations

import random
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from compliance.ml.metrics import evaluate
from compliance.ml.torch.dataset import LedgarDataset, collate_fn
from compliance.ml.torch.model import FastTextClassifier
from compliance.ml.torch.vocab import Vocab


def set_seed(seed: int) -> None:
    """torch / numpy / python 三处都要设，否则"同 seed 复现"是假的。

    加速器后端要单独设：torch.manual_seed 只覆盖 CPU 生成器。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    epochs: int = 15
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    patience: int = 3            # early stopping：连续几个 epoch macro-F1 不提升就停
    warmup_epochs: int = 1
    seed: int = 42
    checkpoint_path: str = "artifacts/torch_fasttext_best.pt"


@torch.no_grad()
def _predict(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_true, all_pred = [], []
    for token_ids, lengths, y in loader:
        token_ids, lengths = token_ids.to(device), lengths.to(device)
        logits = model(token_ids, lengths)
        all_pred.append(logits.argmax(dim=-1).cpu().numpy())
        all_true.append(y.numpy())
    return np.concatenate(all_true), np.concatenate(all_pred)


def train(
    train_texts, train_labels,
    val_texts, val_labels,
    n_classes: int,
    cfg: TrainConfig | None = None,
    use_mlflow: bool = True,
    model_fn=None,
    max_len: int = 256,
) -> dict:
    """完整训练循环，返回最终在 validation 上的 evaluate() 结果字典。

    model_fn: (vocab_size, n_classes) -> nn.Module，不传则默认 FastTextClassifier。
    换模型（比如 Day 6 的小 Transformer）不用再复制一遍训练循环。
    max_len: 序列截断长度。self-attention 是 O(T^2)，Transformer 类模型用更短的
             max_len 能大幅降低训练成本（fastText 的均值池化是 O(T)，不敏感）。

    注意 cfg 默认值是 None 而不是 TrainConfig()：Python 的默认参数在**函数定义时
    求值一次**，之后所有调用共享同一个实例。TrainConfig 不是 frozen，
    一旦有人往 cfg 上写一笔，就污染了整个进程后续所有训练。
    """
    cfg = cfg if cfg is not None else TrainConfig()
    set_seed(cfg.seed)
    device = pick_device()

    vocab = Vocab.build(train_texts, min_freq=2)
    train_ds = LedgarDataset(train_texts, train_labels, vocab, max_len=max_len)
    val_ds = LedgarDataset(val_texts, val_labels, vocab, max_len=max_len)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate_fn
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate_fn
    )

    if model_fn is None:
        model_fn = lambda vocab_size, n_classes: FastTextClassifier(vocab_size, n_classes)
    model = model_fn(len(vocab), n_classes).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    warmup_steps = cfg.warmup_epochs * len(train_loader)
    total_steps = cfg.epochs * len(train_loader)

    def lr_lambda(step: int) -> float:
        # LambdaLR 从 step=0 开始调用，用 step+1 避免第一个 batch 的学习率为 0
        step = step + 1
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * min(progress, 1.0)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    criterion = nn.CrossEntropyLoss()

    best_macro_f1 = -1.0
    epochs_without_improvement = 0
    history: list[dict] = []
    Path(cfg.checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    # MLflow run 用 context manager 托管：训练中途抛异常（OOM、数据格式不对）时，
    # end_run() 仍会被调用。裸写 start_run()/end_run() 会让失败的 run 一直挂在
    # active 状态，污染之后所有实验。
    with ExitStack() as stack:
        if use_mlflow:
            import mlflow

            mlflow.set_experiment("ledgar-fasttext")
            stack.enter_context(mlflow.start_run())
            mlflow.log_params(vars(cfg))

        for epoch in range(1, cfg.epochs + 1):
            model.train()
            total_loss, n_batches = 0.0, 0
            for token_ids, lengths, y in train_loader:
                token_ids, lengths, y = token_ids.to(device), lengths.to(device), y.to(device)

                optimizer.zero_grad()
                logits = model(token_ids, lengths)
                loss = criterion(logits, y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                optimizer.step()
                scheduler.step()

                total_loss += loss.item()
                n_batches += 1

            train_loss = total_loss / n_batches
            y_true, y_pred = _predict(model, val_loader, device)
            m = evaluate(y_true, y_pred, n_classes)

            print(
                f"epoch {epoch:2d}  train_loss={train_loss:.4f}  "
                f"val_micro_f1={m.micro_f1:.4f}  val_macro_f1={m.macro_f1:.4f}"
            )
            history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": m.macro_f1})
            if use_mlflow:
                mlflow.log_metrics(
                    {
                        "train_loss": train_loss,
                        "val_micro_f1": m.micro_f1,
                        "val_macro_f1": m.macro_f1,
                    },
                    step=epoch,
                )

            if m.macro_f1 > best_macro_f1:
                best_macro_f1 = m.macro_f1
                epochs_without_improvement = 0
                torch.save(
                    {"model_state": model.state_dict(), "vocab": vocab.token_to_id, "epoch": epoch},
                    cfg.checkpoint_path,
                )
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= cfg.patience:
                    print(f"early stopping：validation macro-F1 连续 {cfg.patience} 个 epoch 未提升")
                    break

        if use_mlflow:
            mlflow.log_metric("best_val_macro_f1", best_macro_f1)

    # 恢复最优 checkpoint 再评估一次，保证返回的是"最好的那版"而不是"最后一版"
    #
    # weights_only=True：只反序列化张量和基础类型，禁止 pickle 执行任意代码。
    # PyTorch 2.6 起这已是默认值。我们存的是 state_dict + 一个 dict，完全够用；
    # 写 weights_only=False 等于为了绕过报错关掉一道安全防线 —— 在合规场景里
    # 尤其不能这么做。见 IMPROVEMENTS I-15。
    ckpt = torch.load(cfg.checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state"])
    y_true, y_pred = _predict(model, val_loader, device)
    final = evaluate(y_true, y_pred, n_classes)

    return {
        "micro_f1": final.micro_f1,
        "macro_f1": final.macro_f1,
        "best_epoch": ckpt["epoch"],
        "summary": final.summary(),
        "history": history,
    }
