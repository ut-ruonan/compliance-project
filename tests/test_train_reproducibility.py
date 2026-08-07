"""Day 5 要求：同 seed 跑两次，loss 曲线必须逐位相同。

不可复现的训练毫无意义——你没法判断一次实验的好坏是真的改进，
还是随机噪声。这条测试钉死 set_seed() 真的设全了 torch/numpy/python 三处。
"""

import pandas as pd
import pytest

from compliance.ml.torch.train import TrainConfig, train


@pytest.fixture
def toy_data():
    n = 80
    texts = [f"provision {i} regarding indemnification and liability clause" for i in range(n)]
    labels = [i % 4 for i in range(n)]
    return pd.DataFrame({"text": texts, "label": labels})


def _run(tmp_path, toy_data, tag: str, seed: int) -> list[float]:
    cfg = TrainConfig(
        epochs=2,
        batch_size=16,
        seed=seed,
        patience=99,  # 不提前停，保证每次跑的 epoch 数一样多
        checkpoint_path=str(tmp_path / f"ckpt_{tag}.pt"),
    )
    result = train(
        toy_data.text.tolist(), toy_data.label.tolist(),
        toy_data.text.tolist(), toy_data.label.tolist(),
        n_classes=4, cfg=cfg, use_mlflow=False,
    )
    return [h["train_loss"] for h in result["history"]]


def test_same_seed_gives_identical_loss_curve(tmp_path, toy_data):
    losses_a = _run(tmp_path, toy_data, "a", seed=42)
    losses_b = _run(tmp_path, toy_data, "b", seed=42)

    # 逐位相等在 MPS/CUDA 上会因归约顺序不确定而偶发失败，故用相对容差
    assert losses_a == pytest.approx(losses_b, rel=1e-6), (
        f"同 seed 的两次训练 loss 曲线不一致：{losses_a} vs {losses_b}"
    )


def test_different_seed_gives_different_loss_curve(tmp_path, toy_data):
    """反向断言 —— 没有这一条，上面那条测试是假的。

    一个把所有随机性写死（比如权重全初始化为 0、不 shuffle）的 set_seed，
    照样能让"同 seed → 同曲线"通过。只有再证明"不同 seed → 不同曲线"，
    才说明 seed 真的被接到了权重初始化和数据打乱上。

    原则升级：测试没断言的字段 = 没保护；**测试没覆盖的方向 = 没保护**。
    """
    losses_a = _run(tmp_path, toy_data, "seed42", seed=42)
    losses_c = _run(tmp_path, toy_data, "seed7", seed=7)

    assert losses_a != pytest.approx(losses_c, rel=1e-6), (
        f"不同 seed 得到了相同的 loss 曲线，说明 seed 根本没生效：{losses_a}"
    )
