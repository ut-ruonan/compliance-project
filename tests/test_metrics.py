"""Day 3 的指标测试。测试我写全了，你让它们变绿。

三层验证：
  1. 手算的小例子 —— 你能在纸上验证
  2. 和 sklearn 交叉比对 —— 证明你的实现和业界口径一致
  3. 一个反直觉的性质 —— 理解它比通过它重要
"""

import numpy as np
import pytest

from compliance.ml.metrics import (
    confusion_counts,
    evaluate,
    macro_f1,
    micro_f1,
    worst_classes,
)


# ── 第一层：手算小例子 ──────────────────────────────────────

def test_confusion_counts_tiny():
    #        样本:  0  1  2  3  4
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 2, 2])

    tp, fp, fn = confusion_counts(y_true, y_pred, n_classes=3)

    # 类 0：真实 {0,1}，预测 {0} → TP=1, FP=0, FN=1
    # 类 1：真实 {2,3}，预测 {1,2} → TP=1, FP=1, FN=1
    # 类 2：真实 {4},   预测 {3,4} → TP=1, FP=1, FN=0
    assert tp.tolist() == [1, 1, 1]
    assert fp.tolist() == [0, 1, 1]
    assert fn.tolist() == [1, 1, 0]


def test_confusion_counts_perfect_prediction():
    y = np.array([0, 1, 2, 1, 0])
    tp, fp, fn = confusion_counts(y, y, n_classes=3)
    assert tp.tolist() == [2, 2, 1]
    assert fp.sum() == 0
    assert fn.sum() == 0


def test_macro_f1_tiny_by_hand():
    y_true = np.array([0, 0, 1, 1, 2])
    y_pred = np.array([0, 1, 1, 2, 2])
    # 类 0: P=1/1=1.0,   R=1/2=0.5  → F1=2*1*0.5/1.5   = 0.6667
    # 类 1: P=1/2=0.5,   R=1/2=0.5  → F1=0.5
    # 类 2: P=1/2=0.5,   R=1/1=1.0  → F1=2*0.5*1/1.5   = 0.6667
    # macro = (0.6667 + 0.5 + 0.6667) / 3 = 0.6111
    assert macro_f1(y_true, y_pred, 3) == pytest.approx(0.6111, abs=1e-4)


# ── 第二层：和 sklearn 交叉验证 ──────────────────────────────

@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("n_classes", [2, 7, 100])
def test_matches_sklearn(seed, n_classes):
    """随机数据上和 sklearn 逐位对齐。这条过了，你的指标就能对外报了。"""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, n_classes, size=2000)
    y_pred = rng.integers(0, n_classes, size=2000)
    labels = list(range(n_classes))

    assert micro_f1(y_true, y_pred, n_classes) == pytest.approx(
        f1_score(y_true, y_pred, average="micro", labels=labels, zero_division=0)
    )
    assert macro_f1(y_true, y_pred, n_classes) == pytest.approx(
        f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    )


def test_matches_sklearn_on_imbalanced_data():
    """长尾分布 —— 这才是 LEDGAR 的真实形状（最大类 vs 最小类差几十倍）。"""
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(42)
    # 类 0 占一半，其余 19 类平分剩下的
    y_true = np.concatenate([np.zeros(1000, int), rng.integers(1, 20, size=1000)])
    y_pred = np.concatenate([np.zeros(900, int), rng.integers(0, 20, size=1100)])
    labels = list(range(20))

    assert macro_f1(y_true, y_pred, 20) == pytest.approx(
        f1_score(y_true, y_pred, average="macro", labels=labels, zero_division=0)
    )


def test_no_warnings_on_never_predicted_class():
    """有的类模型一次都没预测过 → precision 是 0/0。
    要按 0 处理，而且不许刷一屏 RuntimeWarning。"""
    y_true = np.array([0, 1, 2, 3, 4])
    y_pred = np.array([0, 0, 0, 0, 0])

    with np.errstate(all="raise"):          # 有除零就直接炸
        v = macro_f1(y_true, y_pred, 5)
    assert 0.0 <= v <= 1.0


# ── 第三层：那个反直觉的性质 ────────────────────────────────

@pytest.mark.parametrize("seed", [0, 7, 99])
def test_micro_f1_equals_accuracy_in_single_label(seed):
    """单标签多分类下，micro-F1 恒等于 accuracy。

    这不是巧合，是数学恒等式。为什么？
    每个样本恰好贡献一个预测：预测对了给某类 +1 TP，
    预测错了同时给某类 +1 FP、给另一类 +1 FN。
    所以 ΣTP + ΣFP == ΣTP + ΣFN == 样本数，
    micro-P 和 micro-R 相等，F1 也就等于它们，正好是 accuracy。

    **推论：在 LEDGAR 上报 micro-F1 和报 accuracy 是同一件事。**
    真正有信息量的是 macro-F1 —— 它才反映长尾类的表现。
    LexGLUE 两个都报，是因为多标签任务（ECtHR/EUR-LEX）里两者不等。

    想明白了写进 notes/day03_metrics.md。面试高频。
    """
    rng = np.random.default_rng(seed)
    y_true = rng.integers(0, 12, size=500)
    y_pred = rng.integers(0, 12, size=500)

    acc = (y_true == y_pred).mean()
    assert micro_f1(y_true, y_pred, 12) == pytest.approx(acc)


def test_macro_is_stricter_than_micro_on_imbalanced_data():
    """长尾数据上，只学会大类的模型 micro 很高、macro 很低。
    这条测试把「为什么必须看 macro」钉死。"""
    y_true = np.concatenate([np.zeros(950, int), np.arange(1, 51) % 5 + 1])
    y_pred = np.zeros(1000, int)               # 一律预测大类

    mi = micro_f1(y_true, y_pred, 6)
    ma = macro_f1(y_true, y_pred, 6)
    assert mi > 0.9
    assert ma < 0.2
    assert mi - ma > 0.7


# ── evaluate() 与诊断 ───────────────────────────────────────

def test_evaluate_returns_consistent_bundle():
    rng = np.random.default_rng(3)
    y_true = rng.integers(0, 10, size=300)
    y_pred = rng.integers(0, 10, size=300)

    m = evaluate(y_true, y_pred, n_classes=10)

    assert m.n_samples == 300
    assert m.n_classes == 10
    assert m.per_class_f1.shape == (10,)
    assert m.support.shape == (10,)
    assert m.support.sum() == 300
    assert m.micro_f1 == pytest.approx(m.accuracy)
    assert m.macro_f1 == pytest.approx(m.per_class_f1.mean())


def test_worst_classes_returns_lowest_f1_first():
    y_true = np.array([0] * 50 + [1] * 50 + [2] * 50)
    y_pred = np.array([0] * 50 + [1] * 50 + [0] * 50)   # 类 2 全错

    m = evaluate(y_true, y_pred, n_classes=3)
    worst = worst_classes(m, k=2)

    assert worst[0][0] == 2
    assert worst[0][1] == pytest.approx(0.0)
    assert worst[0][2] == 50
    assert len(worst) == 2
