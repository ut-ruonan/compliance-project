"""
评估指标 —— Day 3 上午由你实现。

为什么第一件事是写指标，而不是训模型：
**所有模型都要用这把尺子量。尺子错了，后面全是错的。**
而且手写一遍你才会真正理解 micro / macro 的差别 —— 这是 LEDGAR 这种
100 类不平衡任务的核心，也是面试必问。

只用 numpy。写完之后 tests/test_metrics.py 会拿 sklearn 交叉验证你的实现。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from compliance.ingestion.datasets import PUBLISHED_BASELINES


@dataclass(frozen=True)
class ClassificationMetrics:
    """一次评估的完整结果。对标 LexGLUE 的口径：micro-F1 / macro-F1。"""

    accuracy: float
    micro_f1: float
    macro_f1: float
    macro_precision: float
    macro_recall: float
    n_samples: int
    n_classes: int
    per_class_f1: np.ndarray      # shape (n_classes,)
    support: np.ndarray           # shape (n_classes,)，每类的真实样本数

    def summary(self) -> str:
        """一行能贴进 notes 的摘要。"""
        return (
            f"micro-F1={self.micro_f1:.4f}  macro-F1={self.macro_f1:.4f}  "
            f"acc={self.accuracy:.4f}  macro-P/R={self.macro_precision:.4f}/{self.macro_recall:.4f}  "
            f"n={self.n_samples}  classes={self.n_classes}"
        )

    def vs_baseline(self, name: str = "TFIDF+SVM") -> str:
        """和 LexGLUE 已发表基线的差距。TODO

        从 compliance.ingestion.datasets.PUBLISHED_BASELINES 取数，
        返回类似 "micro-F1 0.862 vs TFIDF+SVM 0.870 (-0.008)"。
        """
        ref = PUBLISHED_BASELINES[name]
        diff = self.micro_f1 - ref['micro_f1']

        return f"micro-F1 {self.micro_f1:.3f} vs {name} {ref['micro_f1']:.3f} ({diff:+.3f})" 

def confusion_counts(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """返回每一类的 (TP, FP, FN)，各是 shape (n_classes,) 的整数数组。

    这是所有指标的地基。先把它写对，上面的都是除法。

    TODO(Day 3):
      对第 c 类：
        TP[c] = (y_true == c) & (y_pred == c) 的数量
        FP[c] = (y_true != c) & (y_pred == c) 的数量
        FN[c] = (y_true == c) & (y_pred != c) 的数量
      不要写 for 循环遍历样本 —— 6 万条会很慢。用 np.bincount 或广播。
    """
    true_counts = np.bincount(y_true, minlength=n_classes)
    pred_counts = np.bincount(y_pred, minlength=n_classes)
    tp = np.bincount(y_true[y_true == y_pred], minlength=n_classes)
    fp = pred_counts - tp
    fn = true_counts - tp
    return tp, fp, fn


def micro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """micro-F1：把所有类的 TP/FP/FN 先加总，再算一次 F1。

    含义：**每个样本权重相同**。大类主导结果。

    TODO(Day 3)
    注意：写完跑 tests/test_metrics.py，你会发现一个乍看很奇怪的现象。
          想清楚为什么之后写进 notes —— 这题面试出现频率极高。
    """
    tp, fp, fn = confusion_counts(y_true, y_pred, n_classes)
    micro_p = tp.sum() / (tp.sum() + fp.sum())               
    micro_r = tp.sum() / (tp.sum() + fn.sum())
    micro_f1_score = 2 * micro_p * micro_r / (micro_p + micro_r)

    return micro_f1_score


def _per_class_precision_recall_f1(
    tp: np.ndarray, fp: np.ndarray, fn: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每个类各自的 (precision, recall, f1)，0/0 按 0 处理且不报 RuntimeWarning。

    被 macro_f1() 和 evaluate() 共用，避免同一段安全除法逻辑抄两遍。
    """
    tp = tp.astype(float)
    fp = fp.astype(float)
    fn = fn.astype(float)

    denom_p = tp + fp
    precision = np.divide(tp, denom_p, out=np.zeros_like(tp), where=denom_p != 0)

    denom_r = tp + fn
    recall = np.divide(tp, denom_r, out=np.zeros_like(tp), where=denom_r != 0)

    denom_f1 = precision + recall
    f1 = np.divide(2 * precision * recall, denom_f1, out=np.zeros_like(tp), where=denom_f1 != 0)

    return precision, recall, f1


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """macro-F1：每类各算一次 F1，再取算术平均。

    含义：**每个类别权重相同**。小类和大类一样重要，所以对不平衡数据更严格。
    LEDGAR 上 BERT 的 micro 87.6 而 macro 只有 81.8 —— 差的 5.8 分全在长尾类上。
    """
    tp, fp, fn = confusion_counts(y_true, y_pred, n_classes)
    _, _, f1_per_class = _per_class_precision_recall_f1(tp, fp, fn)
    return f1_per_class.mean()


def evaluate(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> ClassificationMetrics:
    """一次算全所有指标，返回 ClassificationMetrics。"""
    tp, fp, fn = confusion_counts(y_true, y_pred, n_classes)
    precision, recall, f1_per_class = _per_class_precision_recall_f1(tp, fp, fn)
    support = tp + fn

    return ClassificationMetrics(
        accuracy=float((y_true == y_pred).mean()),
        micro_f1=micro_f1(y_true, y_pred, n_classes),
        macro_f1=float(f1_per_class.mean()),
        macro_precision=float(precision.mean()),
        macro_recall=float(recall.mean()),
        n_samples=len(y_true),
        n_classes=n_classes,
        per_class_f1=f1_per_class,
        support=support,
    )


def worst_classes(m: ClassificationMetrics, k: int = 10) -> list[tuple[int, float, int]]:
    """返回 F1 最低的 k 个类：[(class_id, f1, support), ...]。

    这个函数是给你自己看的：macro-F1 低的时候，**问题永远集中在少数几个类**。
    知道是哪几类，才知道该加数据、改特征、还是这几类本来就没法分。
    """
    ranked = sorted(
        zip(range(m.n_classes), m.per_class_f1, m.support),
        key=lambda item: item[1],
    )
    return ranked[:k]
