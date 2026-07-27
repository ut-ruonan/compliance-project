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
        """一行能贴进 notes 的摘要。TODO"""
        raise NotImplementedError

    def vs_baseline(self, name: str = "TFIDF+SVM") -> str:
        """和 LexGLUE 已发表基线的差距。TODO

        从 compliance.ingestion.datasets.PUBLISHED_BASELINES 取数，
        返回类似 "micro-F1 0.862 vs TFIDF+SVM 0.870 (-0.008)"。
        """
        raise NotImplementedError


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
    raise NotImplementedError


def micro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """micro-F1：把所有类的 TP/FP/FN 先加总，再算一次 F1。

    含义：**每个样本权重相同**。大类主导结果。

    TODO(Day 3)
    注意：写完跑 tests/test_metrics.py，你会发现一个乍看很奇怪的现象。
          想清楚为什么之后写进 notes —— 这题面试出现频率极高。
    """
    raise NotImplementedError


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    """macro-F1：每类各算一次 F1，再取算术平均。

    含义：**每个类别权重相同**。小类和大类一样重要，所以对不平衡数据更严格。
    LEDGAR 上 BERT 的 micro 87.6 而 macro 只有 81.8 —— 差的 5.8 分全在长尾类上。

    TODO(Day 3)
    坑：某个类的 TP+FP == 0（模型从没预测过它）时 precision 是 0/0。
        约定按 0 处理，并且**不要让 numpy 打一堆 RuntimeWarning**。
    """
    raise NotImplementedError


def evaluate(
    y_true: np.ndarray, y_pred: np.ndarray, n_classes: int
) -> ClassificationMetrics:
    """一次算全所有指标，返回 ClassificationMetrics。

    TODO(Day 3)
    """
    raise NotImplementedError


def worst_classes(m: ClassificationMetrics, k: int = 10) -> list[tuple[int, float, int]]:
    """返回 F1 最低的 k 个类：[(class_id, f1, support), ...]。

    这个函数是给你自己看的：macro-F1 低的时候，**问题永远集中在少数几个类**。
    知道是哪几类，才知道该加数据、改特征、还是这几类本来就没法分。

    TODO(Day 3)
    """
    raise NotImplementedError
