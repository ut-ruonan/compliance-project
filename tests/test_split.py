"""Day 1 的测试。先写测试再写实现 —— 这是三遍法第二遍的规矩。

现在全是 skip，你实现一个就删一个 skip。
"""

import pandas as pd
import pytest

from compliance.ml.split import make_group_split, make_random_split


@pytest.fixture
def toy() -> pd.DataFrame:
    """故意造一份和真实数据同构的玩具数据：文本重复 + 标签冲突。"""
    return pd.DataFrame(
        {
            "text": ["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["d"] * 10 + ["e"] * 10,
            "is_compliant": ([1] * 6 + [0] * 4) * 5,
        }
    )


def test_group_split_has_zero_leakage(toy):
    s = make_group_split(toy, test_size=0.4, random_state=0)
    assert s.leakage_rate == 0.0
    assert set(s.train["text"]) & set(s.test["text"]) == set()
    assert s.n_train_groups == 3
    assert s.n_test_groups == 2


def test_group_split_keeps_all_rows(toy):
    s = make_group_split(toy, test_size=0.4, random_state=0)
    assert len(s.train) + len(s.test) == len(toy)


def test_random_split_leaks_on_duplicated_text(toy):
    """对照组：随机切分在重复文本上必然泄漏。这条测试证明问题存在。"""
    s = make_random_split(toy, test_size=0.4, random_state=0)
    assert s.leakage_rate > 0.5