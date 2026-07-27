"""数据质量门禁 —— Day 2。

这是本项目的一个卖点：pipeline 自带体检，脏数据进不来。
`tests/fixtures/bad_dataset.csv` 就是那份原始假数据，现在它的职责变了：
**它是回归用例，用来证明门禁真的能拦住东西。**

测试我写好了，实现 loader.py 里的 profile() 让它们全绿。
"""

from pathlib import Path

import pandas as pd
import pytest

from compliance.ingestion.loader import DataProfile, load_raw, profile

FIXTURE = Path(__file__).parent / "fixtures" / "bad_dataset.csv"


@pytest.fixture
def bad() -> pd.DataFrame:
    return pd.read_csv(FIXTURE)


@pytest.fixture
def clean() -> pd.DataFrame:
    """一份健康的数据：全部唯一，标签无冲突。"""
    return pd.DataFrame(
        {
            "text": [f"provision number {i} about indemnification" for i in range(200)],
            "is_compliant": [i % 2 for i in range(200)],
        }
    )


# ── profile() 要算对 ────────────────────────────────────────

def test_profile_detects_duplicates(bad):
    p = profile(bad)
    assert isinstance(p, DataProfile)
    assert p.n_rows == 1000
    assert p.n_unique_texts == 119
    assert p.duplicate_rate == pytest.approx(0.881, abs=1e-3)


def test_profile_detects_label_conflicts(bad):
    assert profile(bad).n_conflicting_labels == 107


def test_profile_on_clean_data_is_all_zeros(clean):
    p = profile(clean)
    assert p.duplicate_rate == 0.0
    assert p.n_conflicting_labels == 0
    assert p.n_unique_texts == p.n_rows


def test_label_distribution_sums_to_one(bad):
    dist = profile(bad).label_distribution
    assert sum(dist.values()) == pytest.approx(1.0)
    assert max(dist.values()) == pytest.approx(0.681, abs=1e-3)


def test_summary_is_human_readable(bad):
    s = profile(bad).summary()
    assert isinstance(s, str) and len(s.splitlines()) >= 3
    assert "119" in s          # 关键数字要出现在摘要里，否则等于没体检


# ── load_raw() 的契约校验 ───────────────────────────────────

def test_load_raw_rejects_missing_columns(tmp_path):
    p = tmp_path / "x.csv"
    pd.DataFrame({"text": ["a"]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="is_compliant"):
        load_raw(p, required_columns=["text", "is_compliant"])


def test_load_raw_rejects_empty_file(tmp_path):
    p = tmp_path / "empty.csv"
    pd.DataFrame({"text": [], "is_compliant": []}).to_csv(p, index=False)
    with pytest.raises(ValueError):
        load_raw(p, required_columns=["text", "is_compliant"])


def test_load_raw_accepts_valid_file():
    df = load_raw(FIXTURE, required_columns=["text", "is_compliant"])
    assert len(df) == 1000


# ── 门禁本身 ────────────────────────────────────────────────
def test_gate_rejects_bad_dataset(bad):
    """门禁：重复率超阈值就拒收，并在报错里说清楚拒收原因。

    TODO: 实现 assert_usable()，让这条测试通过。
          想清楚阈值定多少、为什么 —— 面试会问"你怎么定这个数的"。
    """
    from compliance.ingestion.loader import DataQualityError, assert_usable

    with pytest.raises(DataQualityError, match="duplicate"):
        assert_usable(profile(bad), max_duplicate_rate=0.05)


def test_gate_accepts_clean_dataset(clean):
    from compliance.ingestion.loader import assert_usable

    assert_usable(profile(clean), max_duplicate_rate=0.05)   # 不抛异常即通过
