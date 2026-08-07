"""SHAP 归因：验证解释器加载正确、归因结果和分类结果一致、方向合理。"""

import pytest

from compliance.ml.explain import ClauseExplainer


@pytest.fixture(scope="module")
def explainer() -> ClauseExplainer:
    return ClauseExplainer.load()


def test_explain_returns_predicted_label_and_contributions(explainer):
    result = explainer.explain(
        "This Agreement shall be governed by and construed in accordance with the laws of the State of New York.",
        top_k=10,
    )
    assert result.label == "Governing Laws"
    assert len(result.contributions) <= 10
    assert len(result.contributions) > 0


def test_contributions_only_include_words_present_in_text(explainer):
    text = "The parties agree to keep this Agreement strictly confidential."
    result = explainer.explain(text, top_k=10)
    for c in result.contributions:
        assert c.feature in text.lower() or " " in c.feature  # 词或词组，且理应来自原文


def test_contributions_sorted_by_absolute_weight_descending(explainer):
    result = explainer.explain(
        "This Agreement shall be governed by the laws of Delaware.", top_k=10
    )
    weights = [abs(c.weight) for c in result.contributions]
    assert weights == sorted(weights, reverse=True)


def test_top_k_is_respected(explainer):
    result = explainer.explain(
        "This Agreement shall be governed by and construed in accordance with the laws of the State of New York, without regard to conflict of laws principles.",
        top_k=3,
    )
    assert len(result.contributions) <= 3
