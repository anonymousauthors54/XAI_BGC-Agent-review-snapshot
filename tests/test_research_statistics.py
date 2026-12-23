"""Test paired confidence intervals and multiple-comparison correction."""

import pytest

from src.experiments.statistics import (
    holm_bonferroni,
    mcnemar_exact,
    paired_bootstrap_difference,
)


def test_paired_bootstrap_preserves_identical_pairs():
    outcome = paired_bootstrap_difference(
        [1, 0, 1, 0],
        [1, 0, 1, 0],
        n_bootstrap=100,
    )

    assert outcome.difference == 0.0
    assert outcome.lower == 0.0
    assert outcome.upper == 0.0


def test_exact_mcnemar_counts_discordant_pairs():
    outcome = mcnemar_exact([1, 1, 1, 0], [0, 0, 1, 1])

    assert outcome.a_only_correct == 2
    assert outcome.b_only_correct == 1
    assert outcome.discordant == 3
    assert outcome.p_value == pytest.approx(1.0)


def test_holm_bonferroni_preserves_input_order():
    assert holm_bonferroni([0.04, 0.01, 0.03]) == pytest.approx((0.06, 0.03, 0.06))
