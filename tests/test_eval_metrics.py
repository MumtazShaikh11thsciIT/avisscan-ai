"""Unit tests for aviscan.eval.metrics."""

import numpy as np
import pytest

from aviscan.eval.metrics import (
    binary_metrics,
    confusion_matrix,
    pr_auc,
    rankdata,
    roc_auc,
    select_threshold,
)


class TestConfusionMatrix:
    def test_perfect(self):
        cm = confusion_matrix([0, 0, 1, 1], [0, 0, 1, 1])
        assert cm.tolist() == [[2, 0], [0, 2]]

    def test_mixed(self):
        cm = confusion_matrix([0, 0, 0, 1, 1], [0, 1, 1, 0, 1])
        assert cm.tolist() == [[1, 2], [1, 1]]

    def test_length_mismatch_raises(self):
        with pytest.raises(ValueError):
            confusion_matrix([0, 1], [0])


class TestRocAuc:
    def test_perfect_separation(self):
        assert roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)

    def test_reversed(self):
        assert roc_auc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) == pytest.approx(0.0)

    def test_all_ties(self):
        assert roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)

    def test_single_class_nan(self):
        assert np.isnan(roc_auc([0, 0, 0], [0.1, 0.2, 0.3]))

    def test_rank_formula(self):
        y = [0, 0, 0, 1, 1]
        p = [0.2, 0.4, 0.6, 0.3, 0.9]
        auc = roc_auc(y, p)
        ranks = rankdata(p)
        expected = (ranks[[3, 4]].sum() - 2 * 3 / 2.0) / (2 * 3)
        assert auc == pytest.approx(expected)


class TestPrAuc:
    def test_perfect(self):
        assert pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)

    def test_bounds(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        p = rng.random(200)
        assert 0.0 <= pr_auc(y, p) <= 1.0

    def test_no_positives_nan(self):
        assert np.isnan(pr_auc([0, 0, 0], [0.5, 0.5, 0.5]))


class TestSelectThreshold:
    def test_youden_separates_classes(self):
        t = select_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        assert 0.2 < t <= 0.8

    def test_fixed_half(self):
        assert select_threshold([0, 1], [0.4, 0.6], method="0.5") == 0.5

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError):
            select_threshold([0, 1], [0.5, 0.5], method="nope")


class TestBinaryMetrics:
    def test_known_case(self):
        m = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)
        assert m["sensitivity"] == pytest.approx(1.0)
        assert m["specificity"] == pytest.approx(1.0)
        assert m["precision"] == pytest.approx(1.0)
        assert m["f1"] == pytest.approx(1.0)
        assert m["confusion_matrix"] == [[2, 0], [0, 2]]
        assert m["threshold"] == 0.5
        assert m["n_pos"] == 2 and m["n_neg"] == 2

    def test_threshold_auto(self):
        m = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
        assert m["threshold"] > 0.2

    def test_all_negative(self):
        m = binary_metrics([0, 0, 0], [0.1, 0.2, 0.3], threshold=0.5)
        assert m["n_pos"] == 0
        assert np.isnan(m["sensitivity"])
        assert m["specificity"] == pytest.approx(1.0)
