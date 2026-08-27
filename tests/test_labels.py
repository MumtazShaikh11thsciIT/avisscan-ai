"""Tests for the ICDR -> referral label mapping.

All fixtures in this test suite are synthetic and exist purely to exercise
code mechanics — they are not medical data.
"""

import numpy as np
import pytest

from aviscan.data.labels import (
    GRADE_TO_REFERRAL,
    NO_REFERRAL,
    REFERRAL,
    GradeError,
    map_grade_to_referral,
    referral_label_name,
)


def test_grade_zero_and_one_map_to_no_referral():
    assert map_grade_to_referral(0) == NO_REFERRAL
    assert map_grade_to_referral(1) == NO_REFERRAL


def test_grades_two_three_four_map_to_referral():
    assert map_grade_to_referral(2) == REFERRAL
    assert map_grade_to_referral(3) == REFERRAL
    assert map_grade_to_referral(4) == REFERRAL


def test_mapping_table_consistency():
    assert GRADE_TO_REFERRAL == {0: 0, 1: 0, 2: 1, 3: 1, 4: 1}


def test_array_mapping():
    grades = np.array([0, 1, 2, 3, 4, 0, 4])
    result = map_grade_to_referral(grades)
    assert isinstance(result, np.ndarray)
    assert result.dtype == np.int64
    np.testing.assert_array_equal(result, [0, 0, 1, 1, 1, 0, 1])


def test_messidor_range_grades_zero_to_three():
    # Messidor-2 / IDRiD only use grades 0-3; mapping must behave identically.
    np.testing.assert_array_equal(
        map_grade_to_referral(np.array([0, 1, 2, 3])), [0, 0, 1, 1]
    )


def test_out_of_range_grade_raises():
    with pytest.raises(GradeError):
        map_grade_to_referral(5)
    with pytest.raises(GradeError):
        map_grade_to_referral(-1)
    with pytest.raises(GradeError):
        map_grade_to_referral(np.array([0, 7]))


def test_non_integer_grade_raises():
    with pytest.raises(GradeError):
        map_grade_to_referral(1.5)
    with pytest.raises(GradeError):
        map_grade_to_referral(np.array([0.0, 2.7]))


def test_label_names():
    assert referral_label_name(0) == "no_referral"
    assert referral_label_name(1) == "referral"
    with pytest.raises(GradeError):
        referral_label_name(2)


def test_scalar_returns_python_int():
    assert isinstance(map_grade_to_referral(2), int)
