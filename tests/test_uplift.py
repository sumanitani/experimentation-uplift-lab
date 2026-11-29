import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import app
from uplift.model import values
from uplift.statistics import adjust, effect, ratio_variance, sample_per_arm, simulation


def test_welch_multiplicity_and_sample_size():
    contrast = effect([3, 4, 5, 6], [1, 2, 3, 4])
    assert contrast["effect"] == 2
    assert contrast["low"] < 2 < contrast["high"]
    assert adjust([0.03, 0.01, 0.04], "holm") == pytest.approx([0.06, 0.03, 0.06])
    assert adjust([0.03, 0.01, 0.04], "bh") == pytest.approx([0.04, 0.03, 0.04])
    assert sample_per_arm(0.1, 0.01) > sample_per_arm(0.1, 0.02)
    with pytest.raises(ValueError):
        ratio_variance([1, 2], [0, 0])


def test_known_null_calibration():
    result = simulation(1500, 47)
    assert 0.92 < result["coverage"] < 0.98
    assert 0.025 < result["fixed_false_positive"] < 0.075
    assert result["naive_peeking"] > 0.10
    assert result["alpha_spending"] < 0.07
    assert abs(result["cuped_bias"]) < 0.02


def test_incremental_policy_value_is_costed_only_for_contacts():
    value, _ = values(
        np.array([0.6, 0.4]),
        np.array([1, 0]),
        np.array([1, 1]),
        0.5,
        {
            "conversion_margin": 5,
            "contact_cost": 1,
        },
    )
    assert value.tolist() == [9, 0]


def test_target_api_requires_valid_treatment_features():
    result = TestClient(app).post(
        "/target", json={"history": 1, "recency": 0, "mens": 0, "womens": 0, "newbie": 0}
    )
    assert result.status_code == 422
