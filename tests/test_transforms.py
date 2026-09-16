from __future__ import annotations

from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from volume_forecast.transforms import LogInverter, to_log


class TestLogInverterFit:
    def test_naive_has_unit_factor(self):
        inverter = LogInverter.fit(np.array([0.5, -0.5, 1.0]), kind="naive")
        assert inverter.kind == "naive"
        assert inverter.factor == 1.0

    def test_smearing_is_the_mean_of_exponentiated_residuals(self):
        resid = np.array([-0.2, 0.0, 0.3])
        inverter = LogInverter.fit(resid, kind="smearing")
        assert inverter.kind == "smearing"
        assert inverter.factor == pytest.approx(float(np.mean(np.exp(resid))))

    def test_smearing_factor_exceeds_one_for_centred_residuals(self):
        # Jensen's inequality: mean(exp(e)) > exp(mean(e)) = 1 for centred noise.
        resid = np.random.default_rng(0).normal(0.0, 0.3, 5000)
        assert LogInverter.fit(resid - resid.mean()).factor > 1.0

    def test_lognormal_uses_half_the_sample_variance(self):
        resid = np.array([-0.4, 0.1, 0.2, 0.3])
        inverter = LogInverter.fit(resid, kind="lognormal")
        assert inverter.kind == "lognormal"
        assert inverter.factor == pytest.approx(float(np.exp(0.5 * np.var(resid, ddof=1))))

    def test_smearing_is_the_default_kind(self):
        assert LogInverter.fit(np.array([0.1, 0.2])).kind == "smearing"

    def test_non_finite_residuals_are_dropped(self):
        resid = np.array([0.1, np.nan, 0.2, np.inf, -np.inf])
        finite = LogInverter.fit(resid)
        assert finite.factor == pytest.approx(float(np.mean(np.exp([0.1, 0.2]))))

    def test_all_non_finite_residuals_fall_back_to_naive(self):
        inverter = LogInverter.fit(np.array([np.nan, np.inf]))
        assert (inverter.kind, inverter.factor) == ("naive", 1.0)

    def test_empty_residuals_fall_back_to_naive(self):
        assert LogInverter.fit(np.array([])).kind == "naive"

    def test_unknown_kind_is_rejected(self):
        with pytest.raises(ValueError, match="unknown correction kind"):
            LogInverter.fit(np.array([0.1, 0.2]), kind="bogus")

    def test_unknown_kind_is_tolerated_when_there_is_nothing_to_fit(self):
        # The empty short-circuit runs before the kind is validated.
        assert LogInverter.fit(np.array([]), kind="bogus").kind == "naive"

    def test_inverter_is_immutable(self):
        inverter = LogInverter.fit(np.array([0.1]))
        with pytest.raises(FrozenInstanceError):
            inverter.factor = 2.0  # type: ignore[misc]


class TestLogInverterCall:
    def test_naive_inversion_is_plain_exponentiation(self):
        inverter = LogInverter(factor=1.0, kind="naive")
        log_pred = np.array([0.0, 1.0, 2.0])
        assert inverter(log_pred) == pytest.approx(np.exp(log_pred))

    def test_factor_scales_the_exponentiated_prediction(self):
        inverter = LogInverter(factor=1.25, kind="smearing")
        assert inverter(np.array([0.0, np.log(4.0)])) == pytest.approx([1.25, 5.0])

    def test_accepts_lists_and_returns_an_array(self):
        out = LogInverter(factor=1.0, kind="naive")([0.0, 0.0])
        assert isinstance(out, np.ndarray)
        assert out.tolist() == [1.0, 1.0]

    def test_round_trip_through_to_log_recovers_the_volume(self):
        volume = np.array([1.0e6, 2.5e6, 9.0e5])
        inverter = LogInverter(factor=1.0, kind="naive")
        assert inverter(to_log(volume)) == pytest.approx(volume)


class TestToLog:
    def test_matches_numpy_log(self):
        volume = np.array([1.0, np.e, 100.0])
        assert to_log(volume) == pytest.approx(np.log(volume))

    def test_casts_integer_input_to_float(self):
        assert to_log(np.array([1, 2, 3])).dtype == np.float64
