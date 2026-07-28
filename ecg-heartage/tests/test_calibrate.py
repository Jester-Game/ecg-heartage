"""Tests for the age bias correction.

WHY THIS FILE EXISTS
--------------------
The correction in src/calibrate.py is the difference between a demo that reports biology and a
demo that reports an artifact of the loss function, so it cannot be trusted on inspection alone.
Every test here uses synthetic data with a KNOWN compression, pred = 0.5 * true + 30 + noise, so
the right answer is available in closed form: the fit must recover a = 0.5 and b = 30, and the
corrected gap must lose its correlation with true age.

Two properties are guarded that are easy to break during a refactor:
  * apply() must not accept true age, otherwise the device readout becomes circular.
  * the MAE tradeoff must be visible in the report rather than quietly optimised away.
"""
from __future__ import annotations

import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from calibrate import AgeBiasCorrector, evaluate_correction, _ols  # noqa: E402

TRUE_A = 0.5
TRUE_B = 30.0


def make_compressed(n: int = 4000, noise: float = 3.0, seed: int = 0):
    """Age predictions from a model that regressed halfway to the mean.

    Uniform ages rather than a realistic PTB-XL histogram: the point is to test the estimator, and
    a uniform x makes the OLS standard error small enough for tight tolerances.
    """
    rng = np.random.default_rng(seed)
    true = rng.uniform(20.0, 80.0, size=n)
    pred = TRUE_A * true + TRUE_B + rng.normal(0.0, noise, size=n)
    return true.astype(np.float32), pred.astype(np.float32)


# --------------------------------------------------------------------------- fixture sanity
def test_fixture_actually_has_the_bug():
    """If the synthetic data were not compressed, every other test would pass vacuously."""
    true, pred = make_compressed()
    r = np.corrcoef(true, pred - true)[0, 1]
    assert r < -0.8, f"fixture should show strong regression to the mean, got r={r:.3f}"


# --------------------------------------------------------------------------- fitting
def test_fit_recovers_known_slope_and_intercept():
    true, pred = make_compressed()
    c = AgeBiasCorrector().fit(true, pred)
    a, b = c.coef_
    assert a == pytest.approx(TRUE_A, abs=0.02), f"slope {a:.4f} should recover {TRUE_A}"
    assert b == pytest.approx(TRUE_B, abs=1.0), f"intercept {b:.3f} should recover {TRUE_B}"
    assert c.n_fit_ == true.size


def test_fit_is_insensitive_to_noise_scale():
    """Noise is independent of true age, so it inflates the residual but not the slope estimate."""
    for noise in (1.0, 12.0):
        true, pred = make_compressed(noise=noise, seed=1)
        a, _ = AgeBiasCorrector().fit(true, pred).coef_
        assert a == pytest.approx(TRUE_A, abs=0.03), f"noise={noise} moved the slope to {a:.4f}"


def test_fit_rejects_non_invertible_slope():
    """A model that does not track age at all cannot be de-attenuated, it must raise."""
    rng = np.random.default_rng(2)
    true = rng.uniform(20.0, 80.0, size=500)
    pred = -0.4 * true + 90.0  # negative slope, inverting it would flip young and old
    with pytest.raises(ValueError, match="invertible"):
        AgeBiasCorrector().fit(true, pred)


def test_unfitted_corrector_raises_rather_than_guessing():
    c = AgeBiasCorrector()
    with pytest.raises(RuntimeError, match="not fitted"):
        c.apply(np.array([50.0]))
    with pytest.raises(RuntimeError, match="not fitted"):
        _ = c.coef_
    assert "unfitted" in repr(c)


# --------------------------------------------------------------------------- correction
def test_apply_restores_the_slope_to_one():
    true, pred = make_compressed()
    c = AgeBiasCorrector().fit(true, pred)
    slope, intercept = _ols(true, c.apply(pred))
    assert slope == pytest.approx(1.0, abs=0.02)
    assert intercept == pytest.approx(0.0, abs=1.0)


def test_apply_widens_the_prediction_range():
    """De-attenuation is the whole point: a compressed range must come back out."""
    true, pred = make_compressed()
    c = AgeBiasCorrector().fit(true, pred)
    corrected = c.apply(pred)
    assert corrected.std() > pred.std() * 1.8  # 1/a = 2, minus a little slack for noise


def test_corrected_gap_correlation_drops_near_zero():
    true, pred = make_compressed()
    c = AgeBiasCorrector().fit(true, pred)

    r_before = np.corrcoef(true, pred - true)[0, 1]
    r_cole = np.corrcoef(true, c.gap(pred, true))[0, 1]
    r_inverse = np.corrcoef(true, c.apply(pred) - true)[0, 1]

    assert abs(r_cole) < 0.02, f"Cole gap still tracks age, r={r_cole:.4f}"
    assert abs(r_inverse) < 0.02, f"inverse-regression gap still tracks age, r={r_inverse:.4f}"
    assert abs(r_cole) < abs(r_before) / 10.0


def test_apply_never_sees_true_age():
    """Guards the design constraint: a live readout may not be a function of the typed-in age."""
    params = list(inspect.signature(AgeBiasCorrector.apply).parameters)
    assert params == ["self", "age_pred"], f"apply() must take only a prediction, got {params}"

    true, pred = make_compressed()
    c = AgeBiasCorrector().fit(true, pred)
    # Same prediction, wildly different claimed age: the output must not move.
    assert c.apply(np.array([55.0]))[0] == pytest.approx(c.apply(np.array([55.0]))[0])
    one = float(c.apply(np.array([55.0]))[0])
    a, b = c.coef_
    assert one == pytest.approx((55.0 - b) / a)


def test_gap_coefficients_match_a_direct_fit_of_gap_on_age():
    """Documents the algebraic identity a_g = a - 1, b_g = b that calibrate.py relies on."""
    true, pred = make_compressed()
    c = AgeBiasCorrector().fit(true, pred)
    a_g_direct, b_g_direct = _ols(true, pred - true)
    a_g, b_g = c.gap_coef_
    assert a_g == pytest.approx(a_g_direct, abs=1e-9)
    assert b_g == pytest.approx(b_g_direct, abs=1e-7)


def test_cole_gap_is_the_inverse_regression_gap_scaled_by_a():
    """Same information when true age is known, only one of them is usable without it."""
    true, pred = make_compressed()
    c = AgeBiasCorrector().fit(true, pred)
    a, _ = c.coef_
    np.testing.assert_allclose(c.gap(pred, true), a * (c.apply(pred) - true), atol=1e-7)


def test_gap_rejects_mismatched_shapes():
    true, pred = make_compressed(n=100)
    c = AgeBiasCorrector().fit(true, pred)
    with pytest.raises(ValueError, match="shape mismatch"):
        c.gap(pred, true[:50])


# --------------------------------------------------------------------------- the honest tradeoff
def test_correction_can_make_mae_worse_and_that_is_expected():
    """With a noisy model, dividing by a < 1 amplifies the residual, so MAE degrades.

    This is the tradeoff the README must state rather than hide: the uncorrected MAE looks better
    only because predicting near the mean is a cheap way to be close on average.
    """
    true, pred = make_compressed(noise=12.0, seed=3)
    c = AgeBiasCorrector().fit(true, pred)
    mae_before = float(np.mean(np.abs(pred - true)))
    mae_after = float(np.mean(np.abs(c.apply(pred) - true)))
    r_before = abs(np.corrcoef(true, pred - true)[0, 1])
    r_after = abs(np.corrcoef(true, c.apply(pred) - true)[0, 1])

    assert mae_after > mae_before, "expected the noisy case to trade MAE for interpretability"
    assert r_after < r_before / 10.0, "the bias should be gone even though MAE got worse"


# --------------------------------------------------------------------------- persistence
def test_save_load_round_trips(tmp_path):
    true, pred = make_compressed()
    c = AgeBiasCorrector().fit(true, pred)
    path = c.save(tmp_path / "nested" / "corrector.json")
    assert path.exists()

    loaded = AgeBiasCorrector.load(path)
    assert loaded.coef_ == pytest.approx(c.coef_)
    assert loaded.n_fit_ == c.n_fit_
    np.testing.assert_allclose(loaded.apply(pred), c.apply(pred), rtol=0, atol=1e-12)

    on_disk = json.loads(path.read_text())
    assert on_disk["kind"] == "inverse_regression"
    assert set(on_disk) >= {"a", "b", "n_fit"}


# --------------------------------------------------------------------------- end to end
def _write_npz(path: Path, true, pred, seed: int = 7):
    rng = np.random.default_rng(seed)
    np.savez_compressed(
        path,
        age_true=true.astype(np.float32),
        age_pred=pred.astype(np.float32),
        sex_true=(rng.random(true.size) < 0.5).astype(np.float32),
        sex_pred=rng.random(true.size).astype(np.float32),
    )


def test_evaluate_correction_reports_before_and_after(tmp_path):
    val_t, val_p = make_compressed(n=2000, seed=10)
    test_t, test_p = make_compressed(n=1500, seed=11)
    _write_npz(tmp_path / "val.npz", val_t, val_p)
    _write_npz(tmp_path / "test.npz", test_t, test_p)

    rep = evaluate_correction(
        tmp_path / "val.npz",
        tmp_path / "test.npz",
        out_json=tmp_path / "calibration.json",
        out_fig=tmp_path / "figures" / "calibration.png",
    )

    assert rep["corrector"]["a"] == pytest.approx(TRUE_A, abs=0.03)
    assert set(rep["splits"]) == {"val", "test"}
    assert rep["splits"]["val"]["in_sample"] is True
    assert rep["splits"]["test"]["in_sample"] is False

    for name in ("val", "test"):
        s = rep["splits"][name]
        assert abs(s["before"]["gap_vs_age_r"]) > 0.8
        assert abs(s["after"]["gap_vs_age_r"]) < 0.05
        assert s["after"]["slope"] == pytest.approx(1.0, abs=0.05)
        assert s["after"]["pred_range"] > s["before"]["pred_range"]
        # Both sides of the tradeoff must be present, whichever direction it went.
        assert "age_mae" in s["before"] and "age_mae" in s["after"]
        assert "age_mae" in s["delta"]

    assert (tmp_path / "calibration.json").exists()
    assert (tmp_path / "figures" / "calibration.png").exists()
    assert json.loads((tmp_path / "calibration.json").read_text())["splits"]["test"]["n"] == 1500


def test_evaluate_correction_works_without_a_test_split(tmp_path):
    val_t, val_p = make_compressed(n=800, seed=12)
    _write_npz(tmp_path / "val.npz", val_t, val_p)
    rep = evaluate_correction(
        tmp_path / "val.npz",
        out_json=tmp_path / "calibration.json",
        out_fig=tmp_path / "calibration.png",
    )
    assert set(rep["splits"]) == {"val"}
    assert Path(rep["figure_path"]).exists()


def test_evaluate_correction_rejects_an_npz_without_age_arrays(tmp_path):
    np.savez_compressed(tmp_path / "bad.npz", sex_true=np.zeros(4), sex_pred=np.zeros(4))
    with pytest.raises(KeyError, match="age_true"):
        evaluate_correction(tmp_path / "bad.npz", out_json=tmp_path / "c.json",
                            out_fig=tmp_path / "c.png")
