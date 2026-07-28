"""Tests for the hand-feature confound baseline.

The point of src/features.py is to be the honest yardstick the CNN gets measured against, so a
silently broken extractor is worse than no extractor at all: it would make the CNN look good for
the wrong reason. These tests pin down the contract (shapes, names, no NaN leaking downstream,
determinism) and check the one number that can be verified from first principles, the heart rate
of a synthetic strip with beats placed at known positions.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from features import (  # noqa: E402
    FEATURE_NAMES,
    MAX_DISCARD_FRAC,
    _extract_raw,
    bootstrap_ci,
    extract_features,
)

FS = 100
LEN = 1000


def synthetic_ecg(bpm: float, fs: int = FS, n: int = LEN, noise: float = 0.0,
                  seed: int = 0) -> np.ndarray:
    """A crude but unambiguous beat train: Gaussian QRS bumps at an exact interval.

    Not a realistic ECG (no P or T waves), which is the point. The R peak positions are known
    exactly, so any detector that works at all has to recover the heart rate.
    """
    period = int(round(60.0 * fs / bpm))
    x = np.zeros(n, dtype=np.float64)
    t = np.arange(n)
    # Start half a period in so the first beat is not clipped by the edge of the window.
    for c in range(period // 2, n, period):
        x += np.exp(-0.5 * ((t - c) / 1.5) ** 2)
    if noise > 0:
        x += np.random.default_rng(seed).normal(0, noise, n)
    x = (x - x.mean()) / x.std()  # match the z-scoring in data/ptbxl_leadI.npz
    return x.astype(np.float32)


def test_shape_and_name_agreement():
    X = np.stack([synthetic_ecg(b) for b in (55.0, 70.0, 95.0)])
    F, names = extract_features(X, fs=FS)
    assert F.shape == (3, len(names))
    assert names == FEATURE_NAMES
    assert len(names) == len(set(names)), "feature names must be unique"
    assert F.dtype == np.float32


def test_no_nan_or_inf_in_output():
    rng = np.random.default_rng(0)
    X = np.stack([
        synthetic_ecg(60.0),
        synthetic_ecg(120.0, noise=0.3, seed=1),
        rng.normal(0, 1, LEN).astype(np.float32),   # pure noise, detection may misbehave
        np.zeros(LEN, dtype=np.float32),            # dead lead, detection must fail cleanly
    ])
    F, _ = extract_features(X, fs=FS)
    assert np.isfinite(F).all(), "imputation must leave no NaN or Inf for the models"


def test_flat_record_fails_detection_before_imputation():
    """A dead lead should produce NaN in the raw pass, not a fabricated heart rate."""
    X = np.stack([synthetic_ecg(60.0), np.zeros(LEN, dtype=np.float32)])
    raw = _extract_raw(X, fs=FS)
    assert np.isnan(raw[1, FEATURE_NAMES.index("hr_mean_bpm")])
    assert not np.isnan(raw[0, FEATURE_NAMES.index("hr_mean_bpm")])


def test_determinism():
    X = np.stack([synthetic_ecg(b, noise=0.2, seed=i) for i, b in enumerate((60.0, 80.0))])
    a, names_a = extract_features(X, fs=FS)
    b, names_b = extract_features(X.copy(), fs=FS)
    assert names_a == names_b
    np.testing.assert_array_equal(a, b)


def test_row_independence():
    """Feature values must not depend on which other records are in the batch."""
    x1, x2 = synthetic_ecg(60.0), synthetic_ecg(100.0)
    single = _extract_raw(x1[None, :], fs=FS)
    batch = _extract_raw(np.stack([x1, x2]), fs=FS)
    np.testing.assert_allclose(single[0], batch[0], rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("bpm", [50.0, 60.0, 75.0, 100.0, 120.0])
def test_known_heart_rate_recovered(bpm: float):
    X = synthetic_ecg(bpm)[None, :]
    F, names = extract_features(X, fs=FS)
    hr = F[0, names.index("hr_mean_bpm")]
    # Beat spacing is quantised to whole samples at 100 Hz, so the achievable rate is
    # 6000/round(6000/bpm) rather than bpm exactly. 2 bpm covers that plus slack.
    assert abs(hr - bpm) < 2.0, f"expected ~{bpm} bpm, got {hr:.1f}"


def test_sixty_bpm_exactly():
    """The headline sanity check: 10 beats one second apart must read as 60 bpm."""
    X = synthetic_ecg(60.0)[None, :]
    F, names = extract_features(X, fs=FS)
    assert abs(F[0, names.index("hr_mean_bpm")] - 60.0) < 0.5
    assert F[0, names.index("n_beats")] == 10
    assert abs(F[0, names.index("rr_mean_ms")] - 1000.0) < 5.0


def test_rr_variability_zero_for_regular_rhythm():
    F, names = extract_features(synthetic_ecg(60.0)[None, :], fs=FS)
    assert F[0, names.index("rr_sd_ms")] == pytest.approx(0.0, abs=1e-6)
    assert F[0, names.index("rr_rmssd_ms")] == pytest.approx(0.0, abs=1e-6)
    assert F[0, names.index("rr_cv")] == pytest.approx(0.0, abs=1e-6)


def test_rr_variability_positive_for_irregular_rhythm():
    """Jittered beat positions must raise SD and RMSSD above the regular-rhythm case."""
    rng = np.random.default_rng(3)
    t = np.arange(LEN)
    x = np.zeros(LEN)
    pos = 50
    while pos < LEN:
        x += np.exp(-0.5 * ((t - pos) / 1.5) ** 2)
        pos += 100 + int(rng.integers(-25, 26))
    x = ((x - x.mean()) / x.std()).astype(np.float32)
    F, names = extract_features(x[None, :], fs=FS)
    assert F[0, names.index("rr_sd_ms")] > 50.0
    assert F[0, names.index("rr_rmssd_ms")] > 50.0


def test_polarity_invariance():
    """Lead I is inverted in a fair number of records; HR must not depend on sign."""
    x = synthetic_ecg(75.0)
    up, _ = extract_features(x[None, :], fs=FS)
    down, names = extract_features((-x)[None, :], fs=FS)
    i = names.index("hr_mean_bpm")
    assert up[0, i] == pytest.approx(down[0, i], abs=0.5)


def test_band_power_tracks_a_known_tone():
    """A 2 Hz sine must put its relative power in the 0-5 Hz band, a 25 Hz sine in 15-40 Hz."""
    t = np.arange(LEN) / FS
    low = np.sin(2 * np.pi * 2.0 * t).astype(np.float32)
    high = np.sin(2 * np.pi * 25.0 * t).astype(np.float32)
    F, names = extract_features(np.stack([low, high]), fs=FS)
    assert F[0, names.index("relpow_0_5hz")] > 0.9
    assert F[1, names.index("relpow_15_40hz")] > 0.9


def test_relative_band_powers_are_actually_relative():
    """The three fractions are shares of one total, so they cannot sum past 1.

    Regression test. The 0-5 Hz mask used to start at freqs >= 0 while the denominator started
    at freqs > 0, so the DC bin was counted in the numerator only and the "fractions" were free
    to exceed 1 without anything noticing.
    """
    rng = np.random.default_rng(7)
    t = np.arange(LEN) / FS
    band = [FEATURE_NAMES.index(n) for n in ("relpow_0_5hz", "relpow_5_15hz", "relpow_15_40hz")]
    X = np.stack([
        np.sin(2 * np.pi * 2.0 * t),                       # inside the lowest band
        np.sin(2 * np.pi * 25.0 * t),                       # inside the highest band
        np.sin(2 * np.pi * 2.0 * t) + 10.0,                 # same tone, large DC offset
        rng.normal(0, 1, LEN),                              # broadband
        rng.normal(3.0, 0.5, LEN),                          # broadband, offset
        synthetic_ecg(60.0).astype(np.float64) + 2.0,       # beat train, offset
    ]).astype(np.float32)
    raw = _extract_raw(X, fs=FS)
    shares = raw[:, band]
    assert np.isfinite(shares).all()
    assert (shares >= 0.0).all(), f"a power share went negative: {shares}"
    assert (shares.sum(axis=1) <= 1.0 + 1e-6).all(), \
        f"relative band powers must sum to at most 1, got {shares.sum(axis=1)}"


@pytest.mark.parametrize("dc", [0.0, 1.0, 10.0, -25.0])
def test_band_powers_invariant_to_dc_offset(dc: float):
    """Adding a constant to a record must not change its relative band powers.

    A DC offset is not oscillation at any frequency, so it belongs to no band. The module
    docstring promises these features stay usable on un-normalised signals, and
    degrade_batch(renormalize=False) produces exactly those, so this cannot rely on the npz
    being z-scored. Before the fix a unit 2 Hz sine read 1.00 at dc=0, 5.00 at dc=1 and 401 at
    dc=10.
    """
    t = np.arange(LEN) / FS
    base = np.sin(2 * np.pi * 2.0 * t)
    band = [FEATURE_NAMES.index(n) for n in ("relpow_0_5hz", "relpow_5_15hz", "relpow_15_40hz")]
    ref = _extract_raw(base.astype(np.float32)[None, :], fs=FS)[0, band]
    got = _extract_raw((base + dc).astype(np.float32)[None, :], fs=FS)[0, band]
    np.testing.assert_allclose(got, ref, rtol=1e-6, atol=1e-9)
    assert ref[0] > 0.9, f"a 2 Hz tone should sit in the 0-5 Hz band, got {ref[0]:.3f}"
    assert got.sum() <= 1.0 + 1e-6


def _flaky_metric(n_failures: int):
    """A metric that raises ValueError on its first `n_failures` calls, then returns 1.0.

    Deterministic by call count rather than by resample content, so the discard total asserted
    below is exact instead of probabilistic.
    """
    state = {"calls": 0}

    def metric(*arrays) -> float:
        state["calls"] += 1
        if state["calls"] <= n_failures:
            raise ValueError("only one class present in y_true")
        return 1.0

    return metric


def test_bootstrap_ci_reports_discard_count():
    """Regression test: discards used to vanish, so a CI could rest on a handful of resamples."""
    y = np.arange(50.0)
    with pytest.warns(RuntimeWarning):
        ci = bootstrap_ci(_flaky_metric(200), y, y, n_boot=1000, seed=0)
    assert ci.n_discarded == 200
    assert ci.n_used == 800
    assert ci.n_used + ci.n_discarded == 1000


def test_bootstrap_ci_warns_when_many_resamples_discarded():
    y = np.arange(50.0)
    n_bad = int(MAX_DISCARD_FRAC * 1000) + 50
    with pytest.warns(RuntimeWarning, match=r"discarded \d+/1000 resamples"):
        ci = bootstrap_ci(_flaky_metric(n_bad), y, y, n_boot=1000, seed=0)
    assert ci.n_discarded == n_bad


def test_bootstrap_ci_silent_when_nothing_is_discarded():
    """A healthy bootstrap must stay quiet, or the warning becomes noise people filter out."""
    y = np.arange(50.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ci = bootstrap_ci(_flaky_metric(0), y, y, n_boot=200, seed=0)
    assert ci.n_discarded == 0
    assert ci.n_used == 200


def test_bootstrap_ci_raises_when_every_resample_fails():
    """A metric that never succeeds is a bug; it must not come back as a NaN interval."""
    y = np.arange(50.0)
    with pytest.raises(ValueError, match="all 200 resamples were discarded"):
        bootstrap_ci(_flaky_metric(200), y, y, n_boot=200, seed=0)


def test_bootstrap_ci_counts_non_finite_metric_values():
    """Returning NaN is the same silent failure as raising, so it is counted the same way."""
    y = np.arange(50.0)
    state = {"calls": 0}

    def metric(*arrays) -> float:
        state["calls"] += 1
        return np.nan if state["calls"] <= 300 else 2.0

    with pytest.warns(RuntimeWarning):
        ci = bootstrap_ci(metric, y, y, n_boot=1000, seed=0)
    assert ci.n_discarded == 300
    assert ci.lo == pytest.approx(2.0)


def test_bootstrap_ci_endpoints_stay_indexable():
    """lo/hi keep positions 0 and 1 so existing index-based callers are not broken."""
    rng = np.random.default_rng(1)
    y = rng.normal(60.0, 10.0, 200)
    p = y + rng.normal(0, 3.0, 200)
    ci = bootstrap_ci(lambda a, b: float(np.mean(np.abs(a - b))), y, p, n_boot=200, seed=0)
    assert ci[0] == ci.lo and ci[1] == ci.hi
    assert ci.lo < ci.hi
    assert ci.n_discarded == 0


def test_bootstrap_ci_survives_realistic_single_class_resamples():
    """The case the original except clause was written for still works, now with a count."""
    from sklearn.metrics import roc_auc_score

    y = np.zeros(20)
    y[0] = 1.0  # ~36% of resamples of size 20 miss the only positive
    scores = np.linspace(0.0, 1.0, 20)
    with pytest.warns(RuntimeWarning):
        ci = bootstrap_ci(roc_auc_score, y, scores, n_boot=1000, seed=0)
    assert 0 < ci.n_discarded < 1000
    assert 0.0 <= ci.lo <= ci.hi <= 1.0


def test_rejects_wrong_rank():
    with pytest.raises(ValueError):
        _extract_raw(np.zeros(LEN, dtype=np.float32), fs=FS)


def test_real_data_features_are_physiological():
    """Guard against a detector that technically runs but reports nonsense on PTB-XL."""
    npz = Path(__file__).resolve().parents[1] / "data" / "ptbxl_leadI.npz"
    if not npz.exists():
        pytest.skip("data/ptbxl_leadI.npz not built")
    X = np.load(npz)["X"][:400]
    F, names = extract_features(X, fs=FS)
    assert np.isfinite(F).all()
    hr = F[:, names.index("hr_mean_bpm")]
    assert 60.0 < np.median(hr) < 90.0, f"median HR {np.median(hr):.1f} bpm is not plausible"
    assert np.mean((hr > 30.0) & (hr < 200.0)) > 0.98
    qrs = F[:, names.index("qrs_width_ms")]
    assert 20.0 < np.median(qrs) < 200.0
