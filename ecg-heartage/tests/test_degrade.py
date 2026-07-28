"""Correctness tests for the cheap-front-end signal chain in src/degrade.py.

WHY THIS FILE EXISTS
degrade.py is the scientific core of the project: every claim of the form "performance drops
from X to Y when the SNR falls to 15 dB" is only as trustworthy as the code that produced the
15 dB. A silent bug here does not crash anything, it just produces a plausible-looking wrong
dose-response curve. So each stage is tested against its own physical definition rather than
against a golden output file: the low-pass must actually remove high-frequency power, the
requested SNR must be measurable back out of the result, the quantizer must actually produce
2**bits levels.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from degrade import PRESETS, degrade_batch, measure_snr_db  # noqa: E402

FS = 100
LEN = 1000


def synthetic_ecg(n: int = 8, length: int = LEN, seed: int = 1) -> np.ndarray:
    """Spiky, z-scored, ECG-like test signal. Not a real ECG, just something with structure.

    Deliberately contains no sub-1 Hz component: the drift tests measure power in a narrow
    low-frequency bin, and a slow component in the fixture would leak into that bin and could
    cancel or reinforce the injected wander depending on its phase.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(length) / FS
    x = np.zeros((n, length))
    for i in range(n):
        rate = rng.uniform(0.9, 1.4)  # beats per second
        x[i] = np.exp(-((np.sin(np.pi * rate * t)) ** 2) * 60.0)  # narrow recurring spikes
    x += 0.02 * rng.standard_normal((n, length))
    x = (x - x.mean(axis=-1, keepdims=True)) / x.std(axis=-1, keepdims=True)
    return x.astype(np.float32)


def band_power(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Mean power of each record inside [lo, hi) Hz, via the periodogram."""
    spec = np.abs(np.fft.rfft(np.asarray(x, dtype=np.float64), axis=-1)) ** 2
    freq = np.fft.rfftfreq(x.shape[-1], d=1.0 / FS)
    sel = (freq >= lo) & (freq < hi)
    return spec[..., sel].sum(axis=-1)


# --------------------------------------------------------------------------- contract
def test_shape_and_dtype_preserved():
    x = synthetic_ecg()
    y = degrade_batch(x, fs=FS, seed=0, **PRESETS["ad8232_typical"])
    assert y.shape == x.shape
    assert y.dtype == np.float32
    assert np.isfinite(y).all()


def test_noop_when_all_effects_none():
    x = synthetic_ecg()
    y = degrade_batch(x, fs=FS, seed=0)
    assert y is not x, "must not hand back the caller's buffer"
    np.testing.assert_array_equal(y, x)
    # The "clinical" preset is the reference arm of every experiment, so it has to be an exact
    # identity even though renormalize defaults to True.
    np.testing.assert_array_equal(degrade_batch(x, **PRESETS["clinical"]), x)


def test_float64_input_accepted_and_downcast():
    x = synthetic_ecg().astype(np.float64)
    y = degrade_batch(x, fs=FS, seed=0, snr_db=20.0)
    assert y.dtype == np.float32
    assert y.shape == x.shape


# --------------------------------------------------------------------------- determinism
def test_same_seed_identical_output():
    x = synthetic_ecg()
    cfg = PRESETS["ad8232_poor"]
    a = degrade_batch(x, fs=FS, seed=7, **cfg)
    b = degrade_batch(x, fs=FS, seed=7, **cfg)
    np.testing.assert_array_equal(a, b)


def test_different_seed_differs():
    x = synthetic_ecg()
    cfg = PRESETS["ad8232_poor"]
    a = degrade_batch(x, fs=FS, seed=7, **cfg)
    b = degrade_batch(x, fs=FS, seed=8, **cfg)
    assert not np.array_equal(a, b)


def test_effect_streams_are_independent():
    """Turning EMG on must not change the baseline-wander realisation.

    Ablations are only paired if each effect draws from its own sub-stream. If they shared one
    generator, adding EMG would shift the wander phases and the two runs would differ for a
    reason that has nothing to do with EMG.
    """
    x = synthetic_ecg(n=4)
    wander_only = degrade_batch(x, fs=FS, seed=3, wander_amp=0.3, renormalize=False)
    with_emg = degrade_batch(x, fs=FS, seed=3, wander_amp=0.3, emg_amp=0.1, renormalize=False)
    emg_component = with_emg - wander_only
    # If the streams were shared, the difference would carry leftover wander energy below 1 Hz.
    # With independent streams it is pure EMG, so the sub-1 Hz share is negligible.
    assert band_power(emg_component, 0.0, 1.0).sum() < 1e-3 * band_power(
        emg_component, 20.0, 45.0
    ).sum()


# --------------------------------------------------------------------------- bandwidth
def test_lowpass_attenuates_high_frequency():
    t = np.arange(LEN) / FS
    x = np.sin(2 * np.pi * 45.0 * t)[None, :].astype(np.float32)
    y = degrade_batch(x, fs=FS, lowpass_hz=20.0, renormalize=False)
    retained = band_power(y, 40.0, 50.0) / band_power(x, 40.0, 50.0)
    assert retained[0] < 0.01, f"45 Hz tone should be crushed by a 20 Hz low-pass, kept {retained[0]:.4f}"


def test_lowpass_preserves_in_band_content():
    t = np.arange(LEN) / FS
    x = np.sin(2 * np.pi * 5.0 * t)[None, :].astype(np.float32)
    y = degrade_batch(x, fs=FS, lowpass_hz=20.0, renormalize=False)
    retained = band_power(y, 3.0, 8.0) / band_power(x, 3.0, 8.0)
    assert retained[0] > 0.9, f"5 Hz tone should pass a 20 Hz low-pass, kept {retained[0]:.4f}"


def test_highpass_attenuates_drift():
    t = np.arange(LEN) / FS
    x = np.sin(2 * np.pi * 0.1 * t)[None, :].astype(np.float32)
    y = degrade_batch(x, fs=FS, highpass_hz=1.0, renormalize=False)
    retained = band_power(y, 0.0, 0.5) / band_power(x, 0.0, 0.5)
    assert retained[0] < 0.05, f"0.1 Hz drift should not survive a 1 Hz high-pass, kept {retained[0]:.4f}"


@pytest.mark.parametrize("kwargs", [
    {"lowpass_hz": 60.0},      # above Nyquist
    {"lowpass_hz": 50.0},      # exactly Nyquist
    {"highpass_hz": 55.0},
    {"lowpass_hz": 0.0},
    {"lowpass_hz": -5.0},
    {"lowpass_hz": 10.0, "highpass_hz": 20.0},   # inverted pass band
    {"wander_amp": 0.1, "wander_hz": 80.0},      # drift above Nyquist
])
def test_bad_frequency_args_raise(kwargs):
    x = synthetic_ecg(n=2)
    with pytest.raises(ValueError):
        degrade_batch(x, fs=FS, **kwargs)


def test_wander_hz_without_amp_raises():
    """A config typo must fail loudly rather than quietly produce a no-wander run."""
    with pytest.raises(ValueError):
        degrade_batch(synthetic_ecg(n=2), fs=FS, wander_hz=0.3)


# --------------------------------------------------------------------------- SNR
@pytest.mark.parametrize("target", [30.0, 20.0, 10.0, 0.0])
def test_requested_snr_is_achieved(target):
    x = synthetic_ecg(n=64)
    y = degrade_batch(x, fs=FS, seed=0, snr_db=target, renormalize=False)
    got = measure_snr_db(x, y)
    # Per-record tolerance is set by the finite length of the noise draw: at L = 1000 the
    # realized noise power has a relative std of sqrt(2/L) = 4.5%, i.e. about 0.2 dB.
    assert np.abs(got - target).max() < 0.8, f"worst record off by {np.abs(got - target).max():.3f} dB"
    assert abs(got.mean() - target) < 0.1, f"mean SNR {got.mean():.3f} dB vs requested {target}"


def test_snr_reference_excludes_artifacts():
    """snr_db must mean ECG-to-noise, not (ECG+artifact)-to-noise.

    Because each effect has its own RNG sub-stream, the wander realisation is identical in both
    runs below, so their difference is exactly the added white noise. If the implementation had
    referenced the artifact-laden signal, the noise would be louder than requested and the
    measured SNR would come out low.
    """
    x = synthetic_ecg(n=32)
    target = 20.0
    quiet = degrade_batch(x, fs=FS, seed=5, wander_amp=0.5, renormalize=False)
    noisy = degrade_batch(x, fs=FS, seed=5, wander_amp=0.5, snr_db=target, renormalize=False)
    noise = noisy - quiet
    p_sig = np.mean(np.asarray(x, dtype=np.float64) ** 2, axis=-1)
    got = 10.0 * np.log10(p_sig / np.mean(noise**2, axis=-1))
    assert abs(got.mean() - target) < 0.15, f"mean SNR {got.mean():.3f} dB vs requested {target}"


def test_lower_snr_is_more_degraded():
    x = synthetic_ecg(n=16)
    prev = None
    for snr in (30.0, 20.0, 10.0, 0.0):
        y = degrade_batch(x, fs=FS, seed=0, snr_db=snr, renormalize=False)
        err = float(np.mean((y - x) ** 2))
        if prev is not None:
            assert err > prev
        prev = err


# --------------------------------------------------------------------------- quantization
@pytest.mark.parametrize("bits", [2, 4, 6, 8])
def test_quantization_level_count(bits):
    x = synthetic_ecg(n=6)
    y = degrade_batch(x, fs=FS, bits=bits, renormalize=False)
    for row in y:
        assert len(np.unique(row)) <= 2**bits, f"more than 2**{bits} levels in one record"


def test_quantization_error_bounded_by_half_step():
    x = synthetic_ecg(n=6)
    bits = 6
    y = degrade_batch(x, fs=FS, bits=bits, renormalize=False).astype(np.float64)
    x64 = x.astype(np.float64)
    step = (x64.max(axis=-1) - x64.min(axis=-1)) / (2**bits - 1)
    worst = np.abs(y - x64).max(axis=-1)
    assert np.all(worst <= step / 2 + 1e-6), "quantization error exceeds half a step"


def test_more_bits_is_closer_to_clean():
    x = synthetic_ecg(n=6)
    errs = [float(np.mean((degrade_batch(x, bits=b, renormalize=False) - x) ** 2))
            for b in (4, 8, 12, 16)]
    assert errs == sorted(errs, reverse=True), f"error should fall with bit depth, got {errs}"


@pytest.mark.parametrize("bits", [0, -1, 30, 12.5])
def test_bad_bits_raise(bits):
    with pytest.raises(ValueError):
        degrade_batch(synthetic_ecg(n=2), fs=FS, bits=bits)


def test_flat_record_survives_quantization():
    """A constant record has no dynamic range; the quantizer must not divide by zero."""
    x = np.zeros((2, LEN), dtype=np.float32)
    y = degrade_batch(x, fs=FS, bits=12, renormalize=False)
    assert np.isfinite(y).all()
    np.testing.assert_array_equal(y, x)


# --------------------------------------------------------------------------- artifacts
def test_wander_adds_low_frequency_power():
    x = synthetic_ecg(n=8)
    y = degrade_batch(x, fs=FS, seed=0, wander_amp=0.5, wander_hz=0.3, renormalize=False)
    before = band_power(x, 0.2, 0.4)
    after = band_power(y, 0.2, 0.4)
    assert np.all(after > 5.0 * before), "0.3 Hz drift should dominate that bin"


def test_wander_is_suppressed_by_the_front_end_highpass():
    """Checks the chain ORDER, not just the effects.

    Drift enters at the electrodes, so a 0.5 Hz analog high-pass must remove most of it. If the
    implementation added wander after the filters instead, this ratio would be about 1.
    """
    x = synthetic_ecg(n=8)
    unfiltered = degrade_batch(x, fs=FS, seed=0, wander_amp=1.0, wander_hz=0.3, renormalize=False)
    filtered = degrade_batch(
        x, fs=FS, seed=0, wander_amp=1.0, wander_hz=0.3, highpass_hz=0.5, renormalize=False
    )
    kept = band_power(filtered, 0.2, 0.4).sum() / band_power(unfiltered, 0.2, 0.4).sum()
    assert kept < 0.3, f"a 0.5 Hz high-pass should suppress 0.3 Hz drift, kept {kept:.3f}"


def test_emg_adds_power_in_its_band():
    x = synthetic_ecg(n=8)
    y = degrade_batch(x, fs=FS, seed=0, emg_amp=0.3, renormalize=False)
    assert np.all(band_power(y, 25.0, 40.0) > 3.0 * band_power(x, 25.0, 40.0))
    # and leaves the low frequencies essentially alone
    ratio = band_power(y, 0.0, 5.0) / band_power(x, 0.0, 5.0)
    assert np.all(np.abs(ratio - 1.0) < 0.05)


def test_artifact_amplitude_scales_monotonically():
    x = synthetic_ecg(n=8)
    errs = [float(np.mean((degrade_batch(x, seed=0, emg_amp=a, renormalize=False) - x) ** 2))
            for a in (0.05, 0.1, 0.2, 0.4)]
    assert errs == sorted(errs)


@pytest.mark.parametrize("kwargs", [{"emg_amp": -0.1}, {"wander_amp": -1.0}])
def test_negative_amplitudes_raise(kwargs):
    with pytest.raises(ValueError):
        degrade_batch(synthetic_ecg(n=2), fs=FS, **kwargs)


# --------------------------------------------------------------------------- normalization
def test_renormalize_produces_zero_mean_unit_std():
    x = synthetic_ecg(n=8)
    y = degrade_batch(x, fs=FS, seed=0, **PRESETS["ad8232_poor"])
    assert np.abs(y.mean(axis=-1)).max() < 1e-4
    assert np.abs(y.std(axis=-1) - 1.0).max() < 1e-4


def test_renormalize_false_leaves_scale_alone():
    x = synthetic_ecg(n=8) * 10.0
    y = degrade_batch(x, fs=FS, seed=0, bits=16, renormalize=False)
    assert y.std(axis=-1).min() > 5.0


# --------------------------------------------------------------------------- misc
def test_input_is_not_mutated():
    x = synthetic_ecg(n=4)
    before = x.copy()
    degrade_batch(x, fs=FS, seed=0, **PRESETS["ad8232_typical"])
    np.testing.assert_array_equal(x, before)


def test_chunking_does_not_change_results():
    """A batch larger than the internal chunk size must give the same answer per record."""
    import degrade as dg

    x = synthetic_ecg(n=6)
    big = np.tile(x, (700, 1))  # 4200 records, the same 6 cycling, spans several chunks
    assert big.shape[0] > dg._CHUNK
    y = degrade_batch(big, fs=FS, seed=0, bits=12, lowpass_hz=40.0, renormalize=True)
    # First copy of record 0 that lands in the second chunk.
    j = 6 * (dg._CHUNK // 6 + 1)
    assert j > dg._CHUNK and j % 6 == 0
    # Deterministic stages (filter, quantize, renormalize) must be chunk-invariant.
    np.testing.assert_allclose(y[0], y[j], rtol=0, atol=1e-6)


@pytest.mark.parametrize("name", sorted(PRESETS))
def test_every_preset_runs(name):
    x = synthetic_ecg(n=8)
    y = degrade_batch(x, fs=FS, seed=0, **PRESETS[name])
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.isfinite(y).all()


def test_presets_are_ordered_by_severity():
    """good -> typical -> poor must actually be monotonically worse, or the labels lie."""
    x = synthetic_ecg(n=32)
    corrs = []
    for name in ("clinical", "ad8232_good", "ad8232_typical", "ad8232_poor"):
        y = degrade_batch(x, fs=FS, seed=0, **PRESETS[name])
        xz = x - x.mean(axis=-1, keepdims=True)
        yz = y - y.mean(axis=-1, keepdims=True)
        r = (xz * yz).sum(axis=-1) / np.sqrt((xz**2).sum(axis=-1) * (yz**2).sum(axis=-1))
        corrs.append(float(r.mean()))
    assert corrs == sorted(corrs, reverse=True), f"severity order violated: {corrs}"


def test_bad_shape_raises():
    with pytest.raises(ValueError):
        degrade_batch(np.zeros(LEN, dtype=np.float32), fs=FS, snr_db=20.0)


# --------------------------------------------------------------------------- non-finite input
def _with_bad_samples() -> np.ndarray:
    x = synthetic_ecg(n=2).astype(np.float64)
    x[0, 10] = np.nan
    x[1, 500] = np.inf
    return x


def test_non_finite_input_raises():
    """One NaN must not be allowed to become 2000 NaNs.

    Regression for D6. Before the check, a 2x1000 input carrying one NaN and one Inf came back
    with all 2000 samples non-finite: filtfilt convolves the bad sample across the record and
    the closing z-score (mean and std of a NaN-bearing row) spreads it to everything else. The
    result was still float32 of the right shape, so nothing downstream noticed.
    """
    with pytest.raises(ValueError, match="non-finite"):
        degrade_batch(_with_bad_samples(), fs=FS, seed=0, **PRESETS["ad8232_typical"])


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_single_bad_sample_raises(bad):
    x = synthetic_ecg(n=3).astype(np.float64)
    x[1, 42] = bad
    with pytest.raises(ValueError, match="non-finite"):
        degrade_batch(x, fs=FS, seed=0, snr_db=20.0)


def test_non_finite_message_locates_the_damage():
    """The message has to be actionable: how many, and which record to look at."""
    x = synthetic_ecg(n=4).astype(np.float64)
    x[2, 7] = np.nan
    with pytest.raises(ValueError) as excinfo:
        degrade_batch(x, fs=FS, seed=0, bits=12)
    msg = str(excinfo.value)
    assert "1 non-finite" in msg
    assert "1 of 4 record(s)" in msg
    assert "index is 2" in msg


def test_non_finite_rejected_even_with_no_effects():
    """The identity path validates too, or the 'clinical' arm would smuggle NaNs into training.

    Every other argument is checked before the early return; X must be as well, otherwise the
    reference arm of every experiment is the one path with no input validation.
    """
    with pytest.raises(ValueError, match="non-finite"):
        degrade_batch(_with_bad_samples(), fs=FS, seed=0)
    with pytest.raises(ValueError, match="non-finite"):
        degrade_batch(_with_bad_samples(), fs=FS, seed=0, **PRESETS["clinical"])


def test_finite_input_still_passes():
    """Guard against the check being over-eager on legitimate data."""
    x = synthetic_ecg(n=4)
    y = degrade_batch(x, fs=FS, seed=0, **PRESETS["ad8232_poor"])
    assert np.isfinite(y).all()


# --------------------------------------------------------------------------- edge transient
def test_padding_does_not_remove_the_highpass_edge_transient():
    """Regression for D4: the padlen comment used to claim 3 s of pad "kills" the transient.

    It does not. This pins the two facts the corrected comment now states, so that anyone who
    later "fixes" the edges by enlarging padlen sees it fail rather than believing it worked:
      1. padlen=300 and the largest legal pad give effectively the same answer;
      2. a large edge error survives either way.
    """
    x = synthetic_ecg(n=16).astype(np.float64)
    sos = signal.butter(2, 0.5 / (FS / 2), btype="highpass", output="sos")

    ours = signal.sosfiltfilt(sos, x, axis=-1, padlen=int(3 * FS))
    maximal = signal.sosfiltfilt(sos, x, axis=-1, padlen=x.shape[-1] - 1)
    rel = np.sqrt(np.mean((ours - maximal) ** 2)) / np.sqrt(np.mean(ours**2))
    assert rel < 1e-3, f"padding past 3 s should barely matter, relative RMS change {rel:.2e}"

    k = 30  # ~0.3 s, the 0.5 Hz settling time
    for name, y in (("padlen=300", ours), ("maximal pad", maximal)):
        err = y - x
        edge = np.sqrt(np.mean(np.concatenate([err[:, :k], err[:, -k:]], axis=1) ** 2))
        interior = np.sqrt(np.mean(err[:, k:-k] ** 2))
        assert edge > 2.0 * interior, (
            f"{name}: edge error {edge:.3f} should still dominate the interior {interior:.3f}"
        )


def test_edge_transient_only_affects_the_highpassed_arm():
    """The 'clinical' and ad8232_* arms differ at the edges, and that difference is a confound.

    Documented in the module docstring under KNOWN LIMITATION. Asserting it here keeps the
    docstring honest: if someone later crops or otherwise fixes the edges, this test fails and
    the docstring must be updated with it.
    """
    x = synthetic_ecg(n=16)
    clinical = degrade_batch(x, fs=FS, seed=0, **PRESETS["clinical"])
    np.testing.assert_array_equal(clinical, x)  # no filter, so no transient by construction

    filtered = degrade_batch(x, fs=FS, seed=0, highpass_hz=0.5, renormalize=False)
    err = np.asarray(filtered, dtype=np.float64) - np.asarray(x, dtype=np.float64)
    k = 30
    edge = np.sqrt(np.mean(np.concatenate([err[:, :k], err[:, -k:]], axis=1) ** 2))
    assert edge > 0.5 * float(np.asarray(x, dtype=np.float64).std()), (
        f"edge error {edge:.3f} is meant to be a substantial fraction of the signal std; "
        "if this shrank, the KNOWN LIMITATION block in degrade.py is now overstated"
    )


def test_bad_fs_raises():
    with pytest.raises(ValueError):
        degrade_batch(synthetic_ecg(n=2), fs=0, lowpass_hz=10.0)


# --------------------------------------------------------------------------- reported metrics
def test_full_pipeline_fidelity_is_not_the_requested_snr():
    """Regression for D5: the demo used to print this quantity under the header "meas SNR dB".

    measure_snr_db(clean, full pipeline) counts band-limiting and re-normalization as "noise",
    so for a preset requesting 25 dB it reports about 10 dB, and it reports nearly the same
    value with the white noise removed entirely. A reader who quotes it as an SNR is quoting a
    band-limiting metric. This test pins that gap so the column cannot quietly be relabelled
    back.
    """
    x = synthetic_ecg(n=32)
    cfg = dict(PRESETS["ad8232_good"])
    requested = cfg["snr_db"]

    with_noise = np.median(measure_snr_db(x, degrade_batch(x, fs=FS, seed=0, **cfg)))
    no_noise_cfg = {k: v for k, v in cfg.items() if k != "snr_db"}
    without_noise = np.median(measure_snr_db(x, degrade_batch(x, fs=FS, seed=0, **no_noise_cfg)))

    assert with_noise < requested - 10.0, (
        f"fidelity {with_noise:.2f} dB should sit far below the requested {requested} dB; "
        "if it no longer does, the two demo columns may have converged"
    )
    assert abs(with_noise - without_noise) < 2.0, (
        f"turning the white noise off moved this metric from {with_noise:.2f} to "
        f"{without_noise:.2f} dB, so it is dominated by band-limiting, not noise"
    )


@pytest.mark.parametrize("name", ["ad8232_good", "ad8232_typical", "ad8232_poor"])
def test_noise_stage_alone_reproduces_requested_snr(name):
    """The honest column: measured on the noise stage by itself, snr_db means what it says."""
    x = synthetic_ecg(n=32)
    requested = PRESETS[name]["snr_db"]
    iso = degrade_batch(x, fs=FS, seed=0, snr_db=requested, renormalize=False)
    got = float(np.median(measure_snr_db(x, iso)))
    assert abs(got - requested) < 0.3, f"{name}: isolated noise stage gave {got:.2f} dB"


def test_demo_labels_both_columns_honestly(capsys):
    """The header is the part a reader copies into a results table, so assert on it directly."""
    import degrade as dg

    data = Path(__file__).resolve().parents[1] / "data" / "ptbxl_leadI.npz"
    if not data.exists():
        pytest.skip(f"{data.name} not present")
    dg._demo(n_records=8)
    header = capsys.readouterr().out.splitlines()[1]
    assert "waveform fidelity dB" in header
    assert "noise-stage SNR dB" in header
    assert "meas SNR dB" not in header, "the mislabeled header is back"


def test_measure_snr_db_matches_hand_calculation():
    rng = np.random.default_rng(0)
    clean = rng.standard_normal((3, 4096))
    noise = 0.1 * rng.standard_normal((3, 4096))
    got = measure_snr_db(clean, clean + noise)
    expected = 10.0 * np.log10(np.mean(clean**2, axis=-1) / np.mean(noise**2, axis=-1))
    np.testing.assert_allclose(got, expected, rtol=1e-12)
