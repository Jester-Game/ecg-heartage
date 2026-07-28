"""Software model of a cheap single-lead ECG front-end, applied to clinical recordings.

WHY THIS FILE EXISTS
The project question is "does a $5 AD8232 handheld preserve the age/sex biomarker that a
clinical 12-lead machine captures?". The slow way to answer that is to build the device and
find out. Instead we degrade clean PTB-XL lead I in software along each axis of the cheap
signal chain (bandwidth, noise floor, quantization, contact artifacts), retrain, and measure
the decay. That produces a dose-response curve before any hardware exists, so the hardware
phase becomes a falsifiable prediction test ("the real device should land near here on the
curve") instead of an open-ended "does it work?".

WHAT THIS FILE CANNOT DO
Simulation covers the electronics. It does not cover the lead vector: a thumb-to-thumb grip
is not true lead I, and no amount of filtering turns one into the other. It also cannot add
content above 50 Hz, because PTB-XL records100 is already sampled at 100 Hz. Real EMG extends
well past 100 Hz; here we only model the part of it that survives into a 100 Hz recording.
Those gaps are exactly what the phase 4/5 hardware work exists to close.

KNOWN LIMITATION: THE EDGES OF A HIGH-PASSED RECORD ARE NOT FAITHFUL
Every record is a 10 s window cut out of a longer recording, and the samples before and after
that window are simply gone. A 0.5 Hz high-pass has a settling time of roughly
1/(2*pi*fc) = 0.3 s (30 samples at 100 Hz), so its output near either boundary depends on data
we do not have. filtfilt invents that data by odd-reflecting the record about its endpoints.
This is a fabrication, not a reconstruction, and no amount of padding fixes it. Measured on the
first 200 records of data/ptbxl_leadI.npz with highpass_hz=0.5 and lowpass_hz=40:

    RMS(filtered - clean) over the whole record : 0.4056 (scipy default pad)
                                                  0.3855 (padlen=300, what we use)
                                                  0.3855 (padlen=999, the maximum possible)

So tripling the pad past 3 s changes the result by 1.3e-4 relative, and going from scipy's
default to 3 s buys 5.0% of whole-record RMS error. Meanwhile the error that remains is
concentrated at the boundaries: with padlen=300 the RMS error over the first and last 30
samples is 0.96, against 0.31 over the interior and against a per-record signal std of 1.0 (the
data are z-scored). That is a 3.1x edge-to-interior ratio, and the worst 5% of records see a
peak edge error of 3.8x their own std. Padding cannot remove it because it is inherent to
filtering a truncated window, not an artifact of how much pad we supply.

CONSEQUENCE FOR THE EXPERIMENTS
Every preset with highpass_hz=0.5 (all three ad8232_* arms) emits records whose first and last
~30 to 100 samples are not a faithful model of what that front-end would produce on a
continuous signal. The 'clinical' arm applies no filter at all and therefore has no such
artifact. The two arms consequently differ at the edges for a reason that has nothing to do
with the AD8232, which is a confound the model can in principle learn. Treat any
clinical-vs-degraded gap smaller than the edge effect with suspicion, and if that becomes the
binding uncertainty, the fix is to degrade a longer window and crop, not to pad harder.

SIGNAL CHAIN ORDER (and why)
A real device applies these in a fixed physical order, and the order changes the answer:

    electrodes  ->  [wander + EMG]  ->  analog band-limiting  ->  [white noise]  ->  ADC  ->  DSP
                     step 1              step 2                    step 3          step 4   step 5

  1. Baseline wander and EMG enter AT THE ELECTRODES, upstream of the amplifier. They must be
     added before the band-limiting filters so that the front-end attenuates them exactly as
     the hardware would. Adding drift after a 0.5 Hz high-pass would model an artifact the
     real circuit removes for free, and would overstate how bad the device is.
  2. Band-limiting is the AD8232's own analog high-pass and low-pass.
  3. White noise is added after the filters. Physically it stands in for the broadband floor
     seen at the ADC input (amplifier input-referred noise, electrode noise, reference
     ripple). Putting it here also makes snr_db mean what it says: the SNR you would measure
     at the converter. Noise added before the filter would be partly filtered away, so the
     delivered SNR would silently be better than the requested one.
  4. Quantization is the ADC and is therefore last in the analog chain.
  5. Re-z-scoring is firmware/host DSP, after the converter. The model was trained on
     per-record z-scored input, and any real device would normalize too, so this is the
     honest final step rather than a convenience.

SNR REFERENCE
snr_db is the ratio of ECG power to added white-noise power, per record. "ECG power" means
the band-limited ECG alone, NOT ecg-plus-artifacts. Measuring against the artifact-laden
signal would couple snr_db to wander_amp and emg_amp and make a two-axis sweep
uninterpretable. Keeping them orthogonal is what lets the dose-response curves be read one
axis at a time.
"""
from __future__ import annotations

from typing import Any

import numpy as np
from scipy import signal

# Butterworth order used for every analog-emulating filter. Two poles, applied forward and
# backward by filtfilt, so the effective magnitude response is 4th order and the phase is zero.
# Zero phase matters here: a real analog filter does smear the QRS in time, but we do not want
# the model to learn "degraded recordings are shifted" as a shortcut. Group delay is a separate
# effect and is deliberately not simulated.
FILTER_ORDER = 2

# Muscle artifact band. The upper edge is clamped below Nyquist at call time. At fs = 100 Hz
# that leaves 20 to 45 Hz, which is only the low tail of real forearm EMG. See the module
# docstring: the dataset itself cannot represent more.
EMG_BAND_HZ = (20.0, 45.0)

# Thumb-contact drift is slow. 0.3 Hz is one drift cycle per ~3 s, which is what a hand
# settling on a pair of pads looks like.
DEFAULT_WANDER_HZ = 0.3

# Records are processed in blocks so peak memory stays bounded when the caller passes the whole
# 21506-record array. Filtering promotes to float64 and filtfilt pads, so an unchunked call
# would transiently hold several hundred MB.
_CHUNK = 2048


# --------------------------------------------------------------------------- validation
def _check_cutoff(name: str, hz: float, fs: float) -> float:
    """Reject cutoffs a digital filter cannot express, with a message that says why."""
    nyq = fs / 2.0
    hz = float(hz)
    if not np.isfinite(hz) or hz <= 0.0:
        raise ValueError(f"{name} must be a positive finite frequency in Hz, got {hz!r}")
    if hz >= nyq:
        raise ValueError(
            f"{name}={hz} Hz is at or above the Nyquist frequency ({nyq} Hz) for fs={fs} Hz. "
            "Choose a lower cutoff or resample the data first."
        )
    return hz


def _check_amp(name: str, amp: float) -> float:
    amp = float(amp)
    if not np.isfinite(amp) or amp < 0.0:
        raise ValueError(f"{name} must be a finite non-negative multiple of the signal std, got {amp!r}")
    return amp


def _check_bits(bits: Any) -> int:
    if isinstance(bits, bool) or float(bits) != int(bits):
        raise ValueError(f"bits must be a whole number of ADC bits, got {bits!r}")
    bits = int(bits)
    if not 1 <= bits <= 24:
        raise ValueError(f"bits must be between 1 and 24, got {bits}")
    return bits


# --------------------------------------------------------------------------- effects
def _bandlimit(
    y: np.ndarray,
    fs: float,
    lowpass_hz: float | None,
    highpass_hz: float | None,
) -> np.ndarray:
    """Zero-phase Butterworth band-limiting, emulating the front-end's analog filters."""
    if lowpass_hz is None and highpass_hz is None:
        return y
    nyq = fs / 2.0
    # Three seconds of pad, chosen for a small measured improvement, NOT because it removes the
    # edge transient. It does not. On the first 200 records of ptbxl_leadI.npz at 0.5-40 Hz,
    # moving from sosfiltfilt's default pad to padlen=300 lowers whole-record RMS error from
    # 0.4056 to 0.3855 (5.0%), and padlen=999 gives 0.3855 as well: past ~3 s the pad stops
    # mattering to 4 significant figures. What remains is an edge error of 0.96 RMS over the
    # first and last 30 samples against 0.31 in the interior, on data whose std is 1.0. That
    # residual is inherent to high-passing a truncated 10 s window (the samples outside the
    # window do not exist, so filtfilt reflects the record instead) and cannot be padded away.
    # See KNOWN LIMITATION in the module docstring for what it means for the results.
    padlen = min(int(3 * fs), y.shape[-1] - 1)
    if highpass_hz is not None:
        sos = signal.butter(FILTER_ORDER, highpass_hz / nyq, btype="highpass", output="sos")
        y = signal.sosfiltfilt(sos, y, axis=-1, padlen=padlen)
    if lowpass_hz is not None:
        sos = signal.butter(FILTER_ORDER, lowpass_hz / nyq, btype="lowpass", output="sos")
        y = signal.sosfiltfilt(sos, y, axis=-1, padlen=padlen)
    return y


def _baseline_wander(
    rng: np.random.Generator,
    n: int,
    length: int,
    fs: float,
    amp: float,
    hz: float,
    ref_std: np.ndarray,
) -> np.ndarray:
    """Slow drift from unstable thumb pressure, as a random-phase sinusoid.

    amp is the PEAK amplitude in units of the record's own std (a sinusoid's natural
    parameter). Real wander is broadband below ~1 Hz rather than a single tone; a single tone
    is the harsher and more interpretable choice, because all of its energy sits at one
    frequency instead of being spread out where part of it would fall inside the pass band.
    """
    t = np.arange(length, dtype=np.float64) / fs
    phase = rng.uniform(0.0, 2.0 * np.pi, size=(n, 1))
    return (amp * ref_std) * np.sin(2.0 * np.pi * hz * t[None, :] + phase)


def _emg(
    rng: np.random.Generator,
    n: int,
    length: int,
    fs: float,
    amp: float,
    ref_std: np.ndarray,
) -> np.ndarray:
    """Forearm muscle artifact from gripping the electrodes, as band-limited noise.

    amp is the RMS in units of the record's own std (noise has no meaningful peak, so RMS is
    its natural parameter). The band-passed noise is renormalized to unit RMS per record first,
    so amp keeps the same meaning if EMG_BAND_HZ or fs changes.
    """
    nyq = fs / 2.0
    lo, hi = EMG_BAND_HZ[0], min(EMG_BAND_HZ[1], 0.49 * fs)
    if lo >= hi:
        raise ValueError(
            f"fs={fs} Hz is too low to represent the EMG band {EMG_BAND_HZ} Hz "
            f"(usable upper edge would be {hi:.1f} Hz)"
        )
    sos = signal.butter(FILTER_ORDER, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
    padlen = min(int(3 * fs), length - 1)
    band = signal.sosfiltfilt(sos, rng.standard_normal((n, length)), axis=-1, padlen=padlen)
    rms = np.sqrt(np.mean(band**2, axis=-1, keepdims=True))
    rms = np.where(rms > 0.0, rms, 1.0)
    return (amp * ref_std) * band / rms


def _white_noise(
    rng: np.random.Generator,
    ref_power: np.ndarray,
    snr_db: float,
    shape: tuple[int, int],
) -> np.ndarray:
    """Gaussian noise scaled so each record individually hits the requested SNR.

    sigma^2 = P_signal / 10^(SNR/10). The realized SNR of a finite draw jitters around the
    target by about 10*log10(1 + sqrt(2/L)) = 0.19 dB at L = 1000; the noise is deliberately
    not rescaled to hit the target exactly, because a real noise floor does not know how long
    your recording is.
    """
    sigma = np.sqrt(ref_power / (10.0 ** (snr_db / 10.0)))
    return sigma * rng.standard_normal(shape)


def _quantize(y: np.ndarray, bits: int) -> np.ndarray:
    """Uniform mid-tread quantizer across each record's own min-to-max range.

    This is the optimistic case: it assumes the analog gain is set so the signal exactly fills
    the converter's input range. A real device fixes the gain in advance and must leave
    headroom for the largest R wave it might ever see, which typically costs one to two
    effective bits. Clipping is likewise not modelled.
    """
    lo = y.min(axis=-1, keepdims=True)
    hi = y.max(axis=-1, keepdims=True)
    step = (hi - lo) / (2**bits - 1)
    ok = step > 0.0  # a perfectly flat record has no range to quantize
    safe_step = np.where(ok, step, 1.0)
    q = np.round((y - lo) / safe_step) * safe_step + lo
    return np.where(ok, q, y)


def _renormalize(y: np.ndarray) -> np.ndarray:
    """Per-record z-score, matching what the training data and a real device both do."""
    mu = y.mean(axis=-1, keepdims=True)
    sd = y.std(axis=-1, keepdims=True)
    return (y - mu) / np.where(sd > 0.0, sd, 1.0)


# --------------------------------------------------------------------------- public API
def measure_snr_db(clean: np.ndarray, noisy: np.ndarray) -> np.ndarray:
    """Per-record SNR in dB of `noisy` relative to `clean`, treating the difference as noise.

    Exists so the SNR claim can be checked rather than trusted. Returns shape (N,).
    """
    clean = np.asarray(clean, dtype=np.float64)
    noisy = np.asarray(noisy, dtype=np.float64)
    if clean.shape != noisy.shape:
        raise ValueError(f"shape mismatch: {clean.shape} vs {noisy.shape}")
    p_sig = np.mean(clean**2, axis=-1)
    p_noise = np.mean((noisy - clean) ** 2, axis=-1)
    with np.errstate(divide="ignore"):
        return 10.0 * np.log10(p_sig / p_noise)


def degrade_batch(
    X: np.ndarray,
    fs: int = 100,
    seed: int = 0,
    lowpass_hz: float | None = None,
    highpass_hz: float | None = None,
    snr_db: float | None = None,
    bits: int | None = None,
    wander_amp: float | None = None,
    wander_hz: float | None = None,
    emg_amp: float | None = None,
    renormalize: bool = True,
) -> np.ndarray:
    """Apply a cheap-front-end signal chain to a batch of ECG records.

    Every effect is optional; None means "skip this stage". Passing no effects at all returns
    an unmodified copy, and in that case `renormalize` is skipped too, so that the "clinical"
    preset is an exact identity and clean-vs-degraded comparisons are not confounded by a
    stray re-normalization.

    Args:
        X: float array (N, L), all samples finite. Assumed already per-record z-scored, as
            data/ptbxl_leadI.npz is.
        fs: sample rate in Hz. PTB-XL records100 is 100 Hz, so Nyquist is 50 Hz.
        seed: controls every random draw. Each effect gets its own independent sub-stream, so
            enabling EMG does not change the baseline-wander realisation. That keeps ablations
            paired: the same record sees the same drift at every point of an SNR sweep.
        lowpass_hz: analog low-pass cutoff. Must be below fs/2.
        highpass_hz: analog high-pass cutoff. Must be below fs/2 and below lowpass_hz.
        snr_db: target ECG-to-white-noise ratio, per record. See module docstring.
        bits: ADC resolution.
        wander_amp: peak baseline-drift amplitude, in units of the record's std.
        wander_hz: drift frequency. Defaults to DEFAULT_WANDER_HZ when wander_amp is set.
        emg_amp: RMS muscle-artifact amplitude, in units of the record's std.
        renormalize: re-z-score each record at the end.

    Returns:
        float32 array of the same shape as X.

    Raises:
        ValueError: on a non-finite sample in X, a cutoff at or above Nyquist, a negative
            amplitude, a non-integer bit depth, an inverted pass band, or wander_hz supplied
            without wander_amp.

    Note:
        With highpass_hz set, the first and last ~30 to 100 samples of each record are not a
        faithful model of the front-end. See KNOWN LIMITATION in the module docstring.
    """
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"X must be 2D (N, L), got shape {X.shape}")
    if X.shape[1] < 3:
        raise ValueError(f"records must have at least 3 samples, got L={X.shape[1]}")
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"fs must be a positive sample rate in Hz, got {fs!r}")
    # A single NaN or Inf does not stay local: filtfilt convolves it across the whole record and
    # the final z-score then propagates it to every sample of every record in the batch (one NaN
    # plus one Inf in a 2x1000 input produced 2000 of 2000 non-finite outputs). The corrupted
    # array is still float32 of the right shape, so it trains without complaint and silently
    # poisons the results table. Phase 4/5 hardware captures are exactly where dropped samples
    # and disconnected-lead gaps arrive, so refuse them here instead of downstream.
    finite = np.isfinite(X)
    if not finite.all():
        bad_rows = np.flatnonzero(~finite.all(axis=-1))
        raise ValueError(
            f"X contains {int((~finite).sum())} non-finite sample(s) (NaN or Inf) in "
            f"{bad_rows.size} of {X.shape[0]} record(s); first affected record index is "
            f"{int(bad_rows[0])}. Filtering and re-normalization would spread these across the "
            "whole batch, so clean or drop the affected records before degrading them."
        )

    # Validate everything before touching data, so a typo in a sweep config fails in
    # milliseconds instead of after filtering 21k records.
    if lowpass_hz is not None:
        lowpass_hz = _check_cutoff("lowpass_hz", lowpass_hz, fs)
    if highpass_hz is not None:
        highpass_hz = _check_cutoff("highpass_hz", highpass_hz, fs)
    if lowpass_hz is not None and highpass_hz is not None and highpass_hz >= lowpass_hz:
        raise ValueError(
            f"highpass_hz={highpass_hz} must be below lowpass_hz={lowpass_hz}; "
            "as given the pass band is empty"
        )
    if wander_amp is not None:
        wander_amp = _check_amp("wander_amp", wander_amp)
        wander_hz = DEFAULT_WANDER_HZ if wander_hz is None else _check_cutoff("wander_hz", wander_hz, fs)
    elif wander_hz is not None:
        # Silently ignoring this would let a config typo produce a "no wander" run that the
        # results table labels as a wander run.
        raise ValueError("wander_hz was given without wander_amp, so no drift would be added")
    if emg_amp is not None:
        emg_amp = _check_amp("emg_amp", emg_amp)
    if snr_db is not None:
        snr_db = float(snr_db)
        if not np.isfinite(snr_db):
            raise ValueError(f"snr_db must be finite, got {snr_db!r}")
    if bits is not None:
        bits = _check_bits(bits)

    any_effect = any(
        v is not None for v in (lowpass_hz, highpass_hz, snr_db, bits, wander_amp, emg_amp)
    )
    if not any_effect:
        return X.astype(np.float32, copy=True)

    # One SeedSequence, three independent generators. Splitting the streams is what makes an
    # effect's realisation independent of which other effects are switched on.
    ss_wander, ss_emg, ss_noise = np.random.SeedSequence(seed).spawn(3)
    rng_wander = np.random.default_rng(ss_wander)
    rng_emg = np.random.default_rng(ss_emg)
    rng_noise = np.random.default_rng(ss_noise)

    n, length = X.shape
    out = np.empty((n, length), dtype=np.float32)

    for start in range(0, n, _CHUNK):
        stop = min(start + _CHUNK, n)
        clean = np.asarray(X[start:stop], dtype=np.float64)
        m = stop - start
        # Artifact amplitudes are referenced to the INPUT record's std, not to the running
        # signal, so wander_amp does not change meaning when EMG is also enabled.
        ref_std = clean.std(axis=-1, keepdims=True)

        y = clean.copy()
        artifacts = False

        # Step 1: electrode-level artifacts, upstream of the amplifier.
        if wander_amp is not None:
            y += _baseline_wander(rng_wander, m, length, fs, wander_amp, wander_hz, ref_std)
            artifacts = True
        if emg_amp is not None:
            y += _emg(rng_emg, m, length, fs, emg_amp, ref_std)
            artifacts = True

        # Step 2: the front-end's analog band-limiting, which also acts on the artifacts.
        y = _bandlimit(y, fs, lowpass_hz, highpass_hz)

        # Step 3: broadband floor at the converter input, referenced to the ECG alone.
        if snr_db is not None:
            # With no artifacts, y already IS the band-limited ECG, so the second filter pass
            # is skipped. With artifacts, the ECG component has to be filtered separately.
            ecg = _bandlimit(clean, fs, lowpass_hz, highpass_hz) if artifacts else y
            ref_power = np.mean(ecg**2, axis=-1, keepdims=True)
            y = y + _white_noise(rng_noise, ref_power, snr_db, (m, length))

        # Step 4: the ADC.
        if bits is not None:
            y = _quantize(y, bits)

        # Step 5: host-side normalization.
        if renormalize:
            y = _renormalize(y)

        out[start:stop] = y.astype(np.float32)

    return out


# --------------------------------------------------------------------------- presets
# THESE NUMBERS ARE ENGINEERING ESTIMATES, NOT MEASUREMENTS.
#
# Only the bandwidth figures come from a documented source: the AD8232 is normally used in a
# cardiac-monitor configuration whose analog band is about 0.5 to 40 Hz (this is the figure
# given in the project brief and is what the common breakout boards ship with), against a
# clinical diagnostic band of roughly 0.05 to 150 Hz. The 12-bit depth is the ESP32's
# on-chip SAR ADC resolution.
#
# The noise, drift and EMG numbers are NOT from a datasheet. Nobody publishes "the SNR of a
# thumb-contact dry electrode" because it depends on skin, sweat, grip and motion. They are
# chosen to bracket a plausible range and to be spaced widely enough that any effect on model
# performance is visible above the +-0.5 yr MAE resolution set out in ROADMAP.md:
#
#   ad8232_good     cooperative subject, moist skin, hands resting on a table, still forearms.
#   ad8232_typical  someone holding the device unsupported for 10 s. Mild drift, mild grip
#                   tension. This is what a science-fair demo actually looks like.
#   ad8232_poor     dry winter skin, tense grip, device held at arm's length.
#
# Treat the presets as named landmarks on the dose-response curve, not as predictions. The
# scientific claim comes from the SWEEP over each axis, which does not depend on these values
# being right. Phase 5 is what pins the real device to a point on that curve; if it lands
# nowhere near "typical", the curve is still valid and only the label was wrong.
#
# Sanity check on the bit depth: a 12-bit uniform quantizer spanning a record's full range has
# a quantization SNR of roughly 6.02*12 + 1.76 = 74 dB for a full-scale sinusoid, and an ECG's
# high crest factor costs perhaps 10 to 20 dB of that. Either way it sits far above the analog
# noise floors below, so 12 bits is predicted NOT to be the bottleneck. The sweep tests that.
PRESETS: dict[str, dict[str, Any]] = {
    # Reference point: PTB-XL exactly as distributed. Note it is not truly "clinical" either,
    # since records100 is sampled at 100 Hz and so already carries nothing above 50 Hz.
    "clinical": {},
    "ad8232_good": {
        "highpass_hz": 0.5,
        "lowpass_hz": 40.0,
        "snr_db": 25.0,
        "bits": 12,
        "wander_amp": 0.05,
        "wander_hz": 0.3,
        "emg_amp": 0.02,
    },
    "ad8232_typical": {
        "highpass_hz": 0.5,
        "lowpass_hz": 40.0,
        "snr_db": 15.0,
        "bits": 12,
        "wander_amp": 0.15,
        "wander_hz": 0.3,
        "emg_amp": 0.08,
    },
    "ad8232_poor": {
        "highpass_hz": 0.5,
        "lowpass_hz": 40.0,
        "snr_db": 8.0,
        "bits": 12,
        "wander_amp": 0.40,
        "wander_hz": 0.5,
        "emg_amp": 0.25,
    },
}


# --------------------------------------------------------------------------- demo
def _rowwise_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson r per record between two (N, L) arrays."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    a = a - a.mean(axis=-1, keepdims=True)
    b = b - b.mean(axis=-1, keepdims=True)
    denom = np.sqrt((a**2).sum(axis=-1) * (b**2).sum(axis=-1))
    return (a * b).sum(axis=-1) / np.where(denom > 0, denom, 1.0)


def _demo(n_records: int = 200) -> None:
    """Run every preset over a slice of the real dataset and report how much survives.

    Two different dB columns, because one number cannot answer both questions.

    "waveform fidelity dB" is measure_snr_db(clean, full pipeline): it treats EVERY deviation
    from the clinical record as noise, including the band-limiting, which is a deliberate
    modelling choice rather than a defect. It is therefore NOT the SNR that snr_db sets, and it
    must not be quoted as one. For ad8232_good, which requests snr_db=25, this column reads
    ~9.9 dB, and it still reads ~10.1 dB with the white noise switched off entirely: about 99%
    of what it measures is the 0.5-40 Hz band limit, not noise.

    "noise-stage SNR dB" isolates the stage the sweeps actually control: the same snr_db, run
    alone with renormalize=False, so the only difference from clean is the added white noise.
    That column should reproduce the requested snr_db to a few tenths of a dB, and is the number
    to quote when saying "at 15 dB SNR the model does X".
    """
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "data" / "ptbxl_leadI.npz"
    X = np.load(path)["X"][:n_records]
    print(f"{path.name}: {X.shape} {X.dtype}  (first {n_records} records)")
    print(f"{'preset':<16}{'r mean':>9}{'r med':>9}{'r min':>9}{'r p05':>9}"
          f"{'waveform fidelity dB':>22}{'noise-stage SNR dB':>20}")
    for name, cfg in PRESETS.items():
        deg = degrade_batch(X, fs=100, seed=0, **cfg)
        r = _rowwise_corr(X, deg)
        fidelity = np.median(measure_snr_db(X, deg))
        if cfg.get("snr_db") is None:
            noise_only = "n/a"  # the clinical arm adds no white noise at all
        else:
            iso = degrade_batch(X, fs=100, seed=0, snr_db=cfg["snr_db"], renormalize=False)
            noise_only = f"{np.median(measure_snr_db(X, iso)):.2f}"
        print(f"{name:<16}{r.mean():>9.4f}{np.median(r):>9.4f}{r.min():>9.4f}"
              f"{np.percentile(r, 5):>9.4f}{fidelity:>22.2f}{noise_only:>20}")

    # The bit-depth prediction, checked in isolation on real data.
    for bits in (16, 12, 8, 6):
        q = degrade_batch(X, bits=bits, renormalize=False)
        print(f"quantization only, {bits:2d} bits: median SNR "
              f"{np.median(measure_snr_db(X, q)):6.1f} dB")


if __name__ == "__main__":
    _demo()
