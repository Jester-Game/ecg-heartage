"""Hand-engineered ECG features plus a classical-ML baseline: the confound check.

The CNN in model.py sees the raw waveform and reports an age. That is only interesting if it
is reading something a clinician could not already read off a rhythm strip with a ruler. Heart
rate alone correlates with age; so does heart-rate variability, which falls steadily across the
lifespan. If Ridge on fifteen textbook measurements lands within a year of the CNN, the CNN is
mostly an expensive heart-rate meter and we have to say so in the write-up rather than let the
reader assume otherwise.

This is the check the PheWASNet authors ran against their own model, and it is the first item in
the confound list in ROADMAP.md.

Everything here evaluates on fold 9 (val). Fold 10 is reserved for the single final evaluation
at the end of the project, so this file never loads it.

A caveat that has to be stated up front: data/ptbxl_leadI.npz is z-scored per record, so every
absolute-amplitude feature is destroyed by construction. Millivolt R-wave height is a genuine
age signal (QRS voltage declines with age) and neither these features nor the CNN can see it.
Both models are handicapped in the same way, so the comparison is still fair.
"""
from __future__ import annotations

import json
import subprocess
import time
import warnings
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks, peak_widths
from scipy.stats import kurtosis, skew
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_absolute_error, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptbxl_leadI.npz"
OUT = ROOT / "results" / "features_baseline.json"

# QRS detection constants. The 5-20 Hz band is where QRS energy lives and where P/T waves and
# baseline wander do not, which is the whole idea behind Pan-Tompkins. Squaring the filtered
# signal makes detection independent of R-wave polarity, so records where lead I points down
# do not need a separate code path.
QRS_BAND_HZ = (5.0, 20.0)
QRS_HEIGHT_FRAC = 0.35   # threshold as a fraction of the 99th percentile of the energy signal
REFRACTORY_S = 0.20      # physiological floor on RR: nothing beats faster than 300 bpm
SEARCH_S = 0.06          # window for snapping an energy peak back onto the raw R wave

# Fraction of bootstrap resamples that may be dropped before the resulting CI stops being
# comparable to a clean one and has to announce itself.
MAX_DISCARD_FRAC = 0.05

FEATURE_NAMES: list[str] = [
    "hr_mean_bpm",
    "n_beats",
    "rr_mean_ms",
    "rr_sd_ms",
    "rr_rmssd_ms",
    "rr_cv",
    "qrs_width_ms",
    "r_amp_median",
    "sig_std",
    "p5_p95_range",
    "relpow_0_5hz",
    "relpow_5_15hz",
    "relpow_15_40hz",
    "skewness",
    "kurtosis",
]


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


class BootstrapCI(NamedTuple):
    """A percentile interval plus the bookkeeping needed to judge whether to believe it.

    lo and hi stay in positions 0 and 1 so index-based use keeps working, but the counts travel
    with the interval: a CI built from 3 surviving resamples is not the same object as one built
    from 1000, and no caller can tell them apart if only the endpoints are returned.
    """

    lo: float
    hi: float
    n_used: int
    n_discarded: int


def bootstrap_ci(fn, *arrays, n_boot: int = 1000, seed: int = 0,
                 alpha: float = 0.05) -> BootstrapCI:
    """Percentile bootstrap CI, same convention as train_baseline.py so the numbers compare.

    Resamples on which `fn` raises ValueError or returns a non-finite value are dropped, because
    a resample that happens to be single-class genuinely has no AUC. Both paths have to be
    handled: sklearn 1.8's roc_auc_score does not raise for a single-class y_true, it warns and
    returns NaN, so guarding only the exception would have caught nothing while the NaN filter
    quietly did the discarding.

    The escape hatch is narrow and audited rather than silent. ValueError is also what sklearn
    raises for mismatched shapes, NaN inputs and other real bugs, and NaN is what a metric returns
    when it has given up, so dropping either without a count would let a thoroughly broken metric
    produce an interval indistinguishable from a healthy one. Hence the discards are counted and
    returned, losing more than MAX_DISCARD_FRAC of them warns, and losing all of them raises
    instead of yielding a NaN interval.
    """
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = np.full(n_boot, np.nan)
    first_error = ""
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            stats[b] = fn(*[a[idx] for a in arrays])
        except ValueError as exc:  # a resample that ends up single-class breaks AUC
            first_error = first_error or f"{type(exc).__name__}: {exc}"

    good = np.isfinite(stats)          # covers both raised errors and metrics returning NaN
    n_discarded = int(n_boot - good.sum())
    stats = stats[good]
    if stats.size == 0:
        raise ValueError(
            f"bootstrap_ci: all {n_boot} resamples were discarded, so there is no interval to "
            f"report. A metric that fails on every resample is broken, not unlucky. "
            f"First error: {first_error or 'metric returned non-finite values'}"
        )
    if n_discarded > MAX_DISCARD_FRAC * n_boot:
        warnings.warn(
            f"bootstrap_ci: discarded {n_discarded}/{n_boot} resamples "
            f"({100.0 * n_discarded / n_boot:.1f}%). The interval is built from {stats.size} "
            f"resamples and is not comparable to one computed from all {n_boot}. "
            f"First error: {first_error or 'metric returned non-finite values'}",
            RuntimeWarning,
            stacklevel=2,
        )
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return BootstrapCI(float(lo), float(hi), int(stats.size), n_discarded)


def _ci_note(ci: BootstrapCI) -> str:
    """Suffix printed next to a CI so a thinned bootstrap is visible where the number is read."""
    if ci.n_discarded == 0:
        return ""
    return f"   [{ci.n_discarded}/{ci.n_used + ci.n_discarded} resamples discarded]"


def cnn_val_reference() -> dict | None:
    """Mean CNN val metrics across whatever baseline seeds have already been run.

    Read from results/, never hard-coded, so this line cannot drift out of date or be invented.
    Returns None when no baseline run exists yet.
    """
    runs = sorted((ROOT / "results").glob("baseline_s*.json"))
    maes, aucs = [], []
    for p in runs:
        try:
            v = json.loads(p.read_text())["val"]
            maes.append(v["age_mae"])
            aucs.append(v["sex_auc"])
        except (KeyError, json.JSONDecodeError):
            continue
    if not maes:
        return None
    return {
        "n_seeds": len(maes),
        "age_mae_mean": float(np.mean(maes)),
        "age_mae_seeds": [float(m) for m in maes],
        "sex_auc_mean": float(np.mean(aucs)),
        "sex_auc_seeds": [float(a) for a in aucs],
    }


def _band_power(X: np.ndarray, fs: int) -> np.ndarray:
    """Relative power in three bands, computed for the whole batch at once.

    Chunked because the complex spectrum of the full 21.5k-record array is several hundred MB
    and there is no reason to hold all of it.

    Every band mask is intersected with the same support as the denominator, so the numerator can
    never contain energy the denominator does not and the three fractions sum to at most 1 by
    construction. The DC bin is what makes this matter: it carries the mean of the record, which
    on an un-normalised signal dwarfs everything else, and counting it in the 0-5 Hz numerator but
    not in the total turned "relative power" into an unbounded function of the offset (a unit 2 Hz
    sine read 1.00 at zero offset, 5.00 at +1 and 401 at +10). data/ptbxl_leadI.npz is z-scored so
    this was latent there, but degrade_batch(renormalize=False) hands back exactly the kind of
    offset signal the module docstring promises to support.
    """
    n = X.shape[1]
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    edges = [(0.0, 5.0), (5.0, 15.0), (15.0, 40.0)]
    total_mask = (freqs > 0.0) & (freqs <= 50.0)
    masks = [total_mask & (freqs >= lo) & (freqs < hi) for lo, hi in edges]

    out = np.empty((X.shape[0], len(edges)), dtype=np.float64)
    for start in range(0, X.shape[0], 2048):
        block = X[start:start + 2048].astype(np.float64)
        psd = np.abs(np.fft.rfft(block, axis=1)) ** 2
        total = psd[:, total_mask].sum(axis=1)
        total = np.where(total <= 0, np.nan, total)  # a flat record has no spectrum to speak of
        for j, m in enumerate(masks):
            out[start:start + 2048, j] = psd[:, m].sum(axis=1) / total
    return out


def _beat_features(x: np.ndarray, fs: int, b: np.ndarray, a: np.ndarray) -> np.ndarray:
    """Per-record rhythm and QRS morphology. Returns NaN for anything undetectable.

    Order matches the first eight entries of FEATURE_NAMES.
    """
    out = np.full(8, np.nan)

    energy = filtfilt(b, a, x.astype(np.float64)) ** 2
    ref = np.percentile(energy, 99.0)
    if not np.isfinite(ref) or ref <= 0:
        return out

    peaks, _ = find_peaks(
        energy, height=QRS_HEIGHT_FRAC * ref, distance=max(1, int(REFRACTORY_S * fs))
    )
    out[1] = len(peaks)
    if len(peaks) == 0:
        return out

    # Width of the QRS energy burst at half its prominence. At fs=100 one sample is 10 ms, so
    # this resolves QRS duration only coarsely; it is a proxy, not a measurement.
    widths, _, _, _ = peak_widths(energy, peaks, rel_height=0.5)
    out[6] = np.median(widths) * 1000.0 / fs

    # Snap each energy peak onto the largest raw deflection nearby, then take |amplitude| so
    # that inverted lead I records are treated the same as upright ones.
    half = max(1, int(SEARCH_S * fs))
    amps = []
    for p in peaks:
        lo, hi = max(0, p - half), min(len(x), p + half + 1)
        seg = x[lo:hi]
        amps.append(abs(seg[np.argmax(np.abs(seg))]))
    out[7] = float(np.median(amps))

    if len(peaks) < 2:
        return out
    rr = np.diff(peaks) * (1000.0 / fs)
    out[0] = 60000.0 / rr.mean()
    out[2] = rr.mean()
    if len(rr) >= 2:
        out[3] = rr.std(ddof=1)
        out[4] = np.sqrt(np.mean(np.diff(rr) ** 2))  # RMSSD: beat-to-beat, the vagal index
        out[5] = out[3] / out[2] if out[2] > 0 else np.nan
    return out


def _extract_raw(X: np.ndarray, fs: int = 100) -> np.ndarray:
    """Features before imputation, so callers can count how often detection failed."""
    X = np.asarray(X)
    if X.ndim != 2:
        raise ValueError(f"expected (N, L), got {X.shape}")
    n = X.shape[0]
    feats = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=np.float64)

    nyq = fs / 2.0
    b, a = butter(2, [QRS_BAND_HZ[0] / nyq, QRS_BAND_HZ[1] / nyq], btype="band")
    for i in range(n):
        feats[i, :8] = _beat_features(X[i], fs, b, a)

    Xf = X.astype(np.float64)
    # sig_std is ~1.0 for every record because the npz is z-scored per record. It is kept so the
    # degradation study can reuse this function on un-normalised signals, and because a feature
    # with zero variance is worth showing rather than quietly dropping.
    feats[:, 8] = Xf.std(axis=1)
    p5, p95 = np.percentile(Xf, [5, 95], axis=1)
    feats[:, 9] = p95 - p5
    feats[:, 10:13] = _band_power(X, fs)
    feats[:, 13] = skew(Xf, axis=1)
    feats[:, 14] = kurtosis(Xf, axis=1)
    return feats


def extract_features(X: np.ndarray, fs: int = 100) -> tuple[np.ndarray, list[str]]:
    """Classic single-lead ECG measurements for every record in X.

    X is (N, L) float32 at `fs` Hz. Returns (N, 15) float32 and the matching names.

    Records where QRS detection fails get NaN internally and are then filled with the column
    median of this call. Imputation uses no labels, so it cannot leak the target; the fold-aware
    version lives in run_baseline, which imputes everything from train-fold medians.
    """
    feats = _extract_raw(X, fs)
    med = np.nanmedian(feats, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)  # a column that is NaN everywhere collapses to 0
    bad = ~np.isfinite(feats)
    feats[bad] = np.take(med, np.where(bad)[1])
    return feats.astype(np.float32), list(FEATURE_NAMES)


def run_baseline(seed: int = 0) -> dict:
    """Fit linear and boosted models on the hand features and report val metrics.

    Train is fold <= 8, evaluation is fold == 9. Fold 10 is never read.
    """
    t_start = time.time()
    d = np.load(DATA)
    X, age, sex, fold = d["X"], d["age"], d["sex"], d["fold"]

    print("=" * 74)
    print("HAND-FEATURE CONFOUND BASELINE")
    print("=" * 74)
    print(f"  records {X.shape[0]}  length {X.shape[1]} @ 100 Hz  seed {seed}")
    print(f"  extracting {len(FEATURE_NAMES)} features ...", flush=True)

    t0 = time.time()
    raw = _extract_raw(X, fs=100)
    t_feat = time.time() - t0

    # Honest accounting of detector failures, per column and overall.
    nan_by_col = np.isnan(raw).sum(axis=0)
    no_beats = int((raw[:, 1] == 0).sum())
    n_hr_fail = int(np.isnan(raw[:, 0]).sum())      # fewer than 2 beats: no RR at all
    n_hrv_fail = int(np.isnan(raw[:, 4]).sum())     # fewer than 3 beats: no RMSSD
    rows_any_nan = int(np.isnan(raw).any(axis=1).sum())
    print(f"  done in {t_feat:.1f}s")
    print(f"  detection failures: 0 R peaks {no_beats}, <2 peaks (no HR) {n_hr_fail}, "
          f"<3 peaks (no HRV) {n_hrv_fail}")
    print(f"  records with at least one NaN feature: {rows_any_nan} "
          f"({100.0 * rows_any_nan / len(raw):.2f}%), median-imputed from the train fold")

    tr, va = fold <= 8, fold == 9
    med = np.nanmedian(raw[tr], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    F = raw.copy()
    bad = ~np.isfinite(F)
    F[bad] = np.take(med, np.where(bad)[1])
    F = F.astype(np.float32)

    Xtr, Xva = F[tr], F[va]
    age_tr, age_va = age[tr], age[va]
    sex_tr, sex_va = sex[tr], sex[va]
    print(f"  train {Xtr.shape[0]}  val {Xva.shape[0]}  (test fold untouched)")

    scaler = StandardScaler().fit(Xtr)
    Str, Sva = scaler.transform(Xtr), scaler.transform(Xva)

    # Sanity note on the degenerate column, printed rather than hidden.
    zero_var = [FEATURE_NAMES[j] for j in np.where(scaler.var_ < 1e-12)[0]]
    if zero_var:
        print(f"  zero-variance features (no information, expected from z-scoring): {zero_var}")

    print("\n" + "-" * 74)
    print("AGE  (val MAE, years)")
    print("-" * 74)

    _mae = lambda y, p: float(np.mean(np.abs(y - p)))  # noqa: E731

    ridge = Ridge(alpha=1.0).fit(Str, age_tr)
    p_ridge = ridge.predict(Sva)
    mae_ridge = float(mean_absolute_error(age_va, p_ridge))
    ci_ridge = bootstrap_ci(_mae, age_va, p_ridge, seed=seed)
    print(f"  Ridge(alpha=1)                 MAE {mae_ridge:6.2f}   "
          f"95% CI [{ci_ridge.lo:.2f}, {ci_ridge.hi:.2f}]{_ci_note(ci_ridge)}")

    gbr = GradientBoostingRegressor(
        n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=seed
    ).fit(Str, age_tr)
    p_gbr = gbr.predict(Sva)
    mae_gbr = float(mean_absolute_error(age_va, p_gbr))
    ci_gbr = bootstrap_ci(_mae, age_va, p_gbr, seed=seed)
    print(f"  GradientBoostingRegressor      MAE {mae_gbr:6.2f}   "
          f"95% CI [{ci_gbr.lo:.2f}, {ci_gbr.hi:.2f}]{_ci_note(ci_gbr)}")

    const = float(age_tr.mean())
    mae_const = float(np.abs(age_va - const).mean())
    print(f"  constant predictor ({const:.1f} yrs)   MAE {mae_const:6.2f}   <- trivial floor (val)")
    print(f"  same trivial predictor on test                14.23   (from verify_data.py)")
    best_mae = min(mae_ridge, mae_gbr)
    print(f"  => hand features buy {mae_const - best_mae:.2f} yrs over guessing the mean "
          f"({100.0 * (mae_const - best_mae) / mae_const:.1f}% of the floor)")

    print("\n" + "-" * 74)
    print("SEX  (val ROC AUC)")
    print("-" * 74)
    logreg = LogisticRegression(max_iter=2000, random_state=seed).fit(Str, sex_tr)
    q_lr = logreg.predict_proba(Sva)[:, 1]
    auc_lr = float(roc_auc_score(sex_va, q_lr))
    ci_lr = bootstrap_ci(roc_auc_score, sex_va, q_lr, seed=seed)
    print(f"  LogisticRegression             AUC {auc_lr:6.3f}   "
          f"95% CI [{ci_lr.lo:.3f}, {ci_lr.hi:.3f}]{_ci_note(ci_lr)}")

    gbc = GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=seed
    ).fit(Str, sex_tr)
    q_gbc = gbc.predict_proba(Sva)[:, 1]
    auc_gbc = float(roc_auc_score(sex_va, q_gbc))
    ci_gbc = bootstrap_ci(roc_auc_score, sex_va, q_gbc, seed=seed)
    print(f"  GradientBoostingClassifier     AUC {auc_gbc:6.3f}   "
          f"95% CI [{ci_gbc.lo:.3f}, {ci_gbc.hi:.3f}]{_ci_note(ci_gbc)}")
    print(f"  majority class                 AUC  0.500   <- trivial floor")

    print("\n" + "-" * 74)
    print("WHICH FEATURES CARRY THE AGE SIGNAL")
    print("-" * 74)
    ridge_coef = np.abs(ridge.coef_)
    gbr_imp = gbr.feature_importances_
    perm = permutation_importance(
        gbr, Sva, age_va, n_repeats=10, random_state=seed,
        scoring="neg_mean_absolute_error",
    )
    order = np.argsort(perm.importances_mean)[::-1]
    print(f"  {'feature':<16} {'|ridge coef|':>12} {'gbr gain':>10} "
          f"{'perm dMAE (val)':>16}")
    for j in order:
        print(f"  {FEATURE_NAMES[j]:<16} {ridge_coef[j]:12.3f} {gbr_imp[j]:10.3f} "
              f"{perm.importances_mean[j]:12.3f} +-{perm.importances_std[j]:.3f}")

    print("  note: the three relative band powers nearly sum to 1, so the Ridge coefficients on")
    print("        them are collinear and individually meaningless. Trust the permutation column.")

    perm_sex = permutation_importance(
        gbc, Sva, sex_va, n_repeats=10, random_state=seed, scoring="roc_auc"
    )
    top_sex = np.argsort(perm_sex.importances_mean)[::-1][:5]
    print("\n  top-5 for sex (perm dAUC on val): "
          + ", ".join(f"{FEATURE_NAMES[j]} {perm_sex.importances_mean[j]:.3f}" for j in top_sex))

    print("\n" + "-" * 74)
    print("VERDICT: HAND FEATURES vs CNN  (val fold, same records)")
    print("-" * 74)
    cnn = cnn_val_reference()
    if cnn is None:
        print("  no results/baseline_s*.json found, so no CNN number to compare against yet")
    else:
        print(f"  CNN ECGNet, mean of {cnn['n_seeds']} seed(s)   age MAE {cnn['age_mae_mean']:6.2f}"
              f"   sex AUC {cnn['sex_auc_mean']:.3f}")
        print(f"  best hand-feature model            age MAE {best_mae:6.2f}"
              f"   sex AUC {max(auc_lr, auc_gbc):.3f}")
        d_age = best_mae - cnn["age_mae_mean"]
        d_auc = max(auc_lr, auc_gbc) - cnn["sex_auc_mean"]
        print(f"  difference                         age {d_age:+6.2f} yrs   sex AUC {d_auc:+.3f}")
        # ROADMAP fixes the resolution of this comparison in advance: MAE differences under
        # ~0.5 yrs and AUC differences under ~0.014 are inside the noise and must not be claimed.
        age_real = abs(d_age) > 0.5
        auc_real = abs(d_auc) > 0.014
        print(f"  ROADMAP resolution limits: MAE 0.5 yrs, AUC 0.014")
        print(f"  age gap is {'REAL' if age_real else 'WITHIN NOISE'}, "
              f"sex gap is {'REAL' if auc_real else 'WITHIN NOISE'}")

    out = {
        "script": "src/features.py",
        "git": git_sha(),
        "seed": seed,
        "n_records": int(X.shape[0]),
        "n_train": int(tr.sum()),
        "n_val": int(va.sum()),
        "test_fold_used": False,
        "feature_names": list(FEATURE_NAMES),
        "extract_seconds": round(t_feat, 1),
        "total_seconds": round(time.time() - t_start, 1),
        "detection_failures": {
            "zero_r_peaks": no_beats,
            "fewer_than_2_peaks_no_hr": n_hr_fail,
            "fewer_than_3_peaks_no_hrv": n_hrv_fail,
            "records_with_any_nan": rows_any_nan,
            "nan_by_feature": {n: int(c) for n, c in zip(FEATURE_NAMES, nan_by_col)},
        },
        "val": {
            "age_mae_ridge": mae_ridge,
            "age_mae_ridge_ci": [ci_ridge.lo, ci_ridge.hi],
            "age_mae_gbr": mae_gbr,
            "age_mae_gbr_ci": [ci_gbr.lo, ci_gbr.hi],
            "age_mae_constant": mae_const,
            "sex_auc_logreg": auc_lr,
            "sex_auc_logreg_ci": [ci_lr.lo, ci_lr.hi],
            "sex_auc_gbc": auc_gbc,
            "sex_auc_gbc_ci": [ci_gbc.lo, ci_gbc.hi],
        },
        # How many bootstrap resamples each interval actually rests on. Recorded rather than
        # assumed, so a CI that quietly lost most of its resamples cannot be read as a clean one.
        "bootstrap_resamples_discarded": {
            "age_mae_ridge_ci": ci_ridge.n_discarded,
            "age_mae_gbr_ci": ci_gbr.n_discarded,
            "sex_auc_logreg_ci": ci_lr.n_discarded,
            "sex_auc_gbc_ci": ci_gbc.n_discarded,
            "n_boot": ci_ridge.n_used + ci_ridge.n_discarded,
        },
        "cnn_val_reference": cnn,
        "trivial_baselines": {
            "age_mae_constant_val": mae_const,
            "age_mae_constant_test": 14.23,
            "sex_auc_majority": 0.5,
        },
        "importance": {
            "ridge_abs_coef": {n: float(v) for n, v in zip(FEATURE_NAMES, ridge_coef)},
            "gbr_gain": {n: float(v) for n, v in zip(FEATURE_NAMES, gbr_imp)},
            "perm_age_dmae_val": {
                n: [float(m), float(s)]
                for n, m, s in zip(FEATURE_NAMES, perm.importances_mean, perm.importances_std)
            },
            "perm_sex_dauc_val": {
                n: [float(m), float(s)]
                for n, m, s in zip(
                    FEATURE_NAMES, perm_sex.importances_mean, perm_sex.importances_std
                )
            },
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=2))
    print(f"\n  wrote {OUT}")
    print(f"  total {out['total_seconds']:.1f}s")
    return out


if __name__ == "__main__":
    run_baseline(seed=0)
