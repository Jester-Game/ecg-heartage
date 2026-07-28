"""Remove the regression-to-the-mean bias from predicted age.

WHY THIS FILE EXISTS
--------------------
A network trained with an L1 age loss minimises its error by shrinking predictions toward the
training-fold mean age. The consequence is systematic: the young are over-predicted, the old are
under-predicted, and the raw "age gap" (predicted minus true) ends up strongly anti-correlated
with true age. Our own baseline run measured gap-vs-age r = -0.71 on the validation fold. Left
untreated, a 15-year-old at a science fair demo reads "your heart is 20 years older than you" and
an 80-year-old reads "20 years younger", purely as an artifact of the loss function. Presenting
that as a biological finding would be dishonest, so the artifact is corrected here and the size of
the correction is reported rather than hidden.

TWO CORRECTIONS, ONLY ONE OF WHICH IS LEGAL ON A DEVICE
-------------------------------------------------------
1. INVERSE REGRESSION (the one the device uses).
   Fit ordinary least squares on the VALIDATION fold:

       pred = a * true + b

   A compressed model has a < 1. Invert the relation to de-attenuate a new prediction:

       true_hat = (pred - b) / a

   The inputs are the prediction and two constants frozen at calibration time. True age is NOT
   needed, so the corrected readout is a genuine function of the ECG and the demo is not circular.

2. COLE-STYLE GAP RESIDUALISATION (reporting and cohort analysis ONLY).
   Fit gap = a_g * true + b_g and subtract the fitted trend:

       gap_corrected = gap - (a_g * true + b_g)

   This REQUIRES the subject's true age as an input, so it can never produce a live device
   readout. If you used it in a demo you would be showing the person a number computed from the
   age they just typed in. It is valid for asking "within this cohort, whose gap is unusual after
   removing the age trend", and nothing else. Reference: Cole & Franke, "Predicting Age Using
   Neuroimaging", Trends in Neurosciences 2017, and the follow-up literature on age-bias
   correction in brain-age studies.

   The two are algebraically linked. Because gap = pred - true = (a - 1) * true + b, the OLS fit
   of gap on true has slope a_g = a - 1 and intercept b_g = b exactly, and

       gap_corrected = pred - a * true - b = a * (true_hat - true)

   So the Cole gap is the inverse-regression gap scaled by a. They carry the same information when
   true age is known; only the inverse-regression form survives when it is not.

THE HONEST TRADEOFF
-------------------
Dividing by a < 1 stretches the prediction range back out. That restores the slope and kills the
gap-vs-age correlation, but it also amplifies every error the model makes, so MAE usually gets
slightly WORSE after correction. That is the correct thing to accept: an uncorrected MAE looks
better only because predicting near the mean is a cheap way to be close on average. Both numbers
are reported side by side in results/calibration.json and neither is suppressed.

Usage:
    python3 src/calibrate.py --val results/preds/baseline_s0_val.npz
    python3 src/calibrate.py --val results/preds/baseline_s0_val.npz \
                             --test results/preds/baseline_s0_test.npz
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"


# --------------------------------------------------------------------------- math
def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Ordinary least squares y = slope * x + intercept, returned as (slope, intercept).

    Written out rather than delegated to np.polyfit so the estimator is obvious to a reader and
    so the degenerate cases raise something informative instead of a RankWarning.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.shape != y.shape:
        raise ValueError(f"x and y must have the same shape, got {x.shape} and {y.shape}")
    if x.size < 2:
        raise ValueError("need at least 2 points to fit a line")
    if not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("x and y must be finite")

    xm, ym = x.mean(), y.mean()
    var = float(((x - xm) ** 2).sum())
    if var == 0.0:
        raise ValueError("x has zero variance, slope is undefined")
    slope = float(((x - xm) * (y - ym)).sum() / var)
    return slope, float(ym - slope * xm)


def _corr(x: np.ndarray, y: np.ndarray) -> float:
    """Pearson r, returning nan for a constant input instead of warning."""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    if x.std() == 0.0 or y.std() == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


# --------------------------------------------------------------------------- corrector
class AgeBiasCorrector:
    """De-attenuates compressed age predictions by inverting the calibration line.

    Fit on a held-out fold that was never used to pick the model checkpoint if you want the
    corrected numbers to be honest. In this project the fit happens on the VALIDATION fold and the
    reported result is on TEST, so the constants a and b are not tuned on the split they are
    scored on.
    """

    def __init__(self) -> None:
        self.a_: float | None = None
        self.b_: float | None = None
        self.n_fit_: int = 0

    # -- fitting ------------------------------------------------------------
    def fit(self, age_true: np.ndarray, age_pred: np.ndarray) -> "AgeBiasCorrector":
        """Fit pred = a * true + b by OLS. Note the regression direction: prediction on truth."""
        a, b = _ols(age_true, age_pred)
        if a <= 0.0:
            # A non-positive slope means the model is not tracking age at all, and inverting it
            # would flip or explode the corrected output. Refuse rather than emit nonsense.
            raise ValueError(f"fitted slope must be positive to be invertible, got a={a:.4f}")
        self.a_, self.b_ = a, b
        self.n_fit_ = int(np.asarray(age_true).size)
        return self

    def _check_fitted(self) -> tuple[float, float]:
        if self.a_ is None or self.b_ is None:
            raise RuntimeError("AgeBiasCorrector is not fitted, call fit() or load() first")
        return self.a_, self.b_

    @property
    def coef_(self) -> tuple[float, float]:
        """(a, b) of pred = a * true + b."""
        return self._check_fitted()

    @property
    def gap_coef_(self) -> tuple[float, float]:
        """(a_g, b_g) of gap = a_g * true + b_g.

        Derived rather than refitted: gap = pred - true = (a - 1) * true + b, and OLS is linear,
        so fitting the gap directly gives exactly these numbers. test_calibrate.py asserts it.
        """
        a, b = self._check_fitted()
        return a - 1.0, b

    # -- inference ----------------------------------------------------------
    def apply(self, age_pred: np.ndarray) -> np.ndarray:
        """Corrected age estimate, (pred - b) / a. Takes no true age, so it is device-legal."""
        a, b = self._check_fitted()
        return (np.asarray(age_pred, dtype=np.float64).ravel() - b) / a

    def gap(self, age_pred: np.ndarray, age_true: np.ndarray) -> np.ndarray:
        """Cole-style corrected age gap. REQUIRES true age, so it is cohort analysis only.

        Never route this into a device readout: the subject typed in the age it depends on.
        """
        a, b = self._check_fitted()
        p = np.asarray(age_pred, dtype=np.float64).ravel()
        t = np.asarray(age_true, dtype=np.float64).ravel()
        if p.shape != t.shape:
            raise ValueError(f"shape mismatch, age_pred {p.shape} vs age_true {t.shape}")
        a_g, b_g = self.gap_coef_
        return (p - t) - (a_g * t + b_g)

    # -- persistence --------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        a, b = self._check_fitted()
        return {"kind": "inverse_regression", "a": a, "b": b, "n_fit": self.n_fit_}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AgeBiasCorrector":
        obj = cls()
        obj.a_, obj.b_ = float(d["a"]), float(d["b"])
        obj.n_fit_ = int(d.get("n_fit", 0))
        return obj

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "AgeBiasCorrector":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def __repr__(self) -> str:
        if self.a_ is None:
            return "AgeBiasCorrector(unfitted)"
        return f"AgeBiasCorrector(a={self.a_:.4f}, b={self.b_:.4f}, n_fit={self.n_fit_})"


# --------------------------------------------------------------------------- evaluation
def _stats(age_true: np.ndarray, age_pred: np.ndarray) -> dict[str, Any]:
    """Metrics for one (true, pred) pair. Same shape before and after correction."""
    t = np.asarray(age_true, dtype=np.float64).ravel()
    p = np.asarray(age_pred, dtype=np.float64).ravel()
    slope, intercept = _ols(t, p)
    gap = p - t
    return {
        "age_mae": float(np.mean(np.abs(gap))),
        "age_rmse": float(np.sqrt(np.mean(gap ** 2))),
        "gap_vs_age_r": _corr(t, gap),
        "slope": slope,
        "intercept": intercept,
        "pred_min": float(p.min()),
        "pred_max": float(p.max()),
        "pred_range": float(p.max() - p.min()),
        "pred_std": float(p.std()),
        "gap_mean": float(gap.mean()),
        "gap_std": float(gap.std()),
    }


def _load_preds(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Pull (age_true, age_pred) out of a trainer prediction npz."""
    with np.load(Path(path)) as d:
        missing = [k for k in ("age_true", "age_pred") if k not in d.files]
        if missing:
            raise KeyError(f"{path} is missing {missing}, has {d.files}")
        return (d["age_true"].astype(np.float64).ravel(),
                d["age_pred"].astype(np.float64).ravel())


def evaluate_correction(
    val_npz: str | Path,
    test_npz: str | Path | None = None,
    out_json: str | Path | None = None,
    out_fig: str | Path | None = None,
) -> dict[str, Any]:
    """Fit the corrector on VAL, apply it to every split given, and report before vs after.

    The val block is in-sample by construction (a and b came from it) so its post-correction
    slope is 1.000 by definition and means nothing. The test block, when present, is the honest
    one. Both are labelled in the output so nobody quotes the wrong one.
    """
    out_json = Path(out_json) if out_json is not None else RESULTS / "calibration.json"
    out_fig = Path(out_fig) if out_fig is not None else FIGURES / "calibration.png"

    val_true, val_pred = _load_preds(val_npz)
    corr = AgeBiasCorrector().fit(val_true, val_pred)
    a, b = corr.coef_

    splits: dict[str, tuple[np.ndarray, np.ndarray]] = {"val": (val_true, val_pred)}
    if test_npz is not None:
        splits["test"] = _load_preds(test_npz)

    report: dict[str, Any] = {
        "corrector": corr.to_dict(),
        "fit_source": str(val_npz),
        "note": (
            "a and b were fitted on the val split, so the val 'after' numbers are in-sample. "
            "Quote the test split for anything external."
        ),
        "splits": {},
    }

    for name, (t, p) in splits.items():
        before = _stats(t, p)
        after = _stats(t, corr.apply(p))
        cole = corr.gap(p, t)
        report["splits"][name] = {
            "n": int(t.size),
            "in_sample": name == "val",
            "before": before,
            "after": after,
            "delta": {
                "age_mae": after["age_mae"] - before["age_mae"],
                "gap_vs_age_r": after["gap_vs_age_r"] - before["gap_vs_age_r"],
                "pred_range": after["pred_range"] - before["pred_range"],
            },
            # Reporting-only view. Same information as the inverse-regression gap up to the
            # factor a, but it needs true age, so it is never a device output.
            "cole_gap": {
                "mean": float(cole.mean()),
                "std": float(cole.std()),
                "vs_age_r": _corr(t, cole),
            },
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2))
    report["json_path"] = str(out_json)

    # Plot the split the reader should actually trust.
    plot_name = "test" if "test" in splits else "val"
    pt, pp = splits[plot_name]
    fig_path = _plot(pt, pp, corr, plot_name, out_fig)
    report["figure_path"] = str(fig_path)
    return report


def _plot(
    age_true: np.ndarray,
    age_pred: np.ndarray,
    corr: AgeBiasCorrector,
    split: str,
    out_fig: str | Path,
) -> Path:
    """Left: pred vs true with identity and fitted line. Right: gap vs true, before and after."""
    import matplotlib
    matplotlib.use("Agg")  # no display on a headless run
    import matplotlib.pyplot as plt

    a, b = corr.coef_
    corrected = corr.apply(age_pred)
    gap_raw = age_pred - age_true
    gap_fix = corrected - age_true

    out_fig = Path(out_fig)
    out_fig.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11.5, 4.6))
    # Limits follow only what each panel draws. Letting the corrected range (which overshoots
    # well past any human age) set them would squeeze the actual scatter into a corner.
    lo = float(min(age_true.min(), age_pred.min()))
    hi = float(max(age_true.max(), age_pred.max()))
    pad = 0.04 * (hi - lo)
    line = np.array([lo - pad, hi + pad])
    x_lo, x_hi = float(age_true.min()) - pad, float(age_true.max()) + pad

    ax0.scatter(age_true, age_pred, s=6, alpha=0.25, color="#2b6cb0",
                edgecolors="none", label="raw prediction")
    ax0.plot(line, line, color="black", lw=1.2, ls="--", label="identity (perfect)")
    ax0.plot(line, a * line + b, color="#c53030", lw=1.8,
             label=f"fit: pred = {a:.3f} x true + {b:.1f}")
    ax0.set_xlim(line[0], line[1])
    ax0.set_ylim(line[0], line[1])
    ax0.set_aspect("equal", adjustable="box")
    ax0.set_xlabel("true age (years)")
    ax0.set_ylabel("predicted age (years)")
    ax0.set_title(f"Regression to the mean ({split}, n={age_true.size})")
    ax0.legend(loc="upper left", fontsize=8, framealpha=0.9)
    ax0.grid(alpha=0.2)

    ax1.axhline(0.0, color="black", lw=1.0, ls="--")
    ax1.scatter(age_true, gap_raw, s=6, alpha=0.25, color="#2b6cb0", edgecolors="none",
                label=f"before, r = {_corr(age_true, gap_raw):+.3f}")
    ax1.scatter(age_true, gap_fix, s=6, alpha=0.25, color="#2f855a", edgecolors="none",
                label=f"after, r = {_corr(age_true, gap_fix):+.3f}")
    # Trend lines make the flattening visible through the scatter.
    span = np.array([x_lo, x_hi])
    for g, c in ((gap_raw, "#2b6cb0"), (gap_fix, "#2f855a")):
        s, i = _ols(age_true, g)
        ax1.plot(span, s * span + i, color=c, lw=1.8)
    ax1.set_xlim(x_lo, x_hi)
    ax1.set_xlabel("true age (years)")
    ax1.set_ylabel("age gap (predicted minus true, years)")
    ax1.set_title("Age gap before and after inverse-regression correction")
    ax1.legend(loc="upper right", fontsize=8, framealpha=0.9)
    ax1.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(out_fig, dpi=150)
    plt.close(fig)
    return out_fig


# --------------------------------------------------------------------------- cli
def main() -> None:
    parser = argparse.ArgumentParser(description="Fit and report the age bias correction.")
    parser.add_argument("--val", default=str(RESULTS / "preds" / "baseline_s0_val.npz"),
                        help="prediction npz for the VALIDATION fold, used to fit a and b")
    parser.add_argument("--test", default=None,
                        help="optional prediction npz for the TEST fold, scored out of sample")
    parser.add_argument("--save-corrector", default=None,
                        help="optional path to write the fitted (a, b) as JSON")
    args = parser.parse_args()

    rep = evaluate_correction(args.val, args.test)
    a, b = rep["corrector"]["a"], rep["corrector"]["b"]
    print(f"fitted on {args.val}")
    print(f"  pred = {a:.4f} * true + {b:.3f}   (a < 1 means compressed)")
    print(f"  correction: true_hat = (pred - {b:.3f}) / {a:.4f}\n")

    for name, s in rep["splits"].items():
        tag = "IN-SAMPLE" if s["in_sample"] else "out of sample"
        print(f"[{name}] n={s['n']}  ({tag})")
        print(f"{'':<18}{'before':>10}{'after':>10}")
        for key, label, fmt in (
            ("age_mae", "age MAE (yrs)", "10.3f"),
            ("gap_vs_age_r", "gap-vs-age r", "10.3f"),
            ("slope", "slope a", "10.3f"),
            ("intercept", "intercept b", "10.3f"),
            ("pred_min", "pred min", "10.1f"),
            ("pred_max", "pred max", "10.1f"),
            ("pred_range", "pred range", "10.1f"),
        ):
            print(f"  {label:<16}{s['before'][key]:{fmt}}{s['after'][key]:{fmt}}")
        c = s["cole_gap"]
        print(f"  Cole gap (reporting only): mean {c['mean']:+.3f}  std {c['std']:.3f}  "
              f"vs-age r {c['vs_age_r']:+.4f}")
        d = s["delta"]
        worse = "worse" if d["age_mae"] > 0 else "better"
        print(f"  tradeoff: MAE {d['age_mae']:+.3f} yrs ({worse}), "
              f"gap-vs-age r moved {d['gap_vs_age_r']:+.3f}, "
              f"pred range {d['pred_range']:+.1f} yrs\n")

    if args.save_corrector:
        p = AgeBiasCorrector.from_dict(rep["corrector"]).save(args.save_corrector)
        print(f"corrector -> {p}")
    print(f"report    -> {rep['json_path']}")
    print(f"figure    -> {rep['figure_path']}")


if __name__ == "__main__":
    main()
