"""Direct test of the redundancy explanation, which is currently only a good story.

After the P-wave test failed its pre-specified bar, the surviving explanation was post-hoc:
atrial fibrillation resisted an 8 Hz high-pass because it is detectable TWO ways, by absent P
waves and by irregular RR intervals, so removing one route leaves the other. First-degree AV
block has a single route (P-to-QRS timing) and collapsed hardest.

A post-hoc story that fits six data points is worth very little. This tests it directly by
building the two routes SEPARATELY as simple, interpretable classifiers and watching which one
survives the filter:

    RHYTHM ROUTE     features from R-peak timing only (RR mean, sd, RMSSD, pNN50, CV).
                     Carries no morphology at all.
    MORPHOLOGY ROUTE the median beat waveform, which averages away rhythm irregularity and
                     keeps P/QRS/T shape.

Predictions, stated before running:
  1. For AF, the rhythm route should be largely UNAFFECTED by an 8 Hz high-pass, because R-peak
     timing does not live in the 0-8 Hz band.
  2. For AF, the morphology route SHOULD be damaged, because that is where the P wave lives.
  3. For 1st-degree AV block, there should be NO usable rhythm route at all (its RR intervals are
     normal), so it depends entirely on morphology and has nothing to fall back on.

Prediction 3 is the load-bearing one. If 1dAVb turns out to have a usable rhythm route, the
redundancy explanation is wrong.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from degrade import degrade_batch
from multitask import BINARY, load, patient_split

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FS = 100
N_USE = 40000          # enough for stable AUCs, keeps beat extraction tractable
TARGETS = ["AF", "1dAVb", "LBBB", "SB"]


def r_peaks(x: np.ndarray) -> np.ndarray:
    return find_peaks(x, height=np.percentile(x, 97), distance=20)[0]


def rhythm_features(X: np.ndarray) -> np.ndarray:
    """Timing only. Deliberately contains zero morphology information."""
    F = np.full((len(X), 6), np.nan, dtype=np.float32)
    for i, x in enumerate(X):
        pk = r_peaks(x)
        if len(pk) < 4:
            continue
        rr = np.diff(pk) / FS
        d = np.diff(rr)
        F[i] = [rr.mean(), rr.std(), np.sqrt((d ** 2).mean()),
                (np.abs(d) > 0.05).mean(), rr.std() / max(rr.mean(), 1e-6), len(pk)]
    return F


def median_beat(X: np.ndarray, half: int = 40) -> np.ndarray:
    """Median beat, aligned on R peaks. Averaging beats destroys rhythm irregularity and
    keeps morphology, which is exactly the separation we want."""
    B = np.zeros((len(X), 2 * half), dtype=np.float32)
    for i, x in enumerate(X):
        pk = [p for p in r_peaks(x) if half <= p < len(x) - half]
        if not pk:
            continue
        B[i] = np.median(np.stack([x[p - half:p + half] for p in pk]), axis=0)
    return B


def fit_auc(Ftr, ytr, Fte, yte) -> float:
    if ytr.sum() < 30 or yte.sum() < 15:
        return float("nan")
    m = HistGradientBoostingClassifier(max_iter=150, random_state=0)
    m.fit(np.nan_to_num(Ftr), ytr)
    return float(roc_auc_score(yte, m.predict_proba(np.nan_to_num(Fte))[:, 1]))


def main() -> None:
    d = load()
    tr, _, te = patient_split(d["pid"], seed=0)
    itr, ite = np.where(tr)[0][:N_USE], np.where(te)[0][:N_USE // 4]
    Xtr, Xte = d["X"][itr], d["X"][ite]
    Ytr, Yte = d["Y"][itr], d["Y"][ite]
    print(f"train {len(itr):,}  test {len(ite):,}")

    # Clean and P-stripped versions of the TEST set only. Training always happens on clean data,
    # which mirrors reality: you train on hospital records and deploy on a worse device.
    Xte_hp = degrade_batch(Xte, fs=FS, seed=0, highpass_hz=8.0)

    print("extracting rhythm features and median beats...")
    Rtr, Rte, Rte_hp = rhythm_features(Xtr), rhythm_features(Xte), rhythm_features(Xte_hp)
    Mtr, Mte, Mte_hp = median_beat(Xtr), median_beat(Xte), median_beat(Xte_hp)

    idx = {n: i for i, n in enumerate(BINARY)}
    out = {}
    print(f"\n{'target':<20}{'route':<12}{'clean':>9}{'HP 8Hz':>9}{'drop':>9}")
    print("-" * 60)
    for t in TARGETS:
        j = idx[t]
        ytr, yte = Ytr[:, j].astype(int), Yte[:, j].astype(int)
        row = {}
        for label, (A, B, C) in {"rhythm": (Rtr, Rte, Rte_hp),
                                 "morphology": (Mtr, Mte, Mte_hp)}.items():
            clean = fit_auc(A, ytr, B, yte)
            hp = fit_auc(A, ytr, C, yte)
            row[label] = {"clean": clean, "highpass8": hp, "drop": clean - hp}
            print(f"  {t if label=='rhythm' else '':<18}{label:<12}"
                  f"{clean:>9.3f}{hp:>9.3f}{clean-hp:>+9.3f}")
        out[t] = row
        print()

    print("=" * 60)
    print("VERDICT on the three predictions")
    print("=" * 60)
    af_r, af_m = out["AF"]["rhythm"], out["AF"]["morphology"]
    av_r = out["1dAVb"]["rhythm"]
    p1 = af_r["drop"] < 0.05
    p2 = af_m["drop"] > af_r["drop"]
    p3 = af_r["clean"] - av_r["clean"] > 0.15
    print(f"  1. AF rhythm route survives the filter (drop < 0.05):  "
          f"{af_r['drop']:+.3f}  {'PASS' if p1 else 'FAIL'}")
    print(f"  2. AF morphology route hurt more than rhythm route:    "
          f"{af_m['drop']:+.3f} vs {af_r['drop']:+.3f}  {'PASS' if p2 else 'FAIL'}")
    print(f"  3. 1dAVb has NO usable rhythm route (AF {af_r['clean']:.3f} "
          f"vs 1dAVb {av_r['clean']:.3f}):  {'PASS' if p3 else 'FAIL'}")
    n = sum([p1, p2, p3])
    print(f"\n  {n}/3 predictions held. Redundancy explanation "
          f"{'SUPPORTED' if n == 3 else 'PARTIALLY SUPPORTED' if n == 2 else 'NOT SUPPORTED'}.")

    (RESULTS / "redundancy_test.json").write_text(json.dumps(
        {"routes": out, "predictions_passed": int(n)}, indent=2))
    print("\n  written -> results/redundancy_test.json")


if __name__ == "__main__":
    main()
