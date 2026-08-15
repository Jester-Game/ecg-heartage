"""The experiment that is actually ours: does a CHEAP FRONT END still predict death?

Established already, by others:
  Lima et al. 2021  - 12-lead ECG-age gap predicts mortality (HR 1.79 for gap > +8 yrs).
  Dias et al. 2023  - that survives lead REDUCTION, down to a single lead.

Unclaimed, and what this file measures:
  Both of those used clean hospital-grade signals. Nobody has asked whether the mortality
  signal survives the ANALOG FRONT END of a $17 device: limited bandwidth, dry-electrode noise,
  12-bit quantization, baseline wander, muscle artifact.

If the hazard ratio holds up under degradation, cheap hardware is viable for risk screening.
If it collapses, that is a warning nobody has published. Either way it is a result.

Design notes that matter:
  * Only FIRST exams carry mortality labels in CODE-15%, so the analysis set is those.
  * Cox model adjusted for age and sex, matching Lima's specification so the numbers are
    comparable rather than merely similar.
  * Lima's +/-8 year threshold is reused deliberately. Choosing our own cutoff after seeing the
    data would be fishing.
  * Clean and degraded arms use THE SAME patients, so the comparison is paired and any difference
    is attributable to the signal chain rather than to cohort differences.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from statsmodels.duration.hazard_regression import PHReg
from torch.utils.data import DataLoader, TensorDataset

from degrade import PRESETS, degrade_batch
from models import build
from train_baseline import pick_device

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "data" / "code15" / "code15_leadI.npz"
RESULTS = ROOT / "results"
SEEDS = (0, 1, 2)
GAP_THRESHOLD = 8.0   # years, from Lima et al. Fixed in advance, not tuned.
FS = 100


def predict_age(X: np.ndarray, dev) -> np.ndarray:
    """Seed-ensembled predicted age, which is what a deployed device would use."""
    loader = DataLoader(TensorDataset(torch.from_numpy(X).unsqueeze(1)), batch_size=512)
    outs = []
    for s in SEEDS:
        ck = ROOT / "data" / f"baseline_s{s}.pt"
        if not ck.exists():
            continue
        m = build("ecgnet", width=32).to(dev)
        m.load_state_dict(torch.load(ck, map_location=dev))
        m.train(False)
        pa = []
        with torch.no_grad():
            for (xb,) in loader:
                a, _ = m(xb.to(dev))
                pa.append(a.float().cpu().numpy())
        outs.append(np.concatenate(pa))
    if not outs:
        raise SystemExit("no checkpoints")
    return np.mean(outs, axis=0)


def cox(gap: np.ndarray, age: np.ndarray, sex: np.ndarray,
        death: np.ndarray, timey: np.ndarray) -> dict:
    """Cox PH on gap category, adjusted for age and sex. Returns HRs vs the middle group."""
    over = (gap > GAP_THRESHOLD).astype(float)
    under = (gap < -GAP_THRESHOLD).astype(float)
    # Design: over and under are both contrasted against "within +/-8 yrs", the reference.
    Xd = np.column_stack([over, under, age, sex])
    mod = PHReg(timey, Xd, status=death)
    res = mod.fit(disp=False)
    p = res.params
    se = res.bse
    out = {}
    for i, name in enumerate(["over", "under"]):
        hr = float(np.exp(p[i]))
        lo, hi = float(np.exp(p[i] - 1.96 * se[i])), float(np.exp(p[i] + 1.96 * se[i]))
        out[name] = {"HR": hr, "ci": [lo, hi], "p": float(res.pvalues[i]),
                     "n": int((over if name == "over" else under).sum())}
    out["n_total"] = int(len(gap))
    out["n_deaths"] = int(death.sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="*", default=["clinical", "ad8232_typical", "ad8232_poor"])
    args = ap.parse_args()

    d = np.load(NPZ)
    X, age, sex = d["X"], d["age"], d["sex"]
    death, timey = d["death"], d["timey"]

    # Mortality labels exist only on each patient's first exam.
    keep = np.isfinite(death) & np.isfinite(timey) & (timey > 0)
    print(f"records with usable follow-up: {keep.sum():,} of {len(X):,}")
    X, age, sex = X[keep], age[keep], sex[keep]
    death, timey = death[keep].astype(float), timey[keep].astype(float)
    print(f"  deaths {int(death.sum()):,} ({100*death.mean():.1f}%), "
          f"median follow-up {np.median(timey):.1f} yrs\n")

    if death.sum() < 50:
        print("WARNING: fewer than 50 events. Hazard ratios will be very imprecise.\n")

    dev = pick_device()
    rows, results = [], {}
    for name in args.presets:
        cfg = PRESETS[name]
        Xd = X if not cfg else degrade_batch(X, fs=FS, seed=0, **cfg)
        gap = predict_age(Xd, dev) - age

        # CONFOUND: degradation does not merely add noise, it BIASES the model toward
        # predicting older (mean gap moves +3.9 -> +10.6 -> +21.7 across our presets). With a
        # fixed +8 year threshold that inflates the "over" group from 4,020 to 7,788 of 10,538,
        # and a group holding 74% of the cohort is forced toward HR 1 by construction. Measuring
        # that would be measuring our own threshold, not information loss.
        #
        # A deployed device would calibrate this offset out, so we do too: centre the gap within
        # each condition before thresholding. The centred arm isolates INFORMATION content; the
        # raw arm is kept because the bias itself is a real deployment problem worth reporting.
        gap_c = gap - gap.mean()

        r = cox(gap, age, sex, death, timey)
        rc = cox(gap_c, age, sex, death, timey)
        r["gap_mean"] = float(gap.mean())
        r["gap_sd"] = float(gap.std())
        r["centred"] = rc
        results[name] = r
        rows.append((name, r))
        print(f"{name:16s} gap {gap.mean():+6.2f} +- {gap.std():5.2f}   "
              f"raw over8 n={r['over']['n']:5d} HR {r['over']['HR']:.2f}   "
              f"centred n={rc['over']['n']:5d} HR {rc['over']['HR']:.2f} "
              f"[{rc['over']['ci'][0]:.2f}, {rc['over']['ci'][1]:.2f}] p={rc['over']['p']:.1e}")

    print("\n" + "=" * 74)
    print("DOES THE MORTALITY SIGNAL SURVIVE A CHEAP FRONT END?")
    print("=" * 74)
    print("Centred within each condition, so this isolates information loss from calibration shift.")
    print(f"{'front end':<18}{'mean gap':>10}{'HR (gap > +8y)':>22}{'HR (gap < -8y)':>22}")
    for name, r in rows:
        o, u = r["centred"]["over"], r["centred"]["under"]
        print(f"  {name:<16}{r['gap_mean']:>+9.2f}{o['HR']:>8.2f} [{o['ci'][0]:.2f},{o['ci'][1]:.2f}]"
              f"{u['HR']:>10.2f} [{u['ci'][0]:.2f},{u['ci'][1]:.2f}]")
    print(f"\n  (deaths in every arm: {rows[0][1]['n_deaths']:,}; same patients throughout, so this is paired)")
    print()
    print("  reference: Lima et al. 12-lead, full CODE-15%: HR 1.79 [1.69,1.90] over,")
    print("             0.78 [0.74,0.83] under, 8,341 deaths")

    (RESULTS / "mortality_degradation.json").write_text(json.dumps(results, indent=2))
    print(f"\n  written -> results/mortality_degradation.json")


if __name__ == "__main__":
    main()
