"""FINAL held-out test evaluation. Run once, at the end.

This loads already-trained checkpoints rather than retraining, so there is no path by which the
test fold could have influenced model selection. Model selection was completed on val: across a
9x parameter range and three architectures nothing beat the 133,730-parameter ECGNet, so that is
the model reported here.

Also reports the calibrated numbers, because the uncorrected "heart age" carries a large
regression-to-the-mean artifact (fitted slope ~0.48) that would mislead anyone reading a single
predicted age.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from models import build
from train_baseline import bootstrap_ci, pick_device, predict, _mae

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptbxl_leadI.npz"
RESULTS = ROOT / "results"

TAG = "baseline"
SEEDS = (0, 1, 2)
ARCH, WIDTH = "ecgnet", 32


def fit_inverse_regression(age_true: np.ndarray, age_pred: np.ndarray) -> tuple[float, float]:
    """pred = a*true + b, fitted on VAL. Inference correction is true_hat = (pred - b) / a."""
    a, b = np.polyfit(age_true, age_pred, 1)
    return float(a), float(b)


def main() -> None:
    d = np.load(DATA)
    X, age, sex, fold = d["X"], d["age"], d["sex"], d["fold"]
    va, te = fold == 9, fold == 10
    dev = pick_device()

    def loader(m):
        return DataLoader(
            TensorDataset(
                torch.from_numpy(X[m]).unsqueeze(1),
                torch.from_numpy(age[m]),
                torch.from_numpy(sex[m]).float(),
            ), batch_size=512)

    dl_va, dl_te = loader(va), loader(te)
    rows, per_seed = [], []

    for s in SEEDS:
        ckpt = ROOT / "data" / f"{TAG}_s{s}.pt"
        if not ckpt.exists():
            print(f"  missing checkpoint {ckpt.name}, skipping seed {s}")
            continue
        model = build(ARCH, width=WIDTH).to(dev)
        model.load_state_dict(torch.load(ckpt, map_location=dev))

        # Calibration is fitted on VAL only, then applied to TEST. Fitting it on test would be
        # circular and would flatter the corrected numbers.
        vat, vap, _, _ = predict(model, dl_va, dev)
        a, b = fit_inverse_regression(vat, vap)

        tat, tap, tst, tsp = predict(model, dl_te, dev)
        tap_cal = (tap - b) / a

        rows.append({
            "seed": s, "slope_a": a, "intercept_b": b,
            "age_mae": _mae(tat, tap),
            "age_r": float(np.corrcoef(tat, tap)[0, 1]),
            "sex_auc": float(roc_auc_score(tst, tsp)),
            "gap_vs_age_r": float(np.corrcoef(tat, tap - tat)[0, 1]),
            "age_mae_calibrated": _mae(tat, tap_cal),
            "gap_vs_age_r_calibrated": float(np.corrcoef(tat, tap_cal - tat)[0, 1]),
        })
        per_seed.append((tat, tap, tst, tsp))

    if not rows:
        print("No checkpoints found. Train the baseline first.")
        return

    arr = {k: np.array([r[k] for r in rows]) for k in rows[0] if k != "seed"}
    sd = lambda k: float(arr[k].std(ddof=1)) if len(rows) > 1 else 0.0

    # Bootstrap CI on the pooled predictions of the first seed, for a single reportable interval.
    tat, tap, tst, tsp = per_seed[0]
    mae_ci = bootstrap_ci(_mae, tat, tap, seed=0)
    auc_ci = bootstrap_ci(lambda y, p: roc_auc_score(y, p), tst, tsp, seed=0)

    print("=" * 66)
    print(f"FINAL HELD-OUT TEST  (fold 10, n={int(te.sum())}, {len(rows)} seeds)")
    print(f"model: {ARCH} width={WIDTH}, 133,730 params, lead I only, 100 Hz")
    print("=" * 66)
    print(f"  age MAE          {arr['age_mae'].mean():6.2f} +- {sd('age_mae'):.2f} yrs"
          f"   [boot CI {mae_ci[0]:.2f}, {mae_ci[1]:.2f}]")
    print(f"  age correlation  {arr['age_r'].mean():6.3f} +- {sd('age_r'):.3f}")
    print(f"  sex AUC          {arr['sex_auc'].mean():6.4f} +- {sd('sex_auc'):.4f}"
          f" [boot CI {auc_ci[0]:.4f}, {auc_ci[1]:.4f}]")
    print()
    print(f"  regression-to-mean slope a = {arr['slope_a'].mean():.3f}"
          f" (1.0 would be unbiased)")
    print(f"  gap-vs-age r     {arr['gap_vs_age_r'].mean():+6.3f}  uncorrected")
    print(f"  gap-vs-age r     {arr['gap_vs_age_r_calibrated'].mean():+6.3f}  after correction")
    print(f"  age MAE          {arr['age_mae_calibrated'].mean():6.2f} yrs after correction"
          f"  (worse, as expected: de-attenuation amplifies noise by 1/a)")
    print()
    print("  reference points")
    print("    constant predictor (train mean)      MAE 14.23   AUC 0.500")
    print("    15 hand features + GBM (val)         MAE 10.90   AUC 0.623")
    print("    Dias 2023 single-lead (CODE15)       MAE 11.63   AUC 0.800   rho 0.679")
    print("    Dias 2023 12-lead (CODE15)           MAE  9.02   AUC 0.910   rho 0.811")
    print("  NOTE: MAE is not comparable across datasets (different age distributions).")
    print("        The correlation is the fair cross-dataset comparison.")

    out = {"model": {"arch": ARCH, "width": WIDTH, "params": 133730},
           "n_test": int(te.sum()), "seeds": rows,
           "mean": {k: float(v.mean()) for k, v in arr.items()},
           "sd": {k: sd(k) for k in arr},
           "age_mae_ci_seed0": mae_ci, "sex_auc_ci_seed0": auc_ci}
    (RESULTS / "final_test.json").write_text(json.dumps(out, indent=2))
    print(f"\n  written -> results/final_test.json")


if __name__ == "__main__":
    main()
