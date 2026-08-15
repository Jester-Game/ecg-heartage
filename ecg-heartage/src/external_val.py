"""External validation: a PTB-XL-trained model meets a Brazilian cohort it has never seen.

This is the single most predictable question a reviewer asks, and until now we could not answer
it. Everything in RESULTS.md came from one European clinical cohort.

Nothing here is fine-tuned or re-fitted on CODE-15%. We load the existing PTB-XL checkpoints and
run them forward. Fitting anything on this data would convert an external validation into an
internal one, which is the whole thing we are trying to avoid.

CODE-15% ships `nn_predicted_age` from Lima et al.'s 12-lead model, which gives an honest
reference on identical exams: their hospital-grade 12-lead pipeline versus our single lead.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from models import build
from train_baseline import bootstrap_ci, pick_device, _mae

ROOT = Path(__file__).resolve().parents[1]
NPZ = ROOT / "data" / "code15" / "code15_leadI.npz"
RESULTS = ROOT / "results"
SEEDS = (0, 1, 2)


def main() -> None:
    d = np.load(NPZ)
    X, age, sex = d["X"], d["age"], d["sex"]
    nn_pred = d["nn_predicted_age"]
    print(f"CODE-15% subset: {len(X):,} records, {len(np.unique(d['patient_id'])):,} patients")
    print(f"  age {age.mean():.1f} +- {age.std():.1f}, female {sex.mean():.3f}\n")

    dev = pick_device()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X).unsqueeze(1)), batch_size=512
    )

    per_seed, preds = [], []
    for s in SEEDS:
        ck = ROOT / "data" / f"baseline_s{s}.pt"
        if not ck.exists():
            print(f"  missing {ck.name}, skipping"); continue
        model = build("ecgnet", width=32).to(dev)
        model.load_state_dict(torch.load(ck, map_location=dev))
        model.train(False)
        pa, ps = [], []
        with torch.no_grad():
            for (xb,) in loader:
                a, sx = model(xb.to(dev))
                pa.append(a.float().cpu().numpy())
                ps.append(torch.sigmoid(sx).float().cpu().numpy())
        pa, ps = np.concatenate(pa), np.concatenate(ps)
        preds.append((pa, ps))
        per_seed.append({
            "seed": s,
            "age_mae": _mae(age, pa),
            "age_r": float(np.corrcoef(age, pa)[0, 1]),
            "sex_auc": float(roc_auc_score(sex, ps)),
        })

    if not per_seed:
        raise SystemExit("no checkpoints found")

    arr = {k: np.array([r[k] for r in per_seed]) for k in ("age_mae", "age_r", "sex_auc")}
    sd = lambda k: float(arr[k].std(ddof=1)) if len(per_seed) > 1 else 0.0

    # Ensemble the seeds, which is what a deployed device would actually do.
    pa_ens = np.mean([p[0] for p in preds], axis=0)
    ps_ens = np.mean([p[1] for p in preds], axis=0)
    mae_ci = bootstrap_ci(_mae, age, pa_ens, seed=0)
    auc_ci = bootstrap_ci(lambda y, p: roc_auc_score(y, p), sex, ps_ens, seed=0)

    ok = np.isfinite(nn_pred) & np.isfinite(age)
    ref = {
        "age_mae": _mae(age[ok], nn_pred[ok]),
        "age_r": float(np.corrcoef(age[ok], nn_pred[ok])[0, 1]),
        "n": int(ok.sum()),
    }

    print("=" * 68)
    print("EXTERNAL VALIDATION: PTB-XL-trained, lead I only, run on CODE-15%")
    print("=" * 68)
    print(f"  age MAE   {arr['age_mae'].mean():6.2f} +- {sd('age_mae'):.2f}"
          f"   ensemble [{mae_ci[0]:.2f}, {mae_ci[1]:.2f}]")
    print(f"  age r     {arr['age_r'].mean():6.3f} +- {sd('age_r'):.3f}")
    print(f"  sex AUC   {arr['sex_auc'].mean():6.4f} +- {sd('sex_auc'):.4f}"
          f"   ensemble [{auc_ci[0]:.4f}, {auc_ci[1]:.4f}]")
    print()
    print("  reference points on the SAME records")
    print(f"    Lima et al. 12-lead (nn_predicted_age):  MAE {ref['age_mae']:.2f}, r {ref['age_r']:.3f}")
    print(f"    our model on PTB-XL held-out test:       MAE 10.12, r 0.679")
    print(f"    constant predictor on this cohort:       MAE "
          f"{_mae(age, np.full_like(age, age.mean())):.2f}")
    print()
    delta_r = arr["age_r"].mean() - 0.679
    print(f"  transfer gap in correlation vs our own test set: {delta_r:+.3f}")

    out = {
        "n": int(len(X)), "per_seed": per_seed,
        "ensemble": {"age_mae_ci": mae_ci, "sex_auc_ci": auc_ci},
        "mean": {k: float(v.mean()) for k, v in arr.items()},
        "sd": {k: sd(k) for k in arr},
        "reference_12lead": ref,
        "ptbxl_test": {"age_mae": 10.12, "age_r": 0.679, "sex_auc": 0.7650},
    }
    (RESULTS / "external_validation_code15.json").write_text(json.dumps(out, indent=2))
    print(f"  written -> results/external_validation_code15.json")


if __name__ == "__main__":
    main()
