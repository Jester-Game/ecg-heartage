"""Two questions the headline results left open, answered properly.

(1) PAIRED TEST ON THE MORTALITY ARMS.
    We reported hazard ratios of 1.99 (clean) down to 1.46 (poor front end) and then said,
    correctly, that overlapping confidence intervals do not license the claim that the conditions
    differ. That was conservative to the point of being wrong: the arms contain THE SAME PATIENTS,
    so the estimates are correlated and independent CIs are the wrong instrument. The right test
    resamples patients and recomputes the DIFFERENCE, which cancels the shared variance.

(2) DIRECT TEST OF THE P-WAVE HYPOTHESIS.
    From the quality-floor table we inferred that P-wave dependence explains the fragility
    ordering: atrial fibrillation (absent P waves) and first-degree AV block (PR interval) fell
    hardest, while left bundle branch block (gross QRS widening) barely moved. That was an
    inference from a correlation across six targets, which is weak evidence.

    A sharper test: build a degradation that attacks the P wave SPECIFICALLY. P waves occupy
    roughly 0.5-10 Hz; QRS energy sits higher, around 8-40 Hz. A high-pass at 8 Hz therefore
    strips P-wave energy while leaving the QRS largely intact. If the hypothesis is right, that
    filter should damage AF and 1dAVb far more than LBBB and RBBB, and should do so at a noise
    level where broadband degradation does not.

    This is falsifiable: if P-selective filtering hurts everything equally, the mechanism story
    is wrong and the fragility ordering needs another explanation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from statsmodels.duration.hazard_regression import PHReg
from torch.utils.data import DataLoader, TensorDataset

from degrade import PRESETS, degrade_batch
from models import build
from multitask import BINARY, FAMILY, PRETTY, MultiHeadECG, load, patient_split
from train_baseline import pick_device

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FS = 100
GAP_T = 8.0
SEEDS = (0, 1, 2)


# --------------------------------------------------------------------------- part 1
def ensemble_age(X, dev):
    loader = DataLoader(TensorDataset(torch.from_numpy(X).unsqueeze(1)), batch_size=1024)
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
    return np.mean(outs, axis=0)


def log_hr(gap, age, sex, death, timey, idx=None):
    """log hazard ratio for gap > +8 yrs, adjusted for age and sex. Gap centred first."""
    if idx is not None:
        gap, age, sex, death, timey = (v[idx] for v in (gap, age, sex, death, timey))
    g = gap - gap.mean()
    over = (g > GAP_T).astype(float)
    under = (g < -GAP_T).astype(float)
    if over.sum() < 20 or death.sum() < 20:
        return np.nan
    try:
        res = PHReg(timey, np.column_stack([over, under, age, sex]), status=death).fit(disp=False)
        return float(res.params[0])
    except Exception:
        return np.nan


def paired_mortality_test(n_boot: int = 300) -> dict:
    d = np.load(ROOT / "data" / "code15" / "code15_leadI.npz")
    keep = np.isfinite(d["death"]) & np.isfinite(d["timey"]) & (d["timey"] > 0)
    X, age = d["X"][keep], d["age"][keep]
    sex, pid = d["sex"][keep].astype(float), d["patient_id"][keep]
    death, timey = d["death"][keep].astype(float), d["timey"][keep].astype(float)
    print(f"  {keep.sum():,} records, {int(death.sum()):,} deaths, "
          f"{len(np.unique(pid)):,} patients")

    dev = pick_device()
    gaps = {}
    for name in ("clinical", "ad8232_typical", "ad8232_poor"):
        cfg = PRESETS[name]
        Xd = X if not cfg else degrade_batch(X, fs=FS, seed=0, **cfg)
        gaps[name] = ensemble_age(Xd, dev) - age
        print(f"    {name}: point log-HR {log_hr(gaps[name], age, sex, death, timey):.4f}")

    # Bootstrap over PATIENTS, not records, so repeat exams travel together.
    uniq = np.unique(pid)
    idx_of = {p: np.where(pid == p)[0] for p in uniq}
    rng = np.random.default_rng(0)
    diffs = {k: [] for k in ("ad8232_typical", "ad8232_poor")}
    print(f"  bootstrapping {n_boot} patient resamples...")
    for b in range(n_boot):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_of[p] for p in pick])
        base = log_hr(gaps["clinical"], age, sex, death, timey, idx)
        if not np.isfinite(base):
            continue
        for k in diffs:
            v = log_hr(gaps[k], age, sex, death, timey, idx)
            if np.isfinite(v):
                diffs[k].append(base - v)

    out = {}
    for k, vals in diffs.items():
        a = np.array(vals)
        lo, hi = np.percentile(a, [2.5, 97.5])
        out[k] = {"mean_log_hr_diff": float(a.mean()),
                  "ci": [float(lo), float(hi)],
                  "hr_ratio": float(np.exp(a.mean())),
                  "hr_ratio_ci": [float(np.exp(lo)), float(np.exp(hi))],
                  "significant": bool(lo > 0), "n_boot": int(len(a))}
    return out


# --------------------------------------------------------------------------- part 2
def pwave_test() -> dict:
    """Does a P-wave-selective filter hurt P-dependent targets more than QRS-dependent ones?"""
    d = load()
    _, _, te = patient_split(d["pid"], seed=0)
    X, Y = d["X"][te], d["Y"][te]
    dev = pick_device()
    model = MultiHeadECG(len(BINARY)).to(dev)
    model.load_state_dict(torch.load(ROOT / "data" / "mt_s0.pt", map_location=dev))
    model.train(False)

    def auc_all(Xd):
        loader = DataLoader(TensorDataset(torch.from_numpy(Xd).unsqueeze(1)), batch_size=512)
        pb = []
        with torch.no_grad():
            for (xb,) in loader:
                _, b = model(xb.to(dev))
                pb.append(torch.sigmoid(b).float().cpu().numpy())
        pb = np.concatenate(pb)
        return {n: float(roc_auc_score(Y[:, i], pb[:, i])) for i, n in enumerate(BINARY)}

    base = auc_all(X)
    # P-selective: high-pass at 8 Hz removes P-wave energy, leaves QRS (8-40 Hz) largely intact.
    # Control: low-pass at 20 Hz removes HIGH-frequency QRS detail but keeps the P band.
    p_sel = auc_all(degrade_batch(X, fs=FS, seed=0, highpass_hz=8.0))
    q_sel = auc_all(degrade_batch(X, fs=FS, seed=0, lowpass_hz=20.0))
    return {"baseline": base, "highpass8_kills_P": p_sel, "lowpass20_kills_QRS_detail": q_sel}


def main() -> None:
    print("=" * 74)
    print("PART 1: paired test on the mortality arms")
    print("=" * 74)
    mort = paired_mortality_test()
    print(f"\n  {'comparison':<34}{'HR ratio vs clean':>22}{'differs?':>12}")
    for k, v in mort.items():
        tag = "YES" if v["significant"] else "no"
        print(f"  clinical vs {k:<22}{v['hr_ratio']:>8.2f} "
              f"[{v['hr_ratio_ci'][0]:.2f},{v['hr_ratio_ci'][1]:.2f}]{tag:>12}")
    print("\n  HR ratio > 1 means the clean arm has the stronger mortality signal.")
    print("  'differs' = the 95% bootstrap CI on the paired difference excludes zero.")

    print("\n" + "=" * 74)
    print("PART 2: is it really the P wave?")
    print("=" * 74)
    pw = pwave_test()
    print(f"  {'target':<22}{'family':<12}{'base':>8}{'HP 8Hz':>9}{'drop':>8}{'LP 20Hz':>10}{'drop':>8}")
    rows = []
    for b in BINARY:
        d0, dp, dq = pw["baseline"][b], pw["highpass8_kills_P"][b], pw["lowpass20_kills_QRS_detail"][b]
        rows.append((b, d0 - dp, d0 - dq))
        print(f"  {PRETTY[b]:<22}{FAMILY[b]:<12}{d0:>8.3f}{dp:>9.3f}{d0-dp:>+8.3f}"
              f"{dq:>10.3f}{d0-dq:>+8.3f}")
    pdep = ["AF", "1dAVb"]
    qdep = ["LBBB", "RBBB"]
    mp = np.mean([r[1] for r in rows if r[0] in pdep])
    mq = np.mean([r[1] for r in rows if r[0] in qdep])
    print(f"\n  P-dependent targets (AF, 1dAVb) lose {mp:+.3f} to the 8 Hz high-pass")
    print(f"  QRS-dependent targets (LBBB, RBBB) lose {mq:+.3f} to the same filter")
    print(f"  ratio {mp/mq:.1f}x  ->  hypothesis {'SUPPORTED' if mp > 2*mq else 'NOT SUPPORTED'}")

    (RESULTS / "paired_and_pwave.json").write_text(
        json.dumps({"paired_mortality": mort, "pwave": pw}, indent=2))
    print("\n  written -> results/paired_and_pwave.json")


if __name__ == "__main__":
    main()
