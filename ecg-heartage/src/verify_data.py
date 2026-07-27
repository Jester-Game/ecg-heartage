"""Sanity-check the prepared lead-I array before any training happens.

Two things here matter more than the rest:
  * the patient-leakage check, because ~2,900 PTB-XL patients contributed more than one ECG
    and a leak would silently inflate every number we report afterwards;
  * the trivial baselines, because "MAE 11 years" means nothing until you know that guessing
    the mean age already gets you close to that.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptbxl_leadI.npz"

OK, BAD = "  [ok]  ", "  [!!]  "


def main() -> None:
    d = np.load(DATA)
    X, age, sex = d["X"], d["age"], d["sex"]
    fold, pid = d["fold"], d["patient_id"]
    problems = 0

    print("=" * 62)
    print("SHAPE / TYPE")
    print("=" * 62)
    print(f"  X          {X.shape}  {X.dtype}   {X.nbytes / 1024**2:.0f} MB")
    print(f"  age        {age.shape}  {age.dtype}")
    print(f"  sex        {sex.shape}  {sex.dtype}")
    consistent = X.shape[0] == age.shape[0] == sex.shape[0] == fold.shape[0] == pid.shape[0]
    print((OK if consistent else BAD) + "all arrays same length")
    problems += not consistent

    print("\n" + "=" * 62)
    print("SIGNAL INTEGRITY")
    print("=" * 62)
    n_nan, n_inf = int(np.isnan(X).sum()), int(np.isinf(X).sum())
    print((OK if n_nan == 0 else BAD) + f"NaNs: {n_nan}")
    print((OK if n_inf == 0 else BAD) + f"Infs: {n_inf}")
    problems += (n_nan > 0) + (n_inf > 0)

    mu, sd = X.mean(axis=1), X.std(axis=1)
    print(f"  per-record mean: {mu.mean():+.2e}  (target ~0)")
    print(f"  per-record std : {sd.mean():.4f}   (target ~1)")
    normed = abs(mu.mean()) < 1e-4 and abs(sd.mean() - 1) < 0.01
    print((OK if normed else BAD) + "per-record z-scoring applied")
    problems += not normed

    # A record whose raw std was ~0 is a dead lead; after z-scoring it becomes noise.
    flat = int((X.std(axis=1) < 1e-6).sum())
    tiny_range = int(((X.max(axis=1) - X.min(axis=1)) < 1.0).sum())
    print((OK if flat == 0 else BAD) + f"flat/dead records: {flat}")
    print(f"  suspiciously low dynamic range (<1 sd): {tiny_range}")
    problems += flat > 0

    print("\n" + "=" * 62)
    print("LABELS")
    print("=" * 62)
    print(f"  age    mean {age.mean():.1f}   sd {age.std():.1f}   range {age.min():.0f}-{age.max():.0f}")
    print(f"  sex    female fraction {sex.mean():.3f}  (0=male, 1=female)")
    age_ok = age.min() >= 0 and age.max() <= 95
    print((OK if age_ok else BAD) + "no age sentinel (300) survived")
    problems += not age_ok

    print("\n" + "=" * 62)
    print("SPLITS  (PTB-XL strat_fold: 1-8 train / 9 val / 10 test)")
    print("=" * 62)
    tr, va, te = fold <= 8, fold == 9, fold == 10
    for name, m in (("train", tr), ("val", va), ("test", te)):
        print(f"  {name:5s} n={m.sum():6d}  patients={len(np.unique(pid[m])):6d}  "
              f"age {age[m].mean():.1f}  female {sex[m].mean():.3f}")

    print("\n  -- patient leakage --")
    leaks = 0
    for a, b in (("train", tr), ("val", va)), (("train", tr), ("test", te)), (("val", va), ("test", te)):
        shared = np.intersect1d(pid[a[1]], pid[b[1]])
        leaks += len(shared)
        print((OK if len(shared) == 0 else BAD) + f"{a[0]} vs {b[0]}: {len(shared)} shared patients")
    problems += leaks > 0

    multi = int((np.bincount(np.unique(pid, return_inverse=True)[1]) > 1).sum())
    print(f"  patients with >1 ECG: {multi}  (this is why the check above matters)")

    print("\n" + "=" * 62)
    print("TRIVIAL BASELINES  (the model must beat these to mean anything)")
    print("=" * 62)
    train_mean_age = age[tr].mean()
    train_median_age = np.median(age[tr])
    mae_mean = np.abs(age[te] - train_mean_age).mean()
    mae_median = np.abs(age[te] - train_median_age).mean()
    print(f"  age: predict train mean   ({train_mean_age:.1f})  -> test MAE {mae_mean:.2f} yrs")
    print(f"  age: predict train median ({train_median_age:.1f})  -> test MAE {mae_median:.2f} yrs")
    print(f"  sex: majority class                      -> acc {max(sex[te].mean(), 1-sex[te].mean()):.3f}, AUC 0.500")
    print(f"\n  => a real age model must land well under {min(mae_mean, mae_median):.1f} yrs.")
    print(f"     our target is <9.0 yrs; literature is ~6.9 (12-lead, full clinical signal).")

    print("\n" + "=" * 62)
    print(f"RESULT: {'ALL CHECKS PASSED' if problems == 0 else str(problems) + ' PROBLEM(S)'}")
    print("=" * 62)


if __name__ == "__main__":
    main()
