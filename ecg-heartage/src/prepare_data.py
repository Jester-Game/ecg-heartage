"""Build a lead-I-only array from PTB-XL.

Why lead I only: the AD8232 handheld records a single lead across the two thumbs, which
approximates lead I. Training on 12-lead and testing on 1 lead would make the cross-device
comparison meaningless, so we throw away 11 leads on purpose.

Output: data/ptbxl_leadI.npz with X (N, 1000) float32, age, sex, fold, ecg_id.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
PTBXL = ROOT / "data" / "ptbxl"
OUT = ROOT / "data" / "ptbxl_leadI.npz"

# PTB-XL lead order; index 0 is lead I.
LEAD_I = 0
# HIPAA de-identification: any age above 89 is stored as 300. Keeping those would poison
# a regression target, so we drop them and record how many.
AGE_SENTINEL = 300


def main() -> None:
    df = pd.read_csv(PTBXL / "ptbxl_database.csv", index_col="ecg_id")
    n_start = len(df)

    censored = (df.age >= AGE_SENTINEL).sum()
    df = df[(df.age < AGE_SENTINEL) & df.age.notna() & df.sex.notna()]
    print(f"records: {n_start} -> {len(df)}  (dropped {censored} age-censored >89)")

    X = np.zeros((len(df), 1000), dtype=np.float32)
    for i, rel in enumerate(tqdm(df.filename_lr.values, desc="reading lead I")):
        sig, _ = wfdb.rdsamp(str(PTBXL / rel))
        X[i] = sig[:, LEAD_I].astype(np.float32)

    # Per-record z-scoring. Absolute millivolt scale differs between the clinical machines
    # and a hobby front-end, so removing per-record offset/gain is what makes cross-device
    # transfer possible at all.
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-8
    X = (X - mu) / sd
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    np.savez_compressed(
        OUT,
        X=X,
        age=df.age.values.astype(np.float32),
        sex=df.sex.values.astype(np.int64),  # PTB-XL: 0 = male, 1 = female
        fold=df.strat_fold.values.astype(np.int64),
        ecg_id=df.index.values.astype(np.int64),
        # Kept so we can independently verify no patient spans two folds. ~2,900 patients
        # contributed more than one ECG, so this is the leakage check that matters.
        patient_id=df.patient_id.values.astype(np.int64),
    )
    print(f"saved {OUT}  X={X.shape}  ({X.nbytes / 1024**2:.0f} MB uncompressed)")
    print(f"age  mean={df.age.mean():.1f}  range=({df.age.min():.0f}, {df.age.max():.0f})")
    print(f"sex  female fraction={df.sex.mean():.3f}")


if __name__ == "__main__":
    main()
