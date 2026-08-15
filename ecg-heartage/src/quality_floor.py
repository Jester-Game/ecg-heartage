"""The design table: how much analog front-end quality does each clinical target need?

This is the paper's central artifact. One shared model, eight readouts, evaluated through four
simulated front ends from hospital-clean to a bad $17 build. The output is not a single fact but
a specification a hardware engineer can use: if you want atrial fibrillation, you can be cheap;
if you want conduction disease, you cannot.

The mechanism hypothesis, stated before the numbers so it can be falsified:
  RHYTHM targets depend on beat TIMING. R peaks stay locatable under heavy noise, so these
  should be robust.
  CONDUCTION and MORPHOLOGY targets depend on the SHAPE of the QRS complex and the visibility of
  the P wave, which is precisely what limited bandwidth and dry-electrode noise destroy. These
  should degrade first.

Evaluated on held-out PATIENTS, and the same patients in every arm, so differences are
attributable to the signal chain alone.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from degrade import PRESETS, degrade_batch
from multitask import BINARY, FAMILY, PRETTY, MultiHeadECG, load, patient_split
from train_baseline import pick_device, _mae

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FS = 100
ORDER = ["clinical", "ad8232_good", "ad8232_typical", "ad8232_poor"]


def main() -> None:
    d = load()
    _, _, te = patient_split(d["pid"], seed=0)
    X, age, Y = d["X"][te], d["age"][te], d["Y"][te]
    print(f"held-out patients: {te.sum():,} exams\n")

    dev = pick_device()
    model = MultiHeadECG(len(BINARY)).to(dev)
    model.load_state_dict(torch.load(ROOT / "data" / "mt_s0.pt", map_location=dev))
    model.train(False)

    table = {}
    for preset in ORDER:
        cfg = PRESETS[preset]
        Xd = X if not cfg else degrade_batch(X, fs=FS, seed=0, **cfg)
        loader = DataLoader(TensorDataset(torch.from_numpy(Xd).unsqueeze(1)), batch_size=512)
        pa, pb = [], []
        with torch.no_grad():
            for (xb,) in loader:
                a, b = model(xb.to(dev))
                pa.append(a.float().cpu().numpy())
                pb.append(torch.sigmoid(b).float().cpu().numpy())
        pa, pb = np.concatenate(pa), np.concatenate(pb)
        row = {"age_mae": _mae(age, pa), "age_r": float(np.corrcoef(age, pa)[0, 1])}
        for i, name in enumerate(BINARY):
            row[name] = float(roc_auc_score(Y[:, i], pb[:, i]))
        table[preset] = row
        print(f"  {preset:<16} age r {row['age_r']:.3f}  " +
              " ".join(f"{b} {row[b]:.3f}" for b in BINARY))

    print("\n" + "=" * 86)
    print("QUALITY FLOOR: AUC retained through each front end (held-out patients)")
    print("=" * 86)
    hdr = f"{'target':<22}{'family':<12}" + "".join(f"{p.replace('ad8232_',''):>12}" for p in ORDER)
    print(hdr + f"{'loss':>8}")
    print("-" * 86)
    # Sort by how much each target loses, worst-hit last, so the pattern is visible.
    rows = []
    for b in BINARY:
        clean, poor = table["clinical"][b], table["ad8232_poor"][b]
        rows.append((b, clean - poor))
    for b, loss in sorted(rows, key=lambda t: t[1]):
        cells = "".join(f"{table[p][b]:>12.3f}" for p in ORDER)
        print(f"  {PRETTY[b]:<20}{FAMILY[b]:<12}{cells}{-loss:>+8.3f}")
    a = [table[p]["age_r"] for p in ORDER]
    print(f"  {'age (correlation)':<20}{'morphology':<12}" +
          "".join(f"{v:>12.3f}" for v in a) + f"{a[-1]-a[0]:>+8.3f}")

    print("\n  Interpretation")
    fam_loss = {}
    for b, loss in rows:
        fam_loss.setdefault(FAMILY[b], []).append(loss)
    for fam, ls in sorted(fam_loss.items(), key=lambda t: np.mean(t[1])):
        print(f"    {fam:<12} mean AUC lost to a poor front end: {np.mean(ls):+.3f}")

    (RESULTS / "quality_floor.json").write_text(json.dumps(table, indent=2))
    print(f"\n  written -> results/quality_floor.json")


if __name__ == "__main__":
    main()
