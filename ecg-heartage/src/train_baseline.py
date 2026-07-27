"""Baseline: predict age and sex from PTB-XL lead I.

Splits are PTB-XL's own patient-wise strat_fold (1-8 train, 9 val, 10 test). Do not replace
these with a random split: several published results in this area are inflated because records
from the same patient landed in both train and test.
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from model import ECGNet

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptbxl_leadI.npz"


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# TODO(sid): decide how the two task losses are combined.
#
# Why this matters and why I did not just pick one:
#   age_loss is an L1 in YEARS. Early in training it is ~15-20.
#   sex_loss is a BCE in nats. It starts at ~0.69 and never exceeds ~1.
# So a naive `age_loss + sex_loss` lets age dominate by more than an order of magnitude, and
# the sex head barely trains. That is a real failure mode, not a hyperparameter nitpick.
#
# Three defensible strategies, each with a different consequence:
#   1. Fixed weight:      scale sex_loss up (e.g. * 20) so gradients are comparable.
#                         Simple and predictable, but the constant is a guess you must justify.
#   2. Normalize age:     divide age_loss by the training-set age std (~17 yrs) so both losses
#                         are dimensionless. Principled; the ratio then means something.
#   3. Learned weighting: Kendall-style uncertainty weighting, learn a log-variance per task.
#                         Most elegant, adds 2 parameters, harder to explain to a judge.
#
# Write 5-10 lines below. Return a single scalar to backpropagate.
# ---------------------------------------------------------------------------
def combine_losses(age_loss: torch.Tensor, sex_loss: torch.Tensor) -> torch.Tensor:
    raise NotImplementedError(
        "Implement combine_losses(). See the note above for the three strategies."
    )


def score_split(model, loader, dev):
    model.train(False)
    ages_t, ages_p, sex_t, sex_p = [], [], [], []
    with torch.no_grad():
        for x, ya, ys in loader:
            pa, ps = model(x.to(dev))
            ages_t.append(ya.numpy())
            ages_p.append(pa.cpu().numpy())
            sex_t.append(ys.numpy())
            sex_p.append(torch.sigmoid(ps).cpu().numpy())
    at, ap = np.concatenate(ages_t), np.concatenate(ages_p)
    st, sp = np.concatenate(sex_t), np.concatenate(sex_p)
    return {
        "age_mae": float(np.mean(np.abs(at - ap))),
        "sex_auc": float(roc_auc_score(st, sp)),
        "age_gap_std": float(np.std(ap - at)),  # spread of the "heart age gap"
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    args = parser.parse_args()

    d = np.load(DATA)
    X, age, sex, fold = d["X"], d["age"], d["sex"], d["fold"]

    def subset(mask):
        return TensorDataset(
            torch.from_numpy(X[mask]).unsqueeze(1),
            torch.from_numpy(age[mask]),
            torch.from_numpy(sex[mask]).float(),
        )

    tr, va, te = fold <= 8, fold == 9, fold == 10
    print(f"train={tr.sum()}  val={va.sum()}  test={te.sum()}  (patient-wise folds)")

    dl_tr = DataLoader(subset(tr), batch_size=args.bs, shuffle=True, drop_last=True)
    dl_va = DataLoader(subset(va), batch_size=256)
    dl_te = DataLoader(subset(te), batch_size=256)

    dev = pick_device()
    print(f"device: {dev}")
    model = ECGNet().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(dl_tr)
    )
    l1, bce = nn.L1Loss(), nn.BCEWithLogitsLoss()

    best, best_state = float("inf"), None
    for ep in range(1, args.epochs + 1):
        model.train(True)
        for x, ya, ys in dl_tr:
            x, ya, ys = x.to(dev), ya.to(dev), ys.to(dev)
            pa, ps = model(x)
            loss = combine_losses(l1(pa, ya), bce(ps, ys))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        m = score_split(model, dl_va, dev)
        print(f"ep {ep:3d}  val age MAE {m['age_mae']:5.2f} yrs   sex AUC {m['sex_auc']:.4f}")
        if m["age_mae"] < best:
            best = m["age_mae"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    m = score_split(model, dl_te, dev)
    print("\n=== HELD-OUT TEST (fold 10) ===")
    print(f"age MAE      {m['age_mae']:.2f} years      (target < 9)")
    print(f"sex AUC      {m['sex_auc']:.4f}            (target > 0.90)")
    print(f"age-gap std  {m['age_gap_std']:.2f} years  (spread of predicted minus actual)")
    torch.save(best_state, ROOT / "data" / "ecgnet_leadI.pt")


if __name__ == "__main__":
    main()
