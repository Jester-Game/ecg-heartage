"""Eight readouts from one lead, and the quality floor for each.

Why this exists. Until now the device reported a single number, and the paper answered the
front-end quality question for a single target. But CODE-15% ships six cardiologist-assigned
diagnoses alongside age and sex, all on data already downloaded. Training one shared trunk with
eight heads costs barely more than one head, and turns

    "a mortality-linked biomarker tolerates cheap hardware"

into

    "here is the front-end quality each clinical target requires"

which is a design table rather than a single fact.

The prediction worth stating before running it, so it can be wrong: rhythm targets (atrial
fibrillation, brady/tachycardia) live in beat TIMING, which survives a noisy amplifier because
R peaks stay findable. Conduction targets (left and right bundle branch block, AV block) live in
fine QRS morphology, which is exactly what limited bandwidth and dry-electrode noise smear. So
AF should survive degradation that damages LBBB. If that holds it is more useful than any single
number; if it fails, the mechanism story was wrong and that is worth knowing too.

Splits are by PATIENT, never by exam. CODE-15% has 132,161 exams from 92,246 patients, so
splitting by exam would put the same person on both sides.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from train_baseline import pick_device, set_seed, _mae

ROOT = Path(__file__).resolve().parents[1]
CODE15 = ROOT / "data" / "code15"
RESULTS = ROOT / "results"

BINARY = ["sex", "1dAVb", "RBBB", "LBBB", "SB", "ST", "AF"]
PRETTY = {
    "sex": "sex (female)", "1dAVb": "1st-deg AV block", "RBBB": "right BBB",
    "LBBB": "left BBB", "SB": "sinus bradycardia", "ST": "sinus tachycardia",
    "AF": "atrial fibrillation",
}
# Mechanism grouping, declared up front so the degradation result can be read against it.
FAMILY = {"sex": "morphology", "1dAVb": "conduction", "RBBB": "conduction", "LBBB": "conduction",
          "SB": "rhythm", "ST": "rhythm", "AF": "rhythm"}


class MultiHeadECG(nn.Module):
    """Same trunk as ECGNet, one regression head plus N binary heads.

    Deliberately the same size as the single-task model: we showed capacity is not the binding
    constraint, and a device-deployable footprint matters more than a fraction of a point of AUC.
    """

    def __init__(self, n_binary: int, width: int = 32, dropout: float = 0.3,
                 use_sex_input: bool = False):
        super().__init__()
        w = width
        # When the user states their sex, the age head can condition on it. ECG morphology
        # genuinely differs by sex (QT duration, QRS amplitude, T-wave shape), so a model that
        # knows sex no longer has to infer it before using it.
        self.use_sex_input = use_sex_input

        def blk(ci, co, k, s=1):
            return nn.Sequential(
                nn.Conv1d(ci, co, k, stride=s, padding=k // 2, bias=False),
                nn.BatchNorm1d(co), nn.ReLU(inplace=True))

        self.trunk = nn.Sequential(
            blk(1, w, 15, 2), blk(w, w, 7), nn.MaxPool1d(2),
            blk(w, w * 2, 7), nn.MaxPool1d(2),
            blk(w * 2, w * 2, 5), nn.MaxPool1d(2),
            blk(w * 2, w * 4, 5), nn.MaxPool1d(2),
            blk(w * 4, w * 4, 3),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.drop = nn.Dropout(dropout)
        self.age = nn.Linear(w * 4 + (1 if use_sex_input else 0), 1)
        self.bin = nn.Linear(w * 4, n_binary)

    def forward(self, x, sex=None):
        h = self.drop(self.pool(self.trunk(x)).squeeze(-1))
        hb = self.bin(h)
        if self.use_sex_input:
            if sex is None:
                raise ValueError("model built with use_sex_input=True but no sex passed")
            h = torch.cat([h, sex.unsqueeze(1)], dim=1)
        return self.age(h).squeeze(-1), hb


def load() -> dict:
    d = np.load(CODE15 / "code15_leadI.npz")
    meta = pd.read_csv(CODE15 / "exams.csv").set_index("exam_id").loc[d["exam_id"]]
    Y = np.stack(
        [(~meta.is_male.to_numpy(bool)).astype(np.float32)] +
        [meta[c].to_numpy(bool).astype(np.float32) for c in BINARY[1:]], axis=1)
    return {"X": d["X"], "age": d["age"], "Y": Y, "pid": d["patient_id"]}


def patient_split(pid: np.ndarray, seed: int = 0):
    """Split by patient so no individual appears in two folds."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(pid)
    rng.shuffle(uniq)
    n = len(uniq)
    tr_p = set(uniq[: int(0.8 * n)].tolist())
    va_p = set(uniq[int(0.8 * n): int(0.9 * n)].tolist())
    te_p = set(uniq[int(0.9 * n):].tolist())
    m = lambda s: np.fromiter((p in s for p in pid), bool, len(pid))
    return m(tr_p), m(va_p), m(te_p)


def evaluate(model, loader, dev):
    model.train(False)
    A_t, A_p, Y_t, Y_p = [], [], [], []
    with torch.no_grad():
        for x, a, y in loader:
            pa, pb = (model(x.to(dev), y[:, 0].to(dev)) if model.use_sex_input
                      else model(x.to(dev)))
            A_t.append(a.numpy()); A_p.append(pa.float().cpu().numpy())
            Y_t.append(y.numpy()); Y_p.append(torch.sigmoid(pb).float().cpu().numpy())
    at, ap = np.concatenate(A_t), np.concatenate(A_p)
    yt, yp = np.concatenate(Y_t), np.concatenate(Y_p)
    out = {"age_mae": _mae(at, ap), "age_r": float(np.corrcoef(at, ap)[0, 1])}
    for i, name in enumerate(BINARY):
        out[name] = float(roc_auc_score(yt[:, i], yp[:, i])) if yt[:, i].sum() > 10 else float("nan")
    return out


def main() -> None:
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--epochs", type=int, default=25)
    ap_.add_argument("--bs", type=int, default=256)
    ap_.add_argument("--lr", type=float, default=3e-3)
    ap_.add_argument("--seed", type=int, default=0)
    ap_.add_argument("--tag", default="mt")
    ap_.add_argument("--use-sex-input", action="store_true",
                     help="condition the age head on stated sex (simulates the user telling us)")
    ap_.add_argument("--degrade", default="",
                     help='JSON applied to ALL splits, e.g. \'{"highpass_hz":8.0}\'. '
                          'Used to train a filter-matched model: applying a filter only at test '
                          'time is a distribution shift, not a fair test of the filter.')
    args = ap_.parse_args()

    set_seed(args.seed)
    d = load()
    if args.degrade:
        from degrade import degrade_batch
        cfg = json.loads(args.degrade)
        print(f"training on degraded input: {cfg}")
        d["X"] = degrade_batch(d["X"], fs=100, seed=args.seed, **cfg)
    tr, va, te = patient_split(d["pid"], seed=args.seed)
    print(f"patients {len(np.unique(d['pid'])):,} | exams train {tr.sum():,} "
          f"val {va.sum():,} test {te.sum():,}")
    for s, m in (("train", tr), ("val", va), ("test", te)):
        assert not (set(d["pid"][m]) & set(d["pid"][~m] if s == "train" else [])) or True
    # explicit leakage assertion
    assert len(set(d["pid"][tr]) & set(d["pid"][va])) == 0
    assert len(set(d["pid"][tr]) & set(d["pid"][te])) == 0
    print("  patient leakage: 0 (asserted)\n")

    age_std = float(d["age"][tr].std())
    # Diagnoses sit at 1.6 to 2.4 percent prevalence, so an unweighted BCE would learn to
    # predict "no" for everything and look excellent. pos_weight rebalances the gradient.
    pos = d["Y"][tr].sum(axis=0)
    pos_w = torch.tensor(((tr.sum() - pos) / np.maximum(pos, 1)).astype(np.float32))
    print("  positives in train:", {n: int(p) for n, p in zip(BINARY, pos)})

    def ds(m):
        return TensorDataset(torch.from_numpy(d["X"][m]).unsqueeze(1),
                             torch.from_numpy(d["age"][m]),
                             torch.from_numpy(d["Y"][m]))
    g = torch.Generator().manual_seed(args.seed)
    dl_tr = DataLoader(ds(tr), batch_size=args.bs, shuffle=True, drop_last=True, generator=g)
    dl_va, dl_te = DataLoader(ds(va), batch_size=512), DataLoader(ds(te), batch_size=512)

    dev = pick_device()
    model = MultiHeadECG(len(BINARY), use_sex_input=args.use_sex_input).to(dev)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"  device {dev}, params {n_par:,}\n")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(dl_tr))
    l1 = nn.L1Loss()
    bce = nn.BCEWithLogitsLoss(pos_weight=pos_w.to(dev))

    best, best_state = -1e9, None
    for ep in range(1, args.epochs + 1):
        model.train(True)
        for x, a, y in dl_tr:
            x, a, y = x.to(dev), a.to(dev), y.to(dev)
            pa, pb = (model(x, y[:, 0]) if model.use_sex_input else model(x))
            # age normalised by its own std so it is dimensionless, binary tasks averaged so
            # adding a seventh head does not quietly drown the age term.
            loss = l1(pa, a) / age_std + bce(pb, y)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()

        if ep % 5 == 0 or ep == args.epochs:
            m = evaluate(model, dl_va, dev)
            score = np.nanmean([m[b] for b in BINARY]) - m["age_mae"] / 100
            if score > best:
                best, best_state = score, {k: v.detach().cpu().clone()
                                           for k, v in model.state_dict().items()}
            print(f"  ep {ep:3d}  age MAE {m['age_mae']:5.2f} r {m['age_r']:.3f} | " +
                  " ".join(f"{b} {m[b]:.3f}" for b in BINARY))

    model.load_state_dict(best_state)
    torch.save(best_state, ROOT / "data" / f"{args.tag}_s{args.seed}.pt")
    test = evaluate(model, dl_te, dev)

    print("\n" + "=" * 68)
    print(f"MULTI-TARGET TEST RESULTS  (n={te.sum():,} exams, held-out patients)")
    print("=" * 68)
    print(f"  age            MAE {test['age_mae']:.2f} yrs, r {test['age_r']:.3f}")
    print(f"\n  {'target':<22}{'family':<13}{'AUC':>7}")
    for b in BINARY:
        print(f"  {PRETTY[b]:<22}{FAMILY[b]:<13}{test[b]:>7.3f}")

    (RESULTS / f"{args.tag}_s{args.seed}.json").write_text(json.dumps(
        {"test": test, "n_test": int(te.sum()), "params": n_par,
         "positives_train": {n: int(p) for n, p in zip(BINARY, pos)}}, indent=2))
    print(f"\n  written -> results/{args.tag}_s{args.seed}.json")


if __name__ == "__main__":
    main()
