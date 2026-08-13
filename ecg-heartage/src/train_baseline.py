"""Train the age + sex model on PTB-XL lead I.

Discipline enforced here:
  * Splits are PTB-XL's own patient-wise strat_fold (1-8 train / 9 val / 10 test).
  * The TEST fold is only evaluated when --test is passed. Development uses val only.
    Repeated peeking at test is how you overfit 2,164 records without noticing.
  * age_scale for the loss comes from the TRAIN fold, never the full dataset.
  * Every run writes a JSON to results/ and its predictions to results/preds/ so downstream
    analysis (bias correction, bootstrap, saliency) never needs to retrain.

Usage:
    python src/train_baseline.py --seed 0
    python src/train_baseline.py --seed 0 --test          # only at the very end
    python src/train_baseline.py --degrade '{"lowpass_hz":40,"snr_db":20}'
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import subprocess
import time
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from losses import MultiTaskLoss
from models import ARCHITECTURES, build

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptbxl_leadI.npz"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
FS = 100  # Hz, PTB-XL records100


# --------------------------------------------------------------------------- utils
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL
        ).decode().strip()
    except Exception:
        return "unknown"


def bootstrap_ci(fn, *arrays, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    """Percentile bootstrap CI for a metric computed over paired arrays."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    stats = np.empty(n_boot)
    first_error: str | None = None
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            stats[b] = fn(*[a[idx] for a in arrays])
        except ValueError as exc:  # e.g. a resample that ends up single-class for AUC
            stats[b] = np.nan
            if first_error is None:
                first_error = str(exc)

    # Count discards rather than dropping them silently. Two distinct things land here:
    # a raised exception, and a metric that RETURNS NaN without raising. sklearn 1.8's
    # roc_auc_score does the latter for a single-class resample, so catching only the
    # exception would have missed the case this guard exists for.
    keep = np.isfinite(stats)
    n_discarded = int((~keep).sum())
    stats = stats[keep]
    if n_discarded == n_boot:
        raise ValueError(
            f"all {n_boot} bootstrap resamples were discarded; "
            f"first error: {first_error or 'metric returned non-finite'}"
        )
    if n_discarded > 0.05 * n_boot:
        warnings.warn(
            f"bootstrap discarded {n_discarded}/{n_boot} resamples "
            f"({100 * n_discarded / n_boot:.1f}%); the interval is computed from "
            f"{len(stats)} samples. First error: {first_error or 'non-finite metric'}",
            RuntimeWarning,
            stacklevel=2,
        )
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def _mae(y, p):
    return float(np.mean(np.abs(y - p)))


# --------------------------------------------------------------------------- eval
@torch.no_grad()
def predict(model, loader, dev):
    model.train(False)
    A_t, A_p, S_t, S_p = [], [], [], []
    for x, ya, ys in loader:
        pa, ps = model(x.to(dev))
        A_t.append(ya.numpy()); A_p.append(pa.float().cpu().numpy())
        S_t.append(ys.numpy()); S_p.append(torch.sigmoid(ps).float().cpu().numpy())
    return (np.concatenate(A_t), np.concatenate(A_p),
            np.concatenate(S_t), np.concatenate(S_p))


def metrics(at, ap, st, sp, with_ci: bool = False, seed: int = 0) -> dict:
    out = {
        "age_mae": _mae(at, ap),
        "age_rmse": float(np.sqrt(np.mean((at - ap) ** 2))),
        "age_r": float(np.corrcoef(at, ap)[0, 1]),
        "sex_auc": float(roc_auc_score(st, sp)),
        "sex_acc": float(np.mean((sp > 0.5) == (st > 0.5))),
        "age_gap_mean": float(np.mean(ap - at)),
        "age_gap_std": float(np.std(ap - at)),
        # If the model regressed to the mean, the gap correlates with true age. This number
        # is the size of that artifact; calibrate.py removes it.
        "gap_vs_age_r": float(np.corrcoef(at, ap - at)[0, 1]),
        "n": int(len(at)),
    }
    if with_ci:
        out["age_mae_ci"] = bootstrap_ci(_mae, at, ap, seed=seed)
        out["sex_auc_ci"] = bootstrap_ci(lambda y, p: roc_auc_score(y, p), st, sp, seed=seed)
    return out


# --------------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--bs", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--arch", default="ecgnet", choices=list(ARCHITECTURES))
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--strategy", default="normalize",
                        choices=["normalize", "fixed", "uncertainty"])
    parser.add_argument("--fixed-w", type=float, default=20.0)
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--test", action="store_true",
                        help="evaluate the held-out test fold. Use ONCE, at the end.")
    parser.add_argument("--degrade", default="",
                        help='JSON degradation config, e.g. \'{"lowpass_hz":40,"snr_db":20}\'')
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    RESULTS.mkdir(exist_ok=True)
    PREDS.mkdir(parents=True, exist_ok=True)

    d = np.load(DATA)
    X, age, sex, fold = d["X"], d["age"], d["sex"], d["fold"]
    tr, va, te = fold <= 8, fold == 9, fold == 10

    # Optional signal degradation (phase 3). Applied to ALL splits: the question is
    # "if the whole world recorded on a cheap device, does the biomarker survive?"
    degrade_cfg = json.loads(args.degrade) if args.degrade else None
    if degrade_cfg:
        from degrade import degrade_batch  # local import: only needed for phase 3
        X = degrade_batch(X, fs=FS, seed=args.seed, **degrade_cfg)

    # Loss scale from the TRAIN fold only.
    age_scale = float(age[tr].std())

    def subset(m):
        return TensorDataset(
            torch.from_numpy(X[m]).unsqueeze(1),
            torch.from_numpy(age[m]),
            torch.from_numpy(sex[m]).float(),
        )

    g = torch.Generator().manual_seed(args.seed)
    dl_tr = DataLoader(subset(tr), batch_size=args.bs, shuffle=True, drop_last=True, generator=g)
    dl_va = DataLoader(subset(va), batch_size=512)
    dl_te = DataLoader(subset(te), batch_size=512)

    dev = pick_device()
    kw = {} if args.arch == "ecgnet" else {"dropout": args.dropout}
    model = build(args.arch, width=args.width, **kw).to(dev)
    crit = MultiTaskLoss(args.strategy, age_scale=age_scale, fixed_w=args.fixed_w).to(dev)
    n_par = sum(p.numel() for p in model.parameters())

    params = list(model.parameters()) + list(crit.parameters())
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(dl_tr)
    )
    l1, bce = nn.L1Loss(), nn.BCEWithLogitsLoss()

    if not args.quiet:
        print(f"tag={args.tag} seed={args.seed} device={dev} params={n_par:,} "
              f"strategy={args.strategy} age_scale={age_scale:.2f}")
        print(f"train={tr.sum()} val={va.sum()} test={te.sum()} degrade={degrade_cfg}")

    best_mae, best_state, best_ep = float("inf"), None, -1
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train(True)
        for x, ya, ys in dl_tr:
            x, ya, ys = x.to(dev), ya.to(dev), ys.to(dev)
            pa, ps = model(x)
            loss = crit(l1(pa, ya), bce(ps, ys))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()

        m = metrics(*predict(model, dl_va, dev))
        if m["age_mae"] < best_mae:
            best_mae, best_ep = m["age_mae"], ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if not args.quiet and (ep % 5 == 0 or ep == 1):
            print(f"  ep {ep:3d}  val MAE {m['age_mae']:6.2f}  AUC {m['sex_auc']:.4f}"
                  f"  (best {best_mae:.2f} @ {best_ep})")

    train_s = time.time() - t0
    model.load_state_dict(best_state)

    at, ap, st, sp = predict(model, dl_va, dev)
    res = {
        "tag": args.tag, "seed": args.seed, "git": git_sha(),
        "args": vars(args), "params": n_par, "age_scale": age_scale,
        "device": str(dev), "platform": platform.platform(),
        "train_seconds": round(train_s, 1), "best_epoch": best_ep,
        "loss_weights": crit.weights(),
        "val": metrics(at, ap, st, sp, with_ci=True, seed=args.seed),
    }
    np.savez_compressed(PREDS / f"{args.tag}_s{args.seed}_val.npz",
                        age_true=at, age_pred=ap, sex_true=st, sex_pred=sp)

    if args.test:
        tat, tap, tst, tsp = predict(model, dl_te, dev)
        res["test"] = metrics(tat, tap, tst, tsp, with_ci=True, seed=args.seed)
        np.savez_compressed(PREDS / f"{args.tag}_s{args.seed}_test.npz",
                            age_true=tat, age_pred=tap, sex_true=tst, sex_pred=tsp)

    (RESULTS / f"{args.tag}_s{args.seed}.json").write_text(json.dumps(res, indent=2))
    torch.save(best_state, ROOT / "data" / f"{args.tag}_s{args.seed}.pt")

    if not args.quiet:
        v = res["val"]
        print(f"\n  VAL  age MAE {v['age_mae']:.2f} "
              f"[{v['age_mae_ci'][0]:.2f}, {v['age_mae_ci'][1]:.2f}]   "
              f"sex AUC {v['sex_auc']:.4f} [{v['sex_auc_ci'][0]:.4f}, {v['sex_auc_ci'][1]:.4f}]")
        print(f"  gap-vs-age r = {v['gap_vs_age_r']:+.3f}  (regression-to-mean artifact)")
        if args.test:
            t = res["test"]
            print(f"  TEST age MAE {t['age_mae']:.2f} "
                  f"[{t['age_mae_ci'][0]:.2f}, {t['age_mae_ci'][1]:.2f}]   "
                  f"sex AUC {t['sex_auc']:.4f}")
        print(f"  {train_s:.0f}s -> results/{args.tag}_s{args.seed}.json")


if __name__ == "__main__":
    main()
