"""One recording in, an honest readout out.

This is the path a real capture travels on hardware day. Everything else in the repo either
trains a model or evaluates a whole split; nothing turned a single 10 second recording into a
number a person could read. This does.

WHY THE OUTPUT IS A PERCENTILE, NOT A "HEART AGE"

The model's predictions span roughly half the true age range (fitted slope ~0.50 on val). A raw
"your heart age is 47" would therefore tell every young person they are old and every old person
they are young, because the prediction is pulled toward the population mean. Fully de-biasing it
fixes that but inflates error from 10.1 to 14.3 years, worse than guessing the average.

So we report where the person sits relative to others OF THE SAME AGE:

    gap        = predicted_age - chronological_age
    expected   = a * chronological_age + b      (fitted on the val fold)
    residual   = gap - expected                 (age-matched, artifact removed)
    percentile = fraction of val residuals below this one

The user's chronological age is an input, not a prediction. We are contextualising, not guessing,
and the age-matching is what makes the number mean something.

Usage:
    python3 src/predict.py --demo --age 55            # uses a held-out PTB-XL record
    python3 src/predict.py --npz recording.npz --age 17
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from models import build
from train_baseline import pick_device

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptbxl_leadI.npz"
PREDS = ROOT / "results" / "preds"
EXPECTED_LEN = 1000
FS = 100


def load_recording(path: Path) -> np.ndarray:
    """Read a capture and enforce the input contract the model was trained under."""
    d = np.load(path)
    key = next((k for k in ("ecg", "x", "X", "signal", "lead_i") if k in d), None)
    if key is None:
        raise ValueError(
            f"{path.name} has keys {list(d)}; expected one of ecg/x/X/signal/lead_i"
        )
    x = np.asarray(d[key], dtype=np.float32).squeeze()
    if x.ndim != 1:
        raise ValueError(f"expected a 1-D trace, got shape {x.shape}")
    if x.size != EXPECTED_LEN:
        raise ValueError(
            f"expected exactly {EXPECTED_LEN} samples ({EXPECTED_LEN / FS:.0f} s at {FS} Hz), "
            f"got {x.size}. The length is structural, not a preference: the network's pooling "
            f"stack is fixed, and a wrong time base misreports heart rate, which is one of the "
            f"strongest age correlates in the signal."
        )
    if not np.isfinite(x).all():
        raise ValueError("recording contains NaN or Inf")
    # The model was trained on per-record z-scored input. Normalise if the caller did not.
    mu, sd = float(x.mean()), float(x.std())
    if abs(mu) > 1e-3 or abs(sd - 1.0) > 1e-2:
        if sd < 1e-8:
            raise ValueError("recording is flat (zero variance); check electrode contact")
        x = (x - mu) / sd
    return x.astype(np.float32)


def reference_distribution(tag: str = "baseline", seed: int = 0):
    """Age-matched residual reference, fitted on the VALIDATION fold only.

    Using test here would be circular, and using the user's own recording would be meaningless.
    """
    p = PREDS / f"{tag}_s{seed}_val.npz"
    if not p.exists():
        raise FileNotFoundError(
            f"missing {p}. Train the baseline first: python3 src/train_baseline.py --seed {seed}"
        )
    d = np.load(p)
    true, pred = d["age_true"], d["age_pred"]
    gap = pred - true
    a, b = np.polyfit(true, gap, 1)  # expected gap as a function of true age
    residuals = gap - (a * true + b)
    return float(a), float(b), residuals


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--npz", type=Path, help="a recording saved by record_to_npz.py")
    src.add_argument("--demo", action="store_true",
                     help="use a held-out PTB-XL record, so this is testable without hardware")
    ap.add_argument("--age", type=float, required=True, help="chronological age in years")
    ap.add_argument("--tag", default="baseline")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--demo-index", type=int, default=0, help="which test-fold record to use")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of prose")
    args = ap.parse_args()

    if args.demo:
        d = np.load(DATA)
        te = np.where(d["fold"] == 10)[0]
        idx = te[args.demo_index % len(te)]
        x = d["X"][idx].astype(np.float32)
        truth = f"  (demo record, true age {d['age'][idx]:.0f}, " \
                f"true sex {'female' if d['sex'][idx] == 1 else 'male'})"
    else:
        x = load_recording(args.npz)
        truth = ""

    ckpt = ROOT / "data" / f"{args.tag}_s{args.seed}.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"missing checkpoint {ckpt}")
    dev = pick_device()
    model = build("ecgnet", width=32).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    model.train(False)

    with torch.no_grad():
        age_logit, sex_logit = model(torch.from_numpy(x)[None, None].to(dev))
    pred_age = float(age_logit.item())
    p_female = float(torch.sigmoid(sex_logit).item())

    a, b, residuals = reference_distribution(args.tag, args.seed)
    gap = pred_age - args.age
    residual = gap - (a * args.age + b)
    pct = float((residuals < residual).mean() * 100)

    out = {
        "chronological_age": args.age,
        "raw_predicted_age": round(pred_age, 1),
        "raw_gap_years": round(gap, 1),
        "age_matched_residual_years": round(residual, 1),
        "percentile_vs_same_age_peers": round(pct, 1),
        "p_female": round(p_female, 3),
        "sex_call": "female" if p_female > 0.5 else "male",
        "reference_n": int(len(residuals)),
        "model": f"{args.tag}_s{args.seed}, 133730 params, lead I, 100 Hz",
    }

    if args.json:
        print(json.dumps(out, indent=2))
        return

    older = pct >= 50
    print(f"\n  ECG heart-age readout{truth}")
    print(f"  {'-' * 58}")
    print(f"  Your ECG looks {'OLDER' if older else 'YOUNGER'} than "
          f"{pct if older else 100 - pct:.0f}% of people aged {args.age:.0f}.")
    print(f"  Sex from the trace: {out['sex_call']} (p={p_female:.2f})")
    print(f"  {'-' * 58}")
    print(f"  raw predicted age {pred_age:.1f} yrs, age-matched residual "
          f"{residual:+.1f} yrs vs {len(residuals)} reference subjects")
    print("  This is a screening demonstration, not a diagnosis. The raw predicted age is")
    print("  deliberately not the headline: it is compressed toward the population mean.\n")


if __name__ == "__main__":
    main()
