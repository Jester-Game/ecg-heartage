"""Reporting layer: turn a pile of per-run JSONs into the tables and figures that go on a poster.

Training writes one JSON per run and one predictions npz per run. Nothing in that output is
readable by a human at a glance, and nothing in it stops you from reading a 0.2 year difference
between two models as a win. This module exists to do both jobs: format the runs, and refuse to
let a difference smaller than the measurement noise be presented as a result.

The statistical guardrail is not a stylistic choice. From the power analysis fixed in ROADMAP.md
before any experiment was run (n_test = 2164), the 95% CI half-width on MAE is about 0.4 years and
the minimum detectable paired difference is 0.27 to 0.60 years. Anything under roughly 0.5 years is
noise, so `aggregate` prints that warning itself rather than trusting the reader to remember.

Subcommands
-----------
  aggregate   Group results/*.json by tag, print mean +/- sd across seeds as markdown,
              write results/summary.md, and flag every tag pair whose MAE gap is within noise.
  subgroups   Break one predictions npz down by sex and by age bin, as markdown.
              Exposes whether the model is much worse for some group.
  saliency    1D Grad-CAM (or gradient-times-input) over the age head for a few val records,
              saved to results/figures/saliency.png.
  curve       age MAE versus a degradation parameter, with error bars across seeds,
              saved to results/figures/degradation.png.

Examples
--------
    python3 src/evaluate.py aggregate
    python3 src/evaluate.py aggregate --split val --out results/summary.md
    python3 src/evaluate.py subgroups --preds results/preds/baseline_s0_val.npz
    python3 src/evaluate.py subgroups --tag baseline --seed 0 --split val --bins quantile
    python3 src/evaluate.py saliency --tag baseline --seed 0 --n 6 --method gradcam
    python3 src/evaluate.py curve --param snr_db
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "ptbxl_leadI.npz"
RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"
FIGURES = RESULTS / "figures"
FS = 100  # Hz, PTB-XL records100
DPI = 170

# Power analysis on the held-out test fold (n = 2164), fixed in ROADMAP.md before any experiment.
# These are the numbers that decide whether a difference is allowed to be called a result.
N_TEST = 2164
MAE_CI_HALFWIDTH_YEARS = 0.4    # 95% CI half-width on a single MAE estimate
MDD_LOW_YEARS = 0.27            # minimum detectable paired difference, optimistic end
MDD_HIGH_YEARS = 0.60           # minimum detectable paired difference, pessimistic end
NOISE_FLOOR_YEARS = 0.5         # the line we actually enforce when comparing two tags
AUC_PRECISION = 0.014           # 95% precision on sex AUC at this n


# --------------------------------------------------------------------------- formatting
def md_table(headers: Sequence[str], rows: Iterable[Sequence[str]]) -> str:
    """Minimal markdown table. Column widths are padded so the raw text stays readable too."""
    rows = [[str(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    line = "| " + " | ".join(h.ljust(w) for h, w in zip(headers, widths)) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = ["| " + " | ".join(c.ljust(w) for c, w in zip(r, widths)) + " |" for r in rows]
    return "\n".join([line, rule, *body])


def mean_sd(vals: Sequence[float]) -> tuple[float, float | None]:
    """Sample sd (ddof=1). A single seed has no sd, and pretending otherwise would invent data."""
    arr = np.asarray(vals, dtype=float)
    if arr.size == 1:
        return float(arr[0]), None
    return float(arr.mean()), float(arr.std(ddof=1))


def fmt_pm(vals: Sequence[float], prec: int = 2) -> str:
    m, s = mean_sd(vals)
    if s is None:
        return f"{m:.{prec}f}"
    return f"{m:.{prec}f} +/- {s:.{prec}f}"


# --------------------------------------------------------------------------- run loading
def load_runs(results_dir: Path | None = None) -> list[dict[str, Any]]:
    """Read every results/*.json. Files that are not run records are skipped, not guessed at.

    The directory is resolved at call time rather than bound as a default argument, so tests can
    point the module at a scratch directory without touching the real results.
    """
    results_dir = RESULTS if results_dir is None else results_dir
    runs: list[dict[str, Any]] = []
    for p in sorted(results_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text())
        except json.JSONDecodeError:
            print(f"  skipping {p.name}: not valid JSON", file=sys.stderr)
            continue
        if not isinstance(obj, dict) or "tag" not in obj or "seed" not in obj:
            print(f"  skipping {p.name}: missing tag/seed, not a run record", file=sys.stderr)
            continue
        obj["_path"] = str(p)
        runs.append(obj)
    return runs


def group_by_tag(runs: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    tags: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        tags.setdefault(r["tag"], []).append(r)
    for v in tags.values():
        v.sort(key=lambda r: r["seed"])
    return tags


def resolve_split(runs: Sequence[dict[str, Any]], want: str) -> str | None:
    """Pick which split block to report for a tag.

    'auto' prefers test but only if *every* seed has it. Averaging a test MAE from one seed with a
    val MAE from another would produce a number that means nothing.
    """
    if want in ("val", "test"):
        return want if all(want in r for r in runs) else None
    if all("test" in r for r in runs):
        return "test"
    if all("val" in r for r in runs):
        return "val"
    return None


# --------------------------------------------------------------------------- predictions
def preds_path(tag: str, seed: int, split: str) -> Path:
    return PREDS / f"{tag}_s{seed}_{split}.npz"


def load_preds(path: Path) -> dict[str, np.ndarray]:
    z = np.load(path)
    missing = {"age_true", "age_pred", "sex_true", "sex_pred"} - set(z.files)
    if missing:
        raise KeyError(f"{path.name} is missing {sorted(missing)}")
    return {k: np.asarray(z[k]).ravel() for k in ("age_true", "age_pred", "sex_true", "sex_pred")}


def tag_abs_errors(tag: str, runs: Sequence[dict[str, Any]], split: str) -> np.ndarray | None:
    """Per-record |age error|, averaged over the tag's seeds.

    Returns None unless every seed has a predictions file and they all share the same age_true in
    the same order, because a paired test on mismatched records is not a paired test.
    """
    per_seed = []
    ref = None
    for r in runs:
        p = preds_path(tag, r["seed"], split)
        if not p.exists():
            return None
        d = load_preds(p)
        if ref is None:
            ref = d["age_true"]
        elif ref.shape != d["age_true"].shape or not np.allclose(ref, d["age_true"]):
            return None
        per_seed.append(np.abs(d["age_pred"] - d["age_true"]))
    return np.mean(per_seed, axis=0) if per_seed else None


def paired_bootstrap_diff(
    err_a: np.ndarray, err_b: np.ndarray, n_boot: int = 2000, seed: int = 0
) -> tuple[float, float, float]:
    """Percentile bootstrap CI on mean(err_a) - mean(err_b), resampling records jointly.

    Records are shared between the two models, so resampling them in lockstep removes the
    record-difficulty variance and is far more sensitive than comparing two independent CIs.
    """
    rng = np.random.default_rng(seed)
    d = err_a - err_b
    n = d.size
    boots = np.empty(n_boot)
    for b in range(n_boot):
        boots[b] = d[rng.integers(0, n, n)].mean()
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


# --------------------------------------------------------------------------- aggregate
def cmd_aggregate(args: argparse.Namespace) -> int:
    runs = load_runs()
    if not runs:
        print(f"No run JSONs found in {RESULTS}. Train something first.")
        return 1

    tags = group_by_tag(runs)
    header = ["tag", "seeds", "split", "age MAE (yrs)", "sex AUC", "age r",
              "gap-vs-age r", "best epoch", "train (s)"]
    rows: list[list[str]] = []
    summary: dict[str, dict[str, Any]] = {}
    notes: list[str] = []

    for tag, rs in sorted(tags.items()):
        split = resolve_split(rs, args.split)
        if split is None:
            notes.append(f"`{tag}`: no `{args.split}` block present on all {len(rs)} seed(s), "
                         f"skipped.")
            continue
        blocks = [r[split] for r in rs]
        maes = [b["age_mae"] for b in blocks]
        summary[tag] = {
            "split": split,
            "n_seeds": len(rs),
            "mae": maes,
            "n_records": blocks[0].get("n"),
            "runs": rs,
        }
        rows.append([
            tag,
            str(len(rs)) + (" (n=1)" if len(rs) == 1 else ""),
            split,
            fmt_pm(maes),
            fmt_pm([b["sex_auc"] for b in blocks], prec=4),
            fmt_pm([b["age_r"] for b in blocks], prec=3),
            fmt_pm([b["gap_vs_age_r"] for b in blocks], prec=3),
            fmt_pm([r["best_epoch"] for r in rs], prec=1),
            fmt_pm([r["train_seconds"] for r in rs], prec=1),
        ])

    if not rows:
        print("No runs had a usable metrics block.")
        return 1

    out: list[str] = ["# Run summary", ""]
    out.append(f"Aggregated from {len(runs)} run JSON(s) in `results/`. "
               f"Values are mean +/- sample sd across seeds; a tag with one seed shows the bare "
               f"value and is marked `n=1`.")
    out.append("")
    out.append(md_table(header, rows))
    out.append("")

    # Observed CI half-widths, when the trainer recorded them. This is a real check on the
    # assumed precision rather than a restatement of it.
    obs = [(b["age_mae_ci"][1] - b["age_mae_ci"][0]) / 2
           for s in summary.values() for r in s["runs"]
           for b in [r[s["split"]]] if "age_mae_ci" in b]
    out.append("## Statistical guardrail")
    out.append("")
    out.append(f"Power analysis on the held-out test fold (n = {N_TEST}), fixed in ROADMAP.md "
               f"before any experiment was run:")
    out.append("")
    out.append(f"- 95% CI half-width on MAE: about +/- {MAE_CI_HALFWIDTH_YEARS} years.")
    out.append(f"- Minimum detectable paired difference: {MDD_LOW_YEARS} to "
               f"{MDD_HIGH_YEARS} years.")
    out.append(f"- Sex AUC precision: about +/- {AUC_PRECISION}.")
    out.append(f"- Enforced here: any MAE difference below {NOISE_FLOOR_YEARS} years is reported "
               f"as within noise.")
    if obs:
        out.append(f"- Observed bootstrap CI half-widths in these runs: "
                   f"{min(obs):.3f} to {max(obs):.3f} years, measured, not assumed.")
    out.append("")

    # Pairwise comparison.
    out.append("## Pairwise MAE comparisons")
    out.append("")
    tag_list = sorted(summary)
    if len(tag_list) < 2:
        out.append(f"Only one tag (`{tag_list[0]}`) is present, so there is nothing to compare. "
                   f"When a second tag exists this section flags any MAE gap smaller than "
                   f"{NOISE_FLOOR_YEARS} years as within noise.")
    else:
        cmp_rows: list[list[str]] = []
        for i, a in enumerate(tag_list):
            for b in tag_list[i + 1:]:
                sa, sb = summary[a], summary[b]
                if sa["split"] != sb["split"]:
                    cmp_rows.append([f"{a} vs {b}", "n/a", "n/a",
                                     f"different splits ({sa['split']} vs {sb['split']}), "
                                     f"not comparable"])
                    continue
                d = float(np.mean(sa["mae"]) - np.mean(sb["mae"]))
                # A genuine paired test when both tags have per-record predictions on the same
                # records. Falls back to the fixed noise floor when they do not.
                ea = tag_abs_errors(a, sa["runs"], sa["split"])
                eb = tag_abs_errors(b, sb["runs"], sb["split"])
                if ea is not None and eb is not None and ea.shape == eb.shape:
                    _, lo, hi = paired_bootstrap_diff(ea, eb, seed=args.boot_seed)
                    ci = f"[{lo:+.3f}, {hi:+.3f}]"
                    crosses_zero = lo <= 0.0 <= hi
                else:
                    ci, crosses_zero = "n/a (no paired preds)", None
                if abs(d) < NOISE_FLOOR_YEARS:
                    verdict = (f"WITHIN NOISE: |{d:+.3f}| < {NOISE_FLOOR_YEARS} yrs, "
                               f"do not claim a difference")
                elif crosses_zero:
                    verdict = "gap exceeds the noise floor but the paired 95% CI includes zero"
                else:
                    better = a if d < 0 else b
                    verdict = f"{better} is better by {abs(d):.2f} yrs"
                cmp_rows.append([f"{a} vs {b}", f"{d:+.3f}", ci, verdict])
        out.append(md_table(["comparison", "mean MAE diff (a - b)", "paired 95% CI", "verdict"],
                            cmp_rows))
    out.append("")

    if notes:
        out.append("## Notes")
        out.append("")
        out.extend(f"- {n}" for n in notes)
        out.append("")

    if any(s["split"] == "val" for s in summary.values()):
        out.append("Rows marked split `val` are validation-fold numbers, not test. The test fold "
                   "is touched once, at the end.")
        out.append("")

    text = "\n".join(out)
    print(text)
    dest = Path(args.out) if args.out else RESULTS / "summary.md"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text + "\n")
    print(f"wrote {dest}")

    # Also shout the warnings on stderr so they are not lost in a long stdout dump.
    for row in rows:
        if row[1].endswith("(n=1)"):
            print(f"WARNING: tag '{row[0]}' has a single seed, no spread can be estimated.",
                  file=sys.stderr)
    return 0


# --------------------------------------------------------------------------- subgroups
def safe_auc(y: np.ndarray, p: np.ndarray) -> str:
    """AUC needs both classes. Inside a sex subgroup there is only one, and that is the point."""
    if y.size == 0:
        return "n/a (empty)"
    if len(np.unique(y > 0.5)) < 2:
        return "n/a (single class)"
    return f"{roc_auc_score(y > 0.5, p):.4f}"


def age_bins(age: np.ndarray, mode: str) -> list[tuple[str, np.ndarray]]:
    """Decade bins by default. 'quantile' gives true deciles, which is what the word literally
    means but is harder to read on a poster, so both are offered and the choice is printed."""
    if mode == "quantile":
        edges = np.percentile(age, np.linspace(0, 100, 11))
        edges[-1] += 1e-6  # make the top edge inclusive
        labels = [f"{edges[i]:.0f}-{edges[i + 1]:.0f}" for i in range(10)]
    else:
        lo = int(np.floor(age.min() / 10) * 10)
        hi = int(np.ceil((age.max() + 1e-6) / 10) * 10)
        edges = np.arange(lo, hi + 10, 10, dtype=float)
        labels = [f"{int(edges[i])}-{int(edges[i + 1]) - 1}" for i in range(len(edges) - 1)]
    out = []
    for i, lab in enumerate(labels):
        m = (age >= edges[i]) & (age < edges[i + 1])
        if m.any():
            out.append((lab, m))
    return out


def cmd_subgroups(args: argparse.Namespace) -> int:
    path = Path(args.preds) if args.preds else preds_path(args.tag, args.seed, args.split)
    if not path.exists():
        print(f"No predictions file at {path}.")
        print(f"Available: {sorted(p.name for p in PREDS.glob('*.npz')) or 'none'}")
        return 1

    d = load_preds(path)
    age_t, age_p = d["age_true"], d["age_pred"]
    sex_t, sex_p = d["sex_true"], d["sex_pred"]
    abs_err = np.abs(age_p - age_t)

    hdr = ["group", "n", "age MAE", "sex AUC", "mean gap (pred - true)"]
    out: list[str] = [f"# Subgroup breakdown: `{path.name}`", ""]
    out.append(f"n = {age_t.size} records. Age MAE in years. A subgroup MAE is only as "
               f"trustworthy as its n, so n is in the table. With roughly a tenth of the records "
               f"per age bin the per-bin CI is about three times wider than the "
               f"+/- {MAE_CI_HALFWIDTH_YEARS} yr whole-set figure, so read small bins loosely.")
    out.append("")
    out.append("## Overall")
    out.append("")
    out.append(md_table(hdr, [["all", str(age_t.size), f"{abs_err.mean():.2f}",
                               safe_auc(sex_t, sex_p), f"{np.mean(age_p - age_t):+.2f}"]]))
    out.append("")

    # By sex. AUC is undefined inside a single-sex group, so report per-class recall instead:
    # that is the useful number, and quietly printing an AUC here would be wrong.
    out.append("## By sex")
    out.append("")
    sex_rows = []
    for code, name in ((0, "male"), (1, "female")):
        m = sex_t > 0.5 if code == 1 else sex_t <= 0.5
        if not m.any():
            continue
        recall = float(np.mean((sex_p[m] > 0.5) == (sex_t[m] > 0.5)))
        sex_rows.append([name, str(int(m.sum())), f"{abs_err[m].mean():.2f}",
                         safe_auc(sex_t[m], sex_p[m]), f"{np.mean(age_p[m] - age_t[m]):+.2f}",
                         f"{recall:.3f}"])
    out.append(md_table(hdr + ["sex recall @0.5"], sex_rows))
    out.append("")
    out.append("Sex AUC is undefined within a single-sex group by construction. The last column "
               "is per-class recall at threshold 0.5, the meaningful substitute.")
    out.append("")

    label = "true age decile (10-quantiles)" if args.bins == "quantile" else "true age decade"
    out.append(f"## By {label}")
    out.append("")
    out.append(md_table(hdr, [[lab, str(int(m.sum())), f"{abs_err[m].mean():.2f}",
                               safe_auc(sex_t[m], sex_p[m]),
                               f"{np.mean(age_p[m] - age_t[m]):+.2f}"]
                              for lab, m in age_bins(age_t, args.bins)]))
    out.append("")
    out.append("The mean-gap column is the regression-to-the-mean artifact made visible: a model "
               "that shrinks toward the training mean over-predicts the young (positive gap) and "
               "under-predicts the old (negative gap). Bias correction has to remove this before "
               "any per-person 'heart age' claim is made.")
    out.append("")

    text = "\n".join(out)
    print(text)
    if args.out:
        dest = Path(args.out)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(text + "\n")
        print(f"wrote {dest}")
    return 0


# --------------------------------------------------------------------------- saliency
def select_val_records(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pick n validation records spread across the age range.

    Random picks would very likely land on several middle-aged patients, and a saliency panel that
    only covers one part of the age range says nothing about the model overall.
    """
    d = np.load(DATA)
    fold, age, sex = d["fold"], d["age"], d["sex"]
    val = np.flatnonzero(fold == 9)
    order = val[np.argsort(age[val], kind="stable")]
    picks = order[np.linspace(0, len(order) - 1, n).round().astype(int)]
    return d["X"][picks], age[picks], sex[picks]


def upsample(cam: np.ndarray, length: int) -> np.ndarray:
    """Linear interpolation from the feature-map grid back onto the raw sample grid."""
    src = np.linspace(0, length - 1, cam.size)
    return np.interp(np.arange(length), src, cam)


def wrap(text: str, width: int) -> list[str]:
    """Tiny greedy wrapper, kept local so the caption logic stays next to the figure code."""
    words, lines, cur = text.split(), [], ""
    for w in words:
        if len(cur) + len(w) + 1 > width:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines


def cmd_saliency(args: argparse.Namespace) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import torch

    from model import ECGNet

    ckpt = ROOT / "data" / f"{args.tag}_s{args.seed}.pt"
    if not ckpt.exists():
        print(f"No checkpoint at {ckpt}.")
        print(f"Available: {sorted(p.name for p in (ROOT / 'data').glob('*.pt')) or 'none'}")
        return 1
    if not DATA.exists():
        print(f"No dataset at {DATA}.")
        return 1

    # CPU on purpose: a handful of records is nothing, and it keeps the gradients reproducible.
    dev = torch.device("cpu")
    model = ECGNet(width=args.width).to(dev)
    model.load_state_dict(torch.load(ckpt, map_location=dev))
    # Inference mode matters: BatchNorm must use running stats and dropout must be off, otherwise
    # the saliency is partly a picture of which units happened to be dropped.
    model.train(False)

    X, age_true, sex_true = select_val_records(args.n)
    x = torch.from_numpy(X).unsqueeze(1).to(dev)

    if args.method == "gradcam":
        target = model.body[-1]  # last conv block, the deepest map that still has a time axis
        store: dict[str, torch.Tensor] = {}

        def hook(_m, _inp, out):
            store["a"] = out

        h = target.register_forward_hook(hook)
        age_pred, _ = model(x)
        a = store["a"]                                  # (B, C, T')
        grads = torch.autograd.grad(age_pred.sum(), a)[0]
        h.remove()
        w = grads.mean(dim=2, keepdim=True)             # channel weights = GAP of the gradient
        cam = torch.relu((w * a).sum(dim=1))            # (B, T'), positive contributions only
        raw = cam.detach().cpu().numpy()
        feat_len = raw.shape[1]
        sal = np.stack([upsample(r, X.shape[1]) for r in raw])
        method_name = "1D Grad-CAM"
        method_desc = (
            f"Grad-CAM on the last conv block (body[-1]), whose feature map is {feat_len} steps "
            f"long for a 1000-sample input, so the effective resolution is about "
            f"{X.shape[1] / feat_len / FS * 1000:.0f} ms per step, coarser than a QRS complex. "
            f"Channel weights are the temporal mean of d(age)/d(activation); the summed map is "
            f"ReLU'd, so it shows only what pushes the predicted age UP, then linearly upsampled."
        )
    else:
        x = x.clone().requires_grad_(True)
        age_pred, _ = model(x)
        g = torch.autograd.grad(age_pred.sum(), x)[0]
        sal = (g * x).abs().squeeze(1).detach().cpu().numpy()
        method_name = "gradient-times-input, |d(age)/dx * x|"
        method_desc = (
            "Absolute gradient-times-input at the full 100 Hz sample resolution. This is NOT "
            "Grad-CAM: it is a per-sample attribution with no channel pooling and no ReLU on the "
            "map, and it is considerably noisier. Taking the absolute value discards the "
            "direction of the effect."
        )

    age_pred_np = age_pred.detach().cpu().numpy().ravel()

    # Normalise per record to [0, 1] so the colour scale is comparable down the column. The cost is
    # that colours show WHERE the model looked within a record, not how strongly across records.
    norm = np.empty_like(sal)
    for i, s in enumerate(sal):
        span = s.max() - s.min()
        norm[i] = (s - s.min()) / span if span > 0 else np.zeros_like(s)

    t = np.arange(X.shape[1]) / FS
    fig, axes = plt.subplots(args.n, 1, figsize=(11, 1.7 * args.n + 1.6), sharex=True)
    axes = np.atleast_1d(axes)
    im = None
    for i, ax in enumerate(axes):
        lo, hi = float(X[i].min()), float(X[i].max())
        pad = 0.12 * (hi - lo) if hi > lo else 1.0
        im = ax.imshow(norm[i][None, :], aspect="auto", cmap="inferno", vmin=0.0, vmax=1.0,
                       extent=(float(t[0]), float(t[-1]), lo - pad, hi + pad), alpha=0.85)
        ax.plot(t, X[i], color="#7ff7ff", lw=0.9)
        ax.set_ylim(lo - pad, hi + pad)
        ax.set_ylabel("lead I\n(z-scored)", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.text(0.004, 0.96,
                f"true {age_true[i]:.0f} y, predicted {age_pred_np[i]:.1f} y, "
                f"{'female' if sex_true[i] == 1 else 'male'}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8, color="white",
                bbox=dict(facecolor="black", alpha=0.55, edgecolor="none", pad=1.8))
    axes[-1].set_xlabel("time (s)", fontsize=8)

    fig.suptitle(f"Age-head saliency, {method_name}: {args.tag} seed {args.seed}, val fold",
                 fontsize=11, y=0.997)
    cbar = fig.colorbar(im, ax=axes.tolist(), orientation="horizontal",
                        fraction=0.035, pad=0.10, aspect=50)
    cbar.set_label("saliency, min-max normalised within each record", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    caption = (
        f"Method: {method_desc} Records are the {args.n} validation-fold traces evenly spaced "
        f"along the sorted age range, not cherry-picked. Saliency is normalised per record, so "
        f"colours compare positions within a trace and not magnitudes between traces. Saliency "
        f"shows what the network responded to, not what is physiologically causal."
    )
    fig.text(0.012, 0.004, "\n".join(wrap(caption, 132)), fontsize=6.6, va="bottom", ha="left",
             color="#444444")

    FIGURES.mkdir(parents=True, exist_ok=True)
    dest = FIGURES / args.outfile
    fig.savefig(dest, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

    print(f"method: {method_name}")
    print(method_desc)
    print(f"true ages      {np.array2string(age_true, precision=0, floatmode='fixed')}")
    print(f"predicted ages {np.array2string(age_pred_np, precision=1, floatmode='fixed')}")
    print(f"wrote {dest}")
    return 0


# --------------------------------------------------------------------------- curve
def degrade_param(run: dict[str, Any], key: str) -> float | None:
    """Pull one degradation parameter out of a run's stored --degrade JSON string."""
    raw = (run.get("args") or {}).get("degrade", "")
    if not raw:
        return None
    try:
        cfg = json.loads(raw)
    except json.JSONDecodeError:
        return None
    v = cfg.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def cmd_curve(args: argparse.Namespace) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = load_runs()
    if not runs:
        print(f"No run JSONs found in {RESULTS}.")
        return 1
    if args.tags:
        runs = [r for r in runs if r["tag"] in set(args.tags)]

    by_x: dict[float, list[dict[str, Any]]] = {}
    clean: list[dict[str, Any]] = []
    for r in runs:
        v = degrade_param(r, args.param)
        if v is None:
            if not (r.get("args") or {}).get("degrade", ""):
                clean.append(r)
            continue
        by_x.setdefault(v, []).append(r)

    if not by_x:
        print(f"No runs carry the degradation parameter '{args.param}'.")
        print("Degradation configs seen across the run JSONs:")
        for s in sorted({(r.get("args") or {}).get("degrade", "") or "(none)" for r in runs}):
            print(f"  {s}")
        print("\nPhase 3 has not produced degraded runs yet, so there is no curve to plot.")
        print("Train some first, for example:")
        print("  python3 src/train_baseline.py --seed 0 --tag snr20 --degrade '{\"snr_db\":20}'")
        print("No figure was written. Drawing a curve from clean runs alone would be fabrication.")
        return 0

    xs, means, sds, ns = [], [], [], []
    for x in sorted(by_x):
        rs = by_x[x]
        split = resolve_split(rs, args.split)
        if split is None:
            print(f"  skipping {args.param}={x}: seeds disagree on which split is available",
                  file=sys.stderr)
            continue
        m, s = mean_sd([r[split]["age_mae"] for r in rs])
        xs.append(x)
        means.append(m)
        sds.append(s if s is not None else np.nan)
        ns.append(len(rs))

    if not xs:
        print("No degradation level had a usable metrics block.")
        return 1

    xs_a, means_a, sds_a = np.asarray(xs), np.asarray(means), np.asarray(sds)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))

    # Error bars only where a spread was actually measured. A single-seed point gets a bare marker
    # and an n=1 label; a zero-length error bar would imply precision we never measured.
    multi = ~np.isnan(sds_a)
    if multi.any():
        ax.errorbar(xs_a[multi], means_a[multi], yerr=sds_a[multi], fmt="o-", capsize=4, lw=1.6,
                    ms=5, color="#1f5fa8", ecolor="#1f5fa8", label="degraded (mean +/- sd)")
    if (~multi).any():
        ax.plot(xs_a[~multi], means_a[~multi], "s", ms=6, color="#c0392b", ls="none",
                label="degraded (n=1, no error bar)")
    if multi.any() and (~multi).any():
        ax.plot(xs_a, means_a, "-", lw=1.0, color="#1f5fa8", alpha=0.5, zorder=0)
    for x, m, n in zip(xs, means, ns):
        if n == 1:
            ax.annotate("n=1", (x, m), textcoords="offset points", xytext=(0, 9),
                        ha="center", fontsize=7, color="#c0392b")

    # The clean baseline has no value for this parameter (no added noise is not an SNR), so it is
    # drawn as a reference line rather than placed at an invented x coordinate.
    if clean:
        split = resolve_split(clean, args.split)
        if split is not None:
            cm, cs = mean_sd([r[split]["age_mae"] for r in clean])
            ax.axhline(cm, ls="--", lw=1.2, color="#2e7d32",
                       label=f"clean baseline {cm:.2f} yrs (n={len(clean)})")
            if cs is not None:
                ax.axhspan(cm - cs, cm + cs, color="#2e7d32", alpha=0.10)

    if args.floor is not None:
        ax.axhline(args.floor, ls=":", lw=1.2, color="#777777",
                   label=f"predict-train-mean floor {args.floor:.2f} yrs")

    split_names = sorted({resolve_split(by_x[x], args.split) or "?" for x in by_x})
    ax.set_xlabel(args.param)
    ax.set_ylabel("age MAE (years)")
    ax.set_title(f"Age MAE versus {args.param} ({'/'.join(split_names)} fold)")
    ax.grid(alpha=0.25, lw=0.6)
    ax.legend(fontsize=8, frameon=False)
    fig.text(0.01, 0.005,
             f"Error bars are sample sd across seeds. Differences below {NOISE_FLOOR_YEARS} yrs "
             f"are within the measurement noise of this test set.",
             fontsize=7, color="#444444")
    fig.tight_layout(rect=(0, 0.035, 1, 1))

    FIGURES.mkdir(parents=True, exist_ok=True)
    dest = FIGURES / args.outfile
    fig.savefig(dest, dpi=DPI)
    plt.close(fig)

    print(md_table([args.param, "seeds", "age MAE (yrs)"],
                   [[f"{x:g}", str(n) + (" (n=1)" if n == 1 else ""),
                     f"{m:.2f}" if np.isnan(s) else f"{m:.2f} +/- {s:.2f}"]
                    for x, m, s, n in zip(xs, means, sds, ns)]))
    print(f"\nwrote {dest}")
    return 0


# --------------------------------------------------------------------------- cli
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="evaluate.py",
        description="Aggregate runs, break metrics down by subgroup, and draw poster figures.",
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("aggregate", help="markdown table of every tag, mean +/- sd across seeds")
    a.add_argument("--split", default="auto", choices=["auto", "val", "test"],
                   help="which metrics block to report; auto prefers test when all seeds have it")
    a.add_argument("--out", default="", help="markdown destination (default results/summary.md)")
    a.add_argument("--boot-seed", type=int, default=0, help="seed for the paired bootstrap")
    a.set_defaults(fn=cmd_aggregate)

    s = sub.add_parser("subgroups", help="age MAE and sex AUC by sex and by age bin")
    s.add_argument("--preds", default="", help="path to a results/preds/*.npz")
    s.add_argument("--tag", default="baseline", help="used with --seed/--split if --preds is unset")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--split", default="val", choices=["val", "test"])
    s.add_argument("--bins", default="decade", choices=["decade", "quantile"],
                   help="decade bins (readable) or true 10-quantiles of age")
    s.add_argument("--out", default="", help="optional markdown destination")
    s.set_defaults(fn=cmd_subgroups)

    g = sub.add_parser("saliency", help="Grad-CAM or gradient-times-input over the age head")
    g.add_argument("--tag", default="baseline")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--width", type=int, default=32, help="must match the trained checkpoint")
    g.add_argument("--n", type=int, default=6, help="how many val records to show")
    g.add_argument("--method", default="gradcam", choices=["gradcam", "gradxinput"])
    g.add_argument("--outfile", default="saliency.png")
    g.set_defaults(fn=cmd_saliency)

    c = sub.add_parser("curve", help="age MAE versus a degradation parameter")
    c.add_argument("--param", default="snr_db",
                   help="key inside the stored --degrade JSON, e.g. snr_db, lowpass_hz, bits")
    c.add_argument("--tags", nargs="*", default=[], help="restrict to these tags")
    c.add_argument("--split", default="auto", choices=["auto", "val", "test"])
    c.add_argument("--floor", type=float, default=None,
                   help="optional horizontal reference, e.g. 14.23 for the predict-mean baseline")
    c.add_argument("--outfile", default="degradation.png")
    c.set_defaults(fn=cmd_curve)
    return p


def main() -> int:
    args = build_parser().parse_args()
    return int(args.fn(args))


if __name__ == "__main__":
    raise SystemExit(main())
