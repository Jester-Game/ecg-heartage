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
  curve       age MAE versus ONE degradation parameter, with error bars across seeds,
              saved to results/figures/degradation.png. Only runs whose degrade config varies
              that parameter alone are admitted; everything rejected is printed with its reason.

Comparability rules
-------------------
Every number in this file is an average over a set of runs, and an average is only meaningful if
the runs are replicates of each other. Two rules are enforced rather than assumed:

  * `aggregate` refuses to average seeds of one tag whose training configs differ, or a tag whose
    seed numbers repeat, because "mean +/- sample sd across seeds" is a false label for either.
  * `curve` refuses to put a run on the x axis unless its degrade config varies exactly the
    plotted parameter (plus keys explicitly pinned with --hold-fixed). A full-preset run and a
    single-axis run can share an snr_db value and still be measuring different things.

Examples
--------
    python3 src/evaluate.py aggregate
    python3 src/evaluate.py aggregate --split val --out results/summary.md
    python3 src/evaluate.py subgroups --preds results/preds/baseline_s0_val.npz
    python3 src/evaluate.py subgroups --tag baseline --seed 0 --split val --bins quantile
    python3 src/evaluate.py saliency --tag baseline --seed 0 --n 6 --method gradcam
    python3 src/evaluate.py curve --param snr_db
    python3 src/evaluate.py curve --param snr_db --hold-fixed lowpass_hz=40 --clean-tag baseline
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


def run_name(run: dict[str, Any]) -> str:
    """Filename of the run JSON, for error messages that a human can act on."""
    return Path(run["_path"]).name if run.get("_path") else f"{run['tag']}_s{run['seed']}"


# Arg keys that may legitimately differ between seeds of the same tag. `seed` is the axis being
# averaged over, `tag` is the group key, `quiet` only changes logging, and `test` only decides
# whether an extra metrics block was written (resolve_split already guards split comparability).
# Everything else - --degrade, --arch, --width, --epochs, --lr - changes what was trained.
CONFIG_KEYS_IGNORED = ("seed", "tag", "quiet", "test")


def config_disagreements(runs: Sequence[dict[str, Any]]) -> list[str]:
    """Arg keys on which these runs disagree, ignoring the ones allowed to differ.

    A tag is only a set of replicates if its runs were trained the same way. Nothing stops two
    invocations from writing different configs under one --tag, and if that happens the "mean
    +/- sample sd across seeds" label on the aggregate row becomes a lie: the spread is then
    partly a config effect. Reported by key so the note names what actually differs.
    """
    dicts = [{k: v for k, v in (r.get("args") or {}).items() if k not in CONFIG_KEYS_IGNORED}
             for r in runs]
    if not dicts:
        return []
    keys: set[str] = set().union(*(set(d) for d in dicts))
    return sorted(k for k in keys
                  if len({json.dumps(d.get(k), sort_keys=True) for d in dicts}) > 1)


def duplicate_seeds(runs: Sequence[dict[str, Any]]) -> list[int]:
    """Seed values that appear more than once in a tag.

    Two run JSONs with the same tag and seed are a re-run, not a second sample. Counting them as
    two seeds inflates n and shrinks the reported sd toward the within-seed noise.
    """
    seen: dict[int, int] = {}
    for r in runs:
        seen[r["seed"]] = seen.get(r["seed"], 0) + 1
    return sorted(s for s, c in seen.items() if c > 1)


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


def tag_abs_errors(
    tag: str, runs: Sequence[dict[str, Any]], split: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """Per-record |age error| averaged over the tag's seeds, together with its age_true vector.

    Returns None unless every seed has a predictions file and they all share the same age_true in
    the same order, because a paired test on mismatched records is not a paired test.

    age_true is returned rather than discarded because the caller has the same problem one level
    up: pairing errors from two different tags is only valid if both tags scored the same records
    in the same order, and equal array lengths do not prove that.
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
    if not per_seed or ref is None:
        return None
    return np.mean(per_seed, axis=0), ref


def same_records(ref_a: np.ndarray, ref_b: np.ndarray) -> bool:
    """Whether two prediction sets cover the same records in the same order."""
    return ref_a.shape == ref_b.shape and bool(np.allclose(ref_a, ref_b))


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
        # Comparability comes before arithmetic. A tag is a set of replicates or it is nothing,
        # and both checks below describe a directory that cannot be averaged, not a preference.
        dup = duplicate_seeds(rs)
        if dup:
            files = ", ".join(f"`{run_name(r)}`" for r in rs if r["seed"] in dup)
            notes.append(f"`{tag}`: seed(s) {dup} appear more than once ({files}), so a spread "
                         f"'across seeds' would count a re-run as a replicate. Skipped.")
            continue
        bad = config_disagreements(rs)
        if bad:
            notes.append(f"`{tag}`: its {len(rs)} run(s) disagree on {bad}, so they are not "
                         f"seeds of one experiment and were not averaged. Skipped. Give the "
                         f"variants different tags.")
            continue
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
                # A genuine paired test when both tags have per-record predictions over the same
                # records in the same order. Equal lengths are not enough: two tags could each
                # have 2141 predictions over different record sets, and pairing those record by
                # index would be arithmetic on unrelated patients.
                pa = tag_abs_errors(a, sa["runs"], sa["split"])
                pb = tag_abs_errors(b, sb["runs"], sb["split"])
                if pa is None or pb is None:
                    ci, crosses_zero = "n/a (no paired preds)", None
                elif not same_records(pa[1], pb[1]):
                    ci, crosses_zero = "n/a (different records)", None
                else:
                    _, lo, hi = paired_bootstrap_diff(pa[0], pb[0], seed=args.boot_seed)
                    ci = f"[{lo:+.3f}, {hi:+.3f}]"
                    crosses_zero = lo <= 0.0 <= hi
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

    # Also shout the warnings on stderr so they are not lost in a long stdout dump. A dropped tag
    # matters more than a single-seed tag: something the reader expected to see is not there.
    for n in notes:
        print(f"WARNING: {n}", file=sys.stderr)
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
def degrade_config(run: dict[str, Any]) -> dict[str, Any] | None:
    """Parse a run's stored --degrade JSON string into the full config it describes.

    Returns {} for a run with no degradation at all and None when the string is present but is
    not a JSON object. Those two are different facts: one is a clean baseline, the other is a run
    whose conditions are unknown, and collapsing them would let an unreadable run be counted as
    clean.
    """
    raw = (run.get("args") or {}).get("degrade", "")
    if not raw:
        return {}
    try:
        cfg = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return cfg if isinstance(cfg, dict) else None


def degrade_param(run: dict[str, Any], key: str) -> float | None:
    """Pull one degradation parameter out of a run's stored --degrade JSON string.

    A value here says only that the run used this parameter, NOT that it varied only this
    parameter. Use single_axis_reason before putting the value on an x axis.
    """
    cfg = degrade_config(run)
    if not cfg:
        return None
    v = cfg.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def parse_hold_fixed(items: Sequence[str]) -> dict[str, float]:
    """Parse --hold-fixed KEY=VALUE pairs into the constants a curve is allowed to carry.

    The value is mandatory. Whitelisting a bare key would re-open exactly the hole this filter
    exists to close: two runs could then share an x position while differing on the whitelisted
    key, and be averaged as though they were replicates.
    """
    out: dict[str, float] = {}
    for it in items:
        key, sep, val = it.partition("=")
        if not sep:
            raise ValueError(
                f"--hold-fixed expects KEY=VALUE, got {it!r}. A bare key would admit a second "
                f"varying axis, which is the thing this filter prevents."
            )
        try:
            out[key.strip()] = float(val)
        except ValueError:
            raise ValueError(f"--hold-fixed {it!r}: {val!r} is not a number") from None
    return out


def single_axis_reason(
    cfg: dict[str, Any] | None, param: str, hold_fixed: dict[str, float]
) -> str | None:
    """Why this degrade config may not sit on a single-axis `param` curve. None means it may.

    A curve of MAE against snr_db is only a curve of MAE against snr_db if every point differs
    from every other point in snr_db and nothing else. A full sensor preset that happens to
    contain snr_db=15 is a different experiment from a run that set snr_db=15 alone, and
    averaging the two produces a point that measures neither.
    """
    if cfg is None:
        return "degrade JSON is malformed, conditions unknown"
    if not cfg:
        return "clean run, no degradation applied"
    if param not in cfg:
        return f"no '{param}' key (varies {sorted(cfg)})"
    v = cfg[param]
    if not isinstance(v, (int, float)) or isinstance(v, bool):
        return f"'{param}' is {v!r}, not a number"
    for k, want in sorted(hold_fixed.items()):
        # Presence is required, not just agreement. degrade_batch treats a missing key as "skip
        # this stage" (src/degrade.py), so a run without lowpass_hz is not a run holding
        # lowpass_hz at 40 Hz - it is an unfiltered run, a different condition entirely.
        if k not in cfg:
            return f"does not set held-fixed {k} at all, so it is not pinned at {want:g}"
        if float(cfg[k]) != want:
            return f"held-fixed {k}={cfg[k]!r}, but --hold-fixed pins it to {want:g}"
    extra = sorted(set(cfg) - {param} - set(hold_fixed))
    if extra:
        return f"also varies {', '.join(extra)}"
    return None


def clean_reference(
    runs: Sequence[dict[str, Any]], clean_tag: str, pool_all_tags: bool
) -> tuple[list[dict[str, Any]], str]:
    """Runs that define the 'no degradation' reference line, plus a description of the choice.

    Pooling every run with an empty --degrade is wrong by default: 'clean' is not an experiment,
    it is the absence of one, and a results directory accumulates clean runs from every
    architecture and every abandoned smoke test. Averaging those gives a reference line that no
    single model ever achieved. The default is therefore one named tag.
    """
    cleans = [r for r in runs if degrade_config(r) == {}]
    if pool_all_tags:
        tags = sorted({r["tag"] for r in cleans})
        return cleans, f"pooled across all clean tags {tags} (--clean-pool-all)"
    sel = [r for r in cleans if r["tag"] == clean_tag]
    if not sel:
        others = sorted({r["tag"] for r in cleans})
        return [], (f"no clean run with tag '{clean_tag}'; clean tags present: "
                    f"{others or 'none'}. No reference line drawn")
    return sel, f"tag '{clean_tag}' only"


def cmd_curve(args: argparse.Namespace) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    all_runs = load_runs()
    if not all_runs:
        print(f"No run JSONs found in {RESULTS}.")
        return 1
    try:
        hold_fixed = parse_hold_fixed(args.hold_fixed)
    except ValueError as e:
        print(f"error: {e}")
        return 2

    explicit_tags = set(args.tags)
    # --tags is an override of the single-axis rule, not just a filter: naming the runs is the
    # user asserting that they are comparable. Runs outside the named tags are still reported as
    # excluded, so the override cannot hide anything either.
    by_x: dict[float, list[dict[str, Any]]] = {}
    excluded: list[list[str]] = []
    overridden: list[list[str]] = []
    clean_seen: list[dict[str, Any]] = []
    for r in all_runs:
        cfg = degrade_config(r)
        keys = ",".join(sorted(cfg)) if cfg else ("(clean)" if cfg == {} else "(unparseable)")
        if cfg == {}:
            # A clean run is not a curve point by construction, not by filtering. It is counted
            # separately so the interesting exclusions are not buried under a dozen of these.
            clean_seen.append(r)
            continue
        if explicit_tags and r["tag"] not in explicit_tags:
            excluded.append([run_name(r), r["tag"], keys, "not named in --tags"])
            continue
        reason = single_axis_reason(cfg, args.param, hold_fixed)
        v = degrade_param(r, args.param)
        if v is None:
            # No numeric value for this parameter means there is no x to place it at, whatever
            # the user asserted with --tags.
            excluded.append([run_name(r), r["tag"], keys, reason or f"no numeric '{args.param}'"])
            continue
        if reason is not None:
            if not explicit_tags:
                excluded.append([run_name(r), r["tag"], keys, reason])
                continue
            overridden.append([run_name(r), r["tag"], keys, reason])
        by_x.setdefault(v, []).append(r)

    def print_exclusions() -> None:
        """Always print what was dropped and why. A silently filtered curve looks exactly like a
        genuinely clean one, which is how the mixed-axis points survived being looked at."""
        if excluded:
            print(f"\n## Degraded runs excluded from the '{args.param}' curve "
                  f"({len(excluded)} of {len(excluded) + sum(len(v) for v in by_x.values())})\n")
            print(md_table(["run", "tag", "degrade keys", "why excluded"], excluded))
            print(f"\nA run is admitted only when its degrade config varies '{args.param}' and "
                  f"nothing else. Pin the extra keys with --hold-fixed KEY=VALUE if they really "
                  f"are constants of the experiment, or name the tags in --tags to override.")
        else:
            print(f"\nNo degraded run was excluded from the '{args.param}' curve.")
        if clean_seen:
            tags = sorted({r["tag"] for r in clean_seen})
            print(f"\n{len(clean_seen)} clean run(s) carry no degradation and so have no "
                  f"'{args.param}' value to be plotted at; tags {tags}. Only the "
                  f"--clean-tag subset becomes the reference line.")
        if overridden:
            print(f"\n## Admitted by explicit --tags despite not being single-axis "
                  f"({len(overridden)})\n")
            print(md_table(["run", "tag", "degrade keys", "caveat"], overridden))
            print("\nThese points mix axes. The x label names one parameter but the runs differ "
                  "on more than one, so the curve shape is not attributable to the x axis alone.")

    if not by_x:
        print(f"No runs vary the degradation parameter '{args.param}' on its own.")
        print_exclusions()
        print("\nDegradation configs seen across the run JSONs:")
        for s in sorted({(r.get("args") or {}).get("degrade", "") or "(none)" for r in all_runs}):
            print(f"  {s}")
        print("\nTrain single-axis runs first, for example:")
        print("  python3 src/train_baseline.py --seed 0 --tag snr20 --degrade '{\"snr_db\":20}'")
        print("No figure was written. Drawing a curve from clean runs alone would be fabrication.")
        return 0

    xs, means, sds, ns, pt_tags = [], [], [], [], []
    for x in sorted(by_x):
        rs = by_x[x]
        split = resolve_split(rs, args.split)
        if split is None:
            for r in rs:
                excluded.append([run_name(r), r["tag"], f"{args.param}={x:g}",
                                 "seeds at this x disagree on which split is available"])
            continue
        m, s = mean_sd([r[split]["age_mae"] for r in rs])
        xs.append(x)
        means.append(m)
        sds.append(s if s is not None else np.nan)
        ns.append(len(rs))
        pt_tags.append(",".join(sorted({r["tag"] for r in rs})))

    if not xs:
        print("No degradation level had a usable metrics block.")
        print_exclusions()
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
    # drawn as a reference line rather than placed at an invented x coordinate. It is built from
    # one named tag: see clean_reference for why pooling every empty-degrade run is wrong. The
    # selection deliberately looks at all runs, not the --tags subset, because --tags chooses
    # which degraded points to plot and says nothing about the reference.
    clean, clean_why = clean_reference(all_runs, args.clean_tag, args.clean_pool_all)
    clean_line = f"no clean reference: {clean_why}"
    if clean:
        split = resolve_split(clean, args.split)
        if split is None:
            clean_line = (f"no clean reference: the {len(clean)} run(s) from {clean_why} disagree "
                          f"on which split is available")
        else:
            cm, cs = mean_sd([r[split]["age_mae"] for r in clean])
            spread = "" if cs is None else f" +/- {cs:.2f}"
            label = f"clean baseline, {clean_why}: {cm:.2f}{spread} yrs (n={len(clean)})"
            ax.axhline(cm, ls="--", lw=1.2, color="#2e7d32", label=label)
            if cs is not None:
                ax.axhspan(cm - cs, cm + cs, color="#2e7d32", alpha=0.10)
            clean_line = (f"clean reference: {label} on the {split} fold, from "
                          f"{', '.join(run_name(r) for r in clean)}")

    if args.floor is not None:
        ax.axhline(args.floor, ls=":", lw=1.2, color="#777777",
                   label=f"predict-train-mean floor {args.floor:.2f} yrs")

    split_names = sorted({resolve_split(by_x[x], args.split) or "?" for x in xs})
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

    pinned = ", ".join(f"{k}={v:g}" for k, v in sorted(hold_fixed.items())) or "none"
    print(f"# Age MAE versus {args.param}\n")
    print(f"Admission rule: degrade config varies '{args.param}' and nothing else. "
          f"Held fixed: {pinned}. "
          f"{'Single-axis rule overridden by --tags.' if explicit_tags else ''}".rstrip())
    print()
    # The contributing tags are a column, not a footnote: a point whose tags do not match its
    # neighbours' is the visible symptom of the mixing bug this filter exists to prevent.
    print(md_table([args.param, "seeds", "age MAE (yrs)", "tags"],
                   [[f"{x:g}", str(n) + (" (n=1)" if n == 1 else ""),
                     f"{m:.2f}" if np.isnan(s) else f"{m:.2f} +/- {s:.2f}", t]
                    for x, m, s, n, t in zip(xs, means, sds, ns, pt_tags)]))
    print(f"\n{clean_line}")
    print_exclusions()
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

    c = sub.add_parser("curve", help="age MAE versus ONE degradation parameter")
    c.add_argument("--param", default="snr_db",
                   help="key inside the stored --degrade JSON, e.g. snr_db, lowpass_hz, bits")
    c.add_argument("--hold-fixed", nargs="*", default=[], metavar="KEY=VALUE",
                   help="degrade keys allowed alongside --param, pinned to a stated constant "
                        "(e.g. lowpass_hz=40). A bare key is rejected: it would let a second "
                        "axis vary unnoticed")
    c.add_argument("--tags", nargs="*", default=[],
                   help="restrict to these tags AND override the single-axis rule for them; "
                        "any admitted run that is not single-axis is listed with its caveat")
    c.add_argument("--clean-tag", default="baseline",
                   help="tag supplying the clean reference line (default baseline). Only runs "
                        "of this tag with an empty --degrade are used")
    c.add_argument("--clean-pool-all", action="store_true",
                   help="opt in to the old behaviour: pool EVERY run with an empty --degrade, "
                        "across architectures and smoke tests, into one reference line")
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
