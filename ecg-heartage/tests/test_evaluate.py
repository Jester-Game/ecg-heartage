"""Comparability tests for the reporting layer in src/evaluate.py.

WHY THIS FILE EXISTS
Every headline number this project produces is a mean over a set of runs, and a mean is only
meaningful when the runs it averages are replicates of each other. Nothing about an averaging bug
looks wrong: the table renders, the error bars appear, the curve is smooth. The only way it shows
up is if something checks that the pooled runs were actually comparable, so that is what these
tests check.

Two defects found by review are pinned here so they cannot come back:

  D1  `curve` grouped runs by the value of ONE key inside the stored --degrade JSON and ignored
      every other key. On the real results/ directory a run with degrade {"snr_db": 15} and three
      runs of a seven-parameter sensor preset that happens to contain snr_db=15 were averaged
      into one point, and the spread across those four was labelled "sample sd across seeds".

  D2  the "clean baseline" reference line pooled every run with an empty --degrade string: on the
      real directory 14 runs across four architectures including a five-epoch smoke test, drawn
      as a single dashed line reading "clean baseline 9.89 yrs (n=14)".

The fixtures below build a miniature results directory rather than reading the real one, so the
tests keep meaning after new runs land.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import evaluate  # noqa: E402
from evaluate import (  # noqa: E402
    clean_reference,
    config_disagreements,
    degrade_config,
    duplicate_seeds,
    parse_hold_fixed,
    same_records,
    single_axis_reason,
)

SNR_ONLY = {"snr_db": 15}
PRESET = {"highpass_hz": 0.5, "lowpass_hz": 40.0, "snr_db": 15.0, "bits": 12,
          "wander_amp": 0.15, "wander_hz": 0.3, "emg_amp": 0.08}


def run_record(tag: str, seed: int, mae: float, degrade: Any = "", **args: Any) -> dict[str, Any]:
    """A minimal run JSON of the shape train_baseline.py writes."""
    cfg = degrade if isinstance(degrade, str) else json.dumps(degrade)
    return {
        "tag": tag,
        "seed": seed,
        "args": {"seed": seed, "tag": tag, "degrade": cfg, "width": 32, "epochs": 40,
                 "lr": 0.003, "quiet": True, "test": False, **args},
        "best_epoch": 20,
        "train_seconds": 30.0,
        "val": {"age_mae": mae, "age_rmse": mae * 1.3, "age_r": 0.68, "sex_auc": 0.75,
                "gap_vs_age_r": -0.71, "n": 2141},
    }


@pytest.fixture()
def results_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A scratch results/ directory pointed at by the module globals.

    evaluate.py resolves RESULTS at call time precisely so this is possible without touching the
    real run JSONs, which the poster depends on.
    """
    d = tmp_path / "results"
    (d / "figures").mkdir(parents=True)
    monkeypatch.setattr(evaluate, "RESULTS", d)
    monkeypatch.setattr(evaluate, "FIGURES", d / "figures")
    monkeypatch.setattr(evaluate, "PREDS", d / "preds")
    return d


def write_runs(d: Path, runs: list[dict[str, Any]]) -> None:
    for r in runs:
        (d / f"{r['tag']}_s{r['seed']}.json").write_text(json.dumps(r))


def curve_args(**over: Any) -> Any:
    """Defaults matching build_parser()'s curve subcommand."""
    base = dict(param="snr_db", hold_fixed=[], tags=[], clean_tag="baseline",
                clean_pool_all=False, split="auto", floor=None, outfile="degradation.png")
    base.update(over)
    return argparse.Namespace(**base)


# --------------------------------------------------------------------- degrade config parsing
def test_degrade_config_separates_clean_from_unreadable():
    """A clean run and a run whose conditions cannot be read are different facts.

    Collapsing them to a single None is how an unreadable run would end up counted as clean.
    """
    assert degrade_config(run_record("t", 0, 9.0)) == {}
    assert degrade_config(run_record("t", 0, 9.0, degrade="not json")) is None
    assert degrade_config(run_record("t", 0, 9.0, degrade="[1, 2]")) is None
    assert degrade_config(run_record("t", 0, 9.0, degrade=SNR_ONLY)) == SNR_ONLY


# --------------------------------------------------------------------- D1: single-axis admission
def test_single_axis_admits_a_run_that_varies_only_the_plotted_parameter():
    assert single_axis_reason(SNR_ONLY, "snr_db", {}) is None


def test_single_axis_rejects_a_full_preset_that_merely_contains_the_parameter():
    """D1. The preset has snr_db=15 but also six other effects, so it is not an snr_db point."""
    why = single_axis_reason(PRESET, "snr_db", {})
    assert why is not None
    for k in ("lowpass_hz", "wander_amp", "emg_amp", "bits", "highpass_hz", "wander_hz"):
        assert k in why


def test_single_axis_rejects_a_config_without_the_parameter():
    assert "no 'snr_db'" in (single_axis_reason({"lowpass_hz": 15}, "snr_db", {}) or "")


def test_single_axis_rejects_clean_and_unreadable_configs():
    assert "clean run" in (single_axis_reason({}, "snr_db", {}) or "")
    assert "malformed" in (single_axis_reason(None, "snr_db", {}) or "")


def test_single_axis_rejects_a_non_numeric_parameter():
    assert "not a number" in (single_axis_reason({"snr_db": True}, "snr_db", {}) or "")
    assert "not a number" in (single_axis_reason({"snr_db": "15"}, "snr_db", {}) or "")


def test_hold_fixed_admits_a_preset_only_when_every_extra_key_is_pinned():
    pins = {"highpass_hz": 0.5, "lowpass_hz": 40.0, "bits": 12.0,
            "wander_amp": 0.15, "wander_hz": 0.3, "emg_amp": 0.08}
    assert single_axis_reason(PRESET, "snr_db", pins) is None
    partial = {k: v for k, v in pins.items() if k != "emg_amp"}
    assert "emg_amp" in (single_axis_reason(PRESET, "snr_db", partial) or "")


def test_hold_fixed_rejects_a_run_whose_pinned_value_differs():
    pins = {"lowpass_hz": 40.0}
    cfg = {"snr_db": 15, "lowpass_hz": 15.0}
    why = single_axis_reason(cfg, "snr_db", pins)
    assert why is not None and "pins it to 40" in why


def test_hold_fixed_rejects_a_run_that_omits_the_pinned_key():
    """An absent key means the effect was skipped (see degrade_batch), not held at the pin.

    Without this, an snr-only run would be pooled with a filtered+quantised preset run at the
    same snr_db, which is D1 wearing a different hat.
    """
    why = single_axis_reason(SNR_ONLY, "snr_db", {"lowpass_hz": 40.0})
    assert why is not None and "does not set held-fixed lowpass_hz" in why


def test_parse_hold_fixed_refuses_a_bare_key():
    """A bare key would whitelist a second varying axis, which is the bug being prevented."""
    assert parse_hold_fixed(["lowpass_hz=40", "bits=12"]) == {"lowpass_hz": 40.0, "bits": 12.0}
    with pytest.raises(ValueError, match="KEY=VALUE"):
        parse_hold_fixed(["lowpass_hz"])
    with pytest.raises(ValueError, match="not a number"):
        parse_hold_fixed(["lowpass_hz=wide"])


def test_curve_does_not_pool_a_preset_run_with_a_single_axis_run(results_dir, capsys):
    """D1, end to end: the mixed x=15 point must not appear.

    The preset seeds are given a much worse MAE than the snr-only run, so pooling them would be
    visible in the reported mean as well as in the seed count.
    """
    write_runs(results_dir, [
        run_record("snr10", 0, 10.06, degrade={"snr_db": 10}),
        run_record("snr15", 0, 10.05, degrade=SNR_ONLY),
        run_record("snr20", 0, 9.86, degrade={"snr_db": 20}),
        *[run_record("preset", s, 14.0, degrade=PRESET) for s in (0, 1, 2)],
        run_record("baseline", 0, 9.72),
    ])
    assert evaluate.cmd_curve(curve_args()) == 0
    out = capsys.readouterr().out

    row = next(line for line in out.splitlines() if line.startswith("| 15 "))
    assert "snr15" in row and "preset" not in row
    assert "1 (n=1)" in row, "the x=15 point must be the single snr-only run, not four runs"
    assert "10.05" in row and "+/-" not in row, "a lone run has no spread to report"


def test_curve_prints_every_excluded_run_with_a_reason(results_dir, capsys):
    """A silent drop is indistinguishable from a clean curve, so the drop must be printed."""
    write_runs(results_dir, [
        run_record("snr10", 0, 10.06, degrade={"snr_db": 10}),
        run_record("snr20", 0, 9.86, degrade={"snr_db": 20}),
        *[run_record("preset", s, 14.0, degrade=PRESET) for s in (0, 1, 2)],
        run_record("lp15", 0, 10.02, degrade={"lowpass_hz": 15}),
        run_record("baseline", 0, 9.72),
    ])
    assert evaluate.cmd_curve(curve_args()) == 0
    out = capsys.readouterr().out

    assert "excluded" in out
    for seed in (0, 1, 2):
        assert f"preset_s{seed}.json" in out
    assert "lp15_s0.json" in out
    assert "also varies" in out
    assert "no 'snr_db' key" in out


def test_curve_tags_override_admits_mixed_runs_but_labels_them(results_dir, capsys):
    """--tags is the user asserting comparability. It may not do so silently."""
    write_runs(results_dir, [
        run_record("snr10", 0, 10.06, degrade={"snr_db": 10}),
        *[run_record("preset", s, 14.0, degrade=PRESET) for s in (0, 1, 2)],
        run_record("baseline", 0, 9.72),
    ])
    assert evaluate.cmd_curve(curve_args(tags=["snr10", "preset"])) == 0
    out = capsys.readouterr().out
    assert "despite not being single-axis" in out
    assert "mix axes" in out
    assert "preset_s0.json" in out


def test_curve_reports_the_contributing_tags_for_each_point(results_dir, capsys):
    """The tag column is what makes a mixed point visible at a glance in the printed table."""
    write_runs(results_dir, [
        run_record("snr10", 0, 10.06, degrade={"snr_db": 10}),
        run_record("snr10_rerun", 0, 10.10, degrade={"snr_db": 10}),
        run_record("baseline", 0, 9.72),
    ])
    assert evaluate.cmd_curve(curve_args()) == 0
    row = next(ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("| 10 "))
    assert "snr10,snr10_rerun" in row


# --------------------------------------------------------------------- D2: clean reference
def test_clean_reference_uses_one_tag_by_default():
    """D2. Pooling every empty-degrade run averages unrelated architectures into one line."""
    runs = [
        run_record("baseline", 0, 9.72), run_record("baseline", 1, 9.87),
        run_record("resnet", 0, 9.94), run_record("archtest", 0, 9.91, epochs=5),
        run_record("snr10", 0, 10.06, degrade={"snr_db": 10}),
    ]
    sel, why = clean_reference(runs, "baseline", pool_all_tags=False)
    assert [r["tag"] for r in sel] == ["baseline", "baseline"]
    assert "baseline" in why


def test_clean_reference_pool_all_is_opt_in_only():
    runs = [
        run_record("baseline", 0, 9.72), run_record("resnet", 0, 9.94),
        run_record("archtest", 0, 9.91, epochs=5),
        run_record("snr10", 0, 10.06, degrade={"snr_db": 10}),
    ]
    sel, why = clean_reference(runs, "baseline", pool_all_tags=True)
    assert len(sel) == 3, "every clean run, and only clean runs, when explicitly asked for"
    assert "--clean-pool-all" in why


def test_clean_reference_never_admits_a_degraded_run():
    runs = [run_record("baseline", 0, 9.72), run_record("baseline", 1, 10.9, degrade=SNR_ONLY)]
    sel, _ = clean_reference(runs, "baseline", pool_all_tags=False)
    assert [r["seed"] for r in sel] == [0]


def test_clean_reference_explains_itself_when_the_tag_is_absent():
    runs = [run_record("resnet", 0, 9.94)]
    sel, why = clean_reference(runs, "baseline", pool_all_tags=False)
    assert sel == []
    assert "no clean run with tag 'baseline'" in why and "resnet" in why


def test_curve_reference_line_is_the_clean_tag_not_the_pool(results_dir, capsys):
    """D2, end to end. archtest is a deliberate outlier: if it moves the line, pooling is back."""
    write_runs(results_dir, [
        run_record("snr10", 0, 10.06, degrade={"snr_db": 10}),
        run_record("baseline", 0, 9.70), run_record("baseline", 1, 9.90),
        run_record("archtest", 0, 20.0, epochs=5),
        run_record("resnet", 0, 20.0),
    ])
    assert evaluate.cmd_curve(curve_args()) == 0
    out = capsys.readouterr().out
    line = next(ln for ln in out.splitlines() if ln.startswith("clean reference"))
    assert "9.80" in line and "n=2" in line
    assert "baseline_s0.json" in line and "baseline_s1.json" in line
    assert "archtest" not in line and "resnet_s0" not in line


# --------------------------------------------------------------------- aggregate comparability
def test_config_disagreements_names_the_keys_that_differ():
    runs = [run_record("t", 0, 9.7, width=32), run_record("t", 1, 9.8, width=64)]
    assert config_disagreements(runs) == ["width"]


def test_config_disagreements_ignores_keys_that_may_differ_between_seeds():
    """seed, tag, quiet and test cannot change the trained model, so they are not disagreements."""
    runs = [run_record("t", 0, 9.7, quiet=True, test=False),
            run_record("t", 1, 9.8, quiet=False, test=True)]
    assert config_disagreements(runs) == []


def test_config_disagreements_catches_a_degrade_difference_under_one_tag():
    runs = [run_record("t", 0, 9.7), run_record("t", 1, 10.9, degrade=SNR_ONLY)]
    assert config_disagreements(runs) == ["degrade"]


def test_duplicate_seeds_are_detected():
    assert duplicate_seeds([run_record("t", 0, 9.7), run_record("t", 0, 9.9),
                            run_record("t", 1, 9.8)]) == [0]
    assert duplicate_seeds([run_record("t", 0, 9.7), run_record("t", 1, 9.8)]) == []


def test_aggregate_refuses_to_average_seeds_with_different_configs(results_dir, capsys):
    """A tag whose runs were trained differently is not a set of seeds, and its sd is not a
    seed-to-seed spread. Skipped with a note that names the offending keys."""
    write_runs(results_dir, [
        run_record("mixed", 0, 9.0, width=32),
        run_record("mixed", 1, 12.0, width=64),
        run_record("clean", 0, 9.7), run_record("clean", 1, 9.8),
    ])
    args = argparse.Namespace(split="auto", out=str(results_dir / "s.md"), boot_seed=0)
    assert evaluate.cmd_aggregate(args) == 0
    out = capsys.readouterr().out

    assert "| mixed" not in out, "an unaveragable tag must not get a row"
    assert "disagree on ['width']" in out
    assert "| clean" in out


def test_aggregate_refuses_to_treat_a_rerun_as_an_extra_seed(results_dir, capsys):
    d = results_dir
    write_runs(d, [run_record("dup", 0, 9.0), run_record("clean", 0, 9.7),
                   run_record("clean", 1, 9.8)])
    (d / "dup_s0_again.json").write_text(json.dumps(run_record("dup", 0, 12.0)))

    args = argparse.Namespace(split="auto", out=str(d / "s.md"), boot_seed=0)
    assert evaluate.cmd_aggregate(args) == 0
    out = capsys.readouterr().out
    assert "| dup" not in out
    assert "appear more than once" in out


# --------------------------------------------------------------------- paired bootstrap pairing
def test_same_records_requires_identical_values_not_merely_equal_lengths():
    a = np.arange(10.0)
    assert same_records(a, a.copy())
    assert not same_records(a, a[::-1].copy()), "same records in a different order is not paired"
    assert not same_records(a, a + 1.0)
    assert not same_records(a, a[:5])


def test_tag_abs_errors_returns_the_reference_ages_it_was_computed_on(results_dir):
    """The caller cannot check cross-tag pairing unless age_true comes back with the errors."""
    preds = results_dir / "preds"
    preds.mkdir(parents=True, exist_ok=True)
    age = np.arange(20.0, 30.0)
    for seed in (0, 1):
        np.savez(preds / f"t_s{seed}_val.npz", age_true=age, age_pred=age + seed + 1,
                 sex_true=np.zeros(10), sex_pred=np.zeros(10))
    got = evaluate.tag_abs_errors("t", [{"seed": 0}, {"seed": 1}], "val")
    assert got is not None
    errs, ref = got
    assert np.allclose(ref, age)
    assert np.allclose(errs, 1.5), "mean of |+1| and |+2| across the two seeds"


def test_tag_abs_errors_rejects_seeds_scored_on_different_records(results_dir):
    preds = results_dir / "preds"
    preds.mkdir(parents=True, exist_ok=True)
    for seed, age in ((0, np.arange(20.0, 30.0)), (1, np.arange(40.0, 50.0))):
        np.savez(preds / f"t_s{seed}_val.npz", age_true=age, age_pred=age + 1,
                 sex_true=np.zeros(10), sex_pred=np.zeros(10))
    assert evaluate.tag_abs_errors("t", [{"seed": 0}, {"seed": 1}], "val") is None
