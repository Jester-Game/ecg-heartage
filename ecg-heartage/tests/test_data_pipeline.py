"""Regression guard on the dataset contract and the two modules that consume it.

src/verify_data.py prints a human-readable report and was run once by hand. That is fine for a
one-off check and useless as a guard: nobody reads a 100-line report before pushing. These tests
encode the same invariants as assertions so that regenerating or editing the npz, or tweaking the
preprocessing in prepare_data.py, fails loudly instead of silently changing what the model is
trained on.

The invariants are not arbitrary. Each one corresponds to a way a published number could be
wrong:
  * z-scoring:      the network has no input normalisation layer, so it assumes unit-scale input.
  * age sentinel:   PTB-XL encodes ages over 89 as 300 for HIPAA reasons. One surviving 300 shifts
                    the training mean and inflates MAE.
  * patient leakage: ~2,900 patients contributed more than one ECG. A single patient straddling
                    train and test means the model can memorise rather than generalise, and every
                    reported metric becomes meaningless.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pytest
import torch

from losses import STRATEGIES, MultiTaskLoss
from model import ECGNet

N_SAMPLES = 1000  # 10 s at fs=100 Hz
SPLITS = {"train": lambda f: f <= 8, "val": lambda f: f == 9, "test": lambda f: f == 10}


def _inference_model(width: int = 32) -> ECGNet:
    """ECGNet in inference mode. train(False) rather than the usual toggle because BatchNorm
    raises on a batch of 1 while it is in training mode, and one of the shape tests uses B=1."""
    model = ECGNet(width=width)
    model.train(False)
    return model


# ---------------------------------------------------------------- shape and dtype


def test_arrays_have_equal_length(data: Dict[str, np.ndarray]) -> None:
    lengths = {k: len(v) for k, v in data.items()}
    assert len(set(lengths.values())) == 1, f"array lengths disagree: {lengths}"


def test_x_shape_and_dtype(data: Dict[str, np.ndarray]) -> None:
    X = data["X"]
    assert X.ndim == 2, f"X should be (N, {N_SAMPLES}), got shape {X.shape}"
    assert X.shape[1] == N_SAMPLES, (
        f"expected {N_SAMPLES} samples per record (10 s at 100 Hz), got {X.shape[1]}. "
        "The model's conv stack is sized for 1000 and will silently produce a different "
        "receptive field at any other length."
    )
    # float32 not float64: 49 MB vs 98 MB, and torch would have to downcast anyway.
    assert X.dtype == np.float32, f"X dtype should be float32, got {X.dtype}"


def test_label_dtypes(data: Dict[str, np.ndarray]) -> None:
    assert data["age"].dtype == np.float32, f"age dtype {data['age'].dtype}"
    assert data["sex"].dtype == np.int64, f"sex dtype {data['sex'].dtype}"
    assert data["fold"].dtype == np.int64, f"fold dtype {data['fold'].dtype}"


# ---------------------------------------------------------------- signal integrity


def test_no_nan_or_inf(data: Dict[str, np.ndarray]) -> None:
    X = data["X"]
    n_nan = int(np.isnan(X).sum())
    n_inf = int(np.isinf(X).sum())
    assert n_nan == 0, f"{n_nan} NaN values in X; gradients would become NaN on the first batch"
    assert n_inf == 0, f"{n_inf} Inf values in X"


def test_per_record_zscored(data: Dict[str, np.ndarray]) -> None:
    """Every record, not just the average record, must be standardised.

    The tolerances are loose relative to what was measured when this test was written
    (max |mean| 1.9e-6, max |std - 1| 4.2e-7) so that float32 accumulation order does not make
    the test flaky, but tight enough that an un-normalised or differently-normalised rebuild
    fails immediately.
    """
    X = data["X"]
    mu = X.mean(axis=1)
    sd = X.std(axis=1)
    worst_mu = float(np.abs(mu).max())
    worst_sd = float(np.abs(sd - 1.0).max())
    assert worst_mu < 1e-3, (
        f"worst per-record mean is {worst_mu:.3e}, expected ~0. The model has no input "
        "normalisation layer, so it depends on this."
    )
    assert worst_sd < 1e-2, f"worst per-record |std - 1| is {worst_sd:.3e}, expected ~0"


def test_no_flat_records(data: Dict[str, np.ndarray]) -> None:
    """A dead lead has zero variance, which z-scoring turns into a divide-by-zero or a constant."""
    sd = data["X"].std(axis=1)
    n_flat = int((sd < 1e-6).sum())
    assert n_flat == 0, f"{n_flat} records are flat (std < 1e-6), i.e. dead lead or all-zero"


# ---------------------------------------------------------------- labels


def test_age_range_and_no_hipaa_sentinel(data: Dict[str, np.ndarray]) -> None:
    """PTB-XL stores ages above 89 as 300 to de-identify them. None may survive."""
    age = data["age"]
    assert float(age.min()) >= 0.0, f"negative age present: min {age.min()}"
    assert float(age.max()) <= 95.0, (
        f"max age is {age.max()}, above the plausible ceiling of 95. PTB-XL uses 300 as a "
        "HIPAA sentinel for ages over 89; prepare_data.py is supposed to drop those records."
    )
    assert not bool((age == 300).any()), "literal HIPAA sentinel value 300 found in age"


def test_sex_is_binary(data: Dict[str, np.ndarray]) -> None:
    uniq = set(np.unique(data["sex"]).tolist())
    assert uniq <= {0, 1}, f"sex should be 0 (male) / 1 (female), found {sorted(uniq)}"
    assert uniq == {0, 1}, f"one sex class is missing entirely: found {sorted(uniq)}"


# ---------------------------------------------------------------- splits


def test_folds_are_1_to_10(data: Dict[str, np.ndarray]) -> None:
    uniq = set(np.unique(data["fold"]).tolist())
    assert uniq <= set(range(1, 11)), f"fold values outside 1..10: {sorted(uniq)}"


def test_all_three_splits_non_empty(data: Dict[str, np.ndarray]) -> None:
    fold = data["fold"]
    sizes = {name: int(mask(fold).sum()) for name, mask in SPLITS.items()}
    empty = [name for name, n in sizes.items() if n == 0]
    assert not empty, f"empty split(s) {empty}; split sizes {sizes}"


def test_no_patient_leakage_across_splits(data: Dict[str, np.ndarray]) -> None:
    """THE test. If this fails, no metric produced by this repo can be trusted.

    PTB-XL has repeat patients. Two ECGs from the same person are far more similar to each other
    than two ECGs from different people of the same age, so a patient present in both train and
    test lets the network score well by recognising the individual instead of learning the
    age biomarker. The failure is silent: the numbers get BETTER, which is exactly why it needs
    an automated guard rather than a manual eyeball.
    """
    fold, pid = data["fold"], data["patient_id"]
    members = {name: np.unique(pid[mask(fold)]) for name, mask in SPLITS.items()}

    leaks: list[str] = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        shared = np.intersect1d(members[a], members[b])
        if len(shared):
            leaks.append(
                f"{a} vs {b}: {len(shared)} shared patient_id(s), e.g. {shared[:5].tolist()}"
            )

    assert not leaks, (
        "PATIENT LEAKAGE DETECTED between splits:\n  "
        + "\n  ".join(leaks)
        + "\nEvery reported age MAE and sex AUC is invalid until this is fixed. The same person "
        "appearing in train and test lets the model identify the patient rather than estimate "
        "age from the ECG, and the resulting scores look better, not worse. Split by patient_id, "
        "never by ecg_id."
    )


def test_repeat_patients_exist(data: Dict[str, np.ndarray]) -> None:
    """Sanity check on the leakage test above.

    If patient_id were unique per record (e.g. accidentally populated with ecg_id), the leakage
    test would pass trivially and guard nothing. Repeat patients must actually be present.
    """
    n_patients = len(np.unique(data["patient_id"]))
    n_records = len(data["patient_id"])
    assert n_patients < n_records, (
        f"{n_patients} unique patient_id for {n_records} records. Repeat patients are expected "
        "in PTB-XL; one-id-per-record suggests patient_id was filled with the wrong column, "
        "which would make the leakage test vacuous."
    )


def test_ecg_id_is_unique(data: Dict[str, np.ndarray]) -> None:
    ecg_id = data["ecg_id"]
    assert len(np.unique(ecg_id)) == len(ecg_id), "ecg_id contains duplicates; records were doubled"


# ---------------------------------------------------------------- module smoke tests


@pytest.mark.parametrize("batch", [1, 4])
def test_model_forward_shapes(batch: int) -> None:
    model = _inference_model()
    with torch.no_grad():
        age, sex = model(torch.randn(batch, 1, N_SAMPLES))
    assert age.shape == (batch,), f"age head returned {tuple(age.shape)}, expected ({batch},)"
    assert sex.shape == (batch,), f"sex head returned {tuple(sex.shape)}, expected ({batch},)"
    assert torch.isfinite(age).all() and torch.isfinite(sex).all()


def test_model_accepts_real_data(data: Dict[str, np.ndarray]) -> None:
    """Guards the seam between the npz layout and the model's expected input shape."""
    batch = torch.from_numpy(data["X"][:8]).unsqueeze(1)  # (8, 1000) -> (8, 1, 1000)
    assert batch.shape == (8, 1, N_SAMPLES)
    model = _inference_model()
    with torch.no_grad():
        age, sex = model(batch)
    assert age.shape == (8,) and sex.shape == (8,)


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_loss_strategies_return_finite_scalar(strategy: str) -> None:
    loss_fn = MultiTaskLoss(strategy=strategy, age_scale=16.8, fixed_w=20.0)
    age_loss = torch.tensor(15.0)  # L1 in years, realistic starting magnitude
    sex_loss = torch.tensor(0.69)  # BCE in nats at chance
    out = loss_fn(age_loss, sex_loss)
    assert out.ndim == 0, f"{strategy} returned shape {tuple(out.shape)}, expected a scalar"
    assert torch.isfinite(out), f"{strategy} returned non-finite loss {out}"
    weights = loss_fn.weights()
    assert set(weights) == {"age", "sex"}
    assert all(np.isfinite(v) for v in weights.values()), f"non-finite weights {weights}"


@pytest.mark.parametrize("bad_scale", [0.0, -1.0])
def test_normalize_rejects_non_positive_age_scale(bad_scale: float) -> None:
    """age_scale is a divisor, so <= 0 is either a divide-by-zero or a sign flip on the age term."""
    with pytest.raises(ValueError, match="age_scale"):
        MultiTaskLoss(strategy="normalize", age_scale=bad_scale)


def test_unknown_strategy_rejected() -> None:
    with pytest.raises(ValueError, match="strategy"):
        MultiTaskLoss(strategy="magic")
