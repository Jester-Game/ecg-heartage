"""Convert CODE-15% into the exact representation our PTB-XL model was trained on.

The whole point of an external validation is that the model sees the same KIND of input it was
trained on, differing only in the population. So every transform here exists to satisfy the
contract from prepare_data.py: 1000 samples, 10 s, 100 Hz, lead I only, z-scored per record.

Three things about CODE-15% make that non-trivial, and getting any of them wrong would silently
corrupt the comparison rather than raise an error:

1. ZERO PADDING. Tracings are (N, 4096, 12) at 400 Hz. A 10 s record is 4000 real samples and a
   7 s record is 2800, both padded with zeros on BOTH sides to reach 4096. Decimating the padded
   array would feed the network fabricated flatline at the edges, and flatline is not a neutral
   input: it changes the per-record mean and std, and the model has never seen it.

2. SAMPLE RATE. 400 Hz here versus 100 Hz in training. Naive slicing would alias muscle noise
   down into the ECG band, so we decimate with a proper anti-aliasing filter.

3. DC OFFSET. Records are not centred (observed ranges like 3.2 to 6.0 mV). Per-record z-scoring
   removes this, which is also what the device firmware does.

Records whose real span is too short to yield 1000 samples at 100 Hz are REJECTED rather than
padded or stretched. Inventing data to hit a shape is how you get a result that is really an
artifact of your own preprocessing.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.signal import decimate
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
CODE15 = ROOT / "data" / "code15"
HDF5_DIR = CODE15 / "hdf5"

FS_SRC, FS_DST = 400, 100
DECIM = FS_SRC // FS_DST           # 4
TARGET_LEN = 1000                  # 10 s at 100 Hz, the trained contract
MIN_SRC_SAMPLES = TARGET_LEN * DECIM  # 4000 real samples needed before decimation
LEAD_I = 0                         # DI is first in {DI, DII, DIII, AVR, AVL, AVF, V1..V6}


def nonzero_span(rec12: np.ndarray) -> tuple[int, int]:
    """Find the real (unpadded) region using ALL 12 leads.

    Using one lead would be fragile: an individual lead can legitimately sit near zero for a
    stretch, whereas all twelve being exactly zero is padding.
    """
    active = np.nonzero(np.abs(rec12).sum(axis=1) > 0)[0]
    if active.size == 0:
        return 0, 0
    return int(active[0]), int(active[-1]) + 1


def process_part(path: Path, chunk: int = 1000):
    """Yield (exam_id, lead_I_1000samples) for every usable record in one HDF5 part."""
    with h5py.File(path, "r") as f:
        ids = np.asarray(f["exam_id"])
        tr = f["tracings"]
        n = tr.shape[0]
        kept_id, kept_x = [], []
        stats = {"total": n, "too_short": 0, "all_zero": 0, "flat": 0, "kept": 0}

        for start in tqdm(range(0, n, chunk), desc=path.name, leave=False):
            block = tr[start:start + chunk]          # (c, 4096, 12)
            for j in range(block.shape[0]):
                rec = block[j]
                lo, hi = nonzero_span(rec)
                if hi - lo == 0:
                    stats["all_zero"] += 1
                    continue
                if hi - lo < MIN_SRC_SAMPLES:
                    stats["too_short"] += 1
                    continue

                seg = rec[lo:hi, LEAD_I].astype(np.float64)
                # Anti-aliased decimation. zero_phase avoids a group-delay shift that would
                # misalign beats relative to the training distribution.
                ds = decimate(seg, DECIM, ftype="fir", zero_phase=True)
                if ds.size < TARGET_LEN:
                    stats["too_short"] += 1
                    continue
                # Centre crop: the middle of a recording is the least likely to contain
                # lead-attachment transients.
                off = (ds.size - TARGET_LEN) // 2
                x = ds[off:off + TARGET_LEN]

                sd = x.std()
                if not np.isfinite(x).all() or sd < 1e-8:
                    stats["flat"] += 1
                    continue
                x = (x - x.mean()) / sd

                kept_id.append(int(ids[start + j]))
                kept_x.append(x.astype(np.float32))
                stats["kept"] += 1

    return np.array(kept_id, dtype=np.int64), np.asarray(kept_x, dtype=np.float32), stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=CODE15 / "code15_leadI.npz")
    ap.add_argument("--parts", type=int, nargs="*", default=None,
                    help="which part numbers to load; default = every extracted hdf5")
    args = ap.parse_args()

    files = sorted(HDF5_DIR.glob("exams_part*.hdf5"))
    if args.parts is not None:
        want = {f"exams_part{p}.hdf5" for p in args.parts}
        files = [f for f in files if f.name in want]
    if not files:
        raise SystemExit(f"no hdf5 files in {HDF5_DIR}. Unzip the parts first.")

    print(f"loading {len(files)} part(s): {[f.name for f in files]}")
    all_id, all_x, agg = [], [], {}
    for p in files:
        ids, xs, st = process_part(p)
        all_id.append(ids); all_x.append(xs)
        for k, v in st.items():
            agg[k] = agg.get(k, 0) + v
        print(f"  {p.name}: kept {st['kept']:,}/{st['total']:,} "
              f"(too_short {st['too_short']:,}, all_zero {st['all_zero']:,}, flat {st['flat']:,})")

    exam_id = np.concatenate(all_id)
    X = np.concatenate(all_x)

    meta = pd.read_csv(CODE15 / "exams.csv").set_index("exam_id")
    missing = ~np.isin(exam_id, meta.index.values)
    if missing.any():
        raise SystemExit(f"{missing.sum()} exam_ids absent from exams.csv; refusing to guess")
    m = meta.loc[exam_id]

    np.savez_compressed(
        args.out,
        X=X,
        exam_id=exam_id,
        age=m.age.to_numpy(np.float32),
        # exams.csv gives is_male; our model was trained with sex 0=male, 1=female,
        # so invert here rather than at every call site.
        sex=(~m.is_male.to_numpy(bool)).astype(np.int64),
        patient_id=m.patient_id.to_numpy(np.int64),
        death=m.death.astype("float32").to_numpy(),      # NaN where not a first exam
        timey=m.timey.astype("float32").to_numpy(),
        normal_ecg=m.normal_ecg.astype("float32").to_numpy(),
        nn_predicted_age=m.nn_predicted_age.to_numpy(np.float32),
    )

    n_death = int(np.nansum(m.death.to_numpy(dtype="float64")))
    print(f"\nsaved {args.out}")
    print(f"  X {X.shape} float32, {X.nbytes / 1e6:.0f} MB uncompressed")
    print(f"  kept {agg['kept']:,} of {agg['total']:,} "
          f"({100 * agg['kept'] / agg['total']:.1f}%)")
    print(f"  patients {m.patient_id.nunique():,}, "
          f"with mortality label {int(m.death.notna().sum()):,}, deaths {n_death:,}")
    print(f"  age mean {m.age.mean():.1f} range {m.age.min():.0f}-{m.age.max():.0f}, "
          f"female fraction {(~m.is_male).mean():.3f}")


if __name__ == "__main__":
    main()
