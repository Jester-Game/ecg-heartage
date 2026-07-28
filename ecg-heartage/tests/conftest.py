"""Shared pytest setup for the ECG heart-age test suite.

Two jobs, both about making the tests runnable rather than about testing anything:

  1. `src/` is a plain directory, not an installed package, so it has to go on sys.path before
     `import model` / `import losses` can work from inside tests/.

  2. The prepared dataset (data/ptbxl_leadI.npz, ~49 MB) is gitignored and is rebuilt from the
     raw PTB-XL download by src/prepare_data.py. A fresh clone therefore does not have it. Tests
     that need the data ask for the `data` fixture, which SKIPS with an actionable message when
     the file is absent. A missing optional artifact is not a regression, and a red suite on
     clone would train people to ignore red suites.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
NPZ = ROOT / "data" / "ptbxl_leadI.npz"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


@pytest.fixture(scope="session")
def data() -> Dict[str, np.ndarray]:
    """The prepared lead-I dataset, loaded once for the whole session.

    np.load on an npz is lazy: every `d["X"]` re-reads and re-decompresses ~49 MB. The arrays are
    pulled into a plain dict here so the ~20 assertions downstream pay that cost once.
    """
    if not NPZ.exists():
        pytest.skip(
            f"dataset not found at {NPZ}. It is gitignored and must be rebuilt locally with "
            f"`python3 src/prepare_data.py` (needs the raw PTB-XL download in data/ptbxl/)."
        )
    with np.load(NPZ) as d:
        return {k: d[k] for k in d.files}
