"""Turn one serial capture from ecg_capture.ino into an npz the trained model can read.

WHY THIS FILE EXISTS
The firmware emits a framed CSV block over a serial port. Something has to get that block onto
disk in exactly the layout src/train_baseline.py loads, or the hardware arm of the experiment
stalls at the last inch. That layout is not negotiable and not obvious from the CSV alone:
X must be float32 with shape (N, 1000), and the record must be z-scored.

This script is also the last place a bad recording can be caught before it becomes a number in
a results table. A truncated capture, a firmware change that alters the sample count, a
flatlined trace: all of them produce a file that looks fine and a prediction that is wrong but
plausible. So every check here is deliberately fatal rather than a warning.

Usage:
    python3 record_to_npz.py --port /dev/tty.usbserial-0001 --out rec01.npz
    python3 record_to_npz.py --from-file capture.csv --out rec01.npz --age 34 --sex 0
    python3 record_to_npz.py --list-ports

Dependencies: numpy always, pyserial only when reading from a live port.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# pyserial is imported lazily so that --from-file, which is how the parser gets tested and how
# a saved capture gets reprocessed, works on a machine that has never seen the package.
try:
    import serial  # type: ignore
    from serial.tools import list_ports  # type: ignore
except ImportError:  # pragma: no cover - depends on the host environment
    serial = None
    list_ports = None

PYSERIAL_HINT = (
    "pyserial is not installed, so this script cannot read from a serial port.\n"
    "  Install it with:      python3 -m pip install pyserial\n"
    "  Or work offline:      capture the serial text to a file yourself (any terminal\n"
    "                        program will do) and pass it with --from-file capture.csv"
)

# Must match the firmware and, more importantly, the model. ECGNet takes (B, 1, 1000).
EXPECTED_N = 1000
EXPECTED_FS = 100

BEGIN = "#BEGIN"
END = "#END"

# The device z-scores before sending. If what arrives is far from mean 0 / std 1, the firmware
# and this script disagree about the contract, and that is worth stopping over rather than
# quietly renormalising and hiding it.
ZSCORE_TOL = 1e-3


class CaptureError(RuntimeError):
    """Raised when the received text is not a complete, usable record."""


# --------------------------------------------------------------------------- input
def read_from_file(path: Path) -> str:
    if not path.is_file():
        raise CaptureError(f"no such file: {path}")
    return path.read_text(errors="replace")


def read_from_serial(port: str, baud: int, timeout_s: float, trigger: str) -> str:
    """Trigger a recording and read until the END marker or the deadline.

    We stop on the marker rather than on a byte count because the device also emits comment
    and error lines whose length we cannot predict.
    """
    if serial is None:
        raise CaptureError(PYSERIAL_HINT)

    # A short per-read timeout with an outer deadline, so a device that goes silent mid-record
    # fails after timeout_s rather than hanging forever on a blocking read.
    with serial.Serial(port, baud, timeout=1.0) as ser:
        # Opening the port resets many ESP32 boards. Give the bootloader time and drop its
        # chatter, otherwise the banner ends up interleaved with the data block.
        time.sleep(2.0)
        ser.reset_input_buffer()

        if trigger:
            ser.write(trigger.encode())
            ser.flush()

        chunks: list[str] = []
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            line = ser.readline().decode(errors="replace")
            if not line:
                continue
            chunks.append(line)
            sys.stderr.write(line if line.startswith("#") else "")
            if line.startswith(END):
                return "".join(chunks)
            if line.startswith("#ERROR"):
                raise CaptureError(f"device refused to record: {line.strip()}")
        raise CaptureError(
            f"timed out after {timeout_s:.0f}s without seeing '{END}'. "
            "Check the baud rate, and that the sketch is the one running on the board."
        )


# --------------------------------------------------------------------------- parsing
def parse_capture(text: str) -> tuple[np.ndarray, dict[str, str]]:
    """Extract the sample vector and the device's key=value metadata from a raw capture."""
    meta: dict[str, str] = {}
    values: list[str] = []
    errors: list[str] = []
    in_block = False
    saw_end = False

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("#ERROR"):
            # The device already diagnosed the problem (leads off, missed ticks, flatline).
            # Its message is far more useful than anything inferred from a missing marker.
            errors.append(line)
            continue
        if line.startswith(BEGIN):
            if in_block:
                raise CaptureError("two '#BEGIN' markers before an '#END'; capture is garbled")
            in_block = True
            continue
        if line.startswith(END):
            if not in_block:
                raise CaptureError("'#END' arrived before any '#BEGIN'")
            in_block = False
            saw_end = True
            _absorb_meta(line[len(END):], meta)
            continue
        if line.startswith("#"):
            # Comment lines carry the device config and diagnostics. Harvest any key=value
            # pairs; they go into the npz so a recording stays self-describing.
            _absorb_meta(line[1:], meta)
            continue
        if in_block:
            values.append(line)

    if not saw_end:
        if errors:
            raise CaptureError("device refused to record: " + "; ".join(errors))
        raise CaptureError(
            "no complete record found (missing '#BEGIN' ... '#END'). "
            "The capture is truncated, or the device never started."
        )

    # Accept both comma-separated and one-per-line, so a capture pasted from any terminal
    # program parses the same way the live serial read does.
    flat = ",".join(values).replace("\n", ",")
    tokens = [t for t in (tok.strip() for tok in flat.split(",")) if t]
    try:
        x = np.array([float(t) for t in tokens], dtype=np.float32)
    except ValueError as exc:
        raise CaptureError(f"non-numeric value inside the data block: {exc}") from None
    return x, meta


def _absorb_meta(fragment: str, meta: dict[str, str]) -> None:
    for token in fragment.split():
        if "=" in token:
            k, _, v = token.partition("=")
            if k:
                meta[k] = v


# --------------------------------------------------------------------------- validation
def validate(x: np.ndarray, meta: dict[str, str]) -> None:
    """Fail loudly on anything that would make this record incompatible with the model."""
    if x.size != EXPECTED_N:
        raise CaptureError(
            f"expected exactly {EXPECTED_N} samples, got {x.size}. "
            "The model input length is fixed; a short or long record cannot be used."
        )
    declared = meta.get("n")
    if declared is not None and declared.isdigit() and int(declared) != x.size:
        raise CaptureError(
            f"device declared n={declared} but {x.size} samples arrived; capture is truncated"
        )
    fs = meta.get("fs_out")
    if fs is not None and fs.isdigit() and int(fs) != EXPECTED_FS:
        raise CaptureError(
            f"device reports fs_out={fs} Hz, model requires {EXPECTED_FS} Hz. "
            "Resampling here would be guesswork; fix the firmware instead."
        )
    if not np.all(np.isfinite(x)):
        n_bad = int((~np.isfinite(x)).sum())
        raise CaptureError(f"{n_bad} non-finite sample(s) in the record")
    if float(x.std()) < 1e-6:
        raise CaptureError("record is flat; z-scoring it would amplify quantisation noise only")


def zscore(x: np.ndarray) -> np.ndarray:
    """Same normalisation as src/prepare_data.py, 1e-8 guard included."""
    return ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)


# --------------------------------------------------------------------------- output
def save_npz(path: Path, x: np.ndarray, meta: dict[str, str], age: float | None,
             sex: int | None, source: str) -> None:
    """Write in the layout src/train_baseline.py already knows how to load."""
    payload: dict[str, Any] = {
        "X": x.reshape(1, EXPECTED_N).astype(np.float32),
        "fs": np.int64(EXPECTED_FS),
        "source": np.str_(source),
        # Device metadata travels with the recording. Six months later, "which firmware
        # settings produced this trace" is a question you will actually need answered.
        "device_meta": np.str_(" ".join(f"{k}={v}" for k, v in sorted(meta.items()))),
    }
    # Labels are optional because a self-recording has a known age and sex, while a demo
    # recording from a stranger has neither and must not carry fabricated ones.
    if age is not None:
        payload["age"] = np.array([age], dtype=np.float32)
    if sex is not None:
        payload["sex"] = np.array([sex], dtype=np.int64)

    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


# --------------------------------------------------------------------------- cli
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Read one ECG capture from ecg_capture.ino and save it as an npz.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    src = p.add_mutually_exclusive_group()
    src.add_argument("--port", help="serial port, e.g. /dev/tty.usbserial-0001 or COM3")
    src.add_argument("--from-file", type=Path, help="parse a previously saved capture instead")
    p.add_argument("--list-ports", action="store_true", help="list serial ports and exit")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--timeout", type=float, default=45.0,
                   help="seconds to wait for a complete record")
    p.add_argument("--trigger", default="r",
                   help="byte(s) sent to start a recording; empty string to send nothing")
    p.add_argument("--out", type=Path, default=Path("recording.npz"))
    p.add_argument("--age", type=float, default=None, help="true age in years, if known")
    p.add_argument("--sex", type=int, choices=(0, 1), default=None,
                   help="0 = male, 1 = female (PTB-XL convention)")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.list_ports:
        if list_ports is None:
            print(PYSERIAL_HINT, file=sys.stderr)
            return 2
        found = list(list_ports.comports())
        if not found:
            print("no serial ports found")
        for p in found:
            print(f"{p.device}\t{p.description}")
        return 0

    if not args.port and not args.from_file:
        print("give either --port or --from-file (or --list-ports)", file=sys.stderr)
        return 2

    try:
        if args.from_file:
            text = read_from_file(args.from_file)
            source = str(args.from_file)
        else:
            text = read_from_serial(args.port, args.baud, args.timeout, args.trigger)
            source = f"{args.port}@{args.baud}"

        x, meta = parse_capture(text)
        validate(x, meta)
    except CaptureError as exc:
        print(f"[fail] {exc}", file=sys.stderr)
        return 1

    # The device already z-scored. Re-doing it here is cheap and makes the file correct even
    # if the firmware ever regresses, but the deviation is reported rather than swallowed:
    # a device that ships un-normalised data is a bug, not something to paper over.
    mu, sd = float(x.mean()), float(x.std())
    if abs(mu) > ZSCORE_TOL or abs(sd - 1.0) > ZSCORE_TOL:
        print(f"[warn] received record is not unit-normal (mean={mu:+.2e} std={sd:.6f}); "
              "renormalising here, but check the firmware", file=sys.stderr)
    x = zscore(x)

    save_npz(args.out, x, meta, args.age, args.sex, source)

    print(f"[ok]   samples      {x.size} @ {EXPECTED_FS} Hz = {x.size / EXPECTED_FS:.2f} s")
    print(f"[ok]   z-score      mean={float(x.mean()):+.2e}  std={float(x.std()):.6f}")
    print(f"[ok]   range        [{float(x.min()):+.3f}, {float(x.max()):+.3f}]")
    if meta:
        print(f"[ok]   device       {' '.join(f'{k}={v}' for k, v in sorted(meta.items()))}")
    labels = []
    if args.age is not None:
        labels.append(f"age={args.age:g}")
    if args.sex is not None:
        labels.append(f"sex={args.sex} ({'female' if args.sex else 'male'})")
    print(f"[ok]   labels       {' '.join(labels) if labels else 'none (unlabelled recording)'}")
    print(f"[ok]   wrote        {args.out}  X float32 (1, {EXPECTED_N})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
