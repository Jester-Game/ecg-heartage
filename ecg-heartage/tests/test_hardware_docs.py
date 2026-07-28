"""Regression tests for the hardware documentation and the capture firmware.

Why a test file for prose. An adversarial review of `hardware/` found five defects, and four of
them were wrong *numbers or claims in Markdown* rather than wrong code: an electrode topology the
board cannot support, a mounting-hole inset that would have put bosses 20 mm out, a price
attributed to the wrong date, a design rule that disagreed with its own worked example. None of
those can fail a normal test suite, so all of them survived until a human read the files with a
datasheet open. These tests pin the corrected facts so a future edit that reintroduces one fails
here instead of on a bench six months later.

The firmware half is a real behavioural test: `ecg_capture.ino` is compiled with `g++` against
Arduino stubs in both leads-off modes and its refusal logic is exercised. That is the fix that
actually changes device behaviour, so it gets an executable test rather than a grep.
"""
from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
HW = ROOT / "hardware"
BOM = HW / "BOM.md"
CAD = HW / "CAD-SOURCES.md"
FW_README = HW / "firmware" / "README.md"
SKETCH = HW / "firmware" / "ecg_capture" / "ecg_capture.ino"


def read(path: Path) -> str:
    if not path.is_file():
        pytest.fail(f"missing hardware document: {path}")
    return path.read_text()


# --------------------------------------------------------------------------- topology
# The AD8232 datasheet (Rev. A, p.18-19) states that dc leads-off detection "is used in
# three-electrode configurations only", and that in ac mode "the LOD- pin is not used and remains
# in a logic low state". SparkFun's own Eagle schematic shows R19 (0 ohm, AC/!DC to GND) fitted
# and R20 (to 3.3 V) DNP, so an unmodified SEN-12650 is dc mode and therefore three-electrode.
def test_docs_state_the_three_electrode_default() -> None:
    """Every hardware doc must name the default topology, because it sets the pad count."""
    for path in (BOM, CAD, FW_README):
        text = read(path).lower()
        assert "three-electrode" in text or "three electrodes" in text, (
            f"{path.name} does not mention the three-electrode topology at all"
        )
        assert "r19" in text and "r20" in text, (
            f"{path.name} states a topology without citing the AC/DC strap that decides it"
        )


def test_docs_do_not_promise_two_pads_on_a_stock_board() -> None:
    """The old headline claim. A two-pad build needs the ac-mode rework, not just wiring."""
    bom = read(BOM)
    assert "Two stainless thumb pads (or two gel electrodes" not in bom
    # The ac-mode alternative must be documented as a rework, not silently dropped.
    assert "R19" in bom and "R20" in bom
    assert "rework" in bom.lower()


def test_firmware_readme_checklist_is_mode_aware() -> None:
    """The old checklist asked for both lo_p and lo_m to toggle, impossible in ac mode."""
    text = read(FW_README)
    assert "confirm `lo_p` and `lo_m` both read 1" not in text
    assert "lo_m` should read **0**" in text, (
        "the bring-up checklist must say that lo_m stays 0 in ac mode"
    )


def test_sketch_has_an_explicit_leads_off_mode() -> None:
    src = read(SKETCH)
    assert "LEADS_OFF_MODE" in src
    assert "LEADS_OFF_DC" in src and "LEADS_OFF_AC" in src
    # The default must be dc, because that is how the board ships.
    assert re.search(r"#define\s+LEADS_OFF_MODE\s+LEADS_OFF_DC", src), (
        "the sketch's default leads-off mode must be dc, matching an unmodified SEN-12650"
    )


# --------------------------------------------------------------------------- dimensions
def test_pi5_hole_inset_is_not_symmetric() -> None:
    """85 - 58 = 27, so the Pi 5 holes cannot be 3.5 mm from both short edges.

    The Pi Zero 2 W row IS symmetric (65 - 58 = 7, 30 - 23 = 7) and must stay that way; it is the
    similarity between the two boards that made the original error easy to make.
    """
    text = read(CAD)
    pi5_rows = [ln for ln in text.splitlines() if "| Pi 5 " in ln or "| Pi 5|" in ln]
    assert pi5_rows, "no Pi 5 row found in CAD-SOURCES.md"
    for row in pi5_rows:
        assert "3.5 mm all round" not in row, f"Pi 5 row still claims a symmetric inset: {row}"
        assert "23.5" in row, f"Pi 5 row does not carry the 23.5 mm inset: {row}"
    # And the arithmetic that proves it has to be shown, not just asserted.
    assert "85 - 58 = 27" in text

    zero_rows = [ln for ln in text.splitlines() if "| Pi Zero 2 W " in ln]
    assert zero_rows, "no Pi Zero 2 W row found"
    assert any("3.5 mm" in row for row in zero_rows), (
        "the Zero 2 W inset is genuinely 3.5 mm all round and must not be 'corrected' too"
    )
    # Both derivations must remain arithmetically true.
    assert 56 - 49 == 2 * 3.5
    assert 85 - 58 - 3.5 == 23.5
    assert 65 - 58 == 2 * 3.5 and 30 - 23 == 2 * 3.5


def test_boss_od_rule_matches_its_own_example() -> None:
    """`hole + 3 mm` must produce the numbers the same paragraph quotes."""
    text = read(CAD)
    m = re.search(r"Boss outside diameter: hole diameter \+ (\d+(?:\.\d+)?) mm", text)
    assert m, "the boss OD rule is gone or reworded; check the examples still follow it"
    margin = float(m.group(1))
    for hole, expected in ((3.302, 6.3), (2.7, 5.7)):
        assert round(hole + margin, 1) == expected
        assert f"{expected} mm OD" in text or f"{expected} mm OD" in text.replace("  ", " "), (
            f"the {expected} mm OD example for a {hole} mm hole is missing"
        )
    assert "6.5 mm OD for the AD8232" not in text


# --------------------------------------------------------------------------- citations
def test_pi5_price_history_matches_the_cited_source() -> None:
    """Notebookcheck gives the immediately preceding 2 GB price as $55 (effective 2025-12-01).

    $50 was the 2024 launch price, two increases earlier, and citing it as "the earlier price"
    misrepresents the source that is linked three lines away.
    """
    text = read(BOM)
    assert "up from the earlier $50" not in text
    assert "$55" in text and "2025-12-01" in text


def test_adafruit_cad_parts_entry_count_distinguishes_files_from_folders() -> None:
    """The GitHub root tree is 469 directories plus 3 files, not 472 folders."""
    text = read(CAD)
    assert "469" in text
    assert "472 top-level folders" not in text
    assert "472 folders" not in text


# --------------------------------------------------------------------------- firmware behaviour
STUB_ARDUINO_H = r"""
#ifndef ARDUINO_STUB_H
#define ARDUINO_STUB_H
#include <cstdint>
#include <cstdio>
#include <cstdarg>
#include <string>
#include <vector>
#define ESP_ARDUINO_VERSION_MAJOR 3
#define HIGH 1
#define LOW 0
#define INPUT 0
#define OUTPUT 1
#define ADC_11db 3
#define IRAM_ATTR
#define F(x) (x)
typedef struct hw_timer_s hw_timer_t;
typedef int portMUX_TYPE;
#define portMUX_INITIALIZER_UNLOCKED 0
extern int stub_lo_p;
extern int stub_lo_m;
extern unsigned long stub_millis;
extern std::string stub_serial_text;
/* Entering a critical section in the capture loop stands in for the timer having fired. */
#define portENTER_CRITICAL(mux) do { tick_pending = true; } while (0)
#define portEXIT_CRITICAL(mux) do { } while (0)
#define portENTER_CRITICAL_ISR(mux) do { } while (0)
#define portEXIT_CRITICAL_ISR(mux) do { } while (0)
inline unsigned long millis() { return stub_millis += 100; }
inline void pinMode(int, int) {}
inline void digitalWrite(int, int) {}
inline int digitalRead(int pin) {
  if (pin == 32) return stub_lo_p;
  if (pin == 33) return stub_lo_m;
  return LOW;
}
inline int analogRead(int) { static int i = 0; return 2048 + ((i++ % 97) * 7); }
inline void analogReadResolution(int) {}
inline void analogSetPinAttenuation(int, int) {}
inline hw_timer_t *timerBegin(uint32_t) { return (hw_timer_t *)1; }
inline void timerAttachInterrupt(hw_timer_t *, void (*)()) {}
inline void timerAlarm(hw_timer_t *, uint64_t, bool, uint64_t) {}
inline void timerDetachInterrupt(hw_timer_t *) {}
inline void timerEnd(hw_timer_t *) {}
class SerialStub {
 public:
  void begin(unsigned long) {}
  operator bool() const { return true; }
  void println() { stub_serial_text += "\n"; }
  void println(const char *s) { stub_serial_text += s; stub_serial_text += "\n"; }
  void print(const char *s) { stub_serial_text += s; }
  void print(char c) { stub_serial_text += c; }
  void print(float v, int digits) {
    char b[64]; snprintf(b, sizeof(b), "%.*f", digits, (double)v); stub_serial_text += b;
  }
  int printf(const char *fmt, ...) {
    char b[1024]; va_list ap; va_start(ap, fmt);
    int n = vsnprintf(b, sizeof(b), fmt, ap); va_end(ap);
    stub_serial_text += b; return n;
  }
  int available() { return 0; }
  int read() { return -1; }
};
extern SerialStub Serial;
#endif
"""

HARNESS_CPP = r"""
#include "Arduino.h"
int stub_lo_p = LOW;
int stub_lo_m = LOW;
unsigned long stub_millis = 0;
std::string stub_serial_text;
SerialStub Serial;
#include "ecg_capture.ino"
int main(int argc, char **argv) {
  if (argc > 1) stub_lo_p = atoi(argv[1]);
  if (argc > 2) stub_lo_m = atoi(argv[2]);
  setup();
  stub_serial_text.clear();
  record();
  fputs(stub_serial_text.c_str(), stdout);
  return 0;
}
"""


def _build(tmp_path: Path, ac_mode: bool) -> Path:
    """Compile the real sketch against the stubs. Returns the executable."""
    (tmp_path / "Arduino.h").write_text(STUB_ARDUINO_H)
    (tmp_path / "harness.cpp").write_text(HARNESS_CPP)
    shutil.copy(SKETCH, tmp_path / "ecg_capture.ino")
    exe = tmp_path / ("harness_ac" if ac_mode else "harness_dc")
    cmd = ["g++", "-std=c++17", "-O2", "-Wall", "-Werror", "-I", str(tmp_path)]
    if ac_mode:
        cmd.append("-DLEADS_OFF_MODE=1")
    cmd += ["-x", "c++", str(tmp_path / "harness.cpp"), "-o", str(exe)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"sketch failed to compile:\n{proc.stderr}"
    assert proc.stderr.strip() == "", f"sketch compiled with warnings:\n{proc.stderr}"
    return exe


def _run(exe: Path, lo_p: int, lo_m: int) -> str:
    return subprocess.run([str(exe), str(lo_p), str(lo_m)],
                          capture_output=True, text=True).stdout


@pytest.fixture(scope="module")
def gpp() -> str:
    path = shutil.which("g++")
    if path is None:
        pytest.skip("g++ not available; the sketch cannot be compiled on this machine")
    return path


def test_dc_mode_refuses_on_either_leads_off_pin(gpp: str, tmp_path: Path) -> None:
    """Three-electrode mode: both LO+ and LO- carry information, so both must block."""
    exe = _build(tmp_path, ac_mode=False)
    assert "#leads_off=dc electrodes=3" in _run(exe, 0, 0)
    for lo_p, lo_m in ((1, 0), (0, 1), (1, 1)):
        out = _run(exe, lo_p, lo_m)
        assert "#ERROR leads_off" in out, f"dc mode recorded with lo_p={lo_p} lo_m={lo_m}"
        assert "#BEGIN" not in out


def test_ac_mode_ignores_lo_minus(gpp: str, tmp_path: Path) -> None:
    """Two-electrode mode: LO- is tied low by the part, so polling it is a permanent false alarm.

    This is the regression that matters. With the old unconditional `LO+ || LO-` test, a correctly
    built ac-mode device would be indistinguishable from a broken one: a pin that is low by design
    would have been read as a lead that never comes off, and the bring-up checklist would have
    demanded a 0-to-1 transition on it that the silicon cannot produce.
    """
    exe = _build(tmp_path, ac_mode=True)
    out = _run(exe, 0, 1)
    assert "#ERROR" not in out, "ac mode refused to record because of a pin it must ignore"
    assert "#BEGIN" in out and "#END n=1000" in out
    assert "#leads_off=ac electrodes=2" in out

    out = _run(exe, 1, 0)
    assert "#ERROR leads_off" in out, "ac mode ignored LO+, which is its only leads-off signal"
    assert "not which one" in out, "ac mode must not claim to know which electrode came off"


def test_record_carries_the_topology_into_the_capture(gpp: str, tmp_path: Path) -> None:
    """A recording has to say which topology produced it; the npz is what outlives the bench."""
    exe = _build(tmp_path, ac_mode=False)
    out = _run(exe, 0, 0)
    header = [ln for ln in out.splitlines() if ln.startswith("#leads_off=")]
    assert header == ["#leads_off=dc electrodes=3"], out
    # record_to_npz.py harvests key=value pairs off comment lines, so these must be parseable.
    pairs = dict(tok.split("=", 1) for tok in header[0][1:].split())
    assert pairs == {"leads_off": "dc", "electrodes": "3"}
