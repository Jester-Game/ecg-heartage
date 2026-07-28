# Acquisition firmware: capturing an ECG the model can actually read

> **NONE OF THIS HAS BEEN TESTED ON HARDWARE.** There is no AD8232 and no ESP32 in hand, and
> the sketch has never been compiled by the Arduino toolchain or run on a device. Pin numbers,
> the ESP32 timer and ADC APIs, and every timing claim are proposals to be verified on first
> bring-up, not measured results.
>
> What **has** been verified on this machine, with real output pasted below: the sketch compiles
> cleanly as C++ under `g++ -Wall` against Arduino stubs, and its capture, filter, decimation and
> z-score path was **executed on the host** and agrees with an independent numpy implementation
> to 1e-5. The filter response and the aliasing argument were measured. `record_to_npz.py` was
> run end to end on the compiled sketch's actual output, and the resulting npz was fed through
> `ECGNet`. See [What was and was not tested](#what-was-and-was-not-tested) for the precise
> boundary, which matters: the ESP32 timer calls were **stubbed out**, so they are compiled but
> not validated.

---

## The compatibility contract

The project's entire claim rests on one comparison: a network trained on PTB-XL (clinical
12-lead machines, lead I extracted, 100 Hz) evaluated on recordings from a cheap single-lead
front-end. **That comparison is only valid if the device hands the model an input drawn from the
same representation the model was trained on.** If the device silently delivers something else,
the cross-device experiment does not measure the front-end's fidelity, it measures a firmware
bug, and nothing downstream can tell the difference.

So these are requirements, not preferences. All three come directly from
`src/prepare_data.py` and the data contract it produced.

### 1. Exactly 1000 samples, exactly 10.00 seconds, therefore exactly 100 Hz

`ECGNet` takes a `(B, 1, 1000)` tensor. The length is structural: it is fixed by the
convolution stack and the adaptive pool, so 999 samples is not a slightly worse record, it is a
shape error. Less obviously, the **time base** is part of the contract too. The network has no
sample-rate input; it infers rhythm from sample spacing alone. A record that is nominally 10 s
but actually spans 11 s of heartbeats presents a 60 bpm subject as roughly 66 bpm, and heart
rate is one of the strongest age correlates in the signal. That error is systematic, so it
pushes every prediction the same direction rather than averaging out across recordings.

### 2. Per-record z-scoring

`src/prepare_data.py` normalises each record independently:

```python
mu = X.mean(axis=1, keepdims=True)
sd = X.std(axis=1, keepdims=True) + 1e-8
X = (X - mu) / sd
```

The firmware performs the identical operation, `1e-8` guard included, and `record_to_npz.py`
does it again on the host as a cheap safeguard. This is what makes cross-device transfer
possible at all: the absolute millivolt scale of a hobby front-end has no relationship to a
clinical machine's, and z-scoring removes per-record offset and gain so only the *shape* of the
trace reaches the model.

One consequence is worth internalising: because the divisor is the record's own standard
deviation, **any artifact large enough to dominate the variance shrinks the real ECG**. A
baseline wander excursion from thumb pressure does not sit politely alongside the QRS, it
rescales it toward zero. This is why the sketch waits for the analog high-pass to settle and
refuses flatlined records.

### 3. Sample at 500 Hz and decimate to 100 Hz with a real anti-aliasing filter

**Do not call `analogRead()` 100 times a second.** Sampling directly at 100 Hz is the single
easiest way to invalidate the whole experiment, and the damage is invisible in the resulting
trace.

At 100 Hz, Nyquist is 50 Hz. Content above 50 Hz does not vanish when you sample slowly, it
**folds** down to `|f - 100k|` and lands inside the ECG band, where it is arithmetically
indistinguishable from signal. Concretely:

| Interference in the analog signal | Where it lands after naive 100 Hz sampling |
|---|---|
| 60 Hz mains hum | **40 Hz**, on top of QRS content |
| forearm EMG at 130 Hz | **30 Hz** |
| forearm EMG at 190 Hz | **10 Hz**, squarely in the QRS band |

EMG is not a corner case here. Gripping a pair of metal pads is a sustained isometric
contraction of the forearm, so muscle noise is the *dominant* artifact for a handheld device,
and real forearm EMG extends to several hundred Hz. Naive sampling smears all of it across the
entire ECG band.

The crucial property is that **aliasing is irreversible**. Ordinary noise can be filtered out
later because it occupies frequencies the signal does not. Aliased noise has been moved onto the
signal's own frequencies; no downstream filter, and no amount of clever post-processing, can
separate them again. It has to be prevented before the sampler, not cleaned up after.

Sampling at 500 Hz puts Nyquist at 250 Hz, so 50 to 250 Hz is captured unambiguously. A digital
low-pass then removes that band **before** decimation, so when 4 of every 5 samples are
discarded there is nothing left to fold. Content above 250 Hz still aliases at the 500 Hz stage;
that part is handled by the AD8232's own analog low-pass. The chain therefore has two
anti-aliasing filters, one per sampling stage:

```
  body -> AD8232 analog band-limit -> 500 Hz ADC -> 129-tap FIR -> decimate x5 -> 100 Hz
          (analog anti-alias for                    (digital anti-alias for
           the 500 Hz sampler)                       the 100 Hz decimator)
```

`src/degrade.py` uses roughly 0.5 to 40 Hz as the AD8232's analog band in its usual
cardiac-monitor configuration. Note that this is a figure taken from that file for consistency
across the project; the actual band depends on the component values on whichever breakout is
used and should be confirmed against the board's schematic during bring-up.

#### What that actually buys, measured

Same synthetic 500 Hz signal (72 bpm beat train plus 60, 130 and 190 Hz interference), taken to
100 Hz two ways, then z-scored and compared against the clean beat train:

```
interference present in the 500 Hz signal: 60, 130, 190 Hz
where they land after 100 Hz sampling:     40, 30, 10 Hz

  naive (every 5th sample)     35-45 Hz power   9.42 %   RMS error vs clean 0.4658
  filtered then decimated      35-45 Hz power   0.49 %   RMS error vs clean 0.0004
  clean reference              35-45 Hz power   0.49 %   RMS error vs clean 0.0000
```

Naive downsampling dumps 9.4% of the record's power into the 35 to 45 Hz band where the folded
mains hum lands, and lands 0.47 standard deviations of RMS error on a z-scored trace. Filtering
first reproduces the clean reference to within 4e-4, and its 35 to 45 Hz content is identical to
the clean signal's. Reproduce with `alias_demo.py` in the scratchpad workflow, or re-derive it;
the point is that the difference is roughly three orders of magnitude, not a marginal
refinement.

#### The filter

129-tap Hamming-windowed sinc, cutoff 40 Hz, generated at runtime in `designLowpass()` so the
cutoff is an editable number rather than an opaque coefficient table. Measured response of that
exact design (computed in numpy at 500 Hz):

| Frequency | Gain |
|---|---|
| 1 to 30 Hz | flat within 0.02 dB |
| 35 Hz | -0.25 dB |
| 40 Hz | -6.01 dB |
| 45 Hz | -30.78 dB |
| 50 Hz (output Nyquist) | -64.00 dB |
| 60 Hz | -57.45 dB |
| worst case anywhere above 50 Hz | **-56.75 dB** (at 55.7 Hz) |

That final row is the number that matters: nothing that could fold into the output band gets
through at better than -56.7 dB. The 40 Hz cutoff is chosen to sit well under the 50 Hz output
Nyquist while preserving QRS content, and it happens to coincide with the AD8232's analog band,
so the digital stage is not narrowing the signal beyond what the front-end already did.

A Hamming window rather than plain truncation because a rectangular truncation leaks at about
-21 dB, which is nowhere near enough to make decimation safe.

**Filter warm-up is handled by recording extra, not by padding.** A causal 129-tap FIR needs 128
samples of run-up before its first fully valid output. The sketch therefore captures
`5000 + 128 = 5128` raw samples (10.256 s) so that the 1000 emitted samples span a true,
transient-free 10.00 s. Zero-padding instead would put a filter transient inside the record, and
after z-scoring that transient competes with the QRS for the variance budget.

### Deliberately NOT done: extra digital high-pass filtering

The sketch applies no digital high-pass. The AD8232's analog high-pass is already in the chain
and is the one the degradation study models. Adding a second one in firmware would push the
device *further* from the training distribution rather than closer to it, since PTB-XL records
come from diagnostic-band machines. If baseline wander turns out to be unmanageable on real
hardware, the honest fix is to change the electrode mechanics or model the extra filtering in
`src/degrade.py` so the simulation and the device still describe the same signal chain, not to
quietly add DSP on one side of the comparison only.

---

## Wiring

**Verify every one of these against your own board before powering anything.** Pin labels below
are the ones commonly silkscreened on AD8232 breakouts, but breakout layouts differ and ESP32
variants (S2, S3, C3) renumber their ADC channels. These are the values the sketch is written
against, not values read off a board that exists.

| AD8232 breakout | ESP32 pin | Notes |
|---|---|---|
| `3.3V` | `3V3` | AD8232 runs from roughly 2.0 to 3.5 V. Do **not** feed it 5 V. |
| `GND` | `GND` | Single common ground. |
| `OUTPUT` | `GPIO 34` | ADC1_CH6. Input-only pin, so firmware cannot accidentally drive it. |
| `LO+` | `GPIO 32` | Digital in. HIGH means the LA electrode lost contact. |
| `LO-` | `GPIO 33` | Digital in. HIGH means the RA electrode lost contact. |
| `SDN` | `GPIO 25` | Active LOW shutdown. Held HIGH by the sketch. Optional; delete if absent. |

**Use ADC1 pins only.** ADC2 is unavailable while WiFi is active on the ESP32, and a capture
that intermittently fails to read is worse than one that never works.

### Electrodes

| Electrode | Handheld placement |
|---|---|
| RA (right arm) | right thumb pad |
| LA (left arm) | left thumb pad |
| RL (right leg) | **open design question, see below** |

Lead I is `LA - RA`, which is why a two-thumb grip approximates it. RL is not a measurement
electrode; it is the driven reference that gives the AD8232's right-leg drive somewhere to push
common-mode interference. **A two-pad handheld has nowhere to put it.** Common approaches are a
third contact under the palm or a split pad under one thumb. This is unresolved here and needs to
be settled empirically on the bench, because it directly affects mains rejection.

This is also precisely the gap `src/degrade.py` says simulation cannot close. Its module
docstring is explicit that the lead vector is hardware-only: a thumb-to-thumb grip is not true
lead I, and no filtering turns one into the other. Whatever RL arrangement is chosen becomes part
of the answer to the project's actual research question, so record the decision rather than
treating it as an implementation detail.

### Safety

**Battery power only.** Anything with electrodes touching skin is never mains-connected. This is
rule 2 in the project README and it is not a matter of convenience: a USB port on a
mains-powered laptop is a galvanic path to the mains earth. Flash over USB with the electrodes
disconnected, then unplug and run from a battery to record.

---

## Files

```
hardware/firmware/
  README.md                     this file
  ecg_capture/ecg_capture.ino   ESP32 sketch: 500 Hz timer capture -> FIR -> 100 Hz -> z-score -> CSV
  record_to_npz.py              host side: serial CSV -> npz in the model's exact format
```

---

## Why the sketch uses a hardware timer instead of `delay()`

A loop of `{ read(); delay(2); }` does not sample at 500 Hz. Its period is 2 ms **plus** however
long the loop body took, so the real rate is always below nominal and drifts with whatever else
the program is doing. Two separate things break.

**The time base becomes unknown.** Suppose the body costs 200 us. The true period is 2.2 ms, so
the actual rate is 455 Hz, and what the firmware calls 10 seconds is 11 seconds of heartbeats
compressed into a 1000-sample window. See requirement 1: this is exactly the failure that turns
a 60 bpm subject into a 66 bpm one. (That arithmetic is an illustration of the mechanism, not a
measurement of any particular board.)

**Spectral fidelity degrades.** Non-uniform sample instants are phase noise. Jitter smears
narrowband content into a raised broadband floor, which partly defeats the anti-aliasing filter,
because a FIR's frequency response is only defined on a uniform sampling grid. Worse, the jitter
here is not random: it correlates with program activity such as serial writes, so it injects
structured artifacts rather than white noise, and structured artifacts are the kind a CNN can
learn to key on.

A hardware timer counts a clock independent of code execution, so sample instants are uniform to
crystal accuracy and errors do not accumulate.

The sketch keeps the ISR trivial (set a flag) and performs `analogRead()` in the capture loop,
because the Arduino-ESP32 ADC call is not documented as safe to run from an ISR. The timer still
defines *when* each sample is taken; residual jitter is the loop's response latency, which is
microseconds against a 2000 us period and, critically, does not accumulate. **Any tick the loop
fails to service before the next one fires is counted and aborts the recording** rather than
being papered over, because a dropped sample silently shortens the time base and there is no way
to detect that from the trace afterwards.

Both the core 2.x and core 3.x ESP32 timer APIs are handled, selected on
`ESP_ARDUINO_VERSION_MAJOR`, since they are not source-compatible.

---

## Refusing to record

The sketch aborts, with a machine-readable `#ERROR` line, on any of:

| Condition | Why it is fatal rather than a warning |
|---|---|
| `LO+` or `LO-` HIGH at start | No contact, so there is nothing to record. |
| Either lead goes off mid-capture | The amplifier rails; the resulting step dominates the z-score and becomes the loudest feature in the record. Checked every single sample, not just at the start. |
| Any missed timer tick | The sampling grid is no longer uniform, so the record's effective rate and time base are unknown. |
| Raw ADC standard deviation below 2 LSB | Z-scoring divides by roughly zero and turns quantisation noise into a convincing-looking waveform. |

A 2 s settle wait runs before capture so the AD8232's analog high-pass can recover from the
step of electrodes making contact.

Saturation (`clipped>0`) is reported as `#WARN` rather than a refusal, because a handful of
clipped samples is recoverable information while a hard refusal on any clipping would make the
device unusable in practice. The count travels with the recording so it can be used as an
exclusion criterion later.

---

## Serial protocol

```
#ECG-HEARTAGE v1
#fs_out=100 n=1000 fs_raw=500 decim=5 taps=129 cut_hz=40.0
#adc_mean=2074.8 adc_sd=159.84 adc_min=1711 adc_max=2954 clipped=0
#BEGIN
0.073764,0.048884,0.151771,0.194106,0.147388,0.320184,0.330184,0.290488,0.580029,0.692086
...  (100 lines of 10 comma-separated values)
#END n=1000
```

Framing matters more than it looks. A bare stream of numbers is indistinguishable from boot
chatter, a partial record, or line noise, so a host reading it would happily save a truncated
capture and produce a confident wrong prediction. The `#BEGIN` / `#END` markers plus the
declared count in the `#END` line let the host fail loudly instead. Values are 10 per line
because a single 12 KB line is a good way to overflow a host-side line buffer.

Comment lines carry the device configuration and diagnostics, and `record_to_npz.py` harvests
every `key=value` pair into the npz so a recording stays self-describing.

---

## Host side: `record_to_npz.py`

Reads a capture from a live serial port or a saved file, validates it hard, and writes it in the
exact layout `src/train_baseline.py` already knows how to load.

```bash
# live capture
python3 record_to_npz.py --port /dev/tty.usbserial-0001 --out rec01.npz --age 34 --sex 0

# reprocess a capture saved from any terminal program (needs no pyserial)
python3 record_to_npz.py --from-file capture.csv --out rec01.npz

python3 record_to_npz.py --list-ports
```

Output npz: `X` float32 `(1, 1000)`, plus `fs`, `source`, `device_meta`, and `age` / `sex` only
when supplied. Labels are optional on purpose: a self-recording has a known age and sex, a demo
recording from a stranger has neither and must not carry fabricated ones.

Dependencies are numpy plus, only for live serial reads, pyserial. pyserial is imported lazily,
so `--from-file` works on a machine that has never seen it.

---

## What was and was not tested

### Verified on this machine, real output

**Filter response** computed in numpy from the same windowed-sinc formula the sketch runs at
boot. The table above is that output. Worst-case gain above 50 Hz: -56.75 dB.

**The aliasing claim** measured, not asserted: the naive-vs-filtered comparison above.

**The sketch compiles and its DSP is numerically correct.** `arduino-cli` is not available here,
but the sketch is ordinary C++, so it was compiled with `g++ -std=c++17 -O2 -Wall` against a set
of Arduino/ESP32 stubs (`analogRead` fed from a file of ADC codes, `digitalRead` returning a
settable leads-off state, the critical-section macros standing in for the timer having fired).
It built with no errors and no warnings, and `record()` ran to completion on 5128 synthetic ADC
codes with `missed_ticks=0`.

Its 1000 emitted samples were then compared against a completely separate numpy implementation
of the same pipeline:

```
samples: sketch=1000  numpy=1000
max abs diff  1.000e-05
mean abs diff 2.155e-06
corr          0.999999999996
sketch z-score: mean=-2.000e-09 std=1.000000
```

The residual is float32-versus-float64 rounding, which is what it should be. This confirms the
filter design, the valid-convolution indexing, the stride-5 decimation and the z-score are all
doing what the numpy model says they do. The sketch's own diagnostic line
(`adc_mean=2074.8 adc_sd=159.84 adc_min=1711 adc_max=2954 clipped=0`) also matched numpy exactly.

**The leads-off refusal path** was exercised by rebuilding the harness with `LO+` held HIGH:

```
#ERROR leads_off (LO+ or LO- is high); grip both pads and retry
[fail] device refused to record: #ERROR leads_off (LO+ or LO- is high); grip both pads and retry
```

**`record_to_npz.py` end to end** on the compiled sketch's actual output, and separately on a
synthetic capture built in numpy:

```
$ python3 record_to_npz.py --from-file harness_out.csv --out from_sketch.npz --age 34 --sex 0
[ok]   samples      1000 @ 100 Hz = 10.00 s
[ok]   z-score      mean=-7.63e-09  std=1.000000
[ok]   range        [-1.912, +4.838]
[ok]   device       adc_max=2954 adc_mean=2074.8 adc_min=1711 adc_sd=159.84 clipped=0 cut_hz=40.0 decim=5 fs_out=100 fs_raw=500 n=1000 n_out=1000 n_raw=5128 taps=129
[ok]   labels       age=34 sex=0 (male)
[ok]   wrote        from_sketch.npz  X float32 (1, 1000)
```

**The resulting npz feeds `ECGNet` directly**, and its `X` matches the PTB-XL training array's
dtype and trailing dimension:

```
npz keys: ['X', 'age', 'device_meta', 'fs', 'sex', 'source']
X (1, 1000) float32  mean=-7.63e-09 std=1.000000
PTB-XL X: (21506, 1000) float32   recording X: (1, 1000) float32
same trailing dim / dtype: True
ECGNet forward on the recording -> age (1,) sex (1,)
```

**Every rejection path**, each returning a non-zero exit code:

```
$ ... --from-file capture_short.csv        # 999 samples
[fail] expected exactly 1000 samples, got 999. The model input length is fixed; a short or long record cannot be used.

$ ... --from-file capture_trunc.csv        # cut off before #END
[fail] no complete record found (missing '#BEGIN' ... '#END'). The capture is truncated, or the device never started.

$ ... --from-file capture_err.csv          # device emitted #ERROR
[fail] device refused to record: #ERROR leads_off (LO+ or LO- is high); grip both pads and retry

$ ... --from-file capture_unnorm.csv       # firmware forgot to z-score
[warn] received record is not unit-normal (mean=+1.50e+03 std=200.000000); renormalising here, but check the firmware
[ok]   z-score      mean=-2.29e-08  std=1.000000
```

**pyserial degradation**, tested under genuinely real conditions since pyserial is not installed
on this machine:

```
$ python3 record_to_npz.py --port /dev/tty.usbserial-0001 --out x.npz
[fail] pyserial is not installed, so this script cannot read from a serial port.
  Install it with:      python3 -m pip install pyserial
  Or work offline:      capture the serial text to a file yourself (any terminal
                        program will do) and pass it with --from-file capture.csv
```

### NOT tested, and cannot be from here

- **The Arduino toolchain has never seen this file.** Compiling under `g++` against stubs proves
  the C++ is well-formed and the arithmetic is right. It proves nothing about whether the sketch
  builds for an ESP32 target.
- **Every ESP32 API call was stubbed, so every signature is unverified.** This is the single
  biggest gap. `timerBegin`, `timerAlarm`, `timerAttachInterrupt`, `analogSetPinAttenuation` and
  friends were satisfied by stub declarations *I wrote to match the sketch*, which is circular by
  construction: it cannot catch a wrong argument order or a renamed function. The core 2.x branch
  of the `ESP_ARDUINO_VERSION_MAJOR` split was never even compiled, since the stub declares
  version 3. Expect to fix this first.
- **The ISR never actually ran.** The harness fakes timer ticks through the critical-section
  macros, so `onSampleTick`, `IRAM_ATTR` placement and the real concurrency between ISR and loop
  are untested. `missed_ticks=0` in the harness is therefore meaningless as evidence about
  timing; it only confirms the bookkeeping logic is consistent.
- **Every pin number.** Nothing has been probed.
- **Whether 500 Hz is actually achievable** with `analogRead()` plus two `digitalRead()` calls in
  the loop on real silicon, and whether `missed_ticks` stays at zero for the full 5128 samples.
- **Real ADC behaviour.** The ESP32 SAR ADC is known to be non-linear near both rails. How much
  that costs is an unmodelled difference from PTB-XL's clinical converters and belongs in the
  write-up.
- **The AD8232's actual analog band** on whatever breakout gets used. The 0.5 to 40 Hz figure is
  carried over from `src/degrade.py` for project consistency, not read off a schematic.
- **Anything involving a human body**: contact impedance, the real EMG level from a sustained
  grip, whether the RL reference question above has a workable answer, and whether a thumb-grip
  trace looks anything like lead I.

That last group is the whole reason phases 4 and 5 exist in `ROADMAP.md`. This firmware is the
instrument for answering those questions, not evidence about them.

---

## First bring-up checklist

Ordered so that each step's failure mode is unambiguous.

1. Compile and flash with nothing connected to `OUTPUT`. Confirm the boot banner and that `s`
   returns a `#STATUS` line.
2. With no electrodes attached, confirm `lo_p` and `lo_m` both read 1, and that `r` refuses with
   `#ERROR leads_off`. Leads-off detection failing open is the worst case, because it lets bad
   records through silently.
3. Attach electrodes to yourself, battery powered. Confirm `lo_p` and `lo_m` both drop to 0.
4. Run `r` and confirm `missed_ticks` never appears. If it does, the loop is not keeping up and
   nothing downstream is trustworthy until it is fixed.
5. Check `adc_mean` sits near mid-rail (roughly 2048 with 12-bit and 11 dB attenuation) and
   `clipped=0`. A mean pinned near 0 or 4095 means the front-end is railed.
6. Capture with `record_to_npz.py` and **plot the trace before believing any prediction.** If it
   does not look like an ECG to your eye, the model's output is meaningless regardless of how
   confident it is.
7. Only then compare against the dose-response curve from `src/degrade.py`. That comparison is
   the actual experiment; everything above is making the instrument trustworthy enough for it to
   mean something.
