# Results

Everything here is measured output. Where a number is an estimate, an engineering assumption, or
unverified, it says so. The running log with dead ends and corrections is in `NOTES.md`.

Model: `ECGNet`, **133,730 parameters**, 1D CNN, single lead (lead I), 10 s at 100 Hz.
Data: PTB-XL, 21,506 usable records from 18,869 patients, patient-wise splits, zero leakage.

---

## 1. Headline

**A 133,730-parameter CNN reads biological age and sex from ten seconds of a single ECG lead, and
its accuracy is limited by the signal rather than by the model or by cheap hardware.**

Held-out test fold (n = 2,164, evaluated once, from saved checkpoints):

| Metric | Result | Reference |
|---|---|---|
| age MAE | **10.12 +- 0.07 yrs** (boot CI 9.83-10.47) | constant predictor 14.23 |
| **age correlation** | **0.679 +- 0.007** | **published single-lead: 0.679** |
| sex AUC | **0.7650 +- 0.0015** (boot CI 0.744-0.783) | published single-lead: 0.800 |

---

## 2. Three independent lines of evidence for an information ceiling

### 2.1 Capacity does not help

| config | arch | seeds | params | age MAE | sex AUC |
|---|---|---|---|---|---|
| **w32 (chosen)** | ecgnet | 3 | **133,730** | **9.81 +- 0.07** | 0.7512 +- 0.0038 |
| w96 | ecgnet | 3 | 1,193,762 | 9.89 +- 0.09 | 0.7536 +- 0.0141 |
| resnet | resnet | 3 | 2,229,146 | 10.02 +- 0.08 | 0.7469 +- 0.0096 |

A 17x larger model is no better, and the residual network is nominally worse. Training for 100
epochs instead of 40 also does nothing.

### 2.2 An independent group hit the same number

Dias et al. 2023 (doi 10.36227/techrxiv.23908089) ran the lead-reduction study on CODE15 with a
ResNeXt and far more data. Their single-lead age correlation is **0.679**. Ours on held-out test
is **0.679**. Different dataset, different architecture, different scale, same answer.

Two independent efforts converging is much stronger evidence that this is a property of the
signal than either result alone.

### 2.3 Degrading the signal barely matters

See section 4. Waveform correlation can fall to 0.90 with essentially no accuracy cost.

**Conclusion:** age information in one ECG lead saturates near rho ~ 0.68. This is the central
claim of the project and it is supported from three directions.

---

## 3. The model is not just measuring heart rate

The obvious criticism of any ECG age model is that it learned heart rate and nothing else. Tested
directly: 15 classic interpretable features (mean HR, RR mean/sd/RMSSD/CV, QRS width, R amplitude,
signal std, p5-p95 range, relative power in three bands, skewness, kurtosis), fitted with Ridge and
gradient boosting.

| Model | Age MAE | Sex AUC |
|---|---|---|
| constant predictor | 13.95 | 0.500 |
| 15 features + Ridge | 12.32 [11.94, 12.72] | 0.592 |
| 15 features + GBM | 10.90 [10.55, 11.30] | 0.623 |
| **CNN** | **9.81** | **0.751** |

The CNN wins by **1.09 yrs on age with non-overlapping confidence intervals**, and by **+0.128
AUC on sex, roughly nine times the +-0.014 measurement precision**. The network is using waveform
morphology that these features do not capture.

---

## 4. Degradation study: what a cheap front end costs

The AD8232 signal chain was simulated (bandwidth limiting, additive noise at a specified SNR,
12-bit quantization, baseline wander, EMG artifact) and applied to the clinical recordings.

First, proof the simulation is not a no-op, measured on 300 real records:

| preset | corr(clean, degraded) | RMS diff | HF power ratio |
|---|---|---|---|
| clinical | 1.0000 | 0.0000 | 1.000 |
| ad8232_good | 0.9193 | 0.4018 | 0.962 |
| ad8232_typical | 0.9045 | 0.4370 | 1.354 |
| ad8232_poor | 0.8310 | 0.5814 | 3.095 |

Model performance under those presets, 3 seeds each:

| condition | age MAE | sex AUC | age r |
|---|---|---|---|
| clinical | 9.81 +- 0.07 | 0.7512 | 0.682 |
| ad8232_good | 9.85 +- 0.03 | 0.7553 | 0.685 |
| ad8232_typical | 9.97 +- 0.13 | 0.7478 | 0.677 |
| ad8232_poor | 10.44 +- 0.24 | 0.7209 | 0.632 |

Only `ad8232_poor` exceeds the 0.5 yr claim threshold.

### The actionable engineering result

Separate sweeps of noise and bandwidth (1 seed per point, so read the trend and not the points):

| SNR | age MAE | | lowpass | age MAE |
|---|---|---|---|---|
| 30 dB | 9.73 | | 40 Hz | 9.78 |
| 20 dB | 9.86 | | 25 Hz | 9.80 |
| 15 dB | 10.05 | | 15 Hz | 10.03 |
| 10 dB | 10.06 | | | |
| 5 dB | 10.82 | | | |

**Noise costs 1.09 yrs across the sweep. Bandwidth costs 0.25 yrs.**

For the build this means: **spend your effort on electrode contact quality and analog noise, not
on bandwidth.** The AD8232's ~40 Hz configuration, which looked like its main weakness, is not a
limitation for this task.

---

## 5. The heart-age number needs care

Fitted on val, applied to test: the regression-to-the-mean slope is **a = 0.497**. The model's
predictions span roughly half the true age range.

| | age MAE | gap-vs-age r |
|---|---|---|
| uncorrected | 10.12 | -0.696 |
| inverse-regression corrected | 14.33 | -0.018 |

The correction works (the artifact is removed) but accuracy collapses below the constant
predictor, because de-attenuating by 1/a also multiplies the noise by 2.01x, and it emits
impossible ages.

**Recommendation: do not display a bare "your heart age is X".** At a = 0.497 that number is
substantially reporting the population mean back at the user, and it will systematically tell
young people they are old and old people they are young. Display a **percentile against same-age
peers** instead, which is what the model actually supports.

---

## 6. What this does not show

- **It does not show the device works.** The simulation cannot reproduce the thumb-to-thumb lead
  vector, real skin-electrode impedance, or motion during recording. Those need hardware.
- The degradation presets are **engineering estimates**, not measurements from a real AD8232.
- Sex AUC (0.765) remains below the published single-lead 0.800, and we did not resolve why. The
  most likely explanation is training-set size, since CODE15 is far larger than our 17,201 records.
- Content above 50 Hz was never tested, because PTB-XL at 100 Hz cannot represent it. The
  bandwidth sweep makes it unlikely to matter, but unlikely is not tested.
- Everything is PTB-XL, a single European clinical cohort. No external-population validation.

---

## 7. Reproducing

```bash
bash scripts/download_ptbxl.sh      # ~1.7 GB
python3 src/prepare_data.py         # 30 s -> data/ptbxl_leadI.npz
python3 src/verify_data.py          # integrity + leakage checks
python3 -m pytest tests/ -q         # 173 tests
python3 src/train_baseline.py --seed 0            # ~30 s on Apple MPS
python3 src/features.py                            # confound baseline
python3 src/final_eval.py                          # held-out test, run once
```

Degradation runs use a preset from `src.degrade.PRESETS`, or a single-axis config such as
`--degrade '{"snr_db":15}'`.

A note on plotting: `evaluate.py curve --param snr_db` deliberately admits only runs whose degrade
config varies that one key, so a two-axis config like `'{"snr_db":15,"lowpass_hz":40}'` is excluded
unless you pass `--hold-fixed lowpass_hz=40`. That strictness is intentional. An earlier version
silently averaged single-axis runs together with full-preset runs and labelled the spread "sd
across seeds", which produced a distorted curve.
