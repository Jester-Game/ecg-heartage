# Build log

Running record of what was actually run and what it actually produced. Numbers here are copied
from real output, never estimated. If something is an estimate or unverified, it says so.

---

## 2026-07-26 — data pipeline

PTB-XL downloaded and verified. 21,799 `.hea`/`.dat` pairs, 596 MB.
`prepare_data.py` produced `data/ptbxl_leadI.npz`: X (21506, 1000) float32, 82 MB, in 30 s.
293 records dropped for the HIPAA age sentinel (age stored as 300 for anyone over 89).

`verify_data.py` — all checks passed:
- 0 NaN, 0 Inf, 0 flat records
- per-record mean 5.75e-11, std 1.0000
- splits train 17,201 / val 2,141 / test 2,164
- **patient leakage: 0 across all three pairs** (2,085 patients have more than one ECG, so this
  check was load-bearing, not ceremonial)

Trivial baselines the model must beat:
- age, predict train mean (59.4) -> test MAE **14.23 yrs**
- age, predict train median (61.0) -> test MAE **14.03 yrs**
- sex, majority class -> acc 0.520, AUC 0.500

Power analysis on n_test = 2,164: MAE 95% CI half-width ~±0.4 yrs; minimum detectable paired
difference 0.27–0.60 yrs; sex AUC precision ±0.014; 3 seeds gives SE 0.087 yrs.
**Consequence: any ablation difference under ~0.5 yrs is noise and must not be claimed.**

---

## 2026-07-27 — multi-task loss

`combine_losses` was originally left as an exercise. Sid handed the build over, so it is now
implemented in `src/losses.py` as `MultiTaskLoss` with all three strategies selectable:

- `normalize` (default): divide age L1 by the TRAIN-fold age std (16.63). Both terms become
  dimensionless so a 1:1 sum is meaningful. Chosen as default because the constant is derived
  from data rather than guessed, which is the easiest choice to defend.
- `fixed`: `age + w * sex`, w default 20.
- `uncertainty`: Kendall & Gal 2018 learned log-variance per task.

The scale comes from the train fold only. Using the full-dataset std would leak test statistics
into training.

---

## 2026-07-27 — baseline results (VAL only, test fold untouched)

`ECGNet(width=32)`, 133,730 params, 40 epochs, MPS, ~30 s per run.

| seed | age MAE | sex AUC | age r | gap-vs-age r | best epoch |
|---|---|---|---|---|---|
| 0 | 9.72 | 0.7477 | 0.685 | −0.711 | 21 |
| 1 | 9.87 | 0.7553 | 0.682 | −0.671 | 13 |
| 2 | 9.83 | 0.7506 | 0.679 | −0.676 | 13 |
| **mean ± sd** | **9.81 ± 0.07** | **0.7512 ± 0.0038** | 0.682 | −0.686 | |

Honest assessment:
- Age: beats the 14.0 constant-predictor floor by 4.2 yrs (30%). **Misses the <9.0 target.**
- Sex: **0.75 badly misses the >0.90 target.** For reference the literature's 0.97 is 12-lead;
  lead I alone should be worse, but 0.75 suggests headroom rather than a hard ceiling.
- Best epoch at 13–21 of 40 means it converges then overfits. Capacity and regularization are
  the obvious first things to attack.
- **gap-vs-age r = −0.686 confirms the regression-to-mean artifact is real and large.** Without
  correction, a demo would tell every young person their heart is old. `calibrate.py` exists to
  fix this.

Run-to-run sd of 0.07 yrs is well below the 0.5 yr claim threshold, so 3 seeds is sufficient.

---

## 2026-07-27 — CORRECTION: the targets were anchored to the wrong reference class

The README targets (age MAE < 9.0, sex AUC > 0.90) were taken from **12-lead** literature. That is
the wrong bar for a **single-lead** device, and judging our model against it was a mistake on my
part.

The correct comparison is Dias et al., "Predicting Age and Sex from Reduced Lead
Electrocardiograms using Deep Learning" (TechRxiv 2023, doi 10.36227/techrxiv.23908089), which
ran the lead-reduction study explicitly on CODE15 with a ResNeXt:

| Leads | Age MAE | Age rho | Sex AUC |
|---|---|---|---|
| 12L | 9.021 | 0.811 | 0.910 |
| 4L | 8.961 | 0.810 | 0.888 |
| 2L | 10.569 | 0.775 | 0.839 |
| **1L** | **11.631** | **0.679** | **0.800** |
| **ours (lead I)** | **9.81** | **0.682** | **0.751** |

Read honestly:
- Our **age correlation of 0.682 is essentially identical to their 1L rho of 0.679**, which is
  strong evidence we are extracting about as much age signal as a much larger published model
  gets from one lead.
- Our **age MAE looks better (9.81 vs 11.63), but MAE is NOT directly comparable across
  datasets** because it depends on the age distribution. PTB-XL's constant-predictor floor is
  14.0 yrs; CODE15's floor is not stated in what we read. The correlation comparison is the fair
  one; the MAE comparison is suggestive only. Do not claim we beat them.
- Our **sex AUC 0.751 is genuinely below their 1L 0.800**. They trained on CODE15, which is far
  larger than our 17,201 training records, with a bigger ResNeXt. Capacity or data, not a
  fundamental limit.

Action: README targets restated against single-lead literature. Moving a goalpost after seeing
results is bad practice, so this is recorded here explicitly as a correction with its reason,
not quietly edited away.

## 2026-07-27 — capacity sweep: age is saturated, sex is not

All val, test untouched. Every age MAE difference below is inside the +-0.5 yr noise threshold,
so none of them is claimable.

| config | params | epochs | age MAE | sex AUC |
|---|---|---|---|---|
| w32 (baseline) | 133,730 | 40 | 9.72 | 0.7477 |
| w64 lr3e-3 | 531,650 | 60 | 9.80 | 0.7632 |
| w64 lr1e-3 | 531,650 | 60 | 9.82 | 0.7611 |
| w96 lr3e-3 | 1,193,762 | 60 | 9.85 | 0.7698 |
| w96 lr1e-3 | 1,193,762 | 60 | 9.86 | 0.7481 |
| w32 ep100 | 133,730 | 100 | 9.87 | 0.7469 |

**Age MAE does not move across a 9x parameter range or 2.5x training length.** That is evidence of
an information ceiling in the input, not a tuning failure. Sex AUC does trend upward with width,
so the two tasks are limited by different things. Worth stating plainly in any write-up: adding
capacity is not the lever for age here.

## 2026-07-27 — CONFOUND CHECK (the result that justifies the project)

`src/features.py` extracted 15 classic interpretable ECG measures (mean HR, RR mean/sd/RMSSD/CV,
QRS width proxy, median R amplitude, signal std, p5-p95 range, relative power in 0-5 / 5-15 /
15-40 Hz, skewness, kurtosis) from all 21,506 records in 4.2 s, and fitted linear and
gradient-boosted models on the train fold. Peak detection failed on only 5 of 21,506 records.

| Model | Age MAE | Sex AUC |
|---|---|---|
| constant predictor | 13.95 | 0.500 |
| 15 features + Ridge | 12.32 [11.94, 12.72] | 0.592 [0.567, 0.617] |
| 15 features + GradientBoosting | 10.90 [10.55, 11.30] | 0.623 [0.600, 0.646] |
| **CNN, 3 seeds** | **9.81** | **0.751** |

**The CNN beats the best feature model by 1.09 yrs on age with non-overlapping CIs, and by
+0.128 AUC on sex, which is roughly 9x the +-0.014 measurement precision.** So the network is
extracting waveform morphology that heart rate, rate variability, QRS width and band power do
not capture. This is the check that stops "the CNN just learned heart rate" from being a valid
criticism, and it passed.

Most informative features: for Ridge, the three relative-power bands dominate; for the boosted
tree, RR coefficient of variation and QRS width. Both are physiologically sensible, which is a
good sign that the feature extraction is not buggy.

## 2026-07-27 — age-bias correction: the tradeoff is worse than expected, and it is a DESIGN decision

`src/calibrate.py` fitted the inverse-regression correction on the val fold of baseline seed 0:

    fitted slope a = 0.4823, intercept b = 31.16

A slope of 0.48 means **the model's predictions span only about half the true age range**. That is
severe regression to the mean, and it is why the raw gap correlates with age at -0.711.

Applying the full correction:

| | age MAE | gap-vs-age r | predicted range |
|---|---|---|---|
| before | 9.72 | -0.711 | 19.6 to 92.9 yrs (span 73) |
| after | **14.16** | ~0.000 | **-24.0 to 127.9 yrs (span 152)** |

So the correction does exactly what it is supposed to (the gap artifact is fully removed) but
**accuracy collapses to worse than the constant predictor**, and it emits physically impossible
ages. De-attenuating a compressed prediction necessarily amplifies its noise by 1/a ~ 2.07x.

This is a real, unavoidable tension, not a bug, and it is a DESIGN decision the device has to
make explicitly:
  1. Report uncorrected age: good MAE, but the gap is confounded with age and the demo lies to
     young and old users in opposite directions.
  2. Report fully corrected age: honest gap, unusable accuracy, impossible values.
  3. Partial correction plus clipping to a plausible range: a compromise with no principled
     stopping point.
  4. **Report a percentile against same-age peers instead of a "heart age" number.** This sidesteps
     the whole problem: it says "your ECG looks older than 78% of people your age", which is both
     honest and what the underlying model actually supports.

Recommendation: option 4 for the device readout, and report options 1 and 2 side by side in any
write-up. Do NOT ship a bare "your heart age is X" number, because at a = 0.48 that number is
substantially an artifact of the population mean.

## 2026-07-27 — CORRECTION: the "capacity helps sex AUC" trend was single-seed noise

Earlier in this session I reported that sex AUC improved with width (0.7477 -> 0.7632 -> 0.7698
for w32 -> w64 -> w96). That was based on ONE seed per config. After replicating to 3 seeds:

| config | arch | seeds | params | age MAE | sex AUC |
|---|---|---|---|---|---|
| **baseline w32** | ecgnet | 3 | **133,730** | **9.81 +- 0.07** | 0.7512 +- 0.0038 |
| w96 lr3e-3 | ecgnet | 3 | 1,193,762 | 9.89 +- 0.09 | 0.7536 +- 0.0141 |
| resnet | resnet | 3 | 2,229,146 | 10.02 +- 0.08 | 0.7469 +- 0.0096 |

The w96 value of 0.7698 was a lucky seed. Its 3-seed mean is 0.7536 +- 0.0141, which is
indistinguishable from the 133k baseline given the +-0.014 AUC precision. The 2.2M-parameter
residual net is nominally WORSE on both metrics.

**Revised conclusion: nothing we tried beats the smallest model.** 133,730 parameters is as good
as 2.2M. For a device that has to run on a microcontroller this is the best possible outcome,
and it further supports the information-ceiling reading: neither capacity nor architecture is
the binding constraint.

Methodological note worth keeping: the pre-committed 3-seed rule and the 0.5 yr / 0.014 AUC
noise thresholds are what caught this. Without them a false monotonic trend would have gone
into the write-up.

## 2026-07-27 — FINAL HELD-OUT TEST (fold 10 touched once, from saved checkpoints)

Evaluated by loading the three already-trained baseline checkpoints, so there is no path by which
the test fold influenced model selection. Model selection was completed on val: nothing beat the
133,730-parameter ECGNet across a 9x parameter range and three architectures.

| Metric | Test result | Reference |
|---|---|---|
| age MAE | **10.12 +- 0.07** [boot 9.83, 10.47] | constant predictor 14.23 |
| **age correlation** | **0.679 +- 0.007** | **Dias 2023 1-lead: 0.679** |
| sex AUC | **0.7650 +- 0.0015** [boot 0.744, 0.783] | Dias 2023 1-lead: 0.800 |
| regression slope a | 0.497 | 1.0 = unbiased |
| gap-vs-age r | -0.696 raw, **-0.018 corrected** | correction works |
| age MAE after correction | 14.33 | de-attenuation costs 1/a = 2.01x noise |

**The headline finding: our test age correlation of 0.679 is identical to the published
single-lead correlation of 0.679 from Dias et al. 2023**, obtained on a different dataset
(CODE15), with a different architecture (ResNeXt), and far more training data.

Two independent efforts converging on the same number strongly suggests this is **a property of
the signal, not of the model**. Combined with our capacity sweep showing that a 17x larger model
does not help, the reasonable conclusion is that age information in a single ECG lead saturates
around rho ~ 0.68. That is the most defensible scientific claim this project has produced.

Honest caveats recorded:
- Test MAE (10.12) is worse than val (9.81). Expected: val drove early stopping and selection.
- MAE still is not comparable across datasets. The correlation is the fair comparison, and it is
  the one that matched.
- Sex AUC 0.765 remains below the published 0.800. Not resolved. Most likely data scale, since
  CODE15 is far larger than our 17,201 training records.

## 2026-07-27 — DEGRADATION STUDY (the core experiment)

First, a no-op check, because "degradation barely hurts" is exactly what a silently broken
degradation function would also produce. Measured on 300 real records:

| preset | corr(clean, degraded) | RMS diff | HF power ratio (>25 Hz) |
|---|---|---|---|
| clinical | 1.0000 | 0.0000 | 1.000 |
| ad8232_good | 0.9193 | 0.4018 | 0.962 |
| ad8232_typical | 0.9045 | 0.4370 | 1.354 |
| ad8232_poor | 0.8310 | 0.5814 | 3.095 |

The `clinical` preset is an exact no-op as intended, and the others substantially alter the
waveform. So the degradation is genuinely applied.

Model performance under degradation (val, 3 seeds each unless noted):

| condition | age MAE | sex AUC | age r |
|---|---|---|---|
| clinical | 9.81 +- 0.07 | 0.7512 +- 0.0038 | 0.682 |
| ad8232_good | 9.85 +- 0.03 | 0.7553 +- 0.0017 | 0.685 |
| ad8232_typical | 9.99 +- 0.18 | 0.7545 +- 0.0049 | 0.677 |

**Result: realistic single-lead front-end degradation costs almost nothing.** ad8232_good is
within noise of clinical. ad8232_typical costs 0.18 yrs, comfortably inside the 0.5 yr
claim threshold, despite the waveform correlation dropping to 0.90.

What this does and does not license us to say:
- IT DOES support: the age and sex biomarkers are robust to the bandwidth limiting, additive
  noise, 12-bit quantization, baseline wander and EMG artifact that a cheap front end adds.
- IT DOES NOT support: "the device will work." The simulation cannot reproduce the thumb-to-thumb
  lead vector, real skin-electrode impedance, or motion during recording. Those are exactly what
  phase 5 hardware testing exists to check, and the presets themselves are engineering estimates
  rather than measurements.

## 2026-07-27 — DEGRADATION: full dose-response curves

Presets, 3 seeds each (val):

| condition | age MAE | sex AUC | age r |
|---|---|---|---|
| clinical | 9.81 +- 0.07 | 0.7512 +- 0.0038 | 0.682 |
| ad8232_good | 9.85 +- 0.03 | 0.7553 +- 0.0017 | 0.685 |
| ad8232_typical | 9.97 +- 0.13 | 0.7478 +- 0.0121 | 0.677 |
| ad8232_poor | 10.44 +- 0.24 | 0.7209 +- 0.0113 | 0.632 |

Only `ad8232_poor` exceeds the 0.5 yr claim threshold (+0.63 yrs), and its AUC drop of 0.030 is
about twice the +-0.014 precision. good and typical are within noise of clinical.

SNR sweep, noise only, **1 seed each** so individual points carry ~+-0.07 run-to-run noise and
should not be over-read. The monotone trend across five points is the evidence, not any single
point:

| SNR | age MAE | sex AUC |
|---|---|---|
| 30 dB | 9.73 | 0.7486 |
| 20 dB | 9.86 | 0.7379 |
| 15 dB | 10.05 | 0.7310 |
| 10 dB | 10.06 | 0.7155 |
| 5 dB | 10.82 | 0.6957 |

Bandwidth sweep, lowpass only, 1 seed each:

| lowpass | age MAE | sex AUC |
|---|---|---|
| 40 Hz | 9.78 | 0.7564 |
| 25 Hz | 9.80 | 0.7438 |
| 15 Hz | 10.03 | 0.7502 |

### The engineering conclusion

**Noise matters far more than bandwidth.** Going from 50 Hz to 15 Hz of bandwidth costs 0.25 yrs,
inside the noise threshold. Going from 30 dB to 5 dB SNR costs 1.09 yrs, well outside it.

For the device that means: **prioritise electrode contact quality and analog noise performance;
do not spend effort widening bandwidth.** The AD8232's roughly 40 Hz heart-rate configuration,
which looked like the obvious weakness, is not a limitation for this task.

### This overturns my earlier 500 Hz hypothesis

Earlier today I argued 100 Hz was the binding limit because a QRS complex spans only 8-10 samples
at that rate, and started a 1.7 GB re-download of `records500` to test it. The bandwidth sweep
contradicts that: if content above 15 Hz contributes almost nothing, content above 50 Hz (which
is the only thing 500 Hz sampling would add) is very unlikely to help.

**Recommendation: do not wait on the 500 Hz download.** It is not disproven, since we never tested
above 50 Hz directly, but the prior for it mattering is now low. If it finishes on its own it is
still worth one run to confirm. Recording the reversal here rather than deleting the earlier
hypothesis, because the sequence of being wrong and then measuring it is the useful part.

## 2026-07-27: adversarial review found 7 code defects and 5 doc errors

Two review agents were pointed at the work with instructions to assume it was broken. Both found
real problems with numerical evidence. Recording which of our REPORTED results are affected:

### Code defects

| id | file | defect | affects reported results? |
|---|---|---|---|
| D1 | evaluate.py | `curve` groups by one degrade key and ignores the rest, so SNR-only runs get averaged with full-preset runs and the spread is mislabeled "sd across seeds" | **No.** Our tables were aggregated manually by tag, not with `curve`. |
| D2 | evaluate.py | "clean baseline" line pools 14 runs across 4 architectures including a 5-epoch smoke test | **No.** Same reason. |
| D3 | features.py | relative band powers include the DC bin in the numerator but not the denominator; a DC offset of 10 makes `relpow_0_5hz` read 401 | **No.** Latent: our data is z-scored so DC is ~0. Real for un-normalised input. |
| D4 | degrade.py | the padlen comment is empirically false. padlen=999 is identical to padlen=300, and the residual edge error is 4.4x the in-window signal std in the first/last ~0.3 s. It cannot be padded away. | **Yes, mildly.** All three AD8232 presets carry edge artifacts the `clinical` arm does not. This biases CONSERVATIVELY: it makes degradation look slightly worse than it is, so the robustness finding is if anything understated. |
| D5 | degrade.py | demo column labelled "meas SNR dB" is ~99% a band-limiting metric, not the requested SNR | **No.** Our correlation and RMS numbers came from an independent verification script. |
| D6 | degrade.py | one NaN in the input silently destroys all 2000 output samples; no finiteness check although every other arg is validated | No, but unsafe for phase 4/5 hardware captures. |
| D7 | features.py | `bootstrap_ci` swallows any ValueError and drops the resample with no count, so a CI from 3 survivors looks like a healthy one | No, but it is a silent-failure class bug. |

The `snr_db` implementation itself was independently verified correct: per-record, power-based,
20 dB requested gives 20.074 dB measured with sd 0.196, matching the predicted finite-length
jitter of 0.19 dB.

### Hardware doc errors

24 prices were checked against live vendor pages and **every one matched to the cent**, including
the odd-precision ones that look most like fabrication. Errors found:

- **MATERIAL: leads-off detection is wrong for the two-pad build.** Per the AD8232 datasheet, DC
  leads-off is "used in three-electrode configurations only"; AC leads-off is the two-electrode
  mode and in it LOD- "is not used and remains in a logic low state". Parsing the SparkFun
  SEN-12650 Eagle file shows R19 = 0 ohm to GND populated and R20 = DNP, so **the board ships
  hardwired to DC mode, i.e. three electrodes**. Our BOM headlined a two-thumb-pad build and the
  firmware checklist requires both LO+ and LO- to toggle, which cannot happen in a two-electrode
  build. This would have cost real bench time to discover.
- Pi 5 hole inset stated as "3.5 mm all round" and tagged VERIFIED. Width checks out
  (56 - 49 = 7), length does not (85 - 58 = 27). Bosses placed from that table would be 20 mm out.
- Three minor: a price citation inconsistency, a boss-OD example disagreeing with its own rule,
  and a folder count that counted files as folders.

All are being fixed. The lesson worth keeping: the adversarial pass earned its cost, and the two
defects that mattered most were both cases of an unexamined assumption rather than a coding
mistake.

## 2026-07-27 (evening): cost reduction and session wrap

Sid asked whether the build could be cheaper. It can, by a lot, and the reason is a framing error
in the original BOM rather than expensive parts.

**`BOM.md` costs a demo device. The experiment needs a rig.** Those are different objects. The
experiment needs real ECG through a cheap front end in the trained representation, and nothing
else. On-device inference, display, battery and enclosure are all demo polish.

New `hardware/MINIMAL-RIG.md`: **roughly $17**, versus $71.35 for the BOM MINIMUM tier and $156.07
for RECOMMENDED. If any Arduino/ESP32/Pi is already on hand, marginal cost is **$11.99**.

Cuts justified by our own measurements, not by guessing:
- External ADS1115 ($14.95) cut because our quantization test gave median SNR 65.2 dB at 12 bits,
  and performance only degrades below roughly 20 dB.
- Display, battery, proto board, wire, buttons cut because the host laptop does all of it.
- Wider bandwidth explicitly not purchased, because the bandwidth sweep showed 50 Hz to 15 Hz
  costs only 0.25 yrs.

**Open risk recorded honestly:** the ESP32 internal ADC is nonlinear as well as 12-bit, and we
simulated quantization but NOT nonlinearity. So skipping the external ADC is cheaper than it is
justified. Mitigation is to characterise the ADC against a reference, or fall back to the ADS1115
if measured performance disappoints.

Verified price: ShillehTek AD8232 kit $11.99, product page read today, includes electrodes and
lead cables. NOT verified: ESP32-C3 SuperMini at ~$5, because Amazon served an anti-bot page.
Flagged as unverified in the doc rather than stated as fact.

### Two background tasks

Both spun off from findings in this session:
- README two-pad claim: **landed** (README now says two thumb pads plus a driven third contact).
- `train_baseline.bootstrap_ci` has the same silent-swallow bug as the one fixed in `features.py`
  (D7). Task was still running at wrap time, so `train_baseline.py` was deliberately left untouched
  to avoid a conflict. **Check this landed before trusting any new CI from the trainer.**

### Tomorrow

Sensor testing with the AI models. The pieces that are ready and waiting: `degrade.py` presets to
compare a real capture against, `final_eval.py` for held-out numbers, `calibrate.py` for the
percentile readout, and `firmware/record_to_npz.py` to get a real recording into the exact npz
format the model expects.

## Open questions

- Does more capacity or longer training close the gap to the targets, or is lead I at 100 Hz a
  genuine information ceiling? (Sweep in progress.)
- PTB-XL also ships `records500` at 500 Hz. If 100 Hz is the limiter, re-preparing at 500 Hz is
  a cheap experiment, though it changes the device sampling requirement.
- The targets in README were set from 12-lead literature. If they turn out to be unreachable from
  one lead, the honest move is to report that as a finding, not to quietly move the goalposts.

## 2026-08-12: predict.py, bootstrap fix, and a much bigger finding about CODE-15%

Built `src/predict.py`, the missing end-to-end path. One recording in, an honest readout out.
Reports a percentile against same-age peers rather than a raw heart age, because the fitted slope
of ~0.50 means a bare predicted age is substantially the population mean read back at the user.
Method: gap = pred - chrono, expected = a*chrono + b fitted on VAL, residual = gap - expected,
percentile = fraction of val residuals below it. Chronological age is an input, not a prediction.

Verified working on held-out records, and it enforces the 1000-sample contract with an error that
explains why the length is structural. `--demo` mode means it is testable with no hardware.

Fixed the `bootstrap_ci` silent-swallow bug in `train_baseline.py` that the background task never
completed. Same fix as `features.py` D7: count discards, warn above 5%, raise at 100%, and catch
non-finite RETURNS as well as raised exceptions (sklearn 1.8 returns NaN rather than raising).

### CODE-15% is open, and it has mortality data

Checked Zenodo record 4916206. Openly downloadable, no request, no credentialing:

- **345,779 exams from 233,770 patients** (PTB-XL is 21,799 from 18,869, so roughly 16x larger)
- columns include `age`, `is_male`, `patient_id`, and critically **`death`** (true if the patient
  died during follow-up) and **`timey`** (time to death, or follow-up time)
- 12-lead at 400 Hz, 4096 samples, zero-padded; lead order starts with DI, which is our lead I
- 46.3 GB total, but split across `exams_part{0..17}.zip`, so a partial download is viable
- also ships `nn_predicted_age` from Lima et al., which is a useful cross-check

**Why this matters more than external validation.** I previously said linking the age gap to an
outcome was the real impact ceiling and would need weeks of CITI credentialing for MIMIC. That was
wrong. The outcome data is sitting on Zenodo.

This unlocks the question that actually makes the project matter:

> **Does the age gap from a $17 single-lead device still predict mortality?**

Lima et al. showed the 12-lead ECG-age gap predicts mortality. Nobody has asked whether that
survives lead reduction AND cheap-hardware degradation. We already have the degradation simulator
and the lead-I pipeline, so the marginal work is a download plus a survival analysis.

Caveats to handle: 400 Hz with zero padding needs care when resampling to 100 Hz; mortality is
recorded only on each patient's first exam; age range is 16 to 85 so no children; and the download
is large enough that we should take 2 or 3 parts rather than all 18.

## 2026-08-12 (late): CODE-15% full download, and a novelty correction

### NOVELTY CORRECTION: the mortality question was already answered

I proposed "does the single-lead age gap predict mortality" as the high-impact upgrade. It is
already done, by the same paper we have been benchmarking against.

Dias et al. 2023 (SBCAS/TechRxiv), contribution #3 verbatim: "Demonstration that our age and sex
prediction models can serve as effective predictors of mortality for 12L ECGs and reduced lead
ECGs." They report hazard ratios for every lead set including 1L (HR 2.65 overestimation, 0.64
underestimation), on CODE-15%, the exact dataset I proposed downloading.

Also claimed: PROPHECG-Age Single (npj Digital Medicine, Jan 2026) built ECG-age from REAL wearable
single-lead patches, validated on two cohorts (MAE 10.01 and 11.88), and released model + weights.

**What is still unclaimed:** Dias reduced LEADS on clean hospital signals. PROPHECG used
medical-grade patches. Neither degraded the ANALOG FRONT END. The open question is therefore:

  > How much analog front-end quality does a mortality-predictive ECG biomarker require?

We have the only degradation simulator in this space, and now the outcome labels. Narrower than
what I pitched, but real. Third time this project's claim has narrowed under checking; each time
the science stayed valid and only the claim shrank.

### Why we are taking all 46.3 GB, and why it is NOT for accuracy

Natural experiment already in hand: Dias trained on the full CODE (~2M exams) and got 1-lead age
r = 0.679. We trained on PTB-XL (17,201 records) and got r = 0.679. **100x the training data,
identical single-lead correlation.** With our capacity sweep showing 17x more parameters also
changes nothing, that is two independent lines saying the ceiling is the signal.

Expected gain from 20x more training data: **age, essentially zero. Sex, maybe +0.03 AUC.**

The real reason is that the survival analysis is powered by DEATHS (3.6% of subjects), not exams:

| parts | exams | deaths | 95% CI on HR | detects HR dropping below |
|---|---|---|---|---|
| 2 | 40,000 | 926 | [1.57, 2.04] | 1.49 |
| 6 | 120,000 | 2,780 | [1.66, 1.93] | 1.61 |
| 18 | 360,000 | 8,341 | [1.71, 1.87] | 1.68 |

2 parts resolves only a 17% collapse in HR; 18 parts resolves 6%. That is 2.7x finer on the one
comparison the paper rests on. At the observed 2 MB/s the full pull is about 4 hours.

### CODE-15% contents (from the verified exams.csv, 345,779 rows)

- 233,770 patients; 233,647 rows carry a mortality label (first exam per patient)
- 8,341 deaths (3.6%), median follow-up 3.5 yrs, max 7.7
- age mean 50.7, range 17-100; male fraction 0.405; 39.4% normal ECGs
- `nn_predicted_age` from Lima et al. is included: their 12-lead model scores MAE 8.53, r 0.832
  on this data. Ours (lead I, PTB-XL-trained) is MAE 10.12, r 0.679. That is the honest gap
  between 12 leads of hospital equipment and one lead, and it belongs in the paper.

### DESIGN CONSTRAINT to respect later

CODE-15% has two uses that CONFLICT, and mixing them would be a silent leak:
  (a) EXTERNAL VALIDATION of the PTB-XL-trained model. Requires that we never train on it.
  (b) TRAINING DATA for the mortality/degradation analysis. Requires its own patient-wise splits.
Do both, but keep them strictly separate: report transfer using the existing PTB-XL checkpoints,
and for (b) split CODE-15% by patient_id and never let a patient cross folds, same rule as PTB-XL.

### Download safety

`scripts/download_code15.sh`: writes only to data/code15/, MD5-verifies every file against the
Zenodo manifest fetched 2026-08-12, moves mismatches to .corrupt rather than accepting them,
skips already-verified files, resumes partials. Proven: exams.csv downloaded and verified clean,
then correctly SKIPped on relaunch.

## 2026-08-13: CODE-15% external validation + the mortality/degradation experiment

### Download reality

Overnight run: parts 0 and 1 verified clean, parts 2-17 all TRUNCATED (0.00 to 0.09 GB against
2.67 GB expected). Not corruption: part2 had a valid ZIP header containing exams_part2.hdf5, and
Zenodo's manifest was unchanged. Cause is throttling or dropped connections under sustained load;
curl exited 0 each time because the server closed cleanly. **Only the MD5 check caught it**, which
is the entire reason it was there. Rewrote the script: size check before MD5 (instant, and
truncation is the real failure mode), 6 retries with exponential backoff, stall detection via
--speed-limit, 45 s pause between files, and never resume into an unverified remnant.

### Loader: only 37% of CODE-15% is usable, and here is why

`src/code15_loader.py`. Measured span distribution, not assumed:

| span | share |
|---|---|
| 7-10 s (mostly exactly 2934 samples = 7.33 s) | 61.7% |
| full 4096 samples (10.24 s) | 36.5% |
| under 7 s or all-zero | 1.4% |

Our contract is 1000 samples at 100 Hz = 10 s. A 7.3 s record yields 733. It cannot be stretched
(falsifies heart rate) or padded (fabricates input the model never saw), so those records are
REJECTED. 15,122 kept of 40,002.

Selection-bias check on the kept subset (this is the part that could have invalidated everything):
age 52.47 vs 53.16 dropped, p=0.19 NOT biased; male fraction 0.416 vs 0.380, p=0.006 marginal;
normal ECG 0.429 vs 0.369, **+6 pp mild bias**; and the reference 12-lead model predicts the kept
subset **+2.7 yrs older** despite it being slightly younger in reality. Report all of this.

Other observed facts: 20,001 records per part (not 20,000), lead 0 is DI, and records carry large
DC offsets (one ranged 3.2 to 6.0 mV) so per-record z-scoring is mandatory rather than cosmetic.

### External validation: the model transfers, with a real gap

PTB-XL-trained checkpoints run forward on CODE-15%, nothing refitted.

| | PTB-XL test | CODE-15% | 12-lead reference, same records |
|---|---|---|---|
| age MAE | 10.12 | **12.86 +- 0.23** | 8.64 |
| age r | 0.679 | **0.608 +- 0.020** | 0.842 |
| sex AUC | 0.765 | **0.728 +- 0.003** | - |

Correlation retains 90% crossing from a European hospital cohort to Brazilian telehealth with zero
fine-tuning, and still beats this cohort's constant predictor (17.17) by a wide margin. Honest
evidence the model learned physiology rather than PTB-XL artifacts.

### THE EXPERIMENT: does the mortality signal survive a cheap front end?

10,538 records with usable follow-up, 398 deaths (3.8%), median follow-up 3.3 yrs. Cox adjusted
for age and sex, Lima's +/-8 yr threshold fixed in advance, same patients in every arm so the
comparison is paired.

**A confound I caught and had to fix.** Degradation does not merely add noise, it BIASES the model
toward predicting older: mean gap moves +3.85 -> +10.56 -> +21.65 across presets. With a fixed +8
threshold the "over" group inflates from 4,020 to 7,788 of 10,538, and a group holding 74% of the
cohort is forced toward HR 1 by construction. Uncentred, the poor arm read HR 1.17 (p=0.37) and I
would have written "cheap hardware destroys the mortality signal." That would have been wrong.
Centring the gap within each condition (which a deployed device would do anyway) isolates
information loss from calibration shift:

| front end | mean gap | HR (gap > +8y) | HR (gap < -8y) |
|---|---|---|---|
| clinical | +3.85 | **2.47 [1.69, 3.61]** p=3e-06 | 0.75 [0.59, 0.97] |
| ad8232_good | +2.29 | **2.63 [1.76, 3.92]** p=2e-06 | 0.61 [0.47, 0.80] |
| ad8232_typical | +10.56 | **1.90 [1.22, 2.96]** p=0.005 | 0.74 [0.55, 1.01] |
| ad8232_poor | +21.65 | 1.43 [0.86, 2.38] **p=0.16** | 0.68 [0.46, 1.02] |

**Finding: the mortality signal survives good and typical cheap-front-end degradation and is lost
at poor quality.** The clean arm also REPLICATES Lima et al.: their 12-lead protective HR is 0.78,
ours is 0.75.

Two honest limits:
1. With 398 deaths the CIs overlap heavily. clinical [1.69,3.61] vs poor [0.86,2.38] are NOT
   significantly different from each other. We can say each of clinical/good/typical is
   individually significant and poor is not. Separating the conditions needs the full download.
2. ad8232_good (2.63) reading above clinical (2.47) is within noise and must not be over-read.

Separate deployment finding worth its own line: a cheap front end makes the model predict everyone
up to 22 years older. Ship that uncalibrated and every user is told their heart is ancient.

## 2026-08-15: FULL-SCALE RESULTS, and a correction to the 398-death conclusion

All 18 CODE-15% parts downloaded and verified overnight (the v2 retry/backoff script worked).
Loader rebuilt at full scale: **132,161 records kept of 345,797 (38.2%), 92,246 patients,
87,413 with usable follow-up, 3,066 deaths.** That is 7.7x the events of the pilot run.

### CORRECTION: "the signal is lost at poor quality" was an artifact of low power

On 398 deaths, ad8232_poor gave HR 1.43 [0.86, 2.38], p=0.16, and I reported that the mortality
signal is destroyed by poor front-end quality. With 3,066 deaths it is **HR 1.46 [1.19, 1.77],
p=2.0e-04**. The point estimate barely moved; the confidence interval shrank and crossed into
significance. The earlier conclusion was underpowered, not wrong-signed, but it was still a
conclusion I should not have drawn.

### The actual finding, at full power

87,413 records, 3,066 deaths, Cox adjusted for age and sex, gap centred within condition,
same patients in every arm so the comparison is paired.

| front end | mean gap | HR (gap > +8y) | HR (gap < -8y) |
|---|---|---|---|
| clinical | +4.19 | **1.99 [1.72, 2.31]** p=1.7e-19 | 0.64 [0.58, 0.70] |
| ad8232_good | +2.57 | **2.03 [1.73, 2.38]** p=2.9e-18 | 0.63 [0.57, 0.69] |
| ad8232_typical | +10.84 | **1.80 [1.51, 2.13]** p=3.3e-11 | 0.65 [0.58, 0.72] |
| ad8232_poor | +21.85 | **1.46 [1.19, 1.77]** p=2.0e-04 | 0.81 [0.70, 0.94] |

**The mortality signal survives every level of cheap-front-end degradation we simulated.** It
degrades gracefully (1.99 -> 2.03 -> 1.80 -> 1.46) rather than collapsing. All four conditions are
individually significant.

Reference: Lima et al. 12-lead on full CODE-15% gives HR 1.79 [1.69, 1.90] over and 0.78
[0.74, 0.83] under. Our clean single-lead arm gives 1.99 [1.72, 2.31], CI overlapping theirs, and
a STRONGER protective direction (0.64 vs 0.78).

Honest limits:
1. Comparing overlapping CIs across conditions is conservative because the arms are PAIRED (same
   patients). clinical [1.72,2.31] vs poor [1.19,1.77] barely overlap; clinical vs typical clearly
   do. A formal paired test of the difference would be more powerful and has NOT been run.
   Do not claim conditions differ from each other on the strength of these CIs alone.
2. The +8 year threshold is Lima's, fixed in advance. Good practice, but it means the "over" group
   is 30-36% of the cohort rather than a tail.

### External validation at full scale

| | PTB-XL test | CODE-15% (132,161 records) | 12-lead reference, same records |
|---|---|---|---|
| age MAE | 10.12 | 12.96 +- 0.27 | 8.62 |
| age r | 0.679 | 0.599 +- 0.021 | 0.842 |
| sex AUC | 0.765 | 0.730 +- 0.004 | - |

Essentially identical to the 2-part pilot (r 0.608 -> 0.599), which is itself reassuring: the
pilot was representative. Constant predictor on this cohort is MAE 17.10.

## 2026-08-16: eight readouts, and the quality-floor design table

Sid asked for an array of outputs rather than one heart age, and for on-device inference with the
app optional. Both are now grounded.

### On-device is confirmed feasible
133,730 params = 522 KB float32, **130.6 KB int8**. ESP32-S3 has 512 KB SRAM, so the quantized
model fits with room spare; ~0.5 s per reading at 240 MHz. No phone required, which matters for a
demo. The app becomes history/tracking only.

### Data ceiling: we already hold everything obtainable
CODE-15% is the openly released 15% slice of CODE (~2M exams). We have all 18 parts. The other 85%
requires written application to the Telehealth Network of Minas Gerais, non-commercial only,
institutional affiliation, ~3 months review. **There is no more open data to get.**

### Multi-target model (src/multitask.py)
One shared trunk, 134,504 params, eight heads. Patient-wise splits on CODE-15%
(train 105,849 / val 13,201 / test 13,111 exams from 92,246 patients, leakage asserted zero).
pos_weight used because diagnoses sit at 1.6-2.4% prevalence.

Test results on held-out patients: age MAE 10.62 r **0.729**, sex AUC **0.813**,
1dAVb 0.976, RBBB 0.967, LBBB 0.989, SB 0.988, ST 0.987, AF 0.973.

Both age r and sex AUC now exceed Dias et al.'s published single-lead numbers on this same
dataset (0.679 and 0.800). **Do not read that as "more data helped."** Our earlier PTB-XL model
transferred to CODE-15% at r 0.599; training in-domain gives 0.729. The gain is DOMAIN MATCH, not
data volume, and the honest comparison to Dias is confounded by their test set being all of
CODE-15% while ours is a 10% patient-held-out slice of it.

### Confound check on the new targets
Sinus brady/tachycardia are DEFINED by heart rate (<50, >100 bpm), so a high AUC there could be
tautological. Tested against a hand-computed heart rate and RR variability on 14,707 records:

| condition | HR alone | RR-sd alone | CNN | gain |
|---|---|---|---|---|
| RBBB | 0.503 | 0.595 | 0.967 | +0.372 |
| AF | 0.586 | 0.598 | 0.973 | +0.375 |
| 1dAVb | 0.637 | 0.532 | 0.976 | +0.339 |
| LBBB | 0.681 | 0.530 | 0.989 | +0.308 |
| SB | 0.775 | 0.741 | 0.988 | +0.213 |
| ST | 0.832 | 0.607 | 0.987 | +0.155 |

Conduction targets and AF: heart rate is near chance, so the network is doing real morphology.
**Caveat to publish: for SB and ST the gain is smaller AND my peak detector is crude, so a good
heart-rate algorithm would close much of that gap. Those two are partly definitional and must not
be advertised as deep-learning wins.**

### THE DESIGN TABLE (src/quality_floor.py), and a refuted hypothesis

AUC through each simulated front end, same held-out patients in every arm:

| target | family | clinical | good | typical | poor | loss |
|---|---|---|---|---|---|---|
| sinus bradycardia | rhythm | 0.988 | 0.989 | 0.987 | 0.974 | -0.014 |
| left BBB | conduction | 0.989 | 0.991 | 0.984 | 0.975 | -0.014 |
| sinus tachycardia | rhythm | 0.987 | 0.987 | 0.985 | 0.958 | -0.029 |
| right BBB | conduction | 0.967 | 0.969 | 0.965 | 0.921 | -0.046 |
| 1st-deg AV block | conduction | 0.976 | 0.973 | 0.961 | 0.896 | -0.079 |
| atrial fibrillation | rhythm | 0.973 | 0.975 | 0.964 | 0.868 | -0.105 |
| sex | morphology | 0.813 | 0.804 | 0.769 | 0.686 | -0.126 |
| age (r) | morphology | 0.729 | 0.711 | 0.655 | 0.526 | -0.202 |

**HYPOTHESIS REFUTED.** I predicted rhythm robust / conduction fragile. Measured: rhythm loses
0.050 on average, conduction 0.046. Indistinguishable.

**The real axis is P-wave dependence and grossness of the feature.** The two most fragile
diagnoses are exactly the two requiring P-wave visibility: AF (diagnosed by ABSENT P waves,
-0.105) and 1st-degree AV block (prolonged PR interval, needs the P wave to measure, -0.079). The
P wave is ~0.1 mV, an order of magnitude below the QRS, so it is the first casualty of a noisy
amplifier. Meanwhile LBBB barely moves (-0.014) because it presents as a grossly widened QRS.

General principle the data supports: **gross pathology survives cheap hardware; subtle physiology
does not.** Age is worst of all (-0.202) because it has no single dramatic feature, only
distributed subtlety.

Design consequence, which is the point of the whole paper: a $17 device can credibly screen for
bundle branch block and rate abnormalities. It should NOT be trusted for AF or AV block without a
better front end, and age estimation needs the best front end of all.

## 2026-08-16 (later): paired mortality test, and the P-wave hypothesis fails its own bar

### U-Net: wrong tool for this task, right tool for one side quest
U-Net is an encoder-decoder for DENSE per-sample output. Our heads emit one number per record, so
a U-Net decoder would be built and then discarded. The legitimate use is ECG DELINEATION (labelling
every sample P / QRS / T), which would let us MEASURE P-wave detectability collapsing with front-end
quality instead of inferring it. Needs delineation labels; PTB-XL and CODE-15% have none, LUDB
(PhysioNet, 200 records) does. Real side quest, not free.

### Plan correction before running it
I had proposed extending the mortality analysis to the multi-target model. That would have been a
mistake: that model trained on CODE-15% patients, so it could only be evaluated on the 13,111
held-out exams, dropping us from 3,066 deaths to roughly 300. The PTB-XL model stays because it is
fully external and keeps the power. Different models, different jobs.

### PART 1: the paired test delivers the claim the CIs could not

Bootstrap over PATIENTS (300 resamples), recomputing the DIFFERENCE in log hazard ratio, which
cancels the variance shared between arms:

| comparison | HR ratio vs clean | 95% CI | differs? |
|---|---|---|---|
| clinical vs ad8232_typical | 1.11 | [0.95, 1.29] | no |
| clinical vs ad8232_poor | **1.38** | **[1.16, 1.69]** | **YES** |

So we can now state: **a poor front end significantly weakens the mortality signal; a typical one
does not measurably.** Previously we could only say each arm was individually significant. This is
the correct instrument because the arms share patients, and independent CIs were needlessly
conservative.

### PART 2: P-wave hypothesis, directionally right, fails the pre-specified bar

Pre-specified: P-dependent targets should lose >2x what QRS-dependent targets lose under an 8 Hz
high-pass (which strips the ~0.5-10 Hz P band while leaving QRS at 8-40 Hz).
Measured: P-dependent (AF, 1dAVb) -0.233, QRS-dependent (LBBB, RBBB) -0.147. **Ratio 1.6x.
NOT SUPPORTED at the bar I set.** Recording the failure rather than moving the bar.

| target | HP 8Hz (kills P) | LP 20Hz (kills QRS detail) |
|---|---|---|
| 1st-deg AV block | **-0.334** | -0.006 |
| sex | -0.228 | -0.024 |
| left BBB | -0.173 | -0.002 |
| atrial fibrillation | -0.131 | -0.004 |
| right BBB | -0.121 | -0.014 |
| sinus bradycardia | -0.009 | -0.002 |
| sinus tachycardia | +0.002 | 0.000 |

**Why AF broke the pattern: REDUNDANCY.** AF is detectable two independent ways, absent P waves AND
irregular RR intervals. Strip the P wave and the rhythm route survives, so AF only loses 0.131.
1st-degree AV block has a single route (P-to-QRS timing) and collapses by 0.334, the largest loss
on the board. Robustness tracks the NUMBER OF INDEPENDENT DETECTION ROUTES, not merely which
waveform component is involved. **This explanation is post-hoc and needs its own test before it
appears in a paper as anything stronger than a hypothesis.**

### The engineering finding, which qualifies our earlier claim

Compare the two columns. Removing everything ABOVE 20 Hz costs at most 0.024 AUC. Removing
everything BELOW 8 Hz costs up to 0.334.

Our earlier "noise matters, bandwidth does not" must be restated: **high-frequency bandwidth does
not matter; low-frequency response matters enormously.** For the build this means the AD8232's
HIGH-PASS CORNER is the specification to care about, and paying for wider high-end bandwidth is
wasted money. That is a sharper and more actionable statement than the original.

## 2026-08-16 (evening): 3 seeds, and the redundancy explanation now TESTED

### Rigor gap fixed
The entire quality-floor table had been built on ONE seed, violating our own 3-seed rule. Retrained
seeds 1 and 2. Standard deviations are tiny, so the table stands, but it should never have shipped
at n=1.

| target | mean | sd (3 seeds) |
|---|---|---|
| age MAE (yrs) | 10.61 | 0.06 |
| age correlation | 0.730 | 0.001 |
| sex | 0.815 | 0.002 |
| 1st-deg AV block | 0.975 | 0.001 |
| right BBB | 0.971 | 0.008 |
| left BBB | 0.990 | 0.001 |
| sinus bradycardia | 0.987 | 0.002 |
| sinus tachycardia | 0.988 | 0.002 |
| atrial fibrillation | 0.971 | 0.004 |

### Redundancy explanation: 3/3 pre-specified predictions held

The post-hoc story from the failed P-wave test is now tested directly. Built the two detection
routes as SEPARATE interpretable classifiers: a rhythm route (R-peak timing features only, zero
morphology) and a morphology route (median beat, which averages rhythm away). Trained on clean
data, evaluated clean and through an 8 Hz high-pass.

| target | route | clean | HP 8Hz | change |
|---|---|---|---|---|
| AF | rhythm | 0.870 | **0.939** | **-0.070 (IMPROVED)** |
| AF | morphology | 0.918 | 0.766 | +0.151 |
| 1dAVb | rhythm | **0.624** (useless) | 0.628 | -0.004 |
| 1dAVb | morphology | 0.910 | 0.802 | +0.108 |
| LBBB | rhythm | 0.856 | 0.570 | +0.286 |
| LBBB | morphology | **0.986** | **0.939** | +0.047 |
| SB | rhythm | **0.964** | 0.967 | -0.003 |
| SB | morphology | 0.875 | 0.708 | +0.167 |

Predictions stated in advance, all three held:
1. AF rhythm route survives the filter (drop < 0.05): -0.070 PASS
2. AF morphology hurt more than AF rhythm: +0.151 vs -0.070 PASS
3. 1dAVb has no usable rhythm route: 0.624 vs AF's 0.870 PASS

**This mechanically explains the whole quality-floor ordering.** AF survives because its rhythm
route is strong and immune. 1dAVb collapses because its rhythm route is worthless, leaving it
wholly dependent on morphology. LBBB survives because its morphology route is both strong and
robust. SB survives because rate is unaffected by spectral filtering.

### UNPLANNED FINDING, and the most actionable one yet

**The AF rhythm route got 0.070 BETTER under the high-pass filter** (0.870 -> 0.939). That is
physics, not noise: stripping sub-8 Hz content removes baseline wander, which makes R peaks easier
to locate, which makes rhythm analysis more reliable.

So filtering is not a uniform tax. **The optimal high-pass corner DEPENDS ON THE TARGET.**
Aggressive filtering helps rhythm targets and hurts morphology targets. A single fixed filter is
therefore a compromise. Design consequence: capture wide and apply TWO software filter settings to
the same recording, one aggressive path for rhythm targets and one preserving low frequencies for
age and conduction. That costs nothing in hardware and beats either single choice.

## 2026-08-16 (night): two proposals refuted, transformer question closed

### DUAL-FILTER PATH: REFUTED. My design recommendation was wrong.

Last session I proposed capturing wide and applying two software filter paths, based on the
hand-built rhythm classifier improving +0.070 under an 8 Hz high-pass. Tested properly by TRAINING
filter-matched models (applying a filter only at test time is a distribution shift, not a fair
test), 3 seeds each, each evaluated on its own filter:

| family | mean gain from training on filtered input |
|---|---|
| rhythm | +0.0021 |
| conduction | +0.0009 |
| morphology | **-0.0183** |

Best single filter, mean AUC over 7 targets: 0.9568. Dual routing: 0.9584. **Gain +0.0015.**

**Why I was wrong:** the hand-built classifier gained from pre-filtering because it is a FIXED
algorithm whose R-peak detector was confused by baseline wander. A CNN's first conv layer can
LEARN whatever filtering helps, so it gains nothing. Generalising from a hand-engineered pipeline
to a learned one was the error.

Silver lining: the device gets SIMPLER, not more complex. One capture path, no dual filtering, no
extra firmware.

### TRANSFORMER: question closed, does not help

PTB-XL val, 3 seeds each:

| model | params | age MAE | sex AUC | age r | sec/run |
|---|---|---|---|---|---|
| CNN (ecgnet) | 133,730 | **9.81 +- 0.07** | **0.7512 +- 0.0038** | 0.682 | 29 |
| ResNet1D | 2,229,146 | 10.02 +- 0.08 | 0.7469 +- 0.0096 | 0.673 | 152 |
| Transformer | 243,810 | 9.95 +- 0.02 | 0.7350 +- 0.0046 | 0.670 | 113 |

Transformer is 0.14 yrs worse on age (inside the 0.5 threshold, so no difference) and 0.016 AUC
worse on sex (just outside the 0.014 threshold, so marginally worse), at 4x the training time.

**Three architectures now land in the same place. That is a fourth independent line of evidence
for the information ceiling**, alongside the capacity sweep, the Dias data comparison, and
degradation robustness. The "did you try a transformer" review question is now answered with
evidence rather than assertion.

### Bug worth remembering
The transformer job never started overnight: its wait loop was `pgrep -f "multitask.py"`, and the
loop's OWN command line contains that string, so it matched itself and waited forever. Same class
of self-matching bug as the earlier `grep -c` counting shell wrappers. When polling for a process,
make sure the poller cannot match itself.

## 2026-08-16 (close): the presentation layer, and three more negative results

Sid asked what changes if the user states their sex, and how outputs should read for laymen versus
doctors. All three questions got measured rather than argued.

### 1. Stated sex does NOT help the model

Trained a sex-conditioned age head (`--use-sex-input`, sex concatenated to the pooled features
before the age head), 3 seeds, patient-wise splits.

| metric | model infers sex | user states sex | gain |
|---|---|---|---|
| age error (yrs) | 10.61 +- 0.06 | 10.50 +- 0.02 | +0.11 |
| age correlation | 0.730 +- 0.001 | 0.736 +- 0.001 | +0.005 |

0.11 yrs against a 0.5 yr claim threshold. **Inside noise, not claimable.** The model already
extracts whatever sex information it needs from the waveform, which is consistent with the
information-ceiling result.

### 2. Sex disagreement as a quality flag: real but too weak to use

Idea: if the device confidently disagrees with the stated sex, the recording is probably bad
(reversed leads, poor contact). Tested on 13,111 held-out records:

| group | n | age MAE |
|---|---|---|
| device agrees with stated sex | 9,649 | 10.43 |
| device disagrees | 3,462 | 11.16 (+0.73) |
| CONFIDENT disagreement (p>0.85) | 232 | 11.64 |
| confident agreement | 2,604 | 10.08 (penalty +1.56) |

Enrichment of disagreement among the worst 10% of predictions: **1.13x**. Directionally real,
far too weak to gate on. Could be one input among several; must not be sold as a self-check.

### 3. THE PPV RESULT, which should reframe the whole product

AUC is what ML reports. PPV is what a clinician asks. At a 95%-sensitivity screening operating
point, per 1,000 people screened:

| condition | AUC | prev | PPV | flagged | real | false alarms |
|---|---|---|---|---|---|---|
| sinus tachycardia | 0.987 | 1.9% | 52.2% | 34 | 18.0 | 16 |
| left BBB | 0.990 | 1.8% | 46.2% | 38 | 17.4 | 20 |
| sinus bradycardia | 0.988 | 1.8% | 36.2% | 46 | 16.7 | 29 |
| atrial fibrillation | 0.971 | 1.9% | **16.2%** | 109 | 17.7 | **91** |
| 1st-deg AV block | 0.976 | 1.4% | 15.1% | 90 | 13.6 | 76 |
| right BBB | 0.971 | 2.2% | **10.8%** | 193 | 20.9 | **172** |

**Five of six AF alarms would be false.** Not a model failure, just 2% prevalence.

**But NPV is 99.9% for every condition.** So the device is excellent at ruling OUT and mediocre at
ruling IN. That inverts the product framing:

  NOT "this device detects atrial fibrillation"
  BUT "this device tells you when you almost certainly do not need to worry, and when you should
      get a proper ECG"

A rule-out instrument. More truthful and far more defensible in front of a cardiologist.

### Presentation design that follows from the numbers

**The eight readouts are two different kinds of thing and must not share a layout.**
- FINDINGS (6 diagnoses) are events: binary, actionable, "go get checked".
- TREND (age gap) is a line: meaningless as one reading, meaningful over months.

**Device screen: three states, not eight numbers.**
1. Nothing found (trustworthy, NPV 99.9%)
2. Worth checking (never "you have AF"; "features a proper ECG should look at")
3. Poor recording, try again (driven by signal quality, not findings)

**Never display a raw heart age** (slope 0.497). Display a percentile against same-age AND
**same-sex** peers. This is where stated sex genuinely matters: not for the model, for the
normative reference distribution.

**Doctor-facing readout needs:** the actual waveform (they will not trust a number without the
trace), standard intervals they recognise (HR, PR, QRS), probabilities not binary calls, an
explicit signal-quality indicator, and a stated operating point so the trade-off is visible.

### Bug caught mid-analysis
The glob `mt_s*.json` silently matched `mt_sexin_s*.json`, so the "baseline" arm pooled the very
runs it was being compared against (n=6 instead of 3). Caught because the seed count looked wrong.
Use `re.fullmatch` for tag comparisons, not shell globs.

### Standing conclusion after today
Sex input, sex-as-QC, dual filters, transformers, bigger CNNs, residual nets, 500 Hz sampling:
all tested, all negative or inside noise. **The modelling side is at its ceiling. Every remaining
gain is in the presentation layer and the hardware.**

### DESIGN DECISION (Sid, 08-16): sex is an INPUT, not an output

Rationale, and it is the right principle: never infer what the user reliably knows. Predicting it
only adds a way to be wrong.

The clean line this draws through the whole design:
  **Age is PREDICTED because the gap between predicted and stated age IS the biomarker.**
  **Sex is INPUT because sex is not a biomarker, it is a covariate.**

Consistent with measurement: the sex-conditioned model was marginally the better one
(10.50 vs 10.61 yrs), so taking sex as input costs nothing.

Implementation consequences:
1. Ship `--use-sex-input`. Stated sex feeds the age head.
2. **Stated sex drives the percentile reference**, which is the place it genuinely matters:
   normative ECG differs by sex, so the comparison must be same-age AND same-sex.
3. **Keep the sex head computing but never display it.** It costs one linear layer. Its only job
   becomes one input to a composite signal-quality score, alongside leads-off detection, signal
   variance and R-peak-count plausibility. On its own it is far too weak (1.13x enrichment), but
   a weak free signal is worth having inside a composite.
4. Do NOT delete the sex head from training. It is a multi-task regulariser and the measured
   benefit of conditioning was computed WITH it present. Removing it is a separate experiment
   nobody has run.

Edge case to handle honestly rather than over-engineer: a wrong or ambiguous sex entry sends the
percentile to the wrong reference distribution. For transgender users the medically correct
reference is genuinely unsettled, since ECG norms track hormonal and anatomical factors rather
than recorded sex. The device should let the field be changed and should say which reference it
used, rather than pretending the question does not exist.

## 2026-08-16: hardware CAD, wiring, and the ESP32-C3 option resolved

### Sizing sheets downloaded and independently verified
`hardware/datasheets/`: Espressif DevKitC-1 DXF (726 KB, import straight to OnShape) and
dimensions PDF, SparkFun AD8232 Eagle files, AD8232 datasheet (via SparkFun's mirror; Analog
Devices blocks direct fetch), Pi 5 mechanical drawing. 7 of 8 links live on first try.

**Re-parsed the AD8232 board file myself rather than trusting the earlier extraction.** Confirmed:
outline 35.56 x 27.94 mm (4 segments on layer 20), four STAND-OFF elements at (2.54,2.54),
(33.02,2.54), (2.54,25.40), (33.02,25.40), drill 3.302 mm, hole pattern 30.48 x 22.86 with a
uniform 2.54 mm inset. First parse attempt was wrong (grabbed package-local hole definitions
instead of placed elements); fixed before reporting, since bosses 20 mm out of place is exactly
the class of error the fact-checker caught on the Pi 5.

### ESP32-C3 SuperMini resolved
22.5 x 18 mm board, 24 x 18 bounding box (USB-C protrudes ~2 mm). $6.00 at Lonely Binary, sold in
multiples of 3. Community-documented (Mischianti, sigmdel, FritzenLab), NOT an official Espressif
drawing, so good but not vendor-verified. Single-core RISC-V @160 MHz, 400 KB SRAM, ADC1 on
GPIO0-4 only.

### CAD generated: `hardware/cad/build_cad.py`, STL in `hardware/cad/stl/`
Parametric, trimesh + manifold3d booleans, all meshes **watertight**. Produces board blanks for
all three boards and base+lid for both build variants.

**FINDING THAT CHANGED THE DECISION: both variants come out identically sized, 115 x 50 x 18 mm.**
The thumb pads set the envelope (2 x 35 mm pads + 25 mm gap + margins = 111 mm), and every board
fits inside that regardless. I had assumed the C3 would buy a smaller device; it does not.

Consequence: the MCU choice is now purely compute/cost/documentation, with size removed. And the
enclosure does not change, so prototyping on the S3 and swapping to the C3 later is free.

Print estimate: ~13 g at 35% infill, about $0.31 of filament per unit.

### Wiring: `hardware/WIRING.md`
Both MCU options pinned out. The binding constraint on every ESP32 part: **ADC2 is unusable while
WiFi is active**, so the ECG signal must sit on ADC1. S3 gets GPIO1 (ADC1_CH0); C3 gets GPIO2
(ADC1_CH2), and the C3's ADC1 budget is only GPIO0-4. Leads-off pins deliberately placed off the
ADC block. On the C3, avoid GPIO8 (onboard LED) and GPIO9 (boot strap).

Also specified the **injection rig** for validation: 100 kΩ / 100 Ω divider gives 1/1001
attenuation (1 V RMS headphone out -> 0.999 mV, ECG amplitude) with 99.9 Ω output impedance.
Bench-only, never with a person connected. Tests the amplifier, ADC and firmware; does NOT test
the electrode-skin interface, lead vector, or motion. That limitation goes in the paper.

RECOMMENDATION: prototype on ESP32-S3 DevKitC-1 (better documented, wider ADC1 budget, ~0.5 s
inference), keep the C3 SuperMini as a cost-down (~1.5-2.5 s [ESTIMATE], unmeasured).

## 2026-08-23: wiring error caught and fixed, diagram drawn

Sid asked for drawn wiring and for the pin assignments to be checked. Checking found a real error.

### CORRECTION: ESP32-C3 ECG pin was on a strapping pin

WIRING.md had the AD8232 output on **GPIO2** for the C3 option. Per Espressif's ESP32-C3 schematic
checklist, **GPIO2, GPIO8 and GPIO9 are strapping pins**, and the boot-mode table requires
**GPIO2 = 1 at reset** for normal SPI boot. The AD8232 output idles near mid-supply (~1.65 V on a
3.3 V rail), which sits in the ambiguous band at a strapping threshold, so it could have
intermittently stopped the board booting. That is a nasty class of bug: works sometimes, fails
sometimes, and looks like a bad solder joint.

Fixed to **GPIO3 (ADC1_CH3)**. Safe non-strapping ADC1 pins on the C3 are GPIO0, GPIO1, GPIO3,
GPIO4; GPIO0/GPIO1 double as the 32 kHz crystal pins and GPIO4 is JTAG MTMS, so GPIO3 is the clean
one. Also documented: avoid GPIO8 (onboard LED), GPIO9 (boot strap), GPIO12-17 (in-package SPI
flash). GPIO6/GPIO7 are JTAG MTCK/MTDO but fine as plain digital inputs.

The S3 assignment (GPIO1 = ADC1_CH0, LO+ GPIO15, LO- GPIO16) was checked and is correct: S3
strapping pins are GPIO0, GPIO3, GPIO45, GPIO46, none of which we use.

### Drawn wiring: `hardware/wiring-diagram.svg`
Electrodes -> AD8232 -> both MCU options side by side, plus grounding rules and the injection rig
with the divider values. Validates as well-formed XML.
