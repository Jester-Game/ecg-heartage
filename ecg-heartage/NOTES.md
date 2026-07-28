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

## Open questions

- Does more capacity or longer training close the gap to the targets, or is lead I at 100 Hz a
  genuine information ceiling? (Sweep in progress.)
- PTB-XL also ships `records500` at 500 Hz. If 100 Hz is the limiter, re-preparing at 500 Hz is
  a cheap experiment, though it changes the device sampling requirement.
- The targets in README were set from 12-lead literature. If they turn out to be unreachable from
  one lead, the honest move is to report that as a finding, not to quietly move the goalposts.
