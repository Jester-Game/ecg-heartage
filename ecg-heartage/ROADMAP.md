# Strategy and Roadmap

Written 2026-07-26, after the data pipeline passed verification. This is the analysis plan.
Writing targets down *before* running experiments is deliberate: it is what separates a result
from fishing, and a judge or reviewer will ask.

## The core idea: simulate the cheap device before building it

The experiment is "can a $5 single-lead front-end reproduce clinical-grade ECG biomarkers?"
The obvious way to answer that is to build the device and try. That is slow, costs money, and if
the answer is no we find out last instead of first.

Instead: **build a software model of the AD8232 signal chain, apply it to PTB-XL, and measure how
performance decays as signal quality degrades.** That produces a dose-response curve. Then the
hardware phase becomes a *prediction test*: the real device lands somewhere on that curve, and we
check whether it lands where the simulation said it would.

This is better science and better risk management at the same time:

- A complete, defensible result exists before any hardware is bought.
- If lead-I age prediction collapses at realistic noise levels, we learn it in week one.
- The hardware phase tests a falsifiable prediction rather than just "does it work."
- Clean division of labour: **simulation covers the signal chain; hardware covers what simulation
  cannot** (thumb-contact lead vector, real skin impedance, real motion).

### What the degradation model contains

| Effect | Clinical machine | AD8232 handheld | How we simulate |
|---|---|---|---|
| Bandwidth | 0.05–150 Hz | ~0.5–40 Hz typical | Butterworth band-pass sweep |
| Noise floor | high SNR, gel electrodes | dry contact, higher Z | additive noise, SNR sweep |
| Quantization | 16-bit | 12-bit ADC (ESP32) | quantize to N bits |
| Baseline wander | minimal | thumb pressure drift | low-freq sinusoid/random walk |
| Muscle artifact | patient at rest | hand/forearm EMG | band-limited noise bursts |
| Lead vector | true lead I | thumb-to-thumb approx | **cannot simulate, hardware only** |

## Phases

| Phase | Goal | Exit criterion | Est. |
|---|---|---|---|
| **0** | Data pipeline | ✅ done, all checks passed | — |
| **1** | Clean baseline | age MAE < 12 yrs, sex AUC > 0.80 on **val** | days |
| **2** | Rigor scaffold | seeds, bootstrap CIs, unit tests, tracking | ~1 wk |
| **3** | **Degradation study** | full dose-response curves, the core result | 1–2 wk |
| **4** | Hardware | AD8232 handheld + printed shell, records clean traces | ~2 wk |
| **5** | Cross-device test | real device lands on predicted curve (or does not) | ~1 wk |
| **6** | Deliverable | poster, demo, write-up | ~1 wk |

Phases 1–3 need no hardware and no money. If time runs short, phases 0–3 alone are a complete
project.

## Statistical rules, fixed now

From power analysis on n_test = 2,164:

- **MAE 95% CI half-width: ~±0.4 years.** Minimum detectable paired gap: **0.27–0.60 yrs**.
  → Any ablation difference under ~0.5 yrs is noise. Do not claim it.
- **Sex AUC precision: ±0.014.** So 0.90 vs 0.92 is not a real difference; 0.90 vs 0.95 is.
- **3 seeds minimum** (SE 0.087 yrs), 5 preferred (0.067). More than 5 is wasted compute.
- **Report bootstrap CIs**, not bare point estimates. 1,000 resamples.
- **The test fold is touched ONCE**, at the very end. All development uses val. Repeated peeking
  at test is how you overfit 2,164 records without noticing.

## Known trap: age-bias correction

Age-prediction models regress toward the mean. They over-predict the young and under-predict the
old, so the raw "age gap" is correlated with true age. Untreated, every 20-year-old at the science
fair reads as "older heart" and every 80-year-old as "younger heart," which is an artifact, not a
finding.

Standard fix (from the brain-age literature): fit `gap ~ a * true_age + b` on the **validation**
fold, then apply that correction to test. Report both corrected and uncorrected, and show the
residual-vs-age plot to prove the correction worked. This must be in place before any live demo.

## Confound checks (do not skip)

1. **Is it just heart rate?** Fit a linear model on a handful of hand-engineered features (heart
   rate, RR variability, QRS duration, R amplitude). If that gets MAE 12 and the CNN gets 9, say so
   plainly. The PheWASNet authors did exactly this to explain their own model.
2. **Saliency.** 1D Grad-CAM over the beat to see which segment drives the prediction. Doubles as
   poster material and as a guard against the model latching onto an artifact.
3. **Sex leakage into age.** Check whether age error differs by sex; report per-subgroup metrics.

## Software

Already installed and sufficient. No new heavyweight dependencies.

| Need | Tool | Status |
|---|---|---|
| Model | PyTorch 2.11 + MPS | ✅ |
| Signal processing | scipy.signal (butter, filtfilt) | ✅ |
| Metrics | scikit-learn | ✅ |
| PhysioNet IO | wfdb 4.3.1 | ✅ |
| Figures | matplotlib | ✅ |
| Unit tests | pytest | to install |
| Tracking | plain JSON per run + a table builder | to write |

Deliberately **not** using Weights & Biases or similar: it needs an account, and a JSON file per
run plus a small aggregator is enough at this scale and keeps everything reproducible offline.

## Files to add

```
src/degrade.py        # AD8232 signal-chain simulation (the core contribution)
src/features.py       # hand-engineered baseline features (confound check)
src/calibrate.py      # age-bias correction
src/evaluate.py       # bootstrap CIs, subgroup metrics, saliency
tests/                # pytest: pipeline invariants, degradation correctness, leakage guard
results/              # one JSON per run
```

## Immediate next actions

1. Fill in `combine_losses()` in `train_baseline.py` (the multi-task weighting decision).
2. Run the clean baseline; confirm it beats the 14.03 yr constant-predictor floor convincingly.
3. Only then start Phase 2.
