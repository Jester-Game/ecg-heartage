# ECG Heart-Age: a $30 handheld that reads what no cardiologist can

**Primary project, chosen 2026-07-25** after a weighted cross-check of 11 candidates
(see `../screening-device-ideas.md`). Score 4.85/5 vs 3.90 for the runner-up, and it held first place
under sensitivity analysis.

## The claim

A CNN reads information out of a 10-second ECG that a human expert cannot extract at all:
biological age, sex (AUC ~0.97), and a growing list of non-cardiac conditions. The gap between what a
person can see in the trace and what the network sees IS the result.

## The experiment (this is what makes it a fair/paper project, not a reimplementation)

> **Can a $5 single-lead front-end reproduce clinical-instrument-grade ECG biomarkers well enough to
> preserve age and sex prediction?**

Reference arm: PTB-XL, recorded on clinical 12-lead machines.
Test arm: an AD8232 handheld, lead I only, recorded by us.
A negative result ("the cheap rig loses the signal") is still a real finding.

## Targets

**These were revised on 2026-07-27 after we realised the original targets were anchored to
12-lead literature, which is the wrong reference class for a single-lead device.** The revision
and its reasoning are recorded in NOTES.md rather than quietly edited, because moving a goalpost
after seeing results is otherwise bad practice.

The right comparison is Dias et al. 2023 (doi 10.36227/techrxiv.23908089), who ran the
lead-reduction study explicitly:

| Leads | Age MAE | Age rho | Sex AUC |
|---|---|---|---|
| 12-lead | 9.02 | 0.811 | 0.910 |
| **1-lead** | **11.63** | **0.679** | **0.800** |
| **ours, lead I** | **9.81** | **0.682** | **0.751** |

Revised targets: match or beat published **single-lead** performance, i.e. age rho >= 0.68 and
sex AUC >= 0.80. Age rho is already met. Sex AUC is not yet.

Note that MAE is not directly comparable across datasets because it depends on the age
distribution, so the correlation is the fair comparison and the MAE column is suggestive only.

## Honest scope

- Age and sex from PTB-XL are established science (Attia, *Nat Med* 2019). Our novelty is the
  low-cost device plus our own cross-device validation, not the biomarker.
- Non-cardiac phenotypes (cirrhosis, CKD, anemia) need lab labels from the MIMIC-IV Clinical
  Database, which is still credentialed. MIMIC-IV-ECG *waveforms* are open; the *labels* are not.
- Nothing here diagnoses anyone. It is a screening/relative-risk demonstrator.

## Rules we do not break

1. **Split by patient, never by recording.** PTB-XL ships `strat_fold`: use folds 1-8 train, 9 val,
   10 test. Many published results in this space are inflated by record-level splits.
2. **Battery power only.** Anything with electrodes touching skin is never mains-connected.
3. **SRC/consent before recording any human other than yourself.** ECG is identifiable data.

## Layout

```
ecg-heartage/
  scripts/download_ptbxl.sh   # fetch 100 Hz records + metadata from PhysioNet
  src/prepare_data.py         # -> data/ptbxl_leadI.npz  (X, age, sex, fold)
  src/model.py                # 1D CNN, two heads
  src/train_baseline.py       # train + eval, reports MAE and AUC
  data/                       # gitignored
```

## Run order

```bash
pip install -r requirements.txt
bash scripts/download_ptbxl.sh
python src/prepare_data.py
python src/train_baseline.py
```

## Hardware (phase 2)

AD8232 single-lead front-end (~$5), two stainless thumb pads plus a driven third contact, ESP32 or
Pi Zero, small display, printed shell. Sample at 500 Hz, downsample to 100 Hz to match the training distribution.
