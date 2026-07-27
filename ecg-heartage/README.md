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

| Task | Literature | Our target on PTB-XL lead I |
|---|---|---|
| Age (regression) | MAE ~6.9 yrs (12-lead, Attia 2019) | MAE < 9 yrs |
| Sex (binary) | AUC 0.97 (12-lead) | AUC > 0.90 |

Lead I alone is a harder problem than 12-lead, so beating the 12-lead numbers is not the goal.
Matching them approximately from one lead is the interesting claim.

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

AD8232 single-lead front-end (~$5), two stainless thumb pads, ESP32 or Pi Zero, small display,
printed shell. Sample at 500 Hz, downsample to 100 Hz to match the training distribution.
