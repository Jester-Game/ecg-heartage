# Compact Screening Device — Candidate Ideas

Last verified: 2026-07-25. Every dataset size below was checked against the source page, not estimated.

**Brief:** one compact device = sensor + 3D-printed enclosure + electronics + a model, screening for
something real. Must be surprising (the "autism from retina" quality), evidence-backed with working
links, and built on data we can actually obtain. Purpose: backup GSDSEF entry, possible paper,
competition use.

**Hard filter learned the hard way:** data availability is a FIRST-CLASS criterion, not a footnote.
We picked a flagship twice before checking whether the data was obtainable.

---

## Master table

| # | Idea | Sensor | Dataset | Size (verified) | Access |
|---|------|--------|---------|-----------------|--------|
| 1 | **ECG phenome / heart-age** | AD8232 (~$5) | PTB-XL | **21,799 ECGs / 18,869 patients** | 🟢 Open, `wget`, 1.7 GB |
| 1b | same, bigger | AD8232 | MIMIC-IV-ECG | **~800,000 ECGs / ~160,000 patients** | 🟢 **Waveforms now OPEN** (see note) |
| 2 | **Digital stethoscope → murmur** | electret mic | CirCor DigiScope | **5,272 recordings / 1,568 subjects**, 33.5 h | 🟢 Open (ODC-BY) |
| 3 | **Lung sounds → crackles/wheezes** | electret mic | ICBHI 2017 | **920 recordings / 126 subjects**, 6,898 cycles | 🟢 Open |
| 4 | **ECG → sleep apnea** | AD8232 | Apnea-ECG | **70 records** (7–10 h each, per-minute labels) | 🟢 Open |
| 5 | **Microscope coupler → malaria** | Pi cam + optics | NIH/NLM Malaria | **27,558 cell images** | 🟢 `tfds.load('malaria')` |
| 6 | **Dermoscope → skin lesion** | Pi cam + macro + LED | ISIC Archive | **549,571 public images** | 🟢 `pip install isic-cli` |
| 7 | **Thermal → diabetic foot** | MLX90640 | Plantar Thermogram DB | **334 thermograms** (122 diabetic / 45 control) | 🟢 Open |
| 8 | **Eye photo → ocular disease** | Pi cam + optics | ODIR-5K | ~10,000 images / 5,000 patients (**only 293 cataract**) | 🟢 Kaggle |
| 9 | **1-channel EEG → sleep staging** | electrodes | Sleep-EDF Expanded | **197 whole-night PSGs** | 🟢 Open |
| 10 | *(parked)* Neonatal pain | mic + cam | USF-MNPAD-I | unknown until granted | 🔴 Case-by-case, patent-encumbered |
| 11 | *(parked)* ALS oro-facial | mic + cam | Toronto NeuroFace | **261 videos** (80 HC / 76 ALS / 105 stroke) | 🟡 Form, 3–5 business days |

### Two corrections from today's check

1. **MIMIC-IV-ECG waveforms are now OPEN**, not credentialed. The release notes say sensitive
   free-text was removed and "project access has been changed to open instead of requiring
   credentialling." **But** linking ECGs to lab values and diagnoses requires the MIMIC-IV Clinical
   Database, which **is still credentialed** (CITI "Data or Specimens Only Research" + signed DUA).
   So: 800k waveforms free today; the liver/kidney/anemia labels still need the CITI gate.
2. **donateacry is far too small to matter: 457 files total**, and brutally imbalanced
   (382 hungry, 27 discomfort, 24 tired, 16 belly pain, **8 burping**). I previously listed it as a
   useful Tier-1 pretraining source. It is not. Treat it as a toy.

---

## 1. ECG phenome / heart-age  ← current front-runner

**Angle.** "Your heartbeat knows your age, your sex, and things about your liver and blood it has no
business knowing." A cardiologist cannot read sex off an ECG. A CNN does it at AUC 0.97. That gap
between what a human can see and what the model sees IS the wow.

**Strategy.**
1. PTB-XL tonight. Train 1D-CNN for age regression + sex classification. Use the provided
   patient-wise 10-fold splits (folds 1–8 train, 9 val, 10 test) so there is no subject leakage.
2. Report the **ECG age gap** (predicted minus chronological). That is the demo: thumbs on pads,
   device says a number.
3. Build handheld: AD8232 + two stainless thumb pads + MCU + small display, printed shell.
4. Validate cross-device: does the PTB-XL-trained model behave sanely on your own 2-lead recordings?
   That is the same $63-fidelity hypothesis, and it is the actual experiment.
5. Stretch: MIMIC-IV-ECG waveforms (open) for scale; CITI credential in parallel to unlock lab labels.

**Details we need.** PTB-XL is 12-lead at 500 Hz (100 Hz version included); your device gives ~lead I
only, so you must train on lead I alone to make the comparison honest. Height/weight fields have
missing values. Skin-contact electronics: battery power only, never mains.

**Evidence.** PheWASNet, Eur Heart J Digital Health 2025 (1,243 phenotypes; cirrhosis 0.80, CKD 0.80,
sepsis 0.84, respiratory failure 0.86). npj Digital Medicine 2025 (645 prevalent + 606 incident
diseases; single-lead analysis included). Sci Reports 2025 (lab values: hemoglobin AUROC 0.87,
NT-proBNP 0.90). Attia, Nat Med 2019 (age/sex).

**Saturation.** Apple/AliveCor own *rhythm* (AFib). Nobody sells heart-age or non-cardiac phenotyping
to consumers. The device is open; the science is established, so novelty = cheap hardware + your
own validation.

---

## 2. Digital stethoscope → heart murmur

**Angle.** "A printed bell and a $3 mic screen a child for a heart murmur where there is no
cardiologist." The CirCor data literally came from mass screening campaigns in Northeast Brazil.

**Strategy.** PCG audio → log-mel spectrogram → CNN, per-auscultation-location, then aggregate to a
patient-level murmur decision. PhysioNet Challenge 2022 gives you a ready-made scoring function and
public leaderboard baselines to compare against, which is a gift for a fair project.

**Details.** Public training portion is 3,163 recordings from 942 patients; the remaining 40% is held
back for challenge scoring. Pediatric only (ages 0–21), so it will not generalize to adults. Murmurs
are annotated in fine detail: timing, shape, pitch, grade, quality.

**Saturation.** Eko Health has FDA-cleared murmur detection. Claimed commercially.

---

## 3. Lung sounds → crackles and wheezes

**Angle.** Same hardware as #2, different target. "Hear what a stethoscope hears, but score it."

**Strategy.** Cycle-level classification (crackle / wheeze / both / normal) then patient-level rollup.
Small data, so heavy augmentation and subject-wise splits are mandatory.

**Details.** 920 recordings, 126 subjects, 6,898 annotated cycles, 5.5 hours total, plus a second
annotation set with 10,775 precise crackle/wheeze event locations. Demographics include age, sex, BMI.
Best challenge system scored only 52.5% on cycle annotations, so this is genuinely hard.

---

## 4. ECG → sleep apnea

**Angle.** "One night of heart data reveals a breathing disorder." Surprising in the right way.

**Strategy.** Per-minute apnea classification from ECG-derived respiration and heart-rate variability.

**Details.** Only 70 records, but each is 7–10 hours with a label every minute, so sample count is
large while *subject* count is tiny. That means confidence intervals will be wide no matter what the
accuracy looks like. Annotations only released for the 35-record learning set.

---

## 5. Microscope coupler → malaria

**Angle.** "A printed coupler turns any school microscope into an automated malaria diagnostician."

**Strategy.** `tfds.load('malaria')` gives 27,558 cell images, balanced 50/50 parasitized vs
uninfected, 337 MB. Train a small CNN, then photograph purchasable prepared blood-smear slides
through your own coupler to generate an unlimited device-arm test set. No patient recruitment, no
gating.

**Details.** Parasite morphology needs roughly 400x–1000x with oil immersion. A $30 USB "1000x" toy
scope will probably not resolve it. NLM's own approach couples a phone to a real light microscope, so
confirm your school lab has one first. NLM already ships a research app (Malaria Screener), so frame
as low-cost hardware plus your own fidelity study.

---

## 6. Dermoscope → skin lesion

**Angle.** Pocket dermatologist. Biggest dataset in the entire field.

**Strategy.** ISIC CLI, fine-tune an EfficientNet, build a macro lens + polarizing film + LED ring in
a printed cover. Fastest possible build, no microscope needed.

**Details / why it is not first.** Most saturated target in medical AI (SkinVision, Esteva 2017,
hundreds of apps), and a missed melanoma is a life-threatening false negative. Use only if you want
speed over originality.

---

## 7. Thermal → diabetic foot

**Angle.** "See an ulcer five weeks before it opens."

**Strategy.** MLX90640 + printed foot cradle; angiosome-level temperature asymmetry features.

**Details.** Only 334 thermograms. Podimetrics SmartMat is FDA-cleared (K150557) and Siren Socks ships,
so the product space is owned. Related: DMR-IR breast thermography is on HuggingFace (6,878 rows) but
breast thermography has contested evidence and FDA warnings, so it fails our evidence rule.

---

## 8. Eye photo → ocular disease

**Angle.** Closest to the original autism-retina inspiration. "One photo of the back of your eye
screens eight diseases."

**Details / the catch.** ODIR-5K is **fundus** imagery, and DIY fundus optics is genuinely hard (this
is why we killed it the first time). The cataract subset is only 293 positives against 2,873 normals.
So the device you would build (anterior eye camera) does not match the data you can get (fundus).
Reported results are strong (Swin-Base 98.6% accuracy) but that is on their images, not yours.

---

## 9. Single-channel EEG → sleep staging

**Angle.** "One electrode replaces a sleep lab."

**Details.** 197 whole-night polysomnograms with expert-scored hypnograms. Electrode placement is
fiddly and overnight recording is a long feedback loop. Include for completeness, low priority.

---

## Killed, do not revisit

ECG→AFib (Apple/AliveCor FDA-cleared) · skin→melanoma as a novelty claim (saturated) ·
fundus→diabetic retinopathy (IDx-DR FDA-cleared) · conjunctiva or nail→anemia (Sanguina ships) ·
retina→systemic "oculomics" (Remidio ships) · tongue→disease (weak evidence) ·
nailfold capillaroscopy (Capillary.io sells the scope + AI) · nail clubbing (done twice) ·
stroke FAST selfie (FAST-AI, 400 patients) · scoliosis photo (ScolioCheck AI ships) ·
face→genetic syndrome (Face2Gene + ethics) · pupillometry→concussion (PupilScreen, PupilCheck) ·
Parkinson's voice+face (NeuralCipher.ai and GIA/Scienza both ship it) ·
wrist accelerometer→dementia (great science, UK Biobank is not public).

---

## Cross-cutting

**The experiment, whichever module wins.** "Can commodity hardware reproduce clinical-instrument-grade
biomarkers well enough to preserve discrimination?" It is disease-agnostic, needs no extra patient
data, and a negative result is still a real finding. This is what makes it a fair/paper project
rather than a reimplementation.

**Human subjects.** Recording anyone other than yourself is human subjects research and needs SRC
approval BEFORE collection. Face, voice, and ECG are all identifiable. File early.

**Safety.** Anything with electrodes touching skin runs on battery only, never mains-connected.

**Statistics.** Always split by subject, never by recording. Several published results in this space
are inflated because they split by sample.
