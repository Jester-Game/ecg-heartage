# ECG heart-age

Can a cheap single-lead ECG front end keep the information that a neural network uses to read biological
age and sex from a heartbeat trace? A small 1D CNN (133,730 parameters) answers that on one lead of
public clinical data, and the hardware folder holds the handheld rig built to test the same question on
cheap electronics.

![Where the network looks, on six validation recordings](ecg-heartage/results/figures/saliency.png)

*Where the network looks (1D Grad-CAM) on six validation recordings, evenly spaced by age rather than picked. The first row, a 3-year-old predicted as 51.8, is one of the misses.*

## Result

Held-out test fold, n = 2,164 records, evaluated once from saved checkpoints. Data: PTB-XL, lead I only,
10 s at 100 Hz, patient-wise splits.

| Metric | This model | Reference |
|---|---|---|
| Age MAE | 10.12 +- 0.07 years | constant predictor 14.23 |
| Age correlation | 0.679 +- 0.007 | published single-lead: 0.679 |
| Sex AUC | 0.7650 +- 0.0015 | published single-lead: 0.800 |

Age matches the published single-lead result. Sex does not reach it, and I say so rather than move the
target. A model 17 times larger did no better, which points to a ceiling set by the signal, not the network.

## Where to look

- [`ecg-heartage/RESULTS.md`](ecg-heartage/RESULTS.md): every measured number, with its condition
- [`ecg-heartage/README.md`](ecg-heartage/README.md): the full question and how the targets were set
- [`ecg-heartage/NOTES.md`](ecg-heartage/NOTES.md): running log, including dead ends and corrections
- [`ecg-heartage/hardware/`](ecg-heartage/hardware/): wiring, firmware, bill of materials, enclosure CAD
- [`ecg-heartage/results/`](ecg-heartage/results/): raw JSON per run and seed

## Limits

This is single-lead ECG from public clinical recordings. It is not a medical device and makes no
diagnostic claim. Cost and hardware performance figures in the subfolder are estimates unless marked
measured.

## License

MIT, see [LICENSE](LICENSE).
