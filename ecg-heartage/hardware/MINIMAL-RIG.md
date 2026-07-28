# The minimal rig: cheapest hardware that can still run the experiment

Written 2026-07-27. Prices checked on the date shown; treat as indicative.

`BOM.md` costs out a **demo device**: self-contained, battery powered, with a display, that a judge
can pick up and use. This file costs out something different and much cheaper: **the smallest
amount of hardware that can answer the scientific question.**

Those are not the same object, and conflating them is what makes the bill of materials expensive.

## Why the experiment needs so little

The claim under test is: *does a cheap single-lead front end preserve the age and sex biomarker?*

To answer that you need exactly one thing: **real ECG captured through a cheap analog front end,
in the same representation the model was trained on** (1000 samples, 10 s, 100 Hz, z-scored).

You do not need on-device inference, a display, a battery, or an enclosure. The model is 133,730
parameters and runs in milliseconds on the laptop that is already sitting there. Streaming raw
samples to the host is arguably *better* for the experiment, because you keep the raw capture and
can re-analyse it later instead of throwing it away behind an on-device prediction.

## What our own results let us cut, and the evidence

| Cut | Saved | Justified by |
|---|---|---|
| External ADS1115 16-bit ADC | $14.95 | Our quantization test: 12 bits gives median SNR **65.2 dB**, and performance only starts moving below roughly 20 dB SNR. Quantization is nowhere near the bottleneck. |
| Display | $16.95 | Host laptop shows the waveform and the prediction. |
| LiPo + charger + pigtail | $10.70 | USB bus power for benchtop work. |
| SparkFun board premium | $12.42 | Same AD8232 silicon. The $11.99 kit bundles electrodes and cables that SparkFun charges $18.70 for separately. |
| Wire, proto board, buttons, switch | $23.90 | The kit ships with lead cables. The dev board has a usable onboard button. |
| Wider analog bandwidth | n/a | Our bandwidth sweep: 50 Hz to 15 Hz costs only 0.25 yrs MAE, inside the noise threshold. Do not pay for bandwidth. |

**One caveat I will not paper over:** the ESP32 internal ADC is not just 12-bit, it is also
*nonlinear*, and our degradation study simulated quantization but **not** nonlinearity. So the
external ADC is genuinely cheaper to skip than to justify. Mitigation: characterise the ADC once
against a known reference and apply a correction curve, or accept it for the demo and use the
external ADC only if measured performance disappoints. This is an open risk, not a settled one.

## The rig

| Item | Part | Supplier | Price | Verified |
|---|---|---|---|---|
| ECG front end, electrodes and cables | AD8232 ECG Module sensor kit | ShillehTek | **$11.99** | yes, product page read 2026-07-27 |
| MCU with ADC | ESP32-C3 SuperMini (USB-C) | Amazon / AliExpress | ~$5 | **NO.** Amazon returned an anti-bot page. Commonly listed near this figure; confirm before ordering. |

**Total: roughly $17**, against $71.35 for the BOM's MINIMUM tier and $156.07 for RECOMMENDED.

If you already own any Arduino, ESP32, or a Pi with an ADC, the marginal cost is **$11.99**.

## Non-negotiables, even at this price

1. **Three electrodes, not two.** The AD8232 datasheet is explicit that dc leads-off detection is
   for three-electrode configurations only, and the common breakout boards ship strapped for dc
   mode. RA, LA and a driven RL reference. The $11.99 kit includes three leads and pads, so this
   costs nothing extra. See `BOM.md` for the full topology discussion.
2. **Gel electrodes first, dry thumb pads later.** Dry stainless contacts are the fun demo but they
   are also the highest-impedance, lowest-SNR option, and SNR is the one axis our study showed
   actually matters. Establish the result with gel pads, then measure how much the dry pads cost
   you. That comparison is itself a publishable-shaped ablation.
3. **Battery or USB, never mains, while attached to a person.** If the device is plugged into a
   laptop that is itself plugged into the wall, run the laptop on battery during recording.
4. **Sample above 100 Hz and decimate properly.** 500 Hz with an anti-aliasing filter down to
   100 Hz. Sampling at 100 Hz directly folds muscle noise into the ECG band. See
   `firmware/README.md`.

## What you lose

- No standalone demo. The device is a tethered sensor, not a product.
- No on-device inference, so nothing to show a judge without a laptop present.
- ADC nonlinearity uncharacterised, as above.
- Generic board quality varies between sellers, and component tolerances are unknown.

None of these affect the validity of the cross-device experiment. All of them affect how good the
demo looks. Buy the demo parts once the science is confirmed, not before.
