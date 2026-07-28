# Bill of Materials: handheld ECG heart-age device

Why this file exists: the model in `src/` is trained on PTB-XL lead I at 100 Hz. The point of the
hardware half of this project is to find out whether a cheap single-lead front end and dry thumb
electrodes still carry the age/sex biomarker that the CNN learned from clinical 12-lead recordings.
That question is only answerable if the hardware is real, buyable, and its signal path is
documented. This file is that documentation.

**Prices checked 2026-07-27. All prices are indicative and in USD.** Component prices move
constantly (the Raspberry Pi 5 line took a large increase in February 2026 because of DRAM cost, see
the compute section). Anything I could not open and read myself is marked, and everything I could
not confirm at all is listed at the bottom under "What I could not verify".

Target device: battery powered handheld. Two stainless thumb pads for RA and LA plus a third
driven RL contact (or three gel electrodes), ~10 s of single-lead ECG at 100 Hz, on-device CNN,
small display showing predicted heart age and P(female).

**Why three and not two:** the AD8232's leads-off detection comes in two modes and the choice
dictates the electrode count. An unmodified SparkFun SEN-12650 is strapped for the dc mode, which
the datasheet says "is used in three-electrode configurations only." A pure two-pad build is
possible but it is a board rework, not a wiring choice. Section 2 has the detail; this is the one
decision in this document that changes the mechanical design, so it is stated up front.

---

## 1. What the model actually demands of the hardware

Grounding numbers, computed from `src/model.py` in this repo on 2026-07-27:

```
params: 133,730   float32 bytes: 534,920   int8 bytes: 133,730
largest single activation tensor: 16,000 elems  -> 62.5 KB float32 / 15.6 KB int8
approx conv MACs per 10 s window: 14,031,232
```

So: about 0.5 MB of weights in float32, 0.13 MB int8, a working buffer well under 256 KB, and
roughly 14 million multiply-accumulates per prediction. This is a small model by any standard. It is
not the constraint. The constraint is the analog front end and the electrodes.

Signal contract the hardware has to hit:

| Property | Training data (PTB-XL) | What the hardware must do |
| --- | --- | --- |
| Lead | I (LA minus RA) | left thumb/arm to right thumb/arm |
| Rate | 100 Hz | sample at 100 Hz, or oversample and decimate |
| Length | 1000 samples (10 s) | capture at least 10 clean seconds |
| Scaling | z-scored per record | z-score on device, so absolute gain does not matter |

Because the input is z-scored per record, front-end gain and ADC reference errors mostly cancel.
**Filter shape does not cancel**, and that is the main honest risk in this build. See the note on
bandwidth in section 2.

---

## 2. ECG analog front end

### AD8232 breakout options

**Option A: SparkFun Single Lead Heart Rate Monitor, SEN-12650, $24.41.**
Verified on the SparkFun product page: 3.3 V operation, analog output, leads-off detection, shutdown
pin, breakout pins for SDN / LO+ / LO- / OUTPUT / 3.3V / GND, RA / LA / RL pads, and a 3.5 mm jack
for the electrode cable. The board only is included; the cable and pads are sold separately.

**Option B: generic AD8232 module, ProtoSupplies listing $14.95 (out of stock when I checked).**
These are the ubiquitous red/blue clone boards. The ProtoSupplies listing is the one I could actually
read: it ships the module plus a 3.5 mm-jack-to-3-snap cable plus three adhesive electrodes, 2.0 to
3.5 V supply, 36 x 28 mm PCB, 1x6 header (GND, 3.3 V, OUTPUT, LO-, LO+, SDN) and a 1x3 header
duplicating the electrode connections.

Honest differences, not marketing:

- The generic modules are cheaper and usually bundle the cable and pads, so the delivered cost per
  working channel is roughly half of SparkFun's.
- The generic modules are electrically copies of the SparkFun/Analog reference design, but component
  tolerances, the quality of the 3.5 mm jack, and whether the RLD (right-leg drive) path is
  populated correctly vary by seller. I have seen no vendor-published test data for them. SparkFun
  publishes the schematic and a hookup guide, which matters when you are trying to explain a
  hardware-induced domain shift rather than just get a pretty trace.
- SparkFun's board has proper labelled test points and a heartbeat LED, which makes bring-up much
  faster.
- Neither board is a medical device and neither is calibrated.

### Leads-off detection decides how many electrodes you need

This is the single most consequential fact in this file, because it sets the electrode count and
therefore the enclosure. From the AD8232 datasheet (Analog Devices, Rev. A, pages 18 and 19):

- **DC leads-off mode** "is used in three-electrode configurations only." It checks each input
  separately, so it reports *which* electrode fell off, by raising `LOD+` for `+IN` (LA) or
  `LOD-` for `-IN` (RA). It needs the third, driven electrode, because that is the only thing
  keeping the subject inside the in-amp's common-mode range. Selected by tying the `AC/DC` pin to
  ground.
- **AC leads-off mode** is the two-electrode mode: "useful when using two electrodes only (it
  does not require the use of a driven electrode)." It pushes a 100 kHz current through a
  conduction path between the inputs (two 10 MOhm resistors returned to `REFOUT` or `RLD`) and
  watches the loop impedance. It "is able to determine only that an electrode has lost its
  connection, not which one. During such an event, the LOD+ pin goes high. In this mode, the
  LOD- pin is not used and remains in a logic low state." Selected by tying `AC/DC` to +VS.

**The SparkFun SEN-12650 ships hardwired to dc mode, so an unmodified board is a three-electrode
board.** Verified by parsing SparkFun's own Eagle schematic
(`Hardware/AD8232_Heart_Rate_Monitor.sch` in their GitHub repo): `R19` is a populated 0 ohm tying
the `AC/!DC` pin to `GND`, and `R20`, the 0 ohm that would tie the same pin to `3.3V`, is marked
DNP. The same netlist shows the two 10 MOhm input bias resistors (`R1`, `R2`) returned to `+VS`
through a populated `R17`, which is the dc-mode pull-up arrangement of datasheet Figure 50 rather
than the ac-mode bias path.

So pick one of two topologies, and say which one you built in every write-up:

| | **A: three electrodes, dc leads-off** | **B: two electrodes, ac leads-off** |
|---|---|---|
| Electrodes | RA and LA thumb pads plus a driven RL contact | RA and LA thumb pads only |
| Board work | none, this is how SEN-12650 ships | rework: move the `AC/DC` strap from `R19` to `R20`, and re-terminate the 10 MOhm bias pair off `+VS` onto `REFOUT` or `RLD` |
| Leads-off tells you | which electrode came off | that one came off, not which |
| Common-mode rejection | RLD actively drives the body; better mains rejection | no driven electrode; expect worse |
| Firmware | `LEADS_OFF_MODE = LEADS_OFF_DC` (the default) | `LEADS_OFF_MODE = LEADS_OFF_AC` |

**Every build tier in section 9 is topology A.** It is the one that needs no rework, it has the
better common-mode rejection, and its leads-off signal is more informative, which matters a lot
during bring-up. Topology B is what you would do if the two-pad form factor is the point of the
exercise; budget a 0603 rework and accept the weaker diagnostics. What you must not do is wire
two electrodes to an unmodified board: dc leads-off has no defined behaviour without the driven
electrode, and the failure looks like a plausible trace rather than an error.

**Bandwidth. Read this before you blame the model.** The AD8232 "cardiac monitor configuration"
implemented on these boards is a two-pole 0.5 Hz high-pass followed by a two-pole 40 Hz low-pass,
with an in-amp gain of 100 and an op-amp stage of 11, so about 1100 V/V total. PTB-XL at 100 Hz has
usable content up to the 50 Hz Nyquist limit, and the underlying records were acquired with a wider
bandwidth than 0.5 to 40 Hz. The 40 Hz corner will visibly round the QRS complex relative to your
training data. That is a real covariate shift, and it is exactly the kind of thing the study part of
this project should quantify: take PTB-XL, apply a matched 0.5 to 40 Hz filter in software, and see
how much test MAE and AUC move. Do that before you build anything, because it costs nothing.

A side benefit: the 40 Hz low-pass is a genuine anti-aliasing filter for 100 Hz sampling, so you do
not need to add one.

### Is the AD8233 a reasonable alternative?

Technically yes, practically no, at this stage.

- AD8232: 170 uA typical supply current, 2.0 to 3.5 V supply, gain 100 in-amp, 80 dB CMRR dc to
  60 Hz, 20-lead 4 x 4 mm LFCSP, supports 2- and 3-electrode configurations.
- AD8233: 50 uA typical supply current, 2 mm x 1.7 mm 20-ball WLCSP, supports 2- and 3-electrode
  configurations. It is the newer, lower-power part aimed at wearables.

Why it does not help you here: the AD8233 comes in a 20-ball WLCSP. There is no hobbyist breakout
that I could find. Using it means designing and reflowing your own PCB with 0.4 mm-pitch balls, or
buying the Analog Devices evaluation board (AD8233CB-EBZ / EVAL-AD8233), whose price I could not
verify. The AD8232 and AD8233 are also not pin compatible, so it is not a drop-in later. Analog
Devices still lists the AD8232 as recommended for new designs.

Verdict: build v1 on an AD8232 breakout. Revisit the AD8233 only if you spin a custom PCB and the
50 uA versus 170 uA difference actually matters, which for a device that records in ~10 s bursts it
almost certainly does not (see the power section: the AFE is a rounding error next to the display).

---

## 3. Electrodes

### (a) Disposable gel electrodes with snap leads

- SparkFun Sensor Cable, Electrode Pads, 3 connector, **CAB-12970, $8.75**. 3.5 mm audio jack on
  one end, snap receptacles on the other, 24 inches, red/blue/black set.
- SparkFun Biomedical Sensor Pad, 10 pack, **SEN-12969, $9.95**. Covidien disposable pads, 24 mm,
  latex-free hydrogel, Ag/AgCl polymer sensor coating.

Tradeoffs: this is the good option for signal quality and it is the closest analogue to what PTB-XL
recordings look like, because clinical acquisition also uses wet Ag/AgCl. Published comparisons put
Ag/AgCl at roughly 3x better SNR than a stainless steel dry electrode. The cost is that the pads are
consumables (about $1 per pad), they need skin prep, they are messy, and they make the device feel
like lab equipment rather than a demo you can hand to someone.

**Use gel electrodes for every validation recording.** If you want to claim "the biomarker survives
cheap hardware", you need a paired dataset: same subject, same session, gel electrodes and dry pads
back to back. Gel is your reference arm.

### (b) Dry stainless steel thumb pads

This is what makes it a device someone will actually pick up. It is also worse, and you should say
so in the README.

What the literature says, honestly:
- Stainless steel dry electrodes show skin-electrode impedance in the range 500 kOhm to 1 MOhm over
  the 1 to 100 Hz ECG band, versus a few kOhm for prepped wet Ag/AgCl.
- Dry electrodes need area. Reported results hold up across activities when the circular electrode
  diameter is 20 mm or more; smaller pads degrade quickly.
- Contact impedance drops over the first minute or two as skin moisture builds under the pad, so the
  first few seconds after grip are the worst. Discard them.
- Stainless has a good stationary SNR among dry materials (better than conductive fabric or
  polymer), but it is still meaningfully worse than gel, and it is far more motion sensitive.

Concrete sourcing. Topology A needs **three** of these, not two: RA, LA and the driven RL
contact. The RL pad does not have to be as large or as carefully placed as the two measurement
pads, because it carries the drive rather than the measurement, but it does need real skin
contact. The easy DIY equivalent for all three is a stainless fender washer bolted through the
enclosure, which gives you a flat 25 to 32 mm disc, a solder point on the back, and mechanical
mounting for free:

- Everbilt 1/4 in x 1-1/4 in stainless fender washer, 20 pack, Home Depot SKU 807792, listed at
  $5.97 in search results. **I could not open the Home Depot product page (HTTP 403), so treat this
  price as unconfirmed.** 1-1/4 in outside diameter is 31.75 mm, comfortably above the 20 mm floor.
- Equivalent parts exist at Bolt Depot (18-8 stainless fender washers, 1/4 in x 1 in part 2931 and
  1/4 in x 1-1/2 in part 2933) and McMaster-Carr. **Both sites blocked automated access, so I have
  no price for either.** Expect single-digit dollars for a small quantity from any fastener supplier.
- Alternative: 304 stainless sheet from a cut-to-size metal supplier, cut into 25 mm discs. More
  work, better cosmetics, price not verified.

Assembly: M6 or 1/4-20 stainless screw through the washer and the enclosure wall, ring terminal or
soldered wire on a solder lug under the inside nut. Do not solder directly to a large stainless
washer without flux for stainless; it is a heat sink and ordinary rosin flux will not wet it.
Mechanical clamping with a lug is more reliable and reversible.

Which electrode goes where: right thumb pad is RA (`-IN`), left thumb pad is LA (`+IN`), and lead
I is LA minus RA. The third pad is RL, and in topology A it is not an upgrade, it is required:
the driven-right-leg amplifier needs a body electrode to push common-mode interference into, and
dc leads-off detection is only defined when it has one. Put it where a hand naturally rests
anyway, such as under the palm or along the side of the case where the fingers wrap. In topology
B there is no RL pad at all and the bias returns through the two 10 MOhm resistors instead, which
is why its common-mode rejection is worse.

---

## 4. Microcontroller / compute

| Board | Price checked | Can it run the 133,730-param CNN? | How |
| --- | --- | --- | --- |
| ESP32-S3-DevKitC-1-N8R8 | $15.00 (DigiKey, 493 in stock) | Yes, comfortably | TFLite Micro via `espressif/esp-tflite-micro`, int8 quantized, weights 134 KB in flash, arena well under 256 KB in the 512 KB SRAM |
| Adafruit ESP32-S3 Feather (5477) | $17.50 (Adafruit) | Yes, same as above | Same, and it has USB-C LiPo charging plus a MAX17048 fuel gauge on board |
| Raspberry Pi Zero 2 W | $17.25 (PiShop.us) | Yes, easiest software path | 64-bit Raspberry Pi OS plus `pip install onnxruntime` (manylinux ARM64 wheels published, currently 1.28.0) or `torch` (ARM64 wheels published, currently 2.13.0) |
| Raspberry Pi 5, 2 GB | $65.00 (PiShop.us) | Yes, trivially, and it is overkill | Same as Zero 2 W |

Details and honest tradeoffs:

**ESP32-S3 (either board).** Two 12-bit SAR ADCs, up to 20 channels, dual Xtensa LX7 at 240 MHz,
512 KB SRAM. Espressif maintains `esp-tflite-micro` with ESP-NN kernel optimizations for the S3 and
publishes a 54 ms figure for their person-detection example at 240 MHz. Our model is about 14 M MACs
per inference, so expect something in the tens-to-low-hundreds of milliseconds int8. Measure it, do
not quote my estimate. The pain is the toolchain: you must export PyTorch to ONNX, convert to
TensorFlow Lite, quantize to int8 with a representative dataset, and verify that quantized outputs
still match float within tolerance. Budget a real day for that, and check the quantized model's age
MAE on the test set before you trust it. Note that `nn.AdaptiveAvgPool1d` and `BatchNorm1d` need to
survive the conversion; folding BN into the preceding conv first makes this much less painful.

DevKitC-1 versus Feather: the DevKitC-1-N8R8 has 8 MB flash and 8 MB PSRAM and is $2.50 cheaper, but
it has no battery charger, so you need a separate charger board and a boost or LDO arrangement. The
Feather has 4 MB flash and 2 MB PSRAM (still ample: 134 KB of int8 weights) and charges a JST-PH
LiPo from USB-C with a battery state-of-charge gauge over I2C. For a self-contained handheld the
Feather is the better buy despite being nominally the smaller part.

**Raspberry Pi Zero 2 W.** By far the easiest software path: run the exact PyTorch `state_dict` you
trained, no quantization, no conversion, no numeric surprises. Cost: it boots in tens of seconds, it
draws roughly 0.6 to 1.3 W idle and up to about 3 W under load (measurements vary a lot by image and
peripherals), and it has no ADC at all, so an external ADC is mandatory rather than optional. On a
1200 mAh cell you get single-digit hours, not weeks. Good for a bench rig or a demo that lives near
a charger; poor for a pocket device.

**Raspberry Pi 5.** Do not use it for this. It wants a 5 V / 5 A USB-PD supply (it negotiates 5 A and
falls back to 3 A), which is not something you run off one LiPo cell without a UPS HAT. And the price
moved the wrong way: as of 2026-02-02 the line is $45 (1 GB), $65 (2 GB), $85 (4 GB), $125 (8 GB),
$205 (16 GB). The cited Notebookcheck piece gives the immediately preceding prices, effective
2025-12-01, as $45 / $55 / $70 / $95 / $145, so the 2 GB went $55 to $65, a second increase on
top of an earlier one, both driven by DRAM pricing. ($50 was the 2024 launch price of the 2 GB
board, two increases ago, and is not the right comparison.) Raspberry Pi has said
the older LPDDR2 boards such as the Zero are not expected to see the same increase. A Pi 5 is a fine
development host for training and dataset work; it is the wrong thing to strap to a battery.

**Recommendation: Adafruit ESP32-S3 Feather.** Cheapest self-contained result, integrated charging,
instant-on, and the model is small enough that TFLite Micro is genuinely comfortable. Keep a Pi Zero
2 W on the bench as the "no quantization, ground truth inference" reference so you can attribute any
accuracy drop to quantization versus to the analog front end.

---

## 5. ADC: use an external one

The ESP32-S3 has two 12-bit SAR ADCs. Espressif's own documentation is candid about them: the
nominal 1100 mV reference actually varies from 1000 to 1200 mV part to part, calibration data is
burned into eFuse and must be applied through the calibration driver (the S3 supports only the curve
fitting scheme), uncalibrated readings deviate noticeably and nonlinearly above about 2750 mV, and
"the ESP32-S3 ADC is sensitive to noise, leading to large discrepancies in ADC readings", with
bypass capacitors and multisampling recommended. On top of that, the ADC shares silicon with the
random number generator, and on the original ESP32 the ADC2 channels conflict with Wi-Fi.

Is an external ADC advisable? **Yes, for the recommended build, and here is the specific reason
rather than a generic "16 bit is better".** Per-record z-scoring means you do not care about
absolute gain or offset accuracy at all. What you do care about is (1) monotonic, low-distortion
conversion, because nonlinearity changes QRS morphology, which is exactly the feature the CNN reads,
and (2) a stable sample clock, because the CNN was trained on a uniform 100 Hz grid. The ESP32 ADC's
weakness is nonlinearity and noise, not resolution, and nonlinearity is the failure mode that would
silently corrupt your study.

- **Adafruit ADS1115, product 1085, $14.95.** 16-bit delta-sigma, 8 to 860 SPS programmable, I2C at
  addresses 0x48 to 0x4B, 2.0 to 5.5 V supply, PGA up to 16x, 150 uA continuous, STEMMA QT
  connectors. Use it single-ended on the AD8232 OUTPUT pin (which sits at about mid-supply) or
  differentially against the board's reference.
- 860 SPS is plenty for a 100 Hz target: sample at 250 SPS and decimate to 100 Hz, or run at 128 SPS
  and resample. It is *not* enough if you later want the native 500 Hz PTB-XL sampling, so if that is
  on the roadmap, plan a different ADC then.
- If you skip it and use the internal ADC anyway: enable the curve-fitting calibration scheme, add a
  0.1 uF bypass at the ADC pin, multisample (average 8 to 64 conversions per output sample), keep the
  input in the middle of the range with the 11 dB attenuator, and drive the sample instants from a
  hardware timer, never from `delay()` in a loop. Then compare against the ADS1115 on the same
  signal before you conclude anything.

---

## 6. Display

| Part | Price | Notes |
| --- | --- | --- |
| Adafruit 1.3 in 240x240 IPS TFT, ST7789, product 4313 | $16.95 | 4-wire SPI, on-board 3/5 V level shifter, microSD slot, EYESPI connector. Enough pixels to draw the raw waveform plus the two numbers. |
| Adafruit Monochrome 0.96 in 128x64 OLED, product 326 | $17.50 | SPI or I2C selectable by cutting jumpers, STEMMA QT, on-board regulator and boost so it works on 3 V or 5 V logic. Lower power, much lower information density. |

Pick the ST7789 TFT. Showing the actual 10 s trace next to "heart age: 47" is the difference between
a device people believe and a device people assume is a random number generator. The OLED is the
right call only if you are chasing standby current, which for a device used in bursts you are not.

Generic 240x240 ST7789 and 0.96 in SSD1306 modules exist for a few dollars from the usual sources.
I did not verify any specific listing, so they are not in the tables.

---

## 7. Power

The device records for about 10 s, infers for well under a second, and shows a result for a few
seconds. Call it a 30 s active burst. Everything else is standby. That shape is what makes a small
cell fine.

| Part | Price | Notes |
| --- | --- | --- |
| Adafruit LiPo 3.7 V 1200 mAh, product 258 | $9.95 | About 4.5 Wh, JST-PH 2-pin, protection circuit included |
| Adafruit LiPo 3.7 V 2500 mAh, product 328 | $14.95 | About 10 Wh, same connector |
| Adafruit Micro-Lipo charger, product 1904 | $6.95 | Micro USB, 100 mA default, 500 mA by closing a jumper. Only needed if the MCU board has no charger. |
| Adafruit PowerBoost 1000 Basic, product 2030 | $14.95 | LiPo to 5.2 V, 1 A+, for a 5 V load such as a Pi Zero 2 W |
| Adafruit PowerBoost 1000C, product 2465 | $19.95 | Same, plus load-sharing charger. This is the right part for a battery-powered Pi Zero 2 W. |
| Adafruit breadboard-friendly SPDT slide switch, product 805 | $0.95 | Hard power cut |

The Adafruit ESP32-S3 Feather already includes USB-C LiPo charging and a MAX17048 fuel gauge, so on
that build you need only the cell and the switch.

**Runtime, computed not guessed.** These are arithmetic on stated assumptions, not measurements.
Measure the real thing before quoting it anywhere.

ESP32-S3 Feather + AD8232 + 1.3 in TFT, 1200 mAh cell:

```
continuous, everything on:
  60 mA  -> 20.0 h
  80 mA  -> 15.0 h
 120 mA  -> 10.0 h

burst use, 30 s at 80 mA = 0.667 mAh per measurement:
  standby 0.1 mA, 10/day -> 9.07 mAh/day  -> 132 days
  standby 0.3 mA, 20/day -> 20.5 mAh/day  ->  58 days
  standby 1.0 mA, 20/day -> 37.3 mAh/day  ->  32 days
```

The spread is entirely driven by standby current, which depends on how well you deep-sleep the S3,
whether the TFT backlight is actually off, and the quiescent draw of the regulator and fuel gauge.
Anything from a month to four months between charges is plausible for burst use. The AD8232 itself
(170 uA) is negligible; the backlight is the whole budget.

Pi Zero 2 W + PowerBoost 1000C, 1200 mAh cell, assuming 90 percent boost efficiency:

```
250 mA @5V -> 375 mA from cell -> 3.2 h
400 mA @5V -> 601 mA from cell -> 2.0 h
580 mA @5V -> 871 mA from cell -> 1.4 h
2500 mAh cell at 400 mA @5V           -> 4.2 h
```

Under two to four hours, and it cannot meaningfully sleep because a cold boot is tens of seconds.
This is the concrete reason the ESP32-S3 wins for the handheld.

Charging safety: use only cells with integral protection circuits (both Adafruit cells above have
them), never charge unattended, and do not put a LiPo in a sealed print without a vent path.

---

## 8. Passives, connectors, wiring, enclosure

| Part | Price | Why |
| --- | --- | --- |
| Adafruit Perma-Proto half-size breadboard PCB, product 1609 | $4.50 | Solder the breadboard layout down once it works. A handheld with jumper wires in it will fail intermittently and you will blame the model. |
| Adafruit hook-up wire set, 22 AWG solid, 6 x 25 ft, product 1311 | $15.95 | Solid core for perfboard. Use stranded silicone wire for anything that flexes to the thumb pads. |
| Adafruit JST-PH 2-pin cable, female, 100 mm, product 261 | $0.75 | Battery pigtail / spare |
| Adafruit tactile switch buttons, 12 mm, 10 pack, product 1119 | $2.50 | "Start recording" button |
| Adafruit SPDT slide switch, product 805 | $0.95 | Power |
| Through-hole resistors, e.g. Adafruit 2780 220 ohm 25 pack | $0.75 | LED series resistors, pull-ups. Any assortment works. |
| 0.1 uF ceramic bypass caps, 10 uF electrolytic bulk cap | price not verified | One 0.1 uF at every IC supply pin, 10 uF near the AFE. Non-optional on an analog board. |
| M3 screws and heat-set inserts for the enclosure | price not verified | Standard hobby hardware |
| 1/4-20 or M6 stainless screw, nut, and solder lug per electrode pad (three of them: RA, LA, RL) | price not verified | Mounts and connects the fender-washer electrodes |
| MH Build Series PLA, 1.75 mm, 1 kg, white, MatterHackers SKU M-EED-KTKU | $22.99 | Enclosure. Cheap, stiff enough, prints without a heated chamber. |
| Prusament PLA, 1 kg, Prusa | $29.99 | Tighter diameter tolerance if you want the nicer finish |

Filament note: a handheld this size is maybe 60 to 100 g of plastic, so one spool covers many
iterations and several failed prints. PLA is fine indoors; if the device will ever sit in a hot car,
print PETG instead.

Wiring notes that matter for signal quality:
- Keep the electrode leads short, twisted or run as a tight pair, and away from the display's SPI
  bus and the LiPo charge path.
- Route the AD8232 analog output to the ADC on its own trace with a ground return next to it.
- Star-ground the AFE at a single point. The classic failure mode on these builds is a ground loop
  through the display driver that puts a beautiful 50 or 60 Hz sine on top of the ECG.
- Do not run Wi-Fi while recording. Turn the radio off for the 10 s capture window. This costs you
  nothing (inference is local) and removes an entire class of noise.

---

## 9. Build tiers

Every line below is a price I read on a vendor page myself, except where flagged. Subtotals are
component costs only: no tax, no shipping, no 3D print time, no tools, and no consumable resupply.

**All three tiers are topology A: three electrodes, dc leads-off, no board rework.** That is why
the gel-pad line item is a 3-connector cable and a pack of pads, and why the dry-electrode line
item is three washers out of a 20 pack. If you want the two-pad topology B instead, the parts
list does not change, only the rework and the firmware `LEADS_OFF_MODE` do.

### MINIMUM: cheapest thing that works

Assumes you already own a USB power bank and a 3D printer with filament. Uses the ESP32-S3 internal
ADC, so it is a demo, not a measurement instrument.

| Item | Part | Supplier | Price | Qty |
| --- | --- | --- | --- | --- |
| ECG front end (incl. cable + 3 gel pads) | generic AD8232 module kit | ProtoSupplies | $14.95 | 1 |
| Compute | ESP32-S3-DevKitC-1-N8R8 | DigiKey | $15.00 | 1 |
| Display | Monochrome 0.96 in OLED 128x64 | Adafruit 326 | $17.50 | 1 |
| Prototyping PCB | Perma-Proto half-size | Adafruit 1609 | $4.50 | 1 |
| Wire | 22 AWG solid, 6 x 25 ft | Adafruit 1311 | $15.95 | 1 |
| Button | tactile switches, 10 pack | Adafruit 1119 | $2.50 | 1 |
| Power switch | SPDT slide switch | Adafruit 805 | $0.95 | 1 |
| Power | USB power bank you already own | - | $0.00 | 1 |

**MINIMUM subtotal: $71.35**

Caveats stated plainly: no external ADC (internal 12-bit SAR, must be calibrated), no dry pads (gel
only), no on-board charging, ProtoSupplies was out of stock when I checked. Generic OLED modules cost
a few dollars instead of $17.50 and would drop this to roughly $60, but I could not verify a listing.

### RECOMMENDED: the build I would actually make

Three electrodes, dc leads-off, SparkFun board used exactly as shipped.

| Item | Part | Supplier | Price | Qty |
| --- | --- | --- | --- | --- |
| ECG front end | Single Lead Heart Rate Monitor AD8232 | SparkFun SEN-12650 | $24.41 | 1 |
| Electrode cable | Sensor cable, 3 connector, 3.5 mm jack | SparkFun CAB-12970 | $8.75 | 1 |
| Gel electrodes | Biomedical sensor pads, 10 pack | SparkFun SEN-12969 | $9.95 | 1 |
| Compute + charger | ESP32-S3 Feather, 4 MB flash / 2 MB PSRAM | Adafruit 5477 | $17.50 | 1 |
| ADC | ADS1115 16-bit, 860 SPS, I2C | Adafruit 1085 | $14.95 | 1 |
| Display | 1.3 in 240x240 IPS TFT, ST7789 | Adafruit 4313 | $16.95 | 1 |
| Battery | LiPo 3.7 V 1200 mAh, protected | Adafruit 258 | $9.95 | 1 |
| Prototyping PCB | Perma-Proto half-size | Adafruit 1609 | $4.50 | 1 |
| Wire | 22 AWG solid, 6 x 25 ft | Adafruit 1311 | $15.95 | 1 |
| Button | tactile switches, 10 pack | Adafruit 1119 | $2.50 | 1 |
| Power switch | SPDT slide switch | Adafruit 805 | $0.95 | 1 |
| Battery pigtail | JST-PH 2-pin cable | Adafruit 261 | $0.75 | 1 |
| Dry electrodes | 1/4 in x 1-1/4 in stainless fender washer, 20 pk (3 used: RA, LA, RL) | Home Depot 807792 | $5.97 (unconfirmed) | 1 |
| Enclosure | MH Build Series PLA 1 kg white | MatterHackers | $22.99 | 1 |

**RECOMMENDED subtotal: $156.07** (of which $5.97 is an unconfirmed price)

This gives you both *electrode materials* on one device, gel and dry, so you can run the paired
gel-versus-dry comparison that the study needs. Note that "both" refers to the electrode
material, not the leads-off topology: the same three connections (RA, LA, RL) carry either the
snap leads or the washers, and the board stays in dc mode throughout. It also gives you a linear
external ADC so nonlinearity is not a confound, on-board charging, and a display good enough to
show the waveform.

### NICE: reference rig plus handheld

Adds a Pi Zero 2 W as an unquantized-inference reference and a larger cell.

| Item | Part | Supplier | Price | Qty |
| --- | --- | --- | --- | --- |
| ECG front end | AD8232 breakout | SparkFun SEN-12650 | $24.41 | 1 |
| Electrode cable | Sensor cable, 3 connector | SparkFun CAB-12970 | $8.75 | 1 |
| Gel electrodes | Biomedical sensor pads, 10 pack | SparkFun SEN-12969 | $9.95 | 1 |
| Handheld compute | ESP32-S3 Feather | Adafruit 5477 | $17.50 | 1 |
| Reference compute | Raspberry Pi Zero 2 W | PiShop.us | $17.25 | 1 |
| Storage | Official Raspberry Pi 32 GB A2 microSD | PiShop.us | $19.95 | 1 |
| ADC | ADS1115 | Adafruit 1085 | $14.95 | 1 |
| Display | 1.3 in 240x240 IPS TFT ST7789 | Adafruit 4313 | $16.95 | 1 |
| 5 V power + charger | PowerBoost 1000C | Adafruit 2465 | $19.95 | 1 |
| Battery | LiPo 3.7 V 2500 mAh | Adafruit 328 | $14.95 | 1 |
| Prototyping PCB | Perma-Proto half-size | Adafruit 1609 | $4.50 | 1 |
| Wire | 22 AWG solid set | Adafruit 1311 | $15.95 | 1 |
| Button | tactile switches, 10 pack | Adafruit 1119 | $2.50 | 1 |
| Power switch | SPDT slide switch | Adafruit 805 | $0.95 | 1 |
| Battery pigtail | JST-PH 2-pin cable | Adafruit 261 | $0.75 | 1 |
| Dry electrodes | stainless fender washers, 20 pk (3 used: RA, LA, RL) | Home Depot 807792 | $5.97 (unconfirmed) | 1 |
| Enclosure | Prusament PLA 1 kg | Prusa | $29.99 | 1 |

**NICE subtotal: $225.22** (of which $5.97 is an unconfirmed price)

Not included in any tier and worth budgeting for separately: a USB isolator if you ever record while
tethered (see safety), spare gel pads at about $1 each, and the usual soldering consumables.

---

## 10. SAFETY. Read this before you touch it to anyone.

This device makes electrical contact with human skin. That changes the rules.

**1. Battery power only, always, during any recording.** The device must run from its internal LiPo
cell whenever electrodes are on a person. Do not record while the device is plugged into a wall
adapter. Do not record while it is plugged into a laptop that is itself plugged into the wall. A
mains-referenced fault path through a person's chest is the specific hazard this rule exists to
eliminate, and it is not theoretical.

**2. Never connect this to mains-powered equipment while worn.** Not a bench supply, not a wall
charger, not a scope, not a mains-connected computer. If you need to charge it, take the electrodes
off the person first, then plug it in. Build the firmware so that it refuses to record while USB
power is present. That is a five-line check and it removes the most likely way someone gets hurt.

**3. Isolation matters if you ever tether it.** Streaming raw samples over USB to a laptop is
extremely convenient for the study, and it is exactly when the risk appears. If you must do it:
- Best: log to on-device storage on battery, disconnect the person, then plug in and download.
- Acceptable: use a laptop running on its own battery with the charger unplugged, and understand that
  you are relying on the laptop's isolation, which you have not verified.
- If you want an actual barrier, put a USB isolator in the line. Analog Devices' ADuM3160 and
  ADuM4160 are the standard full/low-speed USB digital isolators (the ADUM3160BRWZ is rated
  2500 Vrms), and third-party ADuM3160 modules are widely sold. I did not verify a price for any of
  them, so none is in the tables. Note that a USB isolator only isolates the data and power lines
  through the barrier; it does not turn the device into certified medical equipment.

**4. This is not a medical device.** It is not FDA cleared, not CE marked, and not built or tested to
IEC 60601-1. Nothing it outputs is a diagnosis, a screening result, or medical advice. "Heart age" is
a model output derived from a research dataset, not a clinical measurement, and the model's own
test-set error (compare against the trivial baseline of 14.23 years MAE in the repo README) should be
displayed or documented alongside any number the device shows. Do not present it as diagnostic, do
not use it to make or defer a medical decision, and do not let anyone else do so either. If a person
has symptoms, they need a clinician and a real 12-lead ECG.

**5. Do not use it on anyone with an implanted cardiac device**, on broken or irritated skin, or on
anyone who has not been told exactly what it is and agreed to it. If you are collecting recordings
from people other than yourself, that is human subjects research and needs the appropriate approval
and consent process at your institution, however informal the device is.

**6. Physical build rules.** No exposed conductors other than the intended electrodes. Fully enclose
the battery, the charger, and all wiring. Keep the electrode traces and the charge path physically
separated inside the enclosure. Never leave a LiPo charging unattended, and never seal a cell inside
a print with no vent.

---

## 11. What I could not verify

Listed so nobody mistakes a gap for a fact.

- **Home Depot Everbilt 807792 stainless fender washer, $5.97.** The figure appeared in search
  results; the product page returned HTTP 403 to me so I never read it directly. Treat as
  approximate. This is the only unconfirmed price included in a subtotal, and it is $5.97 of $156.07
  and $225.22 respectively.
- **Bolt Depot and McMaster-Carr stainless washer prices.** Both sites blocked automated access
  (403). No price at all.
- **Online Metals 304 stainless sheet price.** Blocked (403). No price.
- **Generic AD8232 module pricing at high-volume marketplaces.** The ProtoSupplies listing at $14.95
  is the only one I could read, and it was out of stock at the time of checking. Search snippets
  suggested $10 to $13 for Amazon listings, but I could not open a listing to confirm, so I did not
  use that number.
- **AD8233 bare-die and evaluation board pricing.** A DigiKey product link for AD8233ACBZ-R7 resolved
  to a discontinued unrelated part. An aggregator quoted $66.92, which looks like a reel or minimum
  order figure rather than a unit price, so I did not repeat it as fact. The AD8233CB-EBZ /
  EVAL-AD8233 evaluation board exists but I have no price for it.
- **Adafruit product 6010, official Raspberry Pi 32 GB A2 microSD, listed at $13.69 but shown as "no
  longer stocked".** I used the PiShop.us price of $19.95 in the NICE tier instead.
- **ESP32-S3 current consumption at 240 MHz with the radio off.** Sources give a modem-sleep range of
  roughly 13 to 107 mA, commonly cited as 30 to 68 mA at 240 MHz. I did not open the datasheet table
  directly. Every runtime number in section 7 is arithmetic on assumed currents, not measurement.
- **Raspberry Pi Zero 2 W power draw.** Published figures range from about 120 to 280 mA idle and up
  to about 580 mA under stress, depending heavily on image, peripherals, and method. I used a range.
- **Inference latency for this specific model on the ESP32-S3.** I extrapolated from Espressif's
  published 54 ms person-detection figure and this model's 14 M MACs. That is an estimate. Measure it.
- **SparkFun's exact schematic values.** The 0.5 Hz high-pass / 40 Hz low-pass / gain 1100 cardiac
  monitor configuration is from the AD8232 datasheet application section and an Analog Devices
  EngineerZone thread discussing the SparkFun board specifically. The component values and the
  `R19` / `R20` / `R17` strapping are now read directly out of SparkFun's Eagle schematic (see
  sources), but the corner frequencies themselves are still inferred from matching those values to
  the datasheet's Figure 66, not measured on a board.
- **Whether a topology B rework actually works.** The datasheet states the mode selection and the
  SparkFun netlist states which straps are fitted, so *what to change* is verified. Nobody here
  has done it: lifting `R19`, fitting `R20`, re-terminating the 10 MOhm bias pair on `REFOUT` or
  `RLD`, and confirming `LO+` still toggles is untested. The `REFOUT` node is also not brought out
  to a header, so that half of the rework is a solder-to-a-pad job.
- **The leads-off strapping of the generic clone boards.** No seller publishes a schematic for
  them. They are copies of the same reference design and are widely assumed to be dc-strapped like
  the SparkFun board, but "widely assumed" is not verified, and it is worth checking continuity
  from the `AC/DC` pin to ground before you plan a topology around it.
- **Prices for 0.1 uF and 10 uF capacitors, M3 hardware, heat-set inserts, and the electrode mounting
  screws and lugs.** Standard low-cost parts, but I did not price a specific listing, so they carry
  no number.
- **Availability and lead time for anything here.** Checked only where noted (DigiKey ESP32-S3
  DevKitC-1-N8R8 showed 493 in stock; ProtoSupplies AD8232 showed out of stock; Adafruit 6010 showed
  no longer stocked).

---

## 12. Sources

Front end and electrodes:
- [SparkFun Single Lead Heart Rate Monitor AD8232 (SEN-12650)](https://www.sparkfun.com/sparkfun-single-lead-heart-rate-monitor-ad8232.html)
- [SparkFun Sensor Cable, Electrode Pads (CAB-12970)](https://www.sparkfun.com/sensor-cable-electrode-pads-3-connector.html)
- [SparkFun Disposable EMG/ECG/EKG Electrode 24mm 10 pack (SEN-12969)](https://www.sparkfun.com/disposable-surface-emg-ecg-ekg-electrode-24mm-10-pack.html)
- [ProtoSupplies AD8232 Heart Rate Monitor Module with Electrodes](https://protosupplies.com/product/ad8232-heart-rate-monitor-module-with-electrodes/)
- [SparkFun AD8232 Hookup Guide](https://learn.sparkfun.com/tutorials/ad8232-heart-rate-monitor-hookup-guide/all)
- [Analog Devices EngineerZone: questions about the SparkFun AD8232 (gain and filter configuration)](https://ez.analog.com/amplifiers/instrumentation-amplifiers/f/q-a/103051/some-questions-about-sparkfun-ad8232)
- [AD8232 datasheet, Analog Devices](https://www.analog.com/media/en/technical-documentation/data-sheets/ad8232.pdf) (leads-off modes: Rev. A p.18-19; pin function table for `LOD+` / `LOD-` / `AC/DC`: Rev. A p.6)
- [SparkFun AD8232_Heart_Rate_Monitor Eagle schematic](https://github.com/sparkfun/AD8232_Heart_Rate_Monitor/blob/master/Hardware/AD8232_Heart_Rate_Monitor.sch) (source of the `R19` = 0 ohm to GND / `R20` = DNP / `R17` = 0 ohm to +VS strapping)
- [AD8233 product page, Analog Devices](https://www.analog.com/en/products/ad8233.html)
- [AD8233 datasheet, Analog Devices](https://www.analog.com/media/en/technical-documentation/data-sheets/ad8233.pdf)
- [EVAL-AD8233 evaluation board](https://www.analog.com/en/resources/evaluation-hardware-and-software/evaluation-boards-kits/eval-ad8233.html)
- [Properties of different types of dry electrodes for wearable smart monitoring devices](https://www.researchgate.net/publication/340372798_Properties_of_different_types_of_dry_electrodes_for_wearable_smart_monitoring_devices)
- [ECG signal quality in intermittent long-term dry electrode recordings, Scientific Reports](https://www.nature.com/articles/s41598-024-56595-0)
- [Dry-Contact and Noncontact Biopotential Electrodes, IEEE RBME](http://www.isn.ucsd.edu/pubs/rbme10.pdf)

Compute, ADC, display:
- [DigiKey ESP32-S3-DEVKITC-1-N8R8](https://www.digikey.com/en/products/detail/espressif-systems/ESP32-S3-DEVKITC-1-N8R8/15295894)
- [Adafruit ESP32-S3 Feather (5477)](https://www.adafruit.com/product/5477)
- [espressif/esp-tflite-micro](https://github.com/espressif/esp-tflite-micro)
- [ESP-IDF ADC oneshot driver, ESP32-S3](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/peripherals/adc/adc_oneshot.html)
- [ESP-IDF ADC calibration driver, ESP32-S3](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/peripherals/adc/adc_calibration.html)
- [ESP32-S3 series datasheet](https://www.espressif.com/sites/default/files/documentation/esp32-s3_datasheet_en.pdf)
- [Adafruit ADS1115 (1085)](https://www.adafruit.com/product/1085)
- [Adafruit 1.3 in 240x240 TFT ST7789 (4313)](https://www.adafruit.com/product/4313)
- [Adafruit 0.96 in 128x64 OLED (326)](https://www.adafruit.com/product/326)
- [PiShop.us Raspberry Pi Zero 2 W](https://www.pishop.us/product/raspberry-pi-zero-2-w/)
- [PiShop.us Raspberry Pi 5 2GB](https://www.pishop.us/product/raspberry-pi-5-2gb/)
- [PiShop.us official Raspberry Pi 32GB A2 microSD](https://www.pishop.us/product/raspberry-pi-sd-card-32gb/)
- [Notebookcheck: Raspberry Pi 5 pricing after the February 2026 DRAM increase](https://www.notebookcheck.net/Raspberry-Pi-5-now-costs-up-to-205-due-to-RAM-crisis.1218213.0.html)
- [Raspberry Pi USB Power Delivery on Raspberry Pi 5, white paper](https://pip-assets.raspberrypi.com/categories/685-app-notes-guides-whitepapers/documents/RP-009856-WP-1-USB%20Power%20delivery%20on%20Raspberry%20Pi%205.pdf)
- [onnxruntime on PyPI](https://pypi.org/project/onnxruntime/)
- [torch on PyPI](https://pypi.org/project/torch/)
- [CNX Software: Raspberry Pi Zero 2 W power consumption](https://www.cnx-software.com/2021/12/09/raspberry-pi-zero-2-w-power-consumption/)

Power, passives, enclosure, isolation:
- [Adafruit LiPo 1200mAh (258)](https://www.adafruit.com/product/258)
- [Adafruit LiPo 2500mAh (328)](https://www.adafruit.com/product/328)
- [Adafruit Micro-Lipo charger (1904)](https://www.adafruit.com/product/1904)
- [Adafruit PowerBoost 1000 Basic (2030)](https://www.adafruit.com/product/2030)
- [Adafruit PowerBoost 1000C (2465)](https://www.adafruit.com/product/2465)
- [Adafruit Perma-Proto half-size (1609)](https://www.adafruit.com/product/1609)
- [Adafruit hook-up wire set (1311)](https://www.adafruit.com/product/1311)
- [Adafruit tactile switch buttons (1119)](https://www.adafruit.com/product/1119)
- [Adafruit SPDT slide switch (805)](https://www.adafruit.com/product/805)
- [Adafruit JST PH 2-pin cable (261)](https://www.adafruit.com/product/261)
- [MatterHackers MH Build Series PLA 1.75mm white 1kg](https://www.matterhackers.com/store/3d-printer-filament/175mm-pla-filament-white-1-kg)
- [Prusament PLA Natural 1kg](https://www.prusa3d.com/product/prusament-pla-natural-1kg/)
- [Home Depot Everbilt 1/4 in x 1-1/4 in stainless fender washer, 20 pack (807792)](https://www.homedepot.com/p/Everbilt-1-4-in-x-1-1-4-in-Stainless-Fender-Washer-20-Pack-807792/204284509)
- [DigiKey ADUM3160BRWZ](https://www.digikey.com/en/products/detail/analog-devices-inc/ADUM3160BRWZ/2361054)
- [Analog Devices EVAL-ADuM4160 USB isolator board (also covers ADuM3160)](https://www.analog.com/en/resources/evaluation-hardware-and-software/evaluation-boards-kits/eval-adum4160.html)
