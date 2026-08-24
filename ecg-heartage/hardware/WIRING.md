# Wiring, both MCU options, plus the validation rig

Every pin choice below is constrained by one hard rule on ESP32 parts: **ADC2 is unusable while
WiFi is active.** The radio and ADC2 share hardware, so an ADC2 read returns garbage or blocks
once WiFi starts. The ECG signal must therefore sit on an **ADC1** channel. This bites people
constantly and is the single most common reason a working ESP32 analog project breaks the moment
networking is switched on.

Digital pins for leads-off detection are deliberately chosen OFF the ADC1 block, so no analog
capability is wasted on a signal that only needs one bit.

---

## Option A: ESP32-S3-DevKitC-1

Best documented, fastest, and the board we hold an official dimension drawing for. ADC1 covers
GPIO1 through GPIO10.

| AD8232 pin | goes to | why |
|---|---|---|
| 3.3V | 3V3 | never 5V. The AD8232 is a 3.3 V part |
| GND | GND | single point, see grounding note |
| OUTPUT | **GPIO1 (ADC1_CH0)** | must be ADC1, see above |
| LO+ | GPIO15 | digital in, non-ADC |
| LO- | GPIO16 | digital in, non-ADC |
| SDN | 3V3 | tie high to keep the amplifier awake. Wire to a GPIO only if you want shutdown |

Electrodes, three-lead configuration (this is not optional, see BOM.md on leads-off modes):

| electrode | body position | AD8232 |
|---|---|---|
| RA (red) | right thumb pad, or right wrist | RA |
| LA (yellow) | left thumb pad, or left wrist | LA |
| RL (green) | driven reference | RL |

## Option B: ESP32-C3 SuperMini

ADC1 covers **GPIO0 through GPIO4 only**, which is a much tighter budget than the S3.

| AD8232 pin | goes to | why |
|---|---|---|
| 3.3V | 3V3 | onboard regulator supplies 500 mA, ample |
| GND | GND | |
| OUTPUT | **GPIO3 (ADC1_CH3)** | ADC1 only. NOT GPIO2: it is a strapping pin (see below). GPIO5 is ADC2, unusable with WiFi |
| LO+ | GPIO6 | digital, outside the ADC block |
| LO- | GPIO7 | digital, outside the ADC block |
| SDN | 3V3 | |

**CORRECTED 2026-08-23.** An earlier version of this file put the ECG output on GPIO2. That is
wrong and would have cost bench time. Per Espressif's ESP32-C3 schematic checklist, **GPIO2, GPIO8
and GPIO9 are strapping pins**, and the boot-mode table requires **GPIO2 = 1 at reset** for normal
SPI boot. The AD8232 output idles near mid-supply (~1.65 V on a 3.3 V rail), which sits in the
ambiguous band at a strapping threshold, so it could intermittently stop the board booting.

Safe ADC1 pins on the C3 that are NOT strapping pins: GPIO0, GPIO1, GPIO3, GPIO4.
GPIO0 and GPIO1 double as the 32 kHz crystal pins and GPIO4 is JTAG MTMS, so **GPIO3 is the clean
choice** and is what this file now specifies.

Also avoid: GPIO8 (onboard blue LED), GPIO9 (boot strap, has an internal pull-up; pulling it low
at reset enters the bootloader), and GPIO12-17 (in-package SPI flash, do not touch).
GPIO6 and GPIO7 are JTAG MTCK/MTDO but are fine as plain digital inputs.

### Choosing between them

Size is NOT a differentiator: the case is 115 x 50 x 18 mm either way, because the thumb pads set
the envelope, not the electronics.

| | ESP32-S3 DevKitC-1 | ESP32-C3 SuperMini |
|---|---|---|
| core | dual Xtensa @ 240 MHz, vector instructions | single RISC-V @ 160 MHz, no vector unit |
| SRAM | 512 KB (+ PSRAM on some SKUs) | 400 KB |
| ADC1 pins | GPIO1-10 | GPIO0-4 |
| est. inference for our 130 KB int8 model | ~0.5 s | **~1.5 to 2.5 s [ESTIMATE]** |
| mounting holes | none, edge clamp | none, edge clamp |
| official dimension drawing | yes, Espressif DXF | no, community-documented only |
| price | ~$15 | ~$6, sold in 3s |

The C3 inference estimate is scaled from the S3 figure by clock ratio and the absence of a vector
unit. It has **not been measured**, and it is the one number in this document that could be off by
a factor of two. Both are acceptable for a device that records for 10 seconds anyway.

**Recommendation: prototype on the S3, keep the C3 as a cost-down.** The enclosure does not change,
so the swap is free later, and during bring-up you want the better-documented board and the wider
ADC1 budget.

---

## Grounding and noise, which matters more than the pin numbers

1. **Star ground.** Run AD8232 GND to the MCU GND at exactly one point. A ground loop between two
   return paths will inject mains hum straight into a 1 mV signal.
2. **Keep the radio away from the analog side.** The stacked layout in the CAD does this
   physically: AD8232 on the floor, MCU in the lid, battery between them.
3. **Short electrode leads, twisted.** RA and LA twisted together reject common-mode interference;
   parallel loose wires act as an antenna loop.
4. **Do not share the USB 5 V rail with the analog front end while recording.** Laptop supplies are
   electrically noisy. Run on battery for any recording you intend to analyse.

## Safety, non-negotiable

- **Battery power only while electrodes are on a person.** Never mains-connected.
- If the device is plugged into a laptop for serial output, run the **laptop on battery** during
  the recording.
- Not a medical device. Not a diagnosis.

---

## The validation rig: signal injection

This is how we test against all 132,161 records instead of a handful of volunteers. We play the
dataset out of a laptop headphone jack, attenuate it to ECG amplitude, and feed it into the
AD8232 exactly as if it came from skin.

**The problem:** a headphone output is roughly 1 V RMS. An ECG at the skin is about 1 mV. So we
need about 1000:1 attenuation.

**The divider:**

```
  laptop headphone tip ----[ R1 = 100 kΩ ]----+---- to AD8232 LA input
                                              |
                                       [ R2 = 100 Ω ]
                                              |
  laptop headphone sleeve (GND) --------------+---- to AD8232 RA input and GND
```

- Attenuation = R2 / (R1 + R2) = 100 / 100100 = **1/1001**, so 1 V in gives 0.999 mV out.
- Output impedance = R1 parallel R2 = **99.9 Ω**, which is far below the AD8232's input impedance,
  so it does not load the front end.
- Use 1% metal film resistors. The exact ratio matters less than knowing it: measure both with a
  meter and record the actual value, because that number becomes the scale factor in analysis.

**Procedure:**
1. Generate a WAV from each PTB-XL / CODE-15% record at the sample rate you will play back.
2. Play it out, capture through the device, save with `record_to_npz.py`.
3. Run the captured version and the original through the model and compare.
4. That gives a **measured** point on the degradation curve, to check against the simulated ones.

**Critical safety rule for the injection rig:** the laptop and the electrodes must never be
connected to a person at the same time. Injection testing is bench-only, no human in the loop.

**Known limitation, state it in the paper:** injection tests the amplifier, the ADC, and the
firmware. It does NOT test the electrode-skin interface, the thumb-to-thumb lead vector, or motion
artifact. Those need real recordings. Injection is the rigorous half, not the whole.
