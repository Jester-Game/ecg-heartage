# CAD Sources and Enclosure Design Spec

Why this file exists: you are designing the handheld enclosure yourself in OnShape / FreeCAD /
Blender. Modelling every off-the-shelf part by hand is wasted time, and guessing dimensions is how
enclosures end up 0.4 mm too tight. This document tells you where the real CAD lives, and gives you
the dimensional constraints to design against.

Every number below is tagged:

- **[VERIFIED]** pulled from a manufacturer datasheet, official drawing, or the actual vendor design
  file, and checked during the writing of this document. The source is cited.
- **[DERIVED]** computed from a verified number. The computation is shown.
- **[ESTIMATE]** my engineering judgement. Treat as a starting point and validate with a test print.

All links below were fetched and returned HTTP 200 at the time of writing. Sites that block
scripted requests are marked; for those I confirmed the page exists through search indexing but
could not read the page contents, and I say so explicitly rather than describing files I did not see.

---

## 1. The three sources to actually use

Ranked by how much of your BOM they cover with real, dimensionally-correct STEP.

### 1. KiCad `kicad-packages3D` (GitLab)

<https://gitlab.com/kicad/libraries/kicad-packages3D>

The single highest-value source for discrete parts: connectors, tactile switches, headers, jacks.
Every model is native `.step` in real 1:1 mm, named by manufacturer part number. No account, no
rate limit, permissive licence (CC-BY-SA with an explicit exception allowing use in your own designs).

You do not need KiCad installed. Clone the repo, or grab single files from the raw URL. Verified
working example:

```
https://gitlab.com/kicad/libraries/kicad-packages3D/-/raw/master/Connector_JST.3dshapes/JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical.step
```

Directories confirmed present and populated:

| Directory | What is in it (files confirmed by listing the repo tree) |
|---|---|
| `Connector_JST.3dshapes` | 100+ JST models. PH series verified: `JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical.step` through `B16B`, plus `S*B-PH-K` horizontal variants. Also SH, XH, ZH families. |
| `Button_Switch_THT.3dshapes` | 82 files. `SW_PUSH_6mm.step` and height variants `_H4.3mm / _H5mm / _H7.3mm / _H8mm / _H9.5mm / _H13mm`, Omron `SW_TH_Tactile_Omron_B3F-*`, C&K `SW_Tactile_SPST_Angled_PTS645*`. |
| `Button_Switch_SMD.3dshapes` | 159 files. `SW_Push_1TS009xxxx-xxxx-xxxx_6x6x5mm.step`, Panasonic `EVQP*`, E-Switch `TL3305A/B/C`, C&K `PTS645*`, Omron `B3FS-*`. |
| `Connector_Audio.3dshapes` | 3.5 mm jacks. Relevant if you keep the SparkFun board's TRS electrode jack. |
| `Connector_PinHeader_2.54mm.3dshapes` | Straight and right-angle 0.1 in headers. |

Browsable index: <https://kicad.github.io/packages3d/> exists but **is the KiCad v5 archive and the
site itself says the models are very old**. Use it only to eyeball what a library contains, then
pull the current file from GitLab. Source geometry (FreeCAD `.FCStd`) lives at
<https://gitlab.com/kicad/libraries/kicad-packages3D-source> if you need to edit a model.

### 2. Adafruit `Adafruit_CAD_Parts` (GitHub)

<https://github.com/adafruit/Adafruit_CAD_Parts>

The GitHub API returns 472 entries in the root tree: **469 directories plus 3 files**
(`.DS_Store`, `LICENSE`, `README.md`). So it is 469 product folders, one per Adafruit product ID,
most containing `.step` plus `.f3d` and often `.stl` and a preview image. No account needed. This is your source for board-level and module-level
models: displays, LiPo cells, dev boards, switches.

Folder contents I verified by listing them directly:

| Folder | Files present |
|---|---|
| `1578 500mAh battery` | `.f3d`, `.step` |
| `2011 2000mAh Battery` | `2000mAh Battery.step`, `.f3d` |
| `3787 1.5in TFT Display` | `.f3d`, `.gif`, `.step`, `.stl` |
| `938 Mono 128x64 OLED Stemma` | `.f3d`, `.gif`, `.step`, `.stl` |
| `5323 Feather ESP32-S3` | `.f3d`, `.jpg`, `.step`, `.stl` |
| `1739 Pizero Large` | `.f3d`, `.step` |
| `1092 Tactile On Off Switch` | `.f3d`, `.step` |

Other folders relevant to this build, present in the listing (I did not open each one, so confirm
the `.step` exists before you rely on it): `1317 150mAh Lipo Battery`, `1570 100mAh Lipo Battery`,
`3898 400mah Battery`, `258 1200mAh lipo`, `328 2500mAh battery`, `4440 0.91 OLED I2C Display`,
`4741 OLED 1.5in`, `931 OLED 128x32 I2C`, `4313 1.3in TFT IPS Display`, `4311 2in TFT IPS Display`,
`4383 1.14in TFT Display`, `6178 1.28in Round TFT`, `5426 QT Py ESP32-S3`,
`5483 Feather ESP32-S3 TFT`, `5691 Feather ESP32 S3 Reverse TFT`, `1119 Tactile Switch 12mm (B3F-40XX)`,
`3347 Metal Ball Tactile Button 6mm`, `805 slide switch`.

Usage guide: <https://learn.adafruit.com/how-to-use-3d-parts-github-repo>. Note the guide's warning
that GitHub renders `.step` as text in the browser; right-click the download button and Save Link As.

### 3. The vendor's own design file, parsed directly

When a vendor publishes Eagle/KiCad sources, that is more authoritative than any 3D model and it
takes two minutes to extract exact geometry. I did this for the AD8232 breakout below and it gave
the board outline and all four mounting hole positions to 0.001 mm. Do this before trusting a
community model.

---

## 2. Per-component sourcing

### AD8232 breakout boards

**SparkFun SEN-12650 (the good one).**

- Product page: <https://www.sparkfun.com/sparkfun-single-lead-heart-rate-monitor-ad8232.html>
- Eagle design files (zip): <https://cdn.sparkfun.com/datasheets/Sensors/Biometric/AD8232_Heart_Rate_Monitor_v10.zip>
- GitHub: <https://github.com/sparkfun/AD8232_Heart_Rate_Monitor>
- Hookup guide: <https://learn.sparkfun.com/tutorials/ad8232-heart-rate-monitor-hookup-guide/all>

**No STEP file exists for this board from SparkFun.** SparkFun does run a 3D model repo at
<https://github.com/sparkfun/3D_Models>, and it does have a `products/12650/` folder, but that
folder contains only `eagleUp.json`. There is no `step/`, `stl/`, or `iges/` subfolder for this
product. I checked. Do not go looking for one.

So model the board yourself from the Eagle file. Here is everything you need, extracted from
`AD8232_Heart_Rate_Monitor_v10.brd` (layer 20 = board outline, `STAND-OFF` package = mounting holes):

| Feature | Value | Source |
|---|---|---|
| Board outline | 35.56 x 27.94 mm rectangle (1.400 x 1.100 in), no cutouts | **[VERIFIED]** layer-20 wires, 4 segments, corners at (0,0) and (35.56, 27.94) |
| Mounting holes | 4x, drill 3.302 mm (0.130 in) | **[VERIFIED]** `STAND-OFF` package |
| Hole positions | (2.54, 2.54), (33.02, 2.54), (2.54, 25.40), (33.02, 25.40) | **[VERIFIED]** |
| Hole pattern | 30.48 x 22.86 mm (1.200 x 0.900 in), 2.54 mm inset from every edge | **[DERIVED]** 33.02 - 2.54 = 30.48; 25.40 - 2.54 = 22.86 |
| Screw size | 3.302 mm clears M3 (3.0 mm major dia) and #4-40 (2.845 mm) | **[DERIVED]** |
| 3.5 mm TRS jack | package `AUDIO-JACK-3.5MM-SMD` at (10.541, 27.686), i.e. on the long edge, overhanging it | **[VERIFIED]** |
| Main header `JP3` | 1x06, 2.54 mm pitch, origin (11.43, 1.27), opposite edge from the jack | **[VERIFIED]** |
| Aux header `JP1` | 1x03, 2.54 mm pitch, origin (1.27, 15.24), on the short left edge | **[VERIFIED]** |

Reproduce this yourself with:

```bash
unzip AD8232_Heart_Rate_Monitor_v10.zip
python3 -c "
import xml.etree.ElementTree as ET
r = ET.parse('AD8232_Heart_Rate_Monitor_v10.brd').getroot()
for w in r.find('drawing/board/plain'):
    if w.get('layer') == '20': print(w.attrib)
"
```

**One circuit fact that matters for your enclosure decisions.** I diffed the SparkFun schematic BOM
against the AD8232 datasheet application circuits. The values match Figure 66, "Circuit for ECG
Waveform Monitoring", exactly: 180 kΩ x2 input protection, 360 kΩ RLD safety resistor, 10 MΩ bias
pairs, 0.33 µF x2, 1.4 MΩ, 1.5 nF, 1 MΩ, 100 kΩ, 1 nF. That is the **Cardiac Monitor
Configuration**: 0.5 Hz two-pole high-pass, 40 Hz two-pole low-pass, total gain 1100
**[VERIFIED]** against ADI datasheet Rev. A p.25.

This is the configuration you want. The datasheet's *other* hands-based circuit (Figure 64,
"Heart Rate Measurement at Hands", 7 Hz HPF and 24 Hz LPF) is explicitly described as: "The overall
narrow-band nature of this filter combination distorts the ECG waveform significantly. Therefore, it
is only suitable to determine the heart rate, and not to analyze the ECG signal characteristics."
Since your model reads morphology, not just rate, do not build that variant. The SparkFun board as
shipped is already the right one.

The datasheet also confirms the thumb-pad approach is a supported topology: "Two or three electrode
configurations" is a front-page feature, and Figure 64 specifies "the heart rate signal is measured
at the hands with stainless steel electrodes" **[VERIFIED]**.

**But which of the two the SparkFun board is wired for is not a free choice, and it decides how
many pads your enclosure needs.** The same Eagle file gives the answer: `R19`, a 0 ohm from the
`AC/!DC` pin to `GND`, is populated, and `R20`, the 0 ohm that would take that pin to `3.3V`, is
DNP **[VERIFIED]** (parsed from the netlist: net `N$11` = `U1.AC/!DC`, `R19.2`, `R20.1`; `R19.1`
is on `GND`; `R20.2` is on `3.3V`). Grounding that pin selects dc leads-off, which the datasheet
says "is used in three-electrode configurations only" (Rev. A, p.18) **[VERIFIED]**. The
board's two 10 MOhm input bias resistors are likewise returned to `+VS` through a populated
`R17`, with `R18` DNP as the alternative termination **[VERIFIED]**, which is the dc-mode pull-up
arrangement rather than the ac-mode bias path.

**Design the enclosure for three electrodes: RA, LA and a driven RL contact.** A two-pad
enclosure commits you to the ac-mode rework described in `BOM.md` section 2, and it is much
cheaper to leave a third pad pocket in the model than to add one to a printed shell later.

Datasheet: <https://cdn.sparkfun.com/datasheets/Sensors/Biometric/AD8232.pdf> (Analog Devices AD8232
Rev. A, 28 pages).

**The generic purple AD8232 module** (the ~$4 clone with a pin header and a TRS jack) is a different
board with a different outline. It is not the SparkFun layout and the SparkFun dimensions above do
not apply. Community models exist:

- GrabCAD <https://grabcad.com/library/ad8232-1> (page returns 200 with a browser user agent, 403 to
  scripted requests, so **I could not read the file list and cannot confirm which formats are
  offered**. Search results describe it as a Fusion 360 model. Free account required to download.)
- Thingiverse <https://www.thingiverse.com/thing:5330841> (Blender remake of the GrabCAD model, by
  jaggz, includes a boolean cutter body. Same caveat: page loads, contents unread.)
- Cults3D <https://cults3d.com/en/3d-model/various/ad8232-ecg-ekg-module-board>
- Printables <https://www.printables.com/model/846286-esp32-ad8232-ekg-heart-rate-monitor> (an
  existing ESP32 + AD8232 enclosure, worth looking at as prior art)

Recommendation: buy the SparkFun board and use the verified Eagle-derived dimensions. It costs more
and it removes an entire class of dimensional risk, plus its filter is already correct.

### ESP32-S3 devkits

Espressif publishes an official dimension drawing and the DXF source. This is better than any
community STEP.

- v1.1 user guide: <https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32s3/esp32-s3-devkitc-1/user_guide_v1.1.html>
- Dimensions PDF: <https://dl.espressif.com/dl/schematics/esp_idf/DXF_ESP32-S3-DevKitC-1_V1.1_20220429.pdf>
- Dimensions DXF: <https://dl.espressif.com/dl/schematics/esp_idf/DXF_ESP32-S3-DevKitC-1_V1.1_20220429.dxf>
- Schematic PDF: <https://dl.espressif.com/dl/schematics/SCH_ESP32-S3-DevKitC-1_V1.1_20221130.pdf>
- PCB layout PDF: <https://dl.espressif.com/dl/schematics/PCB_ESP32-S3-DevKitC-1_V1.1_20220429.pdf>

Import the DXF straight into OnShape or FreeCAD as a sketch and extrude. That is faster than hunting
for a STEP.

| Feature | Value | Source |
|---|---|---|
| PCB length | 62.74 mm | **[VERIFIED]** Espressif dimension drawing |
| PCB width | 25.40 mm | **[VERIFIED]** same |
| Header pitch | 2.54 mm, two rows, each inset 1.27 mm from the long edge | **[VERIFIED]** same |
| First header pin from the antenna end | 2.54 mm | **[VERIFIED]** same |
| USB connectors | two USB-C, on the short end, 8.00 mm deep from the board edge | **[VERIFIED]** same |
| Mounting holes | **none** | **[VERIFIED]** I read the full drawing and there are no hole callouts anywhere on it |

The absence of mounting holes is a real design constraint: you must retain this board by clamping the
PCB edges in a slot, or by a printed lid that presses on it, not by screws.

Caveat: the "Reference design (ZIP)" link on Espressif's page,
`https://documentation.espressif.com/ESP32-S3-DevKitC-1_Reference_Design.zip`, returned 200 but
served an HTML page rather than a zip archive when I fetched it. That link appears to be broken.
The four PDFs and the DXF above all downloaded correctly.

If you use an **Adafruit** ESP32-S3 board instead (Feather ESP32-S3 #5323, QT Py ESP32-S3 #5426,
Feather ESP32-S3 TFT #5483, Feather ESP32 S3 Reverse TFT #5691) you get a proper STEP from the
Adafruit CAD repo and you get mounting holes. For a compact two-thumb handheld this is the easier
path.

### Raspberry Pi Zero 2 W and Pi 5

Raspberry Pi publishes official mechanical drawings as PDF. **They do not publish STEP.** I probed
the obvious candidate URLs (`rpi5-step.zip`, `raspberry-pi-5-step.zip`, `rpizero2-step.zip`,
`rpi4-step.zip`, `rpizero-step.zip` under `datasheets.raspberrypi.com`) and every one returned 404.
I also enumerated the full document list on the Product Information Portal for both boards; the
listings contain mechanical drawings, product briefs, reduced schematics and test-pad drawings,
and no CAD files. If you see a claim that an official Pi STEP file exists at
`datasheets.raspberrypi.com`, it is wrong.

Official drawings, both downloaded and read:

- Pi 5: <https://datasheets.raspberrypi.com/rpi5/raspberry-pi-5-mechanical-drawing.pdf>
- Pi Zero 2 W: <https://pip-assets.raspberrypi.com/categories/584-raspberry-pi-zero-2-w/documents/RP-008358-DS-1-raspberry-pi-zero-2-w-mechanical-drawing.pdf>
- Zero 2 W document index: <https://pip.raspberrypi.com/categories/584-raspberry-pi-zero-2-w>
- Pi 5 product brief: <https://datasheets.raspberrypi.com/rpi5/raspberry-pi-5-product-brief.pdf>

| Board | Outline | Mounting hole pattern | Edge inset | Source |
|---|---|---|---|---|
| Pi Zero 2 W | 65 x 30 mm | 58 x 23 mm | 3.5 mm all round | **[VERIFIED]** drawing; 58 and 23 are **[DERIVED]** as 65 - 2(3.5) and 30 - 2(3.5), consistent with the drawing's own 23 callout |
| Pi 5 | 85 x 56 mm | 58 x 49 mm | 3.5 mm from three edges, **23.5 mm from the fourth** (the USB/Ethernet end) | **[VERIFIED]** drawing shows 85, 56, 58, 49 and 3.5 directly; the 23.5 is **[DERIVED]**, see the arithmetic below |

**The Pi 5 hole pattern is not symmetric along the board's length, and assuming it is puts your
bosses 20 mm out.** Do the subtraction:

```
width:   56 - 49 = 7   -> 3.5 mm on each long edge, symmetric
length:  85 - 58 = 27  -> NOT 2 x 3.5. The holes sit 3.5 mm from one short
                          end and 85 - 58 - 3.5 = 23.5 mm from the other.
```

The Pi Zero 2 W row above really is symmetric (65 - 58 = 7 and 30 - 23 = 7), which is exactly why
carrying "3.5 mm all round" across to the Pi 5 looks harmless and is not. Confirmed against the
drawing's own vector geometry rather than by reading callouts: the four mounting-hole keepout
circles are equal in diameter and their centres form a rectangle 164.4 x 138.8 PDF units, which at
the drawing's 1:1 scale (2.8346 units/mm) is 58.00 x 48.97 mm; the board's top edge line runs
223.9 units (79.0 mm = 85 - 2 x 3 mm corner radius) between x = 7.4 and x = 231.3, so the outline
spans x = -1.10 to 239.80 and the hole columns at x = 8.8 and x = 173.2 sit (8.8 + 1.10)/2.8346 =
3.49 mm and (239.80 - 173.2)/2.8346 = 23.50 mm from the two ends. The far end is the one the
connectors overhang, that is, USB and Ethernet.

Both boards take M2.5 hardware. The Pi 5 drawing carries both a `ø2.7` and a `ø3` callout on through-features
and at the resolution I could read I could not unambiguously assign each callout to a specific hole,
so **measure a physical board or a trusted STEP before you commit to a boss outside diameter**. Allow
a 6 mm diameter keepout around each hole for the screw head and washer. Pi 5 board thickness plus
underside component height: the drawing's side view shows 3 mm below the board and connector heights
of 3.2 / 3.4 / 4.4 / 4.1 mm above it in the USB-C / HDMI region.

Community STEP models that exist (pages confirmed to load; contents unread because both sites block
scripted requests):

- <https://grabcad.com/library/raspberry-pi-5-2>
- <https://www.printables.com/model/637328-raspberry-pi-5-reference-model>

Adafruit's repo has `1739 Pizero Large` with a `.step`, which is the original Pi Zero form factor.
The Zero 2 W shares the 65 x 30 mm outline and hole pattern, so that model is dimensionally usable
for enclosure fitting even though the component topography differs.

### SPI TFT and OLED modules

Best path, in order:

1. **Adafruit CAD repo**, if you buy an Adafruit display. Verified STEP present for
   `3787 1.5in TFT Display` and `938 Mono 128x64 OLED Stemma`. Also listed: `4440 0.91 OLED I2C
   Display`, `4741 OLED 1.5in`, `931 OLED 128x32 I2C`, `4313 1.3in TFT IPS Display`,
   `4311 2in TFT IPS Display`, `4383 1.14in TFT Display`, `6178 1.28in Round TFT`,
   `2088 1.44in TFT Display`, `4506 TFT Bonnet`.
2. **Generic modules** (the ubiquitous 0.96 in SSD1306 I2C OLED, the 2.4/2.8 in ILI9341 SPI TFT):
   these are unbranded and there is no authoritative CAD. Community models exist, pages confirmed
   to load:
   - <https://grabcad.com/library/display-oled-ssd1306-de-0-96-1>
   - <https://www.printables.com/model/374974-ssd1306-096-inch-frame>

   For any generic module, **measure the one you actually have with calipers**. Board outline,
   mounting-hole spacing and glass-to-board offset all vary between suppliers of nominally the same
   module. Model it as a simple parametric block; it takes ten minutes and it will be right.

### LiPo cells

Pouch cells are the part most worth taking from a vendor with published dimensions, because you must
design in swelling clearance and there is no standard.

- Adafruit CAD repo has STEP for `1578 500mAh battery` and `2011 2000mAh Battery`, and folders for
  `1317 150mAh`, `1570 100mAh`, `3898 400mah`, `258 1200mAh`, `328 2500mAh`, `1781 2200mAh`,
  `354 4400mah`, `353 6600mAh`.
- Adafruit product pages state dimensions in the description. Verified example, PID 1578
  (<https://www.adafruit.com/product/1578>): "29mm x 36mm x 4.75mm", 10.5 g, 2-pin JST-PH connector
  on a 102 mm lead **[VERIFIED]**.

Design rule: **[ESTIMATE]** add 1.0 mm to the pouch thickness and 0.5 mm to each in-plane dimension
in your cavity. Pouch cells grow over their life and manufacturing tolerance on the seal edge is
loose. Never design a cavity that puts pressure on the pouch, and never route a screw boss where a
puncture could reach the cell.

### Tactile switches

`kicad-packages3D/Button_Switch_THT.3dshapes` and `Button_Switch_SMD.3dshapes`, listed in section 1.
For the standard 6 x 6 mm through-hole tact switch, `SW_PUSH_6mm_H4.3mm.step` through
`SW_PUSH_6mm_H13mm.step` cover the actuator height range; pick the height that matches the standoff
between your PCB and the enclosure top face, then design the button plunger to bottom out 0.3 mm
before the switch's own travel ends.

Adafruit alternatives with STEP: `1092 Tactile On Off Switch`, `1119 Tactile Switch 12mm (B3F-40XX)`,
`3347 Metal Ball Tactile Button 6mm`, `805 slide switch`, `4431 STEMMA Buttons`.

### JST connectors

`kicad-packages3D/Connector_JST.3dshapes`. Verified file naming, so you can construct the URL
directly once you know the part number. For the 2-pin PH battery connector that Adafruit and
SparkFun use:

```
Connector_JST.3dshapes/JST_PH_B2B-PH-K_1x02_P2.00mm_Vertical.step     (vertical / through-board)
Connector_JST.3dshapes/JST_PH_S2B-PH-K_1x02_P2.00mm_Horizontal.step   (right angle)
```

JST's own site (<https://jst.com/> for the Americas, <https://www.jst-mfg.com/> global) publishes 3D
data per part number on the product page under a "3D Data" download. Search the part number without
the plating suffix. I did not walk that flow end to end, so I cannot confirm whether it requires
registration.

GrabCAD alternative, page confirmed to load: <https://grabcad.com/library/jst-ph-connector-1>.

---

## 3. Repository reference

| Source | Formats | Account required | Notes |
|---|---|---|---|
| **KiCad `kicad-packages3D`** (<https://gitlab.com/kicad/libraries/kicad-packages3D>) | STEP, WRL | No | Best coverage of discretes and connectors. Raw file download verified working. Source geometry in a separate repo. |
| **Adafruit CAD Parts** (<https://github.com/adafruit/Adafruit_CAD_Parts>) | STEP, F3D, often STL | No | 469 folders keyed by Adafruit product ID (472 root-tree entries, of which 3 are files). Only covers Adafruit parts. |
| **SparkFun 3D_Models** (<https://github.com/sparkfun/3D_Models>) | STEP, IGES, STL, SolidWorks source, per the repo README | No | 841 product folders, but coverage is patchy. The AD8232 folder (12650) has no geometry, only `eagleUp.json`. Check before relying on it. |
| **SparkFun / Adafruit product pages and design files** | Eagle `.brd`/`.sch`, KiCad, PDF drawings | No | Most authoritative for board outlines and hole patterns. Parse the `.brd` directly, as shown above. |
| **Raspberry Pi PIP** (<https://pip.raspberrypi.com/>, <https://datasheets.raspberrypi.com/>) | PDF drawings only | No | Official mechanical drawings for every board. **No STEP or CAD files published.** |
| **Espressif esp-dev-kits docs** (<https://docs.espressif.com/projects/esp-dev-kits/>) | PDF dimension drawing, DXF source, schematic PDF, PCB PDF | No | DXF imports cleanly as a sketch. The "reference design ZIP" link is currently broken. |
| **SnapMagic Search**, formerly SnapEDA (<https://www.snapeda.com/>) | STEP for 3D; symbols and footprints for most EDA tools | Not stated in their FAQ; login and signup are offered, and the FAQ says the basic footprint and symbol library "will always be free". I could not confirm from the FAQ whether download specifically requires an account. | Component-level (the AD8232 IC in LFCSP-20), not module-level. Paid tiers exist (InstaPart, $29). |
| **Ultra Librarian** (<https://www.ultralibrarian.com/>) | STEP plus 30+ CAD formats | **Yes.** Their terms state registration is required to download content, whether direct or via a partner site. | ~16 M parts. Free after registration; redistribution of your own designs is permitted. |
| **ComponentSearchEngine / SamacSys** (<https://componentsearchengine.com/>, <https://www.samacsys.com/>) | STEP, symbols, footprints | Yes, an account is required in my experience. **I could not verify this in this session: `componentsearchengine.com` returned HTTP 403 to my request and I did not get to read the terms.** | Same niche as Ultra Librarian. Component-level. |
| **TraceParts** (<https://www.traceparts.com/en>) | STEP, IGES, SolidWorks, and many native formats | Yes | Strong on mechanical hardware (screws, standoffs, inserts) rather than electronics modules. Good for the M2.5/M3 fasteners and heat-set inserts in your BOM. |
| **GrabCAD Community Library** (<https://grabcad.com/library>) | Whatever the uploader posted: STEP, IGES, SolidWorks, Fusion, STL | Yes, free account | Blocks scripted requests (403), so I could confirm specific model pages load in a browser but could not read their file lists. Quality is uneven and unverified against datasheets. Always sanity-check a GrabCAD model's overall dimensions against the manufacturer drawing before you design around it. |
| **Printables** (<https://www.printables.com/>) | Mostly STL, sometimes STEP/3MF | Account required to download | Good for prior-art enclosures and for "reference models" of dev boards. |
| **Thingiverse** (<https://www.thingiverse.com/>) | Mostly STL | Account generally required | Older and less curated than Printables. |
| **Cults3D** (<https://cults3d.com/>) | STL, sometimes STEP | Account required | Mixed free and paid. |

Rule of thumb: **manufacturer drawing beats aggregator STEP beats community STL.** Community models
are for visual fit checks and quick collision clearance. Anything that determines a screw position,
a press fit, or a port cutout should trace back to a drawing or a design file.

---

## 4. Enclosure design spec

### 4.1 The signal-chain constraints that drive the mechanics

Four facts from the AD8232 datasheet (Analog Devices, Rev. A) set most of the geometry.
All **[VERIFIED]**:

1. Instrumentation amplifier input impedance is 10 GΩ ∥ 7.5 pF differential and 5 GΩ ∥ 15 pF
   common mode. These are extraordinarily high-impedance nodes. Any stray capacitance or surface
   leakage you build into the enclosure is in the signal path.
2. CMRR is 80 dB min, 86 dB typ, DC to 60 Hz, and only if the two inputs stay balanced. The
   datasheet's layout section: "To maintain high CMRR over frequency, keep the input traces
   symmetrical and length matched." That instruction extends past the PCB and into your wiring.
3. Supply current is 170 µA typical. PSRR is 76 dB min. The datasheet: "excessive noise on the
   supply pins can adversely affect performance."
4. Layout section: "the use of a ground plane significantly improves the noise rejection of the
   system," and "Keep all of the connections between high impedance nodes as short as possible."

Plus, from Figure 64: hands-based measurement uses **stainless steel electrodes**, and the datasheet
notes that in a two-lead configuration the RLD amplifier can improve CMRR only "if the sense
electrode impedance is small and well matched."

Translation into mechanical requirements:

- The two **measurement** pads (RA and LA) must be **identical** in material, area, and surface
  finish. Not "roughly the same." Cut both from the same stock, finish both the same way.
- The two measurement wires must be the **same length and the same route**, run as a tight twisted
  or parallel pair, symmetric about the board centreline.
- The pads must be **electrically isolated from each other by the enclosure**, with no shared metal
  and no leakage path.
- There is a **third pad, RL**, and it is not optional in the default topology: the board ships in
  dc leads-off mode, which needs a driven electrode (section 2). It carries the right-leg-drive
  output rather than a measurement, so it does not have to match RA and LA in area or finish, and
  its wire does not have to be length-matched to theirs. It does have to be isolated from both of
  them by the same rules, and its wire should not be bundled into the RA/LA twisted pair, because
  RLD is a driven low-impedance node and coupling it into the pair unbalances them.

### 4.2 Electrode isolation and wire routing

**Why isolation is non-negotiable.** The AD8232 measures the *difference* between the two pads.
Any conductive path between them, of any resistance, is a resistor in parallel with the patient and
it attenuates the differential signal toward zero while doing nothing to common-mode interference.
A shared metal chassis, a metal screw touching both pad bosses, a conductive filament, or a film of
sweat bridging the gap will each kill the measurement, and the failure looks like "flat trace with
mains hum" rather than an obvious short.

Concrete rules:

- **No conductive filament.** Do not print any part of this enclosure in carbon-fibre-filled PLA,
  PETG, or nylon, and not in any "conductive" or "ESD-safe" filament. CF-filled filaments have low
  enough surface resistivity to matter across a 20 mm gap between 9 cm² pads. Plain PETG, ASA, ABS,
  PLA, or PA are all fine.
- **No metal fasteners spanning any two pads.** Each of the three pads is an isolated island. If
  you retain a pad with a screw, that screw must not thread into anything that also touches
  another pad. The RL pad is included in this rule: shorting RL to either input feeds the drive
  signal straight back into the measurement.
- **Surface creepage.** Design at least **20 mm** of unbroken insulating surface between the nearest
  edges of the two pads, on both the outside face and any internal path **[ESTIMATE]**. Break the
  outside path with a recessed groove 1 mm deep and 2 mm wide across the middle of the device so that
  sweat pooling cannot form a continuous film. The groove costs nothing and it makes the failure mode
  much less likely.
- **Wire routing.** Run both electrode wires as a **twisted pair**, from the pad solder tabs directly
  to the board's `+IN` / `-IN` inputs, symmetric about the board centreline, same length within
  5 mm **[ESTIMATE]**. Twist at roughly 1 turn per 10 mm. The pair rejects magnetically coupled
  interference; unmatched lengths break the balance that CMRR depends on.
- **Do not run the electrode pair parallel to, or crossing, the USB cable, the battery leads, or the
  antenna keepout.** If a crossing is unavoidable, cross at 90 degrees.
- **Do not clamp the electrode pair against a metal or metallised surface**, and keep it at least
  5 mm off the LiPo pouch **[ESTIMATE]**. The pouch is a large conductive foil sitting at an
  undefined potential; it is a capacitive antenna for mains hum straight into a 5 GΩ node.
- If you add a shield, tie it to the AD8232's `REFOUT` (mid-supply) rather than to system ground, and
  do not let it wrap the electrode pair for more than a short run. A guard at the wrong potential is
  worse than no guard.
- Pad wires should terminate in a **soldered joint on a solder tab or a spot-welded tab**, not a
  spring contact. Spring contacts oxidise, and a varying contact resistance on one side and not the
  other destroys the balance in point 2 above.

### 4.3 Form factor and thumb pads

Anthropometric anchors, all **[VERIFIED]**:

Boike S, Baker MJ, Ray L, Odenthal A, Bohn D, Van Heest A. *Investigating Normative Measurements of
the Thumb and Index Finger to Aid in Reconstructive Surgery.* J Hand Surg Glob Online. 2025;7(5):100792.
n = 162 (92 female, 70 male), mean age 42.5 y.
<https://pmc.ncbi.nlm.nih.gov/articles/PMC12309929/>

| Measure | Male | Female |
|---|---|---|
| Thumb length | 73 mm (SD 5) | 63 mm (SD 4) |
| Thumb girth (circumference) | 68 mm (SD 4) | 59 mm (SD 4) |
| Thumbnail width | 18 mm (SD 1) | 15 mm (SD 1) |

**[DERIVED]** thumb breadth from girth, modelling the cross-section as an ellipse with a 1.3:1
breadth-to-depth ratio (Ramanujan's perimeter approximation, solved numerically):

| Girth | Breadth | Depth |
|---|---|---|
| 68 mm (male mean) | 24.4 mm | 18.7 mm |
| 59 mm (female mean) | 21.1 mm | 16.3 mm |

At +2 SD the male girth is 76 mm, which scales to roughly 27 mm breadth. So a pad that must accept
essentially every adult thumb needs to be at least **27 mm wide**. But full-width coverage is not
required for a good contact; the thumb pulp is what conducts, and its width is closer to the
thumbnail width (18 mm male mean, 20 mm at +2 SD).

Commercial anchor, **[VERIFIED]** from AliveCor's own labeling document
(<https://alivecor.com/assets/old/previous-labeling/kardiamobile/00LB17.4.pdf>): the KardiaMobile
AC-009 is **82 x 32 x 3.5 mm, 18 g, "9 cm² Electrode."** The document does not state whether 9 cm² is
per pad or the total for both, so treat 9 cm² as the upper bound per pad and 4.5 cm² as the lower.
Older housings in the same table: AC-004 with attachment plate 89 x 48 x 9 mm, 10 cm² electrode;
AC-001 118 x 62 x 15 mm, 9 cm² electrode.

**Recommended geometry [ESTIMATE], anchored on the above:**

| Parameter | Value | Rationale |
|---|---|---|
| Overall body | 110 x 55 x 18 mm | Longer and thicker than a KardiaMobile because you are carrying an AD8232 breakout, an MCU, and a cell rather than a single custom PCB. Wide enough that the two hands never touch. |
| Pad size | **25 mm wide x 36 mm long = 9.0 cm²** | Matches the AliveCor 9 cm² figure exactly. 25 mm exceeds the male mean thumb breadth of 24.4 mm, so a centred thumb lands entirely on metal. 36 mm along the thumb axis gives the user latitude in where they plant it. |
| Pad long axis | Aligned with the thumb, that is, parallel to the device's long edge | The thumb pulp is elongated. Aligning the pad to it maximises contact for a given area, which is exactly what AliveCor's instructions describe. |
| Pad gap, inner edge to inner edge | **20 mm minimum, 25 mm nominal** | Creepage (section 4.2), plus it forces the two thumbs apart so the hands cannot bridge the pads. |
| Pad centre-to-centre | **50 mm nominal** | 25 + 25 = pad half-widths plus a 25 mm gap. Comfortable for a relaxed two-handed grip with the device held at chest height. |
| Pad recess | Pads sit **0.3 to 0.5 mm proud** of the surrounding plastic | A flush or recessed pad makes the user hunt for it. Proud pads guarantee contact and give tactile feedback about where to press. |
| Pad thickness | 1.0 to 1.5 mm stainless | Thin enough to press-fit into a shallow pocket, thick enough not to dish under thumb pressure. |
| Pad material | **304 or 316 stainless**, bead-blasted or brushed, no coating | The datasheet specifies stainless for hands measurement. Do not use plated brass; the plating wears through and you get a galvanic junction with a drifting half-cell potential, which is the exact thing the 0.5 Hz high-pass is fighting. |
| Body edge fillet | 3 mm | Comfort in a sustained grip. |
| Grip relief | Concave scallop 1.5 mm deep along both long edges where the fingers wrap | Locates the hands repeatably, which improves measurement-to-measurement consistency of contact area. |
| **RL pad** | **20 x 30 mm = 6.0 cm², on the underside, centred under the grip-relief scallop on one long edge** | The third, driven electrode the default topology requires (section 2). It is not a measurement electrode, so it does not have to match RA/LA in area or finish; it only has to make reliable skin contact somewhere a hand already touches. Putting it on the underside under the fingers means the user does not have to be told about it. **[ESTIMATE]** on every number here. |
| RL pad isolation | Same creepage rule as the pair: **20 mm minimum** of unbroken insulating surface to either measurement pad, on the outside face and internally | RL sits at the RLD output. A leakage path from RL to either input injects the drive signal into the measurement (section 4.2). |

I am not naming specific stainless disc part numbers because I could not verify current availability
or dimensions from a supplier in this session. Specify the geometry above and buy any 304/316 sheet
or laser-cut blank that matches, or cut them from stainless shim stock.

### 4.4 Board mounting

Verified board data, collected in one place:

| Board | Outline (mm) | Hole pattern (mm) | Hole dia (mm) | Screw |
|---|---|---|---|---|
| SparkFun AD8232 SEN-12650 | 35.56 x 27.94 | 30.48 x 22.86, 2.54 mm inset | 3.302 | M3 or #4-40 |
| ESP32-S3-DevKitC-1 v1.1 | 62.74 x 25.40 | none | n/a | edge clamp only |
| Pi Zero 2 W | 65 x 30 | 58 x 23, 3.5 mm inset all round | see note | M2.5 |
| Pi 5 | 85 x 56 | 58 x 49, 3.5 mm from three edges and 23.5 mm from the USB/Ethernet end | see note, ø2.7 / ø3 callouts | M2.5 |

Note on Pi hole diameter: verify against a physical board. See section 2. Note on the Pi 5 inset:
it is **not** 3.5 mm all round. 85 - 58 = 27, not 7. Section 2 shows the derivation.

Standoffs and bosses, all **[ESTIMATE]** based on standard practice:

- **Boss height under a board with through-hole headers: 4.0 mm minimum.** Clipped header tails
  routinely stand 2.5 to 3 mm proud of the solder side, and you need clearance plus a little slack.
  The SparkFun AD8232 has two through-hole headers, so it needs the 4 mm.
- **Boss height under an all-SMD board: 2.5 mm.**
- **Boss outside diameter: hole diameter + 3 mm.** So 6.3 mm OD for the AD8232's 3.302 mm holes
  (3.302 + 3 = 6.302) and 5.7 mm OD for the Pi's ø2.7 (2.7 + 3 = 5.7). The Pi's boss then fits
  inside the 6 mm keepout circle on the Raspberry Pi drawing; the AD8232's does not need to,
  since that keepout is a Raspberry Pi callout. If you round these up for tidiness, round the
  boss, not the rule, and check the keepout again afterwards.
- **Fastening.** Two good options.
  - *Self-tapping screws into printed bosses*: pilot hole = screw major diameter minus 0.4 mm.
    M3 self-tapper into a 2.6 mm pilot. M2.5 into a 2.1 mm pilot. Good for three or four
    assembly cycles, then the plastic gives up.
  - *Brass heat-set inserts*: better if you expect to open the thing repeatedly during development,
    which you will. M3 insert needs a 4.0 mm boss hole, M2.5 needs 3.4 mm; confirm against your
    specific insert's datasheet, they vary. Boss OD should be at least 2x the insert OD.
    Given the iteration ahead of you, use inserts.
- **The ESP32-S3-DevKitC-1 has no holes**, so retain it in a slot: two opposing rails, slot width
  = PCB thickness + 0.3 mm (so 1.9 mm for a 1.6 mm board), slot depth 2 mm, engaging the two long
  edges. Add a printed rib on the lid that presses on a component-free region of the board so it
  cannot rattle out. Leave the antenna end of the board overhanging the rails entirely.

**Antenna keepout.** Do not place any boss, rib, screw, or metal within the PCB antenna's footprint
or directly below it. On the ESP32-S3-DevKitC-1 the antenna is the `MINI-ANT-TYPEB` region at the
end of the board opposite the USB connectors, per Espressif's dimension drawing **[VERIFIED]**.
Keep the enclosure wall thin (1.2 mm) and unfilleted over the antenna, and keep the LiPo cell and
the stainless pads out from under it.

### 4.5 Internal layout and the noise floor

Suggested arrangement along the device's long axis, **[ESTIMATE]** but grounded in the datasheet
facts in section 4.1:

```
[ thumb pad L = LA ]         [ 20-25 mm insulating gap ]         [ thumb pad R = RA ]
      |                                                                     |
      +------- twisted pair, matched length, symmetric about centreline ----+
                                     |
   ==================================|==================================
   |  AD8232 breakout   |   MCU + radio + display   |   LiPo + charger  |
   |  (analog end)      |   (digital mid)           |   (power end)     |
   ==================================================================
        <----------- 25 mm min ----------><--------- 15 mm min -------->
                    |
            single wire, NOT in the pair
                    |
           [ RL pad, underside, under the finger scallop ]
```

- **AD8232 at the analog end**, centred between the two pads, so both electrode wires are the same
  length. This is the single most important placement decision.
- **RL wire routed on its own**, from the breakout's `RL` connection to the underside pad, not
  bundled into the RA/LA twisted pair **[ESTIMATE]**. RLD is a driven low-impedance output; running
  it alongside the pair couples it asymmetrically into two 5 GΩ nodes, which is the balance that
  CMRR depends on. Cross it at 90 degrees if it has to cross.
- **MCU and radio at least 25 mm from the AD8232 body and from any part of the electrode wiring**
  **[ESTIMATE]**. The AD8232 draws 170 µA typical **[VERIFIED]**; a Wi-Fi transmit burst draws
  current three orders of magnitude larger, in packets, and that current step lands on the supply
  rail and on the ground return. PSRR of 76 dB min **[VERIFIED]** is good but it is measured at DC,
  not at packet repetition rates.
- **Battery and any switching regulator or charger IC at the far end**, at least 15 mm from the
  AD8232 and never directly under the electrode wiring **[ESTIMATE]**. Switchers put a
  high-dv/dt node in the box; the AD8232's inputs are 5 GΩ ∥ 15 pF. Physical distance is the cheapest
  attenuator you have.
- **Power the AD8232 from its own LDO**, not from the same node that feeds the radio, and put the
  datasheet's 0.1 µF decoupling cap physically adjacent to the supply pin with 1 µF further away
  **[VERIFIED]** as the datasheet's own recommendation. The datasheet names the ADP150 as a suitable
  low-noise LDO.
- **Provide a mounting feature for a ground plane or a foil shield** between the analog third and the
  digital two-thirds: a 0.5 mm slot in both side walls that a piece of copper or tinned steel shim
  can slide into. The datasheet says a ground plane "significantly improves the noise rejection of the
  system" **[VERIFIED]**. Tie the shim to system ground at exactly one point, near the AD8232's GND
  pin, and route the electrode pair through a notch in the shim rather than around it.
- **If you use the SparkFun board's 3.5 mm TRS jack** rather than soldering directly, note that the
  jack sits on the 27.94 mm edge, centred at x = 10.541 mm, and overhangs the board outline
  **[VERIFIED]**. You will need a cutout or an internal pocket for it even if you never plug anything in.

### 4.6 Cable strain relief

Applies to the USB cable, and to the electrode wiring if you use an external cable rather than
integrated pads. All **[ESTIMATE]**.

- **Never let a solder joint be the mechanical anchor.** Every wire entering the enclosure must be
  mechanically captured before it reaches a joint.
- **Serpentine channel.** The most reliable printed strain relief is a channel with two 180 degree
  bends: channel width = wire OD + 0.2 mm, bend radius = 3x wire OD, at least 25 mm of captured
  length. Friction plus the bends carry the load; nothing reaches the solder joint.
- **Alternative: clamp block.** A 10 x 8 mm printed block with a semicircular groove (radius =
  wire OD / 2 minus 0.15 mm, so it grips) held by one M2 screw. Easier to model, needs a fastener.
- **Alternative: zip-tie post.** Two 2.5 x 1.5 mm slots on either side of the cable path, 4 mm apart.
  Costs nothing to model, works, looks less finished.
- **Entry geometry.** Where the cable exits the shell, the hole must have a 2 mm fillet or a printed
  conical flare on the outside face, never a sharp edge. The cable's failure mode is fatigue at the
  point where the bend radius is smallest.
- **Pull test target: 50 N** applied to the cable for 30 s with no movement at the internal joint and
  no visible strain on the wire insulation. That is roughly the force of a firm yank and it is well
  above anything the device sees in normal use.
- **Electrode wiring specifically:** capture both wires of the RA/LA pair in the *same* channel so
  their routing stays matched. Do not strain-relieve them independently. Give the RL wire its own
  channel, for the same reason it gets its own route in section 4.5.

### 4.7 Printing

All **[ESTIMATE]**, standard FDM practice. Validate the fit numbers with a test coupon before
printing a full shell.

**Material.** **PETG** is the pick. Tough, not brittle, glass transition around 80 C so it survives a
hot car, prints without an enclosure, and it is non-conductive. **ASA** if you want UV stability and
a better surface finish and you have an enclosed printer. **PLA** only for the first dimensional
mock-up; it creeps under the constant pressure of a press-fit pad and it softens at temperatures a
pocket or a car can reach. **Do not use any carbon-fibre-filled or conductive filament** for the
reason in section 4.2.

If you print on resin instead, note that many resins are brittle at 2 mm wall thickness and that
uncured resin is a skin irritant. For a device pressed against skin, thermoplastic is the safer call.

**Walls and layers.**

| Parameter | Value |
|---|---|
| Nozzle | 0.4 mm |
| Layer height | 0.2 mm body, 0.12 mm for the pad-face part if you want a clean top surface |
| Wall thickness, general shell | 2.0 mm (5 perimeters) |
| Wall thickness, around pad pockets | 3.0 mm |
| Wall thickness, over the antenna | 1.2 mm, no fillets, no infill |
| Perimeters | 3 minimum, 5 for the shell |
| Top/bottom layers | 5 |
| Infill | 20 to 25 % gyroid; the shell's stiffness comes from the perimeters, not the infill |

**Press-fit clearance for the stainless pads.** FDM holes and pockets print undersize relative to
the model because of extrusion width compensation and elephant's foot, so a nominal-to-nominal pocket
is already an interference fit. Starting points, on the pocket dimension relative to the pad:

| Fit | Pocket relative to pad |
|---|---|
| Press fit, no adhesive | **-0.05 to -0.10 mm** (pocket smaller than the pad) |
| Slip fit with cyanoacrylate or epoxy | **+0.15 to +0.25 mm** |
| Slip fit with a foam gasket behind the pad | **+0.30 mm** |

**Print a test coupon first.** A 40 x 15 x 4 mm bar with five pockets stepping the clearance from
-0.15 to +0.15 in 0.05 mm increments, printed in the same material, on the same printer, at the same
layer height and in the same orientation as the real part. Press a real pad into each. Pick the
tightest one that seats fully without cracking the wall. This takes fifteen minutes and it saves you
three failed shells. Repeat it whenever you change filament brand.

Design the pad pocket with a **0.3 mm chamfer on the lead-in edge** so the pad self-centres, and add
**two 1.5 mm wire-exit notches** in the pocket floor so the solder tab and wire have somewhere to go
without lifting the pad.

Also add a **relief slot or a 0.5 mm boss** under each pad pocket so you can push a pad back out with
a punch when you inevitably want to change something.

**Supports.** Design so you need none.

- Orient the shell so the **pad face is on the build plate**. That gives the flattest, best-finished,
  most dimensionally accurate face, which is exactly the face that has to seat two metal pads
  coplanar with each other.
- Chamfer every downward-facing overhang at 45 degrees or less. That includes the underside of every
  boss fillet and every internal rib.
- Port cutouts on vertical walls print as bridges. Bridges up to about 10 mm span fine; a USB-C
  cutout is roughly 9 x 3.5 mm, so it bridges. Add a 45 degree chamfer to the top edge of the cutout
  if you want it cleaner.
- If the geometry genuinely needs support somewhere, that is a signal to split the part. A two-piece
  shell with a lip joint prints better and assembles better than a one-piece shell with supports
  inside it.

**Lid joint.** A 1.5 mm lip, 1.0 mm tall, with 0.15 mm clearance per side, plus four M2.5 heat-set
inserts. Avoid snap fits for the first few revisions; you will be opening this constantly.

### 4.8 Parameterize these in OnShape

Drive the whole model from a single variable studio. These eight are the ones you will actually
change, in the order you will change them:

| # | Variable | Start value | Why it changes |
|---|---|---|---|
| 0 | `RL_W`, `RL_L` | 20, 30 mm | The driven third pad. Zero it out only if you have actually done the ac-mode board rework; on a stock board the device does not work without it. Make it a variable rather than fixed geometry, because where a finger lands is the thing you will iterate on. |
| 1 | `PAD_W` | 25 mm | Thumb coverage. You will test this on real hands and it will move. |
| 2 | `PAD_L` | 36 mm | Pad area, and therefore contact impedance. Trades against body length. |
| 3 | `PAD_GAP` | 25 mm | Creepage and grip comfort. The one number that trades signal integrity against ergonomics, so expect to sweep it. |
| 4 | `PAD_FIT` | -0.08 mm | Press-fit clearance. Drives every pad pocket dimension. Changes with filament brand and printer. Never hard-code a pocket size. |
| 5 | `WALL` | 2.0 mm | Global shell thickness. Drives internal cavity from external envelope. |
| 6 | `BOSS_H` | 4.0 mm | Standoff height under the AD8232. Changes the moment you swap the AD8232 breakout for a different board or trim the header tails. |
| 7 | `BODY_L`, `BODY_W`, `BODY_T` | 110, 55, 18 mm | Overall envelope. Everything else should be positioned relative to these, not to absolute coordinates. |

Optional ninth if you plan to try both a Pi and an ESP32: `PCB_HOLE_X` / `PCB_HOLE_Y` as a pair
driving the boss pattern, so you can flip between 30.48 x 22.86 (AD8232), 58 x 23 (Pi Zero 2 W) and
58 x 49 (Pi 5) by changing two numbers. Pair them with a `PCB_HOLE_INSET_X` / `PCB_HOLE_INSET_Y`,
because the pattern is not centred on every board: the Pi 5's holes sit 3.5 mm from three edges and
23.5 mm from the fourth (section 2). Positioning the boss pattern by "centre it on the board" is
exactly the shortcut that puts the Pi 5 bosses 20 mm out.

Two modelling habits that make the sweep cheap:

- Sketch the pad pockets on a construction plane offset from the outer face by `PAD_PROUD`, and
  derive the pocket size from `PAD_W - PAD_FIT` and `PAD_L - PAD_FIT`. Then a fit change is one edit.
- Keep the board bosses in their own part studio, driven by `PCB_HOLE_X`/`PCB_HOLE_Y`/`BOSS_H`, and
  derive it into the shell. Swapping boards then does not touch the shell geometry.

---

## 5. What I could not verify

Stated plainly so you do not treat these as checked.

1. **GrabCAD, Thingiverse and Cults3D file lists.** These sites return 403 to scripted requests. I
   confirmed the specific model pages exist and return 200 to a browser user agent, but I could not
   read them, so **I do not know what formats those specific models are offered in** and I have not
   validated their dimensional accuracy. Every claim about "a Fusion 360 model of the AD8232 exists
   on GrabCAD" comes from search-result descriptions, not from the page itself.
2. **`componentsearchengine.com` returned HTTP 403** to my request. I could not read their terms and
   have not confirmed the registration requirement or the formats offered.
3. **SnapMagic account requirement.** Their FAQ states the basic footprint and symbol library is free
   but does not say whether downloading requires an account. I did not attempt a download.
4. **JST's own 3D data flow.** Both `jst.com` and `jst-mfg.com` load, and search results describe a
   "3D Data" download on each product page, but I did not walk that flow to a downloaded file and
   cannot confirm whether it requires registration.
5. **Raspberry Pi mounting hole diameter.** The Pi 5 drawing shows both a `ø2.7` and a `ø3` callout
   on through-features and I could not unambiguously assign each to a specific hole at the resolution
   I could read. The Zero 2 W drawing shows the 3.5 mm insets and the 23 mm vertical spacing but I
   could not read a hole-diameter callout on it at all. Measure a physical board.
6. **Espressif's "Reference design (ZIP)" link is broken.** It returns 200 but serves HTML rather
   than a zip. The dimension PDF, DXF, schematic PDF and PCB PDF all download correctly.
7. **Whether AliveCor's "9 cm² Electrode" is per pad or total.** Their labeling document does not say.
   I used it as an upper bound.
8. **Stainless pad part numbers, suppliers, and prices.** I did not verify any specific supplier's
   stock or dimensions, so I have named none. Specify the geometry and source it yourself.
9. **All numbers tagged [ESTIMATE].** Wall thicknesses, boss heights, clearances, creepage distance,
   separation distances, pull-test target and the overall envelope are engineering judgement, not
   measured or cited values. The press-fit clearance in particular is printer-specific and the test
   coupon in section 4.7 is not optional.
10. **The generic purple AD8232 module's dimensions.** I have no verified outline for it. The
    SparkFun numbers in this document apply to SEN-12650 only. Its `AC/DC` strapping is likewise
    unverified, so the three-electrode conclusion in section 2 is a SEN-12650 statement, not a
    statement about every AD8232 breakout.
11. **Where the RL pad should actually go, and how big it needs to be.** That the default topology
    needs a third driven electrode is **[VERIFIED]** from the datasheet and the SparkFun netlist.
    The 20 x 30 mm underside pad in section 4.3 is **[ESTIMATE]** in every dimension: no
    literature was consulted for the minimum area of a driven electrode, and nobody has held the
    device. Expect this to be the first thing that moves after the first grip test.
12. **The 23.5 mm Pi 5 hole inset was derived, not read off a callout.** The drawing prints 85,
    56, 58, 49 and a single 3.5. The 23.5 comes from 85 - 58 - 3.5 and is corroborated by the
    drawing's vector geometry (section 2). Anyone committing bosses to a print should still
    measure a physical board, which is the same advice as item 5.
