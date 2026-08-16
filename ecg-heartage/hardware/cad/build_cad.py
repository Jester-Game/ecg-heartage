"""Parametric CAD for the ECG handheld. Generates STL for every part and both build options.

Every dimension here is either VERIFIED from a source file or marked as an estimate. The verified
ones were extracted by parsing the vendor files directly, not read off a web page:

  AD8232 (SparkFun SEN-12650)   35.56 x 27.94 mm board, four M3 standoffs at (2.54, 2.54),
                                (33.02, 2.54), (2.54, 25.40), (33.02, 25.40), drill 3.302 mm.
                                Parsed from AD8232_Heart_Rate_Monitor_v10.brd, layer 20 plus the
                                four STAND-OFF elements. Hole pattern 30.48 x 22.86, 2.54 inset.
  ESP32-S3-DevKitC-1 v1.1       62.74 x 25.40 mm, NO mounting holes. From the Espressif dimension
                                drawing. The absence of holes is a real constraint: it must be
                                edge-clamped.
  ESP32-C3 SuperMini            22.5 x 18 mm board, 24 x 18 bounding box because the USB-C shell
                                protrudes about 2 mm. Community-documented, not an official
                                Espressif drawing, so treat as good but not vendor-verified.

Thumb pad sizing comes from Boike et al. 2025 (n=162): male thumb girth 68 mm mean, which models
to about 24.4 mm breadth, and roughly 27 mm at +2 SD. So a pad that accepts essentially every
adult thumb wants to be 27 mm or wider. Commercial cross-check: KardiaMobile is 82 x 32 x 3.5 mm.

Run:  python3 build_cad.py            # both variants
      python3 build_cad.py --variant c3
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parent / "stl"

# ----------------------------------------------------------------- parameters
P = dict(
    # thumb pads, the numbers you will actually sweep on real hands
    PAD_W=30.0,        # across the body. 27 mm is the +2SD male thumb breadth, 30 gives margin
    PAD_L=35.0,        # along the body
    PAD_GAP=25.0,      # creepage between electrodes AND grip comfort. The key tradeoff.
    PAD_T=1.5,         # stainless pad thickness
    PAD_FIT=-0.08,     # press-fit interference. NEGATIVE = pocket smaller than pad.
    PAD_PROUD=0.4,     # how far the pad stands above the shell, so skin meets metal not plastic
    # shell
    WALL=2.0,
    FLOOR=2.0,
    BODY_H=18.0,
    CORNER_R=4.0,
    MARGIN=8.0,        # plastic around the pads
    # board mounting
    BOSS_H=4.0,        # clears clipped through-hole header tails on the AD8232
    BOSS_OD=6.3,       # hole dia 3.302 + 3
    BOSS_ID=2.6,       # tap for M3 self-tapping
    LID_T=2.0,
)

BOARDS = {
    "ad8232":  dict(L=35.56, W=27.94, T=1.6, holes=[(2.54, 2.54), (33.02, 2.54),
                                                    (2.54, 25.40), (33.02, 25.40)], hole_d=3.302),
    "esp32s3": dict(L=62.74, W=25.40, T=1.6, holes=[], hole_d=0.0),
    "esp32c3": dict(L=24.00, W=18.00, T=1.2, holes=[], hole_d=0.0),
}


def rounded_slab(L, W, H, r, segments=24):
    """A slab with vertical rounded corners, built as a swept polygon."""
    from shapely.geometry import box
    poly = box(0, 0, L, W).buffer(-r, resolution=segments).buffer(r, resolution=segments)
    return trimesh.creation.extrude_polygon(poly, H)


def board_model(kind: str) -> trimesh.Trimesh:
    """A board blank with its real outline and real mounting holes, for fit checking."""
    b = BOARDS[kind]
    m = trimesh.creation.box(extents=[b["L"], b["W"], b["T"]])
    m.apply_translation([b["L"] / 2, b["W"] / 2, b["T"] / 2])
    for (hx, hy) in b["holes"]:
        cyl = trimesh.creation.cylinder(radius=b["hole_d"] / 2, height=b["T"] * 4, sections=32)
        cyl.apply_translation([hx, hy, b["T"] / 2])
        m = m.difference(cyl)
    return m


def enclosure(variant: str, p=P):
    """Base + lid for one build option.

    Layout reasoning, which is the part worth reading:
      * The AD8232 sits on four M3 bosses on the floor. It is the only board with mounting holes,
        so it gets the rigid mount.
      * The MCU is edge-clamped in the lid. The DevKitC-1 has no mounting holes at all, so this is
        forced rather than chosen; the C3 gets the same treatment for consistency.
      * Stacking them puts vertical distance between the radio/regulator and the analog front end,
        which is free noise separation. The battery sits between as a spacer.
      * Electrode jack exits the short end, away from both.
    """
    mcu = "esp32s3" if variant == "s3" else "esp32c3"
    mb = BOARDS[mcu]

    inner_L = p["PAD_L"] * 2 + p["PAD_GAP"] + p["MARGIN"] * 2
    inner_W = p["PAD_W"] + p["MARGIN"] * 2
    # must still physically contain the boards
    inner_L = max(inner_L, BOARDS["ad8232"]["L"] + 12, mb["L"] + 12)
    inner_W = max(inner_W, BOARDS["ad8232"]["W"] + 10, mb["W"] + 10)
    L = inner_L + 2 * p["WALL"]
    W = inner_W + 2 * p["WALL"]
    H = p["BODY_H"]

    base = rounded_slab(L, W, H, p["CORNER_R"])
    cav = rounded_slab(inner_L, inner_W, H, max(p["CORNER_R"] - p["WALL"], 0.5))
    cav.apply_translation([p["WALL"], p["WALL"], p["FLOOR"]])
    base = base.difference(cav)

    # AD8232 bosses, centred in the cavity
    ax = p["WALL"] + (inner_L - BOARDS["ad8232"]["L"]) / 2
    ay = p["WALL"] + (inner_W - BOARDS["ad8232"]["W"]) / 2
    for (hx, hy) in BOARDS["ad8232"]["holes"]:
        boss = trimesh.creation.cylinder(radius=p["BOSS_OD"] / 2, height=p["BOSS_H"], sections=48)
        boss.apply_translation([ax + hx, ay + hy, p["FLOOR"] + p["BOSS_H"] / 2])
        hole = trimesh.creation.cylinder(radius=p["BOSS_ID"] / 2, height=p["BOSS_H"] * 3, sections=32)
        hole.apply_translation([ax + hx, ay + hy, p["FLOOR"] + p["BOSS_H"] / 2])
        base = base.union(boss).difference(hole)

    # 3.5 mm electrode jack exit on the short end
    jack = trimesh.creation.cylinder(radius=3.2, height=p["WALL"] * 6, sections=32)
    jack.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    jack.apply_translation([0, W / 2, p["FLOOR"] + 6])
    base = base.difference(jack)

    # ---- lid with the two thumb-pad pockets
    lid = rounded_slab(L, W, p["LID_T"], p["CORNER_R"])
    pw = p["PAD_W"] + p["PAD_FIT"]
    pl = p["PAD_L"] + p["PAD_FIT"]
    span = pl * 2 + p["PAD_GAP"]
    x0 = (L - span) / 2
    y0 = (W - pw) / 2
    pockets = []
    for i in range(2):
        x = x0 + i * (pl + p["PAD_GAP"])
        pk = trimesh.creation.box(extents=[pl, pw, p["PAD_T"] * 2])
        pk.apply_translation([x + pl / 2, y0 + pw / 2, p["LID_T"] - p["PAD_T"] + p["PAD_T"]])
        lid = lid.difference(pk)
        # wire pass-through under each pad
        wv = trimesh.creation.cylinder(radius=1.6, height=p["LID_T"] * 4, sections=24)
        wv.apply_translation([x + pl / 2, y0 + pw / 2, p["LID_T"] / 2])
        lid = lid.difference(wv)
        pockets.append((x, y0, pl, pw))

    # MCU edge-clamp rails in the lid: two ribs the PCB slides between
    rail_gap = mb["W"] + 0.3
    for side in (-1, 1):
        rail = trimesh.creation.box(extents=[mb["L"] + 2, 2.0, 3.0])
        rail.apply_translation([L / 2, W / 2 + side * (rail_gap / 2 + 1.0), -1.5])
        lid = lid.union(rail)

    return base, lid, dict(L=L, W=W, H=H, inner_L=inner_L, inner_W=inner_W,
                           mcu=mcu, pockets=pockets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["s3", "c3", "both"], default="both")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    for kind in BOARDS:
        m = board_model(kind)
        m.export(OUT / f"board_{kind}.stl")
        b = BOARDS[kind]
        print(f"  board_{kind}.stl        {b['L']:.2f} x {b['W']:.2f} x {b['T']:.1f} mm, "
              f"{len(b['holes'])} holes")

    variants = ["s3", "c3"] if args.variant == "both" else [args.variant]
    for v in variants:
        base, lid, info = enclosure(v)
        base.export(OUT / f"case_{v}_base.stl")
        lid.export(OUT / f"case_{v}_lid.stl")
        print(f"\n  VARIANT {v.upper()}  ({info['mcu']})")
        print(f"    outer   {info['L']:.1f} x {info['W']:.1f} x {info['H']:.1f} mm")
        print(f"    inner   {info['inner_L']:.1f} x {info['inner_W']:.1f} mm")
        print(f"    base    watertight={base.is_watertight}  vol={base.volume/1000:.1f} cm3")
        print(f"    lid     watertight={lid.is_watertight}  vol={lid.volume/1000:.1f} cm3")
        pla = (base.volume + lid.volume) / 1000 * 1.24 * 0.35   # cm3 -> g at 35% infill, PLA
        print(f"    est. print mass at 35% infill: {pla:.0f} g "
              f"(~${pla/1000*22.99:.2f} of filament)")


if __name__ == "__main__":
    main()
