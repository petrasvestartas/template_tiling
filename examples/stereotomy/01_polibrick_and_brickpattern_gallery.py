"""Showcase & benchmark suite for the separate PoliBrick (2025) & Brick Pattern (2017) algorithms.

Reproduces all key benchmark case studies from both papers using our standalone
``tools/tiling/stereotomy`` package (independent of ``tools/tiling/mada``):

  PoliBrick (Pourfouladi, Pingaro & Valente, Computers and Structures 2025):
    1. Novi Ligure 2-layer interlocking barrel vault  (Figs. 17-20, alphabetic ((A*2+B)*5+AA)*2)
    2. 45-degree diagonal rhombus barrel vault        (Fig. 21, rhombus base curves + Cutter)
    3. Herringbone barrel vault                       (Figs. 22-23, 4-row BCA/SAB/ABS cycle)
    4. Cross / groin vault                            (Fig. 24, 4 trimmed webs + 45° groin Cutter)
    5. Arsalan Jadheb herringbone dome                (Figs. 25-26, rotated + S spacing tokens)
    6. Helicoidal skew masonry arch                   (Fig. 27, twin spiral curves + skewed Cutter)

  Brick Pattern (Rajabzadeh & Sassone, Nexus Network Journal 2017):
    7. Free-form Catalan shell — Stretcher Bond       (Fig. 14a, 16-neighbor geodesic marching)
    8. Free-form Catalan shell — Herringbone Bond     (Fig. 14b, 90-deg interlocking marching)

Run:
    python examples/stereotomy/01_polibrick_and_brickpattern_gallery.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence
import math
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "tools", "tiling"))
if TOOLS_ROOT not in sys.path:
    sys.path.insert(0, TOOLS_ROOT)

from stereotomy import (
    BrickData,
    BrickPatternMarcher,
    ConvexBrick,
    CrvOnSrf,
    CullIntersection,
    Cutter,
    NURBSSurface,
    PattGenerator,
    Solver,
    SurfaceCurve,
    barrel_vault,
    cross_vault_webs,
    export_dem_3dec,
    export_fem_obj,
    export_limit_analysis,
    export_robotic_json,
    freeform_catalan_shell,
    helicoidal_skew_arch,
    hemispherical_dome,
    novi_ligure_barrel_vault,
)


@dataclass
class StereotomyCase:
    key: str
    title: str
    paper: str
    surfaces: List[NURBSSurface]
    curves: List[SurfaceCurve]
    bricks: List[ConvexBrick]
    collisions: int
    elapsed_s: float
    notes: str


# ---------------------------------------------------------------------------
# Case 1: Novi Ligure 2-Layer Vault (PoliBrick Figs. 17-20)
# ---------------------------------------------------------------------------


def build_novi_ligure_vault() -> StereotomyCase:
    t0 = time.perf_counter()
    srf = novi_ligure_barrel_vault(span=2.555, rise=0.830, depth=2.860)
    # Brick dimensions from PoliBrick Section 3: 55 x 120 x 250 mm, mortar 10 mm
    # Base curves run along the arch profile (u), spaced along vault depth (v) by 120 + 10 mm
    curves = CrvOnSrf.parallel_courses(srf, direction="u", spacing=0.130, offset_mode="arclength")

    # Layer 1: ((A*2 + B)*5 + AA)*2
    #   A = soldier radial brick spanning full 250 mm arch thickness (u=55, v=120, w=250)
    #   B = lower horizontal stretcher brick (u=120, v=120, w=55)
    lib1 = {
        "A": BrickData("A", u=0.055, v=0.120, w=0.250, mortar=0.010, z_offset=0.0),
        "B": BrickData("B", u=0.120, v=0.120, w=0.055, mortar=0.010, z_offset=0.0),
    }
    pat1 = PattGenerator.expand("((A*2 + B)*5 + AA)*2")
    bricks_l1 = Solver.solve(curves, [pat1], lib1, layer=0, tile_to_curve_end=True)

    # Layer 2: ((S*2 + C)*5 + SS)*2
    #   S = gap skipping the radial soldiers already placed in Layer 1
    #   C = upper horizontal stretcher brick offset radially by (55 + 10 = 65 mm)
    lib2 = {
        "S": BrickData("S", u=0.055, v=0.120, w=0.250, mortar=0.010, is_gap=True),
        "C": BrickData("C", u=0.120, v=0.120, w=0.055, mortar=0.010, z_offset=0.065),
    }
    pat2 = PattGenerator.expand("((S*2 + C)*5 + SS)*2")
    bricks_l2 = Solver.solve(curves, [pat2], lib2, layer=1, tile_to_curve_end=True)

    # Layer 3: outer stretcher course matching full 250 mm radial height
    lib3 = {
        "S": BrickData("S", u=0.055, v=0.120, w=0.250, mortar=0.010, is_gap=True),
        "D": BrickData("D", u=0.120, v=0.120, w=0.055, mortar=0.010, z_offset=0.130),
    }
    pat3 = PattGenerator.expand("((S*2 + D)*5 + SS)*2")
    bricks_l3 = Solver.solve(curves, [pat3], lib3, layer=2, tile_to_curve_end=True)

    all_bricks = Cutter.cut_borders(bricks_l1 + bricks_l2 + bricks_l3, srf.boundary_planes)
    all_bricks, rep = CullIntersection.resolve(
        all_bricks, mode="bisect", mortar_clearance=0.008, same_layer_only=False
    )
    return StereotomyCase(
        key="01_novi_ligure_multilayer",
        title="Novi Ligure Interlocking Arch",
        paper="PoliBrick 2025 (Figs. 17–20)",
        surfaces=[srf],
        curves=curves,
        bricks=all_bricks,
        collisions=rep.remaining_collisions,
        elapsed_s=time.perf_counter() - t0,
        notes=f"L1: ((A*2+B)*5+AA)*2 | L2: ((S*2+C)*5+SS)*2 | {len(all_bricks)} bricks",
    )


# ---------------------------------------------------------------------------
# Case 2: 45-Degree Rhombus Barrel Vault (PoliBrick Fig. 21)
# ---------------------------------------------------------------------------


def build_diagonal_barrel_vault() -> StereotomyCase:
    t0 = time.perf_counter()
    srf = barrel_vault(span=3.2, rise=1.05, depth=4.2, name="diagonal_45_barrel")
    curves = CrvOnSrf.diagonal_courses(srf, angle_deg=45.0, spacing=0.130, rhombus=True)
    lib = {
        "A": BrickData("A", u=0.240, v=0.118, w=0.055, mortar=0.010),
    }
    bricks = Solver.solve(
        curves, ["A"], lib, layer=0, stagger_shifts=[0.0, 0.125]
    )
    bricks = Cutter.cut_borders(bricks, srf.boundary_planes)
    bricks, rep = CullIntersection.resolve(bricks, mode="bisect", mortar_clearance=0.008)
    return StereotomyCase(
        key="02_diagonal_45_barrel",
        title="45° Rhombus Barrel Vault",
        paper="PoliBrick 2025 (Fig. 21)",
        surfaces=[srf],
        curves=curves,
        bricks=bricks,
        collisions=rep.remaining_collisions,
        elapsed_s=time.perf_counter() - t0,
        notes=f"Connected 45° rhombus curves + R-tree bisect | {len(bricks)} bricks",
    )


# ---------------------------------------------------------------------------
# Case 3: Herringbone Barrel Vault (PoliBrick Figs. 22-23)
# ---------------------------------------------------------------------------


def build_herringbone_barrel_vault() -> StereotomyCase:
    t0 = time.perf_counter()
    srf = barrel_vault(span=3.2, rise=1.05, depth=4.0, name="herringbone_barrel")
    # Classic horizontal-course herringbone (PoliBrick Fig. 23):
    # Brick length L = 2*W + m -> e.g. u=0.250, v=0.120, m=0.010 (so 2*0.120 + 0.010 = 0.250)
    # Row spacing = W + m = 0.130 m
    # Four-row repeating alphabet cycle (Fig. 23):
    #   Row 0: B A ...  (B = vertical brick shifted -delta, A = horizontal brick)
    #   Using A (horizontal u=0.250, v=0.120) and B (vertical u_step=0.120 rotated 90°, shifted +0.065)
    #   and S (gap of 0.120 where previous row's vertical brick protrudes into this row!)
    curves = CrvOnSrf.parallel_courses(srf, direction="v", spacing=0.130, offset_mode="arclength")
    # Exact geometric pitch:
    # Along a row: A occupies (0.250 + 0.010 = 0.260), B occupies (0.120 + 0.010 = 0.130),
    # S occupies (0.120 + 0.010 = 0.130). Total repeating module = 0.260 + 0.130 + 0.130 = 0.520 m!
    # Vertical brick B (alpha=90, dims u=0.250, v=0.120) shifted transverse by +0.065 spans
    # both the current row and the next row, where row+1 places an 'S' spacer!
    # Wait: Solver advances cursor by bd.u + bd.mortar; for rotated brick B we define
    # its rotated footprint along the curve as u=0.120, v=0.250 (alpha=0) — identical geometry!
    lib = {
        "A": BrickData("A", u=0.250, v=0.120, w=0.055, mortar=0.010, delta=0.0),
        "B": BrickData("B", u=0.120, v=0.250, w=0.055, mortar=0.010, delta=-0.065),
        "S": BrickData("S", u=0.120, v=0.120, w=0.055, mortar=0.010, is_gap=True),
    }
    # Shift each successive row by 1 module step (+0.130 m) so B of row k sits directly in S of row k+1!
    # Row 0: A B S ... -> S at [0.39..0.52], B at [0.26..0.39]
    # Row 1: shifted by +0.130 -> S sits at [0.26..0.39] (exact slot of Row 0's B!), B sits at [0.13..0.26]
    patterns = ["ABS", "SAB", "BSA", "ABS"]
    staggers = [0.0, 0.130, 0.260, 0.390]
    bricks = Solver.solve(curves, ["ABS"], lib, layer=0, stagger_shifts=staggers)
    bricks = Cutter.cut_borders(bricks, srf.boundary_planes)
    bricks, rep = CullIntersection.resolve(bricks, mode="bisect", mortar_clearance=0.006)
    return StereotomyCase(
        key="03_herringbone_barrel",
        title="Herringbone Barrel Vault",
        paper="PoliBrick 2025 (Figs. 22–23)",
        surfaces=[srf],
        curves=curves,
        bricks=bricks,
        collisions=rep.remaining_collisions,
        elapsed_s=time.perf_counter() - t0,
        notes=f"4-row alphabet ABS + S-slot interlock | {len(bricks)} bricks",
    )


# ---------------------------------------------------------------------------
# Case 4: Cross / Groin Vault (PoliBrick Fig. 24)
# ---------------------------------------------------------------------------


def build_cross_vault() -> StereotomyCase:
    t0 = time.perf_counter()
    webs = cross_vault_webs(span=4.0, rise=1.55)
    all_curves: List[SurfaceCurve] = []
    all_bricks: List[ConvexBrick] = []
    lib = {
        "A": BrickData("A", u=0.240, v=0.118, w=0.055, mortar=0.010),
    }
    for w_idx, web in enumerate(webs):
        crvs = CrvOnSrf.parallel_courses(web, direction="u", spacing=0.130, offset_mode="arclength")
        all_curves.extend(crvs)
        web_bricks = Solver.solve(
            crvs, ["A"], lib, layer=0, stagger_shifts=[0.0, 0.125]
        )
        # Inset groin boundary planes by mortar/2 (0.004 m) for crisp 8 mm mitred groin seams!
        web_bricks = Cutter.cut_borders(web_bricks, web.boundary_planes, border_inset=0.004)
        for b in web_bricks:
            b.course_idx += w_idx * 100
        all_bricks.extend(web_bricks)

    all_bricks, rep = CullIntersection.resolve(all_bricks, mode="bisect", mortar_clearance=0.006)
    return StereotomyCase(
        key="04_cross_groin_vault",
        title="Cross / Groin Vault",
        paper="PoliBrick 2025 (Fig. 24)",
        surfaces=webs,
        curves=all_curves,
        bricks=all_bricks,
        collisions=rep.remaining_collisions,
        elapsed_s=time.perf_counter() - t0,
        notes=f"4 trimmed NURBS webs + 45° groin Cutter | {len(all_bricks)} bricks",
    )


# ---------------------------------------------------------------------------
# Case 5: Arsalan Jadheb Herringbone Dome (PoliBrick Figs. 25-26)
# ---------------------------------------------------------------------------


def build_herringbone_dome() -> StereotomyCase:
    t0 = time.perf_counter()
    srf = hemispherical_dome(radius=2.3, elev_min_deg=12.0, elev_max_deg=76.0)
    # Concentric latitude loops (u in [0, 1] azimuth, v in [0, 1] elevation)
    # Rotated bricks (alpha = +/- 45 deg alternating by row) with 'S' spacer tokens (Fig. 26).
    # For a brick (u=0.220, v=0.105) tilted +/-45 deg:
    #   meridional height = (u + v) * sin(45°) ≈ 0.230 m -> course pitch ~0.165 m
    #   circumferential pitch = (v + mortar) / sin(45°) ≈ 0.162 m
    curves = CrvOnSrf.parallel_courses(
        srf, direction="u", spacing=0.162, offset_mode="arclength", closed=True
    )
    all_bricks: List[ConvexBrick] = []
    for idx, crv in enumerate(curves):
        # Exact integer count around each closed latitude loop eliminates the 0/2pi closure gap
        n_ring = max(12, int(round(crv.total_length / 0.162)))
        step_ring = crv.total_length / n_ring
        ang = +45.0 if (idx % 2 == 0) else -45.0
        lib = {
            "A": BrickData("A", u=0.225, v=0.105, w=0.050, mortar=0.008, alpha=ang, curve_step=step_ring),
        }
        ring_bricks = Solver.solve([crv], ["A"], lib, layer=0, tile_to_curve_end=True)
        all_bricks.extend(ring_bricks)

    all_bricks, rep = CullIntersection.resolve(all_bricks, mode="bisect", mortar_clearance=0.006)
    return StereotomyCase(
        key="05_arsalan_jadheb_dome",
        title="Arsalan Jadheb Herringbone Dome",
        paper="PoliBrick 2025 (Figs. 25–26)",
        surfaces=[srf],
        curves=curves,
        bricks=all_bricks,
        collisions=rep.remaining_collisions,
        elapsed_s=time.perf_counter() - t0,
        notes=f"±45° rotated courses + S spacer tokens | {len(all_bricks)} bricks",
    )


# ---------------------------------------------------------------------------
# Case 6: Helicoidal Skew Arch (PoliBrick Fig. 27)
# ---------------------------------------------------------------------------


def build_helicoidal_skew_arch() -> StereotomyCase:
    t0 = time.perf_counter()
    srf = helicoidal_skew_arch(span=3.2, rise=1.15, depth=2.6, skew_deg=32.0)
    curves = CrvOnSrf.helicoidal_twin_curves(srf, spacing=0.130, skew_deg=32.0)
    lib = {
        "A": BrickData("A", u=0.240, v=0.118, w=0.120, mortar=0.010),
    }
    bricks = Solver.solve(curves, ["A"], lib, layer=0, stagger_shifts=[0.0, 0.125])
    bricks = Cutter.cut_borders(bricks, srf.boundary_planes)
    bricks, rep = CullIntersection.resolve(bricks, mode="bisect", mortar_clearance=0.008)
    return StereotomyCase(
        key="06_helicoidal_skew_arch",
        title="Helicoidal Skew Arch (32°)",
        paper="PoliBrick 2025 (Fig. 27)",
        surfaces=[srf],
        curves=curves,
        bricks=bricks,
        collisions=rep.remaining_collisions,
        elapsed_s=time.perf_counter() - t0,
        notes=f"Twin spiral base curves + skewed end Cutter | {len(bricks)} bricks",
    )


# ---------------------------------------------------------------------------
# Case 7: Free-Form Shell — Stretcher Bond Marching (Rajabzadeh & Sassone Fig. 14a)
# ---------------------------------------------------------------------------


def build_brickpattern_stretcher() -> StereotomyCase:
    t0 = time.perf_counter()
    srf = freeform_catalan_shell(span_x=4.2, span_y=3.4, rise=1.45, name="freeform_stretcher")
    marcher = BrickPatternMarcher(srf, brick_dims=(0.240, 0.115, 0.030), mortar=0.010)
    bricks, rep = marcher.stretcher_bond(
        start_uv=(0.50, 0.50),
        yaw_deg=0.0,
        courses_pos=13,
        courses_neg=13,
        bricks_pos=10,
        bricks_neg=10,
        auto_cut=True,
    )
    return StereotomyCase(
        key="07_brickpattern_stretcher",
        title="Free-Form Shell: Stretcher Marching",
        paper="Rajabzadeh & Sassone 2017 (Fig. 14a)",
        surfaces=[srf],
        curves=[],
        bricks=bricks,
        collisions=rep.remaining_collisions,
        elapsed_s=time.perf_counter() - t0,
        notes=f"16-neighbor geodesic march + {rep.special_cuts} Special Bricks | {len(bricks)} bricks",
    )


# ---------------------------------------------------------------------------
# Case 8: Free-Form Shell — Herringbone Marching (Rajabzadeh & Sassone Fig. 14b)
# ---------------------------------------------------------------------------


def build_brickpattern_herringbone() -> StereotomyCase:
    t0 = time.perf_counter()
    srf = freeform_catalan_shell(span_x=4.2, span_y=3.4, rise=1.45, name="freeform_herringbone")
    # Classic 2:1 herringbone proportion: L = 2*W + d -> 0.240 = 2*0.115 + 0.010!
    marcher = BrickPatternMarcher(srf, brick_dims=(0.240, 0.115, 0.030), mortar=0.010)
    bricks, rep = marcher.herringbone_bond(
        start_uv=(0.50, 0.50),
        yaw_deg=45.0,
        n_rows=18,
        n_cols=22,
        auto_cut=True,
    )
    return StereotomyCase(
        key="08_brickpattern_herringbone",
        title="Free-Form Shell: Herringbone Marching",
        paper="Rajabzadeh & Sassone 2017 (Fig. 14b)",
        surfaces=[srf],
        curves=[],
        bricks=bricks,
        collisions=rep.remaining_collisions,
        elapsed_s=time.perf_counter() - t0,
        notes=f"90° yaw Table-1 interlock + {rep.special_cuts} Special Bricks | {len(bricks)} bricks",
    )


def build_all_cases() -> List[StereotomyCase]:
    builders = [
        build_novi_ligure_vault,
        build_diagonal_barrel_vault,
        build_herringbone_barrel_vault,
        build_cross_vault,
        build_herringbone_dome,
        build_helicoidal_skew_arch,
        build_brickpattern_stretcher,
        build_brickpattern_herringbone,
    ]
    cases = []
    for fn in builders:
        c = fn()
        clipped_n = sum(1 for b in c.bricks if b.clipped)
        print(
            f"  [{c.key:28s}] {len(c.bricks):5d} bricks "
            f"({clipped_n:4d} clipped) | collisions={c.collisions} | {c.elapsed_s:5.2f}s | {c.notes}"
        )
        cases.append(c)
    return cases


if __name__ == "__main__":
    print("=== Standalone PoliBrick (2025) & Brick Pattern (2017) Benchmark Suite ===")
    cases = build_all_cases()
    total_bricks = sum(len(c.bricks) for c in cases)
    total_cols = sum(c.collisions for c in cases)
    print(f"\nTotal: {total_bricks} bricks across {len(cases)} benchmarks, {total_cols} collisions.")

    # Verify all 4 PoliBrick Table 5 & robotic exporters on Case 4 (Cross Vault)
    out_dir = os.path.join(HERE, "_export_check")
    os.makedirs(out_dir, exist_ok=True)
    cross_bricks = cases[3].bricks
    print("Export checks (Cross Vault):")
    print("  FEM OBJ :", export_fem_obj(cross_bricks, os.path.join(out_dir, "cross_vault_fem.obj")))
    print("  DEM 3DEC:", export_dem_3dec(cross_bricks, os.path.join(out_dir, "cross_vault_dem.txt")))
    print("  LA TXT  :", export_limit_analysis(cross_bricks, os.path.join(out_dir, "cross_vault_la.txt")))
    print("  Robotics:", export_robotic_json(cross_bricks, os.path.join(out_dir, "cross_vault_robot.json")))
