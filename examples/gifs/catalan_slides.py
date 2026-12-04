"""Static slides of the Catalan tile vaulting deck, every border made the same way.

Each tiling is laid on its surface grown past the outline (``interpolating_surface`` of the preset sampled with a
margin, no boundary planes), so the courses run over the edge; then ``cut_at_outline`` cuts every brick that
crosses the outline exactly at it. Interior bricks are never cut, every piece at the border is kept.

Usage:
    xvfb-run -a python examples/gifs/catalan_slides.py --slide 16
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pickle
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling"))

import generate_parameter_gifs as G  # noqa: E402

# every tile in the one pale terracotta sampled from photos of Catalan tile vaults, whole or cut, in every layer,
# flat-shaded by one light (as slides 18, 19 and the MADA movie), every tile outlined; which tile is which stays in the code
G.RGB_A = G.RGB_B = G.RGB_CUT = G.RGB_MONO = (206, 150, 118)
MORTAR_RGB = (214, 214, 210)
LIGHT = np.array([-0.45, 0.35, 0.82]) / np.linalg.norm([-0.45, 0.35, 0.82])

WORK = G.WORK_DIR
FONT_DIR = os.environ.get("CATALAN_FONTS", "")
W, H = 3840, 2160
COLS = [(78, 1268), (1324, 2514), (2570, 3760)]


def font(size: int, bold: bool):
    from PIL import ImageFont

    name = "OpenSans-SemiBold.woff" if bold else "OpenSans-Regular.woff"
    path = os.path.join(FONT_DIR, name)
    if FONT_DIR and os.path.exists(path):
        return ImageFont.truetype(path, size)
    return G.load_font(size, bold)


# ============================================================================
# Flat tiles 240 x 115 x 25 mm, 10 mm joints (the size the C++ stereotomy family drew them at), laid past the outline and cut at it
# ============================================================================
L, WD, T, J = 0.240, 0.115, 0.025, 0.010


def meshes(solids: list[dict]):
    from compas.datastructures import Mesh

    return [Mesh.from_vertices_and_faces(s["vertices"], s["faces"]) for s in solids]


def groups_of(solids: list[dict], key=lambda s: s["course"] % 2, layer_rgb=None):
    whole_a = [s for s in solids if not s["cut"] and key(s) == 0]
    whole_b = [s for s in solids if not s["cut"] and key(s) == 1]
    cut_ = [s for s in solids if s["cut"]]
    return [(meshes(whole_a), G.RGB_A), (meshes(whole_b), G.RGB_B), (meshes(cut_), G.RGB_CUT)]


def grid(fn, x0, x1, y0, y1, n=361):
    from stereotomy.flat_tiles import GridSurface

    def f(u, v):
        x = x0 + (x1 - x0) * u
        y = y0 + (y1 - y0) * v
        return np.stack([x, y, fn(x, y)], axis=-1)

    return GridSurface.from_function(f, n, n)


def rect(hx, hy):
    from shapely.geometry import box

    return box(-hx, -hy, hx, hy)


def s16_hypar():
    from stereotomy.flat_tiles import ConformalChart, cut_at_outline, herringbone, lay

    # a herringbone runs both ways, so it needs a conformal chart: its joints open by up to 11 % where the hypar stretches
    srf = grid(lambda x, y: 0.75 + 0.20 * (x * x - y * y), -1.6, 1.6, -1.6, 1.6)
    chart = ConformalChart(srf, plan=rect(1.4 + L, 1.4 + L))
    tiles = lay(chart, herringbone(chart, L, WD, J), T)
    solids = cut_at_outline(tiles, rect(1.4, 1.4))
    return groups_of(solids, key=lambda s: 0 if s["kind"] == "A" else 1), len(solids), ([-1.45, -1.45, 0.3], [1.45, 1.45, 1.2]), -40.0, 38.0


def floor_plane(z: float = 0.0):
    return ((0.0, 0.0, z), (0.0, 0.0, -1.0))


def s16_sail():
    from stereotomy.flat_tiles import cut_at_outline

    solids = cut_at_outline(sail_tiles(), rect(1.6, 1.4), [floor_plane()])
    return groups_of(solids), len(solids), ([-1.65, -1.45, 0.0], [1.65, 1.45, 1.15]), -42.0, 34.0

def barrel_grid(span, rise, depth, along_axis=True, grow=0.35):
    from stereotomy.flat_tiles import GridSurface

    half = 0.5 * span
    r = (half * half + rise * rise) / (2.0 * rise)
    th_max = np.arcsin(half / r) + grow / r
    y_max = 0.5 * depth + grow

    def f(u, v):
        if along_axis:
            y, th = -y_max + 2 * y_max * u, -th_max + 2 * th_max * v
        else:
            th, y = -th_max + 2 * th_max * u, -y_max + 2 * y_max * v
        return np.stack([r * np.sin(th), y, rise - r + r * np.cos(th)], axis=-1)

    return GridSurface.from_function(f, 361, 361)


def s16_barrel():
    from stereotomy.flat_tiles import CourseChart, cut_at_outline, lay, running_bond

    chart = CourseChart(barrel_grid(2.555, 0.83, 2.86))
    tiles = lay(chart, running_bond(chart, L, WD, J), T)
    solids = cut_at_outline(tiles, rect(5.0, 1.43), [floor_plane()])
    return groups_of(solids), len(solids), ([-1.35, -1.5, 0.0], [1.35, 1.5, 0.9]), -32.0, 30.0


def s16_two_layers():
    from stereotomy.flat_tiles import CourseChart, cut_at_outline, lay, running_bond

    c1 = CourseChart(barrel_grid(2.555, 0.83, 2.86, along_axis=True))
    c2 = CourseChart(barrel_grid(2.555, 0.83, 2.86, along_axis=False))
    t1 = lay(c1, running_bond(c1, L, WD, J), T, layer=0)
    t2 = lay(c2, running_bond(c2, L, WD, J), T, layer=1, lift=T + J)
    s1 = cut_at_outline(t1, rect(5.0, 1.43), [floor_plane()])
    s2 = cut_at_outline(t2, rect(5.0, 1.43), [floor_plane()])
    # layer 2 stops 3 courses short of the front so the base wythe shows
    s2 = [s for s in s2 if np.mean([v[1] for v in s["vertices"]]) < 0.95]
    groups = [(meshes(s1), G.RGB_MONO)] + groups_of(s2)
    return groups, len(s1) + len(s2), ([-1.35, -1.5, 0.0], [1.35, 1.5, 0.9]), -32.0, 30.0


def s16_groin():
    from stereotomy.flat_tiles import ConformalChart, GridSurface, cut_solids, lay, running_bond

    a, rise = 1.8, 1.4
    r = (a * a + rise * rise) / (2.0 * rise)
    th_max = np.arcsin(a / r) + 0.25 / r
    solids = []
    for swap in (False, True):
        def f(u, v, swap=swap):
            x = -2.1 + 4.2 * u
            th = -th_max + 2 * th_max * v
            y, z = r * np.sin(th), rise - r + r * np.cos(th)
            return np.stack([y, x, z] if swap else [x, y, z], axis=-1)

        chart = ConformalChart(GridSurface.from_function(f, 361, 361), plan=rect(a + L, a + L))
        tiles = lay(chart, running_bond(chart, L, WD, J), T)
        # each web is the triangle between the two groins and its wall: three plumb planes clip a tile exactly,
        # the groin planes half a joint off the groin so the webs meet across a mortar joint
        g = 0.5 * J / np.sqrt(2.0)
        for sx in (1.0, -1.0):
            web = [((sx * g, -g, 0.0), (-sx, 1.0, 0.0)), ((sx * g, g, 0.0), (-sx, -1.0, 0.0)), ((sx * a, 0.0, 0.0), (sx, 0.0, 0.0))]
            if swap:
                web = [((o[1], o[0], o[2]), (n[1], n[0], n[2])) for o, n in web]
            for t in tiles:
                pieces, was_cut = cut_solids(t, None, web + [floor_plane()])
                solids += [dict(piece, kind=t.kind, course=t.course, layer=t.layer, cut=was_cut) for piece in pieces]
    return groups_of(solids), len(solids), ([-1.85, -1.85, 0.0], [1.85, 1.85, 1.45]), -36.0, 34.0


def s16_rings():
    from stereotomy.flat_tiles import along_courses, cut_at_outline

    radius, zc, top = 2.4, -0.6, np.radians(76.0)
    centre = np.array([0.0, 0.0, zc])
    pitch = (WD + J) / radius
    lat = np.arange(np.arcsin(-zc / radius) - 0.06 + 0.5 * pitch, top, pitch)
    lon = np.linspace(0.0, 2.0 * np.pi, 721)
    courses = [(k, centre + radius * np.column_stack([np.cos(p) * np.cos(lon), np.cos(p) * np.sin(lon), np.full_like(lon, np.sin(p))]))
               for k, p in enumerate(lat)]
    tiles = along_courses(courses, lambda c: (c - centre) / np.linalg.norm(c - centre), L, WD, J, T, (radius, 0.0))
    solids = cut_at_outline(tiles, None, [floor_plane()])
    return groups_of(solids), len(solids), ([-2.4, -2.4, 0.0], [2.4, 2.4, 1.8]), -40.0, 30.0


SLIDE16 = [
    ("s16_sail", "1. Sail Vault — Running Bond"),
    ("s16_barrel", "2. Barrel Vault — Running Bond"),
    ("s16_hypar", "3. Hypar Saddle — Herringbone"),
    ("s16_two_layers", "4. Barrel Vault — Two Crossed Layers"),
    ("s16_groin", "5. Groin Vault — Mitred Groins"),
    ("s16_rings", "6. Dome — Closed Rings"),
]


# ============================================================================
# Slide 10: the two right panels of the algorithm comparison, redone in flat tiles
# ============================================================================
def s10_grammar():
    from stereotomy.flat_tiles import CourseChart, cut_at_outline, lay, running_bond

    half = 0.5 * (L - J)
    chart = CourseChart(barrel_grid(2.4, 0.85, 3.6))
    pattern = [((None, "A"), (None, "A"), (half, "B"))]
    stagger = (0.0, 0.5 * (L + J), 0.25 * (L + J))
    tiles = lay(chart, running_bond(chart, L, WD, J, pattern=pattern, stagger=stagger, angle=np.radians(30.0)), T)
    solids = cut_at_outline(tiles, rect(5.0, 1.8), [floor_plane()])
    groups = groups_of(solids, key=lambda s: 0 if s["kind"] == "A" else 1)
    return groups, len(solids), ([-1.25, -1.85, 0.0], [1.25, 1.85, 0.9]), -125.0, 32.0


def s10_marching():
    from stereotomy.flat_tiles import cut_at_outline

    a, b = 1.7, 1.5
    solids = cut_at_outline(sail_tiles(np.radians(45.0), a=a, b=b, h=0.95), rect(a, b), [floor_plane()])
    return groups_of(solids), len(solids), ([-1.75, -1.55, 0.0], [1.75, 1.55, 1.0]), -45.0, 30.0

def build_slide10() -> None:
    render_all(["s10_grammar", "s10_marching"])
    src = os.environ.get("SLIDE10_SRC", os.path.join(G.OUT_CATALAN, "10_algorithms_comparison.jpg"))
    cv = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(cv)
    for name, (x0, x1) in (("s10_grammar", (1942, 2837)), ("s10_marching", (2883, 3778))):
        dr.rectangle((x0, 1040, x1, 1905), fill=(255, 255, 255))
        meta = json.load(open(os.path.join(WORK, f"{name}.json")))
        box = G.column_crop_boxes([[meta["png"]]], pad=6)[0]
        G.paste_fit(cv, meta["png"], box, (x0, 1060, x1 - x0, 820))
    dr.rectangle((2883, 1985, 3778, 2030), fill=(255, 255, 255))
    dr.text((2887, 2015), "+ Laid past the edge, every tile cut at the outline", fill=G.RGB_TEXT_BLUE, font=font(29, True), anchor="ls")
    # the heat-field panel is not checked for collisions here, so its caption claims only what it shows
    dr.rectangle((998, 1985, 1900, 2030), fill=(255, 255, 255))
    dr.text((1003, 2015), "+ Courses run around the openings", fill=G.RGB_TEXT_BLUE, font=font(29, True), anchor="ls")
    dr.rectangle((1938, 1985, 2840, 2030), fill=(255, 255, 255))
    dr.text((1946, 2015), "- Guide curves authored per patch", fill=G.RGB_TEXT_BLUE, font=font(29, True), anchor="ls")
    cv.save(os.path.join(G.OUT_CATALAN, "10_algorithms_comparison.jpg"), quality=92)


# ============================================================================
# Slide 17: the three tile panels of the state of the art, redone in flat tiles (the block panels stay)
# ============================================================================
def s17_stack45():
    from stereotomy.flat_tiles import cut_at_outline

    solids = cut_at_outline(sail_tiles(np.pi / 4, stack=True), rect(1.6, 1.4), [floor_plane()])
    return groups_of(solids), len(solids), ([-1.65, -1.45, 0.0], [1.65, 1.45, 1.15]), -42.0, 34.0


def s17_hypar_lines():
    from stereotomy.flat_tiles import OffsetChart, cut_at_outline, lay, running_bond

    # rows offset from the straight line x = y of the hypar, so the courses start along its rulings
    d = np.linspace(-2.2, 2.2, 881) / np.sqrt(2.0)
    chart = OffsetChart(lambda x, y: 0.75 + 0.20 * (x * x - y * y), np.column_stack([d, d]), 2.1)
    tiles = lay(chart, running_bond(chart, L, WD, J), T)
    solids = cut_at_outline(tiles, rect(1.4, 1.4))
    return groups_of(solids), len(solids), ([-1.45, -1.45, 0.3], [1.45, 1.45, 1.2]), -40.0, 38.0


def s17_elliptic():
    from stereotomy.flat_tiles import CourseChart, cut_at_outline, lay, running_bond

    chart = CourseChart(grid(lambda x, y: 1.0 - 0.16 * x * x - 0.42 * y * y, -2.3, 2.3, -1.75, 1.75))
    tiles = lay(chart, running_bond(chart, L, WD, J), T)
    solids = cut_at_outline(tiles, rect(2.0, 1.45), [floor_plane()])
    return groups_of(solids), len(solids), ([-2.05, -1.5, 0.0], [2.05, 1.5, 1.05]), -38.0, 32.0


SLIDE17 = [
    (2, "s17_stack45", "3. Sail Vault — Stack Bond at 45°"),
    (4, "s17_hypar_lines", "5. Hypar — Courses Along Its Straight Lines"),
    (5, "s17_elliptic", "6. Elliptic Dome — Long-Axis Courses"),
]


def build_slide17() -> None:
    render_all([name for _, name, _ in SLIDE17])
    src = os.environ.get("SLIDE17_SRC", os.path.join(G.OUT_CATALAN, "17_sota_curved_tiling.jpg"))
    cv = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(cv)
    rows = [(53, 100, 112, 1060), (1084, 1131, 1143, 2070)]
    for k, name, title in SLIDE17:
        meta = json.load(open(os.path.join(WORK, f"{name}.json")))
        x0, x1 = COLS[k % 3]
        ty, _, iy0, iy1 = rows[k // 3]
        dr.rectangle((x0 - 4, ty - 40, x1 + 40, iy1), fill=(255, 255, 255))
        dr.text((x0 + 4, ty - 15), title.format(n=f"{meta['n']:,}"), fill=G.RGB_TEXT_BLUE, font=font(42, True))
        box = G.column_crop_boxes([[meta["png"]]], pad=6)[0]
        G.paste_fit(cv, meta["png"], box, (x0, iy0 + 20, x1 - x0, iy1 - iy0 - 40))
    dr.rectangle((0, 2090, W, H), fill=(255, 255, 255))
    cv.save(os.path.join(G.OUT_CATALAN, "17_sota_curved_tiling.jpg"), quality=92)


# ============================================================================
# Slide 12: the edge cases of panels 1 to 3 in flat tiles (the thick-brick arches of panel 4 stay)
# ============================================================================
def s12_saddle():
    from stereotomy.flat_tiles import CourseChart, cut_at_outline, lay, running_bond

    chart = CourseChart(grid(lambda x, y: 0.75 + 0.20 * (x * x - y * y), -1.9, 1.9, -1.9, 1.9))
    solids = cut_at_outline(lay(chart, running_bond(chart, L, WD, J), T), rect(1.4, 1.4))
    return groups_of(solids), len(solids), ([-1.45, -1.45, 0.3], [1.45, 1.45, 1.2]), -40.0, 38.0


def s12_groin_uncut():
    from shapely.affinity import scale
    from shapely.geometry import MultiPolygon, Point, Polygon
    from stereotomy.flat_tiles import CourseChart, GridSurface, cut_solids, cut_tile, lay, running_bond

    a, rise = 1.8, 1.4
    r = (a * a + rise * rise) / (2.0 * rise)
    th_max = np.arcsin(a / r) + 0.25 / r
    whole, crossing = [], []
    for swap in (False, True):
        def f(u, v, swap=swap):
            x = -2.1 + 4.2 * u
            th = -th_max + 2 * th_max * v
            y, z = r * np.sin(th), rise - r + r * np.cos(th)
            return np.stack([y, x, z] if swap else [x, y, z], axis=-1)

        chart = CourseChart(GridSurface.from_function(f, 361, 361))
        tri = [Polygon([(0, 0), (a, -a), (a, a)]), Polygon([(0, 0), (-a, a), (-a, -a)])]
        if swap:
            tri = [Polygon([(y, x) for x, y in t.exterior.coords]) for t in tri]
        web = MultiPolygon(tri)
        groin_side = scale(web, 3.0, 3.0, origin=(0.0, 0.0))
        # each web keeps the tiles whose centre is on its side of the groin, whole: those crossing the groin overlap the other web
        for tile in lay(chart, running_bond(chart, L, WD, J), T):
            if not web.contains(Point(tile.centre[0], tile.centre[1])):
                continue
            solids, _ = cut_solids(tile, rect(a, a), [floor_plane()])
            crosses = cut_tile(tile, groin_side)[1]
            (crossing if crosses else whole).extend(solids)
    groups = [(meshes(whole), G.RGB_A), (meshes(crossing), G.RGB_WARN)]
    return groups, len(whole) + len(crossing), ([-1.85, -1.85, 0.0], [1.85, 1.85, 1.45]), -36.0, 34.0


def s12_skew():
    from stereotomy.flat_tiles import CourseChart, cut_solids, lay, running_bond, volume

    chart = CourseChart(barrel_grid(2.555, 0.83, 2.86))
    whole, cut_, sliver = [], [], []
    for tile in lay(chart, running_bond(chart, L, WD, J, angle=np.radians(35.0)), T):
        solids, was_cut = cut_solids(tile, rect(5.0, 1.43), [floor_plane()])
        for sd in solids:
            # a cut piece under a fifth of a tile is a sliver: kept, but hard to lay
            small = volume(np.asarray(sd["vertices"]), sd["faces"]) < 0.2 * L * WD * T
            (sliver if was_cut and small else cut_ if was_cut else whole).append(sd)
    groups = [(meshes(whole), G.RGB_A), (meshes(cut_), G.RGB_CUT), (meshes(sliver), G.RGB_WARN)]
    return groups, len(whole) + len(cut_) + len(sliver), ([-1.35, -1.5, 0.0], [1.35, 1.5, 0.9]), -32.0, 30.0


# (row, column, half, panel, label); halves of the 2 x 2 grid of the original slide
SLIDE12 = [
    (0, 0, 0, "s16_sail", "K > 0: sail vault, cut at the outline"),
    (0, 0, 1, "s12_saddle", "K < 0: hypar, cut at the outline"),
    (0, 1, 0, "s12_groin_uncut", "Not cut at the groins: tiles overlap"),
    (0, 1, 1, "s16_groin", "Cut at 45° mitres"),
    (1, 0, 0, "s12_skew", "Skewed courses: small slivers"),
    (1, 0, 1, "s16_barrel", "Border-aligned courses: one cut each"),
]


def build_slide12() -> None:
    render_all(sorted({name for *_, name, _ in SLIDE12}))
    src = os.environ.get("SLIDE12_SRC", os.path.join(G.OUT_CATALAN, "12_geometric_edge_cases.jpg"))
    cv = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(cv)
    cols = [(78, 1885), (1955, 3762)]
    rows = [(130, 950, 982), (1165, 2010, 2018)]
    for row, col, half, name, label in SLIDE12:
        meta = json.load(open(os.path.join(WORK, f"{name}.json")))
        x0, x1 = cols[col]
        hw = (x1 - x0) // 2
        cx0 = x0 + half * hw
        iy0, iy1, ly = rows[row]
        dr.rectangle((cx0, iy0, cx0 + hw, ly + 46), fill=(255, 255, 255))
        box = G.column_crop_boxes([[meta["png"]]], pad=6)[0]
        G.paste_fit(cv, meta["png"], box, (cx0 + 10, iy0, hw - 20, iy1 - iy0))
        dr.text((cx0 + 10, ly), label, fill=G.RGB_TEXT_BLUE, font=font(32, True))
    f_title = font(44, True)
    for (x0, x1), y, title in (((1955, 3762), 30, "2. Groin Seams: Not Cut vs. Cut at 45° Mitres"),
                               ((78, 1885), 1065, "3. Course Direction at the Border: Skewed vs. Aligned")):
        dr.rectangle((x0, y - 10, x1, y + 62), fill=(255, 255, 255))
        dr.text((x0 + 2, y), title, fill=G.RGB_TEXT_BLUE, font=f_title)
    dr.rectangle((0, 2095, W, H), fill=(255, 255, 255))
    cv.save(os.path.join(G.OUT_CATALAN, "12_geometric_edge_cases.jpg"), quality=92)


# ============================================================================
# GIF 20: flat-tile parameter sweep (course angle, bond, vault)
# ============================================================================
def sail_tiles(angle=0.0, stack=False, a=1.6, b=1.4, h=1.1):
    """Flat tiles on the sail (the sphere through the corners of the 2a x 2b plan): courses at ``angle`` in plan,
    each a small circle at a whole number of course pitches from the great circle along them, so the courses
    keep their width, laid in running bond (or stack bond) along each course."""
    from stereotomy.flat_tiles import along_courses

    r = (a * a + b * b + h * h) / (2.0 * h)
    centre = np.array([0.0, 0.0, h - r])
    d, e, z = np.array([np.cos(angle), np.sin(angle), 0.0]), np.array([-np.sin(angle), np.cos(angle), 0.0]), np.array([0.0, 0.0, 1.0])
    t = np.linspace(0.0, np.pi, 1441)
    tiles = []
    for k in range(-int(np.hypot(a, b) / (WD + J)) - 2, int(np.hypot(a, b) / (WD + J)) + 3):
        beta = k * (WD + J) / r
        pl = centre + r * (np.cos(beta) * (np.outer(np.cos(t), d) + np.outer(np.sin(t), z)) + np.sin(beta) * e)
        pl = pl[pl[:, 2] > -0.05]
        if len(pl) > 1:
            tiles += along_courses([(k, pl)], lambda c: (c - centre) / np.linalg.norm(c - centre), L, WD, J, T, (0.0, 0.0),
                                   shift=-0.5 * (k % 2) if stack else 0.0)
    return tiles


G20_ANGLES = [0.0, 18.0, 36.0, 54.0, 72.0, 90.0]
G20_BONDS = ["Half bond", "Third bond", "Stack bond", "Grammar A A ½", "Herringbone 45°", "Herringbone 0°"]
G20_VAULTS = ["s16_sail", "s16_barrel", "s16_groin", "s16_hypar", "s16_two_layers", "s16_rings"]
G20_VAULT_NAMES = ["Sail vault", "Barrel vault", "Groin vault", "Hypar saddle", "Two crossed layers", "Dome in rings"]


def g20_angle(i: str):
    from stereotomy.flat_tiles import cut_at_outline

    solids = cut_at_outline(sail_tiles(np.radians(G20_ANGLES[int(i)])), rect(1.6, 1.4), [floor_plane()])
    return groups_of(solids), len(solids), ([-1.65, -1.45, 0.0], [1.65, 1.45, 1.15]), -42.0, 34.0


def g20_bond(i: str):
    from stereotomy.flat_tiles import CourseChart, cut_at_outline, herringbone, lay, running_bond

    k = int(i)
    chart = CourseChart(barrel_grid(2.555, 0.83, 2.86))
    p = L + J
    if k == 0:
        units = running_bond(chart, L, WD, J)
    elif k == 1:
        units = running_bond(chart, L, WD, J, stagger=(0.0, p / 3.0, 2.0 * p / 3.0))
    elif k == 2:
        units = running_bond(chart, L, WD, J, stagger=(0.0,))
    elif k == 3:
        units = running_bond(chart, L, WD, J, pattern=[((None, "A"), (None, "A"), (0.5 * (L - J), "B"))],
                             stagger=(0.0, 0.5 * p, 0.25 * p))
    else:
        units = herringbone(chart, L, WD, J, angle=np.radians(45.0 if k == 4 else 0.0))
    solids = cut_at_outline(lay(chart, units, T), rect(5.0, 1.43), [floor_plane()])
    key = (lambda s: 0 if s["kind"] == "A" else 1) if k >= 3 else (lambda s: s["course"] % 2)
    return groups_of(solids, key=key), len(solids), ([-1.35, -1.5, 0.0], [1.35, 1.5, 0.9]), -32.0, 30.0


def g20_vault(i: str):
    return globals()[G20_VAULTS[int(i)]]()


def build_gif20() -> None:
    jobs = [f"{fn}:{i}" for i in range(6) for fn in ("g20_angle", "g20_bond", "g20_vault")]
    render_all(jobs, size=(1440, 1530))
    width, height = 2560, 1440
    f_col = font(28, True)
    cols = ["a) Course angle", "b) Bond", "c) Vault"]
    pngs = [[os.path.join(WORK, f"{fn}_{i}.png") for i in range(6)] for fn in ("g20_angle", "g20_bond", "g20_vault")]
    boxes = G.column_crop_boxes(pngs)
    cw = (width - 96 - 56) // 3
    img_h = G.fit_height(boxes, cw, 1140)
    frames = []
    for f in range(6):
        cv = Image.new("RGB", (width, height), (255, 255, 255))
        dr = ImageDraw.Draw(cv)
        for c in range(3):
            x0 = 48 + c * (cw + 28)
            label = [f"{G20_ANGLES[f]:.0f}°", G20_BONDS[f], G20_VAULT_NAMES[f]][c]
            dr.text((x0 + 6, 24), f"{cols[c]}: {label}", fill=G.RGB_TEXT_BLUE, font=f_col)
            G.paste_fit(cv, pngs[c][f], boxes[c], (x0, 70, cw, img_h))
        frames.append(cv.crop((0, 0, width, 70 + img_h + 8)))
    G.save_clean_gif(frames, os.path.join(G.OUT_CATALAN, "20_gif_cpp_stereotomy_params.gif"), duration_ms=1150,
                     blend_y=(66, 70 + img_h + 4))


# ============================================================================
# Rendering and composition
# ============================================================================
# ============================================================================
# Slides 05, 06, 08: column c of the a-b-c gallery slides, the gallery vaults in flat tiles (columns a and b stay)
# ============================================================================
def gallery_vault(builder: str):
    """A gallery vault's layer 1 (and a stair's steps); ``builder@az,el`` views it from that azimuth and elevation."""
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
    import catalan_nurbs as cn

    builder, _, at = builder.partition("@")
    vault = getattr(cn, builder)()
    # layer 1, and on a stair its steps
    shown = vault["layers"][1] + vault["layers"].get(3, [])
    solids = [{"vertices": np.asarray(t["verts"]).tolist(), "faces": t["faces"], "cut": t["is_cut"], "course": t["course"]} for t in shown]
    allv = np.vstack([np.asarray(sd["vertices"]) for sd in solids])
    view = tuple(float(a) for a in at.split(",")) if at else {"build_funicular_pavilion": (-40.0, 40.0)}.get(builder, (-40.0, 35.0))
    groups = groups_of(solids)
    if view[1] >= 0.0:
        groups = [(mortar_shell(vault["meshes"], vault["layers"][1]), MORTAR_RGB)] + groups
    return groups, len(solids), (allv.min(axis=0), allv.max(axis=0)), *view


def mortar_shell(surface_meshes, tiles, reach=0.09):
    """The mortar under a layer of tiles: the vault surface 3 mm under the tiles, split to 3 cm triangles, kept where it
    lies within a joint of a tile or between two tiles, one on each side within ``reach`` (open head joints on bent
    courses, wedges at an oculus); past the outline, where every tile lies on one side, it is dropped."""
    from compas.datastructures import Mesh
    from scipy.spatial import cKDTree
    from shapely.geometry import MultiPoint, Point

    # tile bottoms sampled every centimetre and their outlines, each sample knowing its tile
    samples, owner, rim, rim_owner = [], [], [], []
    for k, t in enumerate(tiles):
        V = np.asarray(t["verts"], dtype=float)
        c = V.mean(axis=0)
        ex, ey, ez = np.linalg.svd(V - c)[2]
        hull = MultiPoint((V - c) @ np.column_stack([ex, ey])).convex_hull
        x0, y0, x1, y1 = hull.bounds
        gx, gy = np.meshgrid(np.arange(x0, x1 + 0.01, 0.01), np.arange(y0, y1 + 0.01, 0.01))
        xy = np.column_stack([gx.ravel(), gy.ravel()])
        xy = xy[[hull.buffer(1e-4).contains(Point(q)) for q in xy]]
        xy = np.vstack([xy, np.asarray(hull.exterior.coords) if hull.geom_type == "Polygon" else xy[:0]])
        ez = ez * np.sign(ez[2] + 1e-12)
        bottom = c + float(((V - c) @ ez).min()) * ez
        samples.append(bottom + xy[:, :1] * ex + xy[:, 1:] * ey)
        owner.append(np.full(len(xy), k))
        ring = hull.exterior if hull.geom_type == "Polygon" else hull
        edge = np.array([ring.interpolate(s).coords[0] for s in np.arange(0.0, ring.length, 0.01)])
        rim.append(bottom + edge[:, :1] * ex + edge[:, 1:] * ey)
        rim_owner.append(np.full(len(edge), k))
    samples, owner = np.vstack(samples), np.concatenate(owner)
    rim, rim_owner = np.vstack(rim), np.concatenate(rim_owner)
    tree, rim_tree = cKDTree(samples), cKDTree(rim)

    shell = []
    for md in surface_meshes:
        V, F = np.asarray(md.V, dtype=float), np.asarray(md.F, dtype=int)
        # split every triangle in four until its edges are about 3 cm
        while np.median(np.linalg.norm(V[F[:, 0]] - V[F[:, 1]], axis=1)) > 0.03:
            e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
            edges, inv = np.unique(e, axis=0, return_inverse=True)
            mid = len(V) + inv.reshape(3, -1)
            V = np.vstack([V, 0.5 * (V[edges[:, 0]] + V[edges[:, 1]])])
            a, b, c = F[:, 0], F[:, 1], F[:, 2]
            F = np.vstack([np.column_stack([a, mid[0], mid[2]]), np.column_stack([mid[0], b, mid[1]]),
                           np.column_stack([mid[2], mid[1], c]), np.column_stack([mid[0], mid[1], mid[2]])])
        fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        vn = np.zeros_like(V)
        for k in range(3):
            np.add.at(vn, F[:, k], fn)
        vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12
        vn *= np.sign(np.sum(vn[:, 2]) + 1e-12)
        # keep a triangle within a joint of a tile, or with another tile's outline on the far side within reach
        C = V[F].mean(axis=1)
        keep = np.zeros(len(F), dtype=bool)
        for lo in range(0, len(F), 20000):
            Cc = C[lo:lo + 20000]
            near = tree.query(Cc)[0] <= 0.5 * J + 0.006
            dist, idx = rim_tree.query(Cc, k=128, distance_upper_bound=reach)
            found = np.isfinite(dist)
            idx = np.minimum(idx, len(rim) - 1)
            d = rim[idx] - Cc[:, None, :]
            facing = np.sum(d * d[:, :1, :], axis=2) < 0.0
            other = rim_owner[idx] != rim_owner[idx[:, :1]]
            keep[lo:lo + 20000] = near | (found[:, 0] & np.any(found & other & facing, axis=1))
        if keep.any():
            used, Fk = np.unique(F[keep], return_inverse=True)
            shell.append(Mesh.from_vertices_and_faces((V[used] - 0.003 * vn[used]).tolist(), Fk.reshape(-1, 3).tolist()))
    return shell


SLIDE08 = [(0, "gallery_vault:build_funicular_pavilion"), (1, "gallery_vault:build_herringbone_dome")]
SLIDE05 = [(0, "gallery_vault:build_cross_groin_vault"), (1, "gallery_vault:build_cloister_vault")]
SLIDE06 = [(0, "gallery_vault:build_gothic_ribbed_catalan"), (1, "gallery_vault:build_sail_vault_iwlab")]
ABC_ROWS = [(104, 1060), (1110, 2060)]


def render_slide08_dome_field() -> str:
    """Column b of the herringbone dome: its rim-distance field with the four bands, the rim and the oculus in red."""
    import matplotlib
    from compas.colors import Color
    from compas.datastructures import Mesh
    from compas.geometry import Polyline
    sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
    import catalan_nurbs as cn

    vault = cn.build_herringbone_dome()
    V, F = np.asarray(vault["meshes"][0].V), np.asarray(vault["meshes"][0].F, dtype=int)
    rad = np.linalg.norm(V[:, :2], axis=1)
    phi = (rad.max() - rad) / (rad.max() - rad.min())
    pos, tgt = G.fit_camera_ortho_fixed(V.min(axis=0), V.max(axis=0), -40.0, 35.0, 2380, 1860, margin=0.92)
    vw = G.make_ortho_viewer(pos, tgt)
    cmap = matplotlib.colormaps["viridis"]
    vw.scene.add(Mesh.from_vertices_and_faces(V.tolist(), F.tolist()), vertexcolor={i: Color(*cmap(float(phi[i]))[:3]) for i in range(len(V))},
                 use_vertexcolors=True, show_lines=False)
    # on the surface (plan / 2.4 m is its uv): iso-lines of the field, then in red the rim, the oculus and the four bands
    srf = vault["surfs"][0]

    def on_surface(xy):
        return np.asarray(srf.eval_offset_points(np.ascontiguousarray(xy / 2.4, dtype=np.float64), 0.0)) + np.array([0.0, 0.0, 0.012])

    t = np.linspace(0.0, 2.0 * np.pi, 361)
    for r in np.arange(rad.min() + 0.15, rad.max(), 0.15):
        vw.scene.add(Polyline(on_surface(np.column_stack([r * np.cos(t), r * np.sin(t)])).tolist()), linecolor=Color(0.08, 0.08, 0.08), linewidth=1.2)
    for r in (rad.max() - 0.005, rad.min() + 0.005):
        vw.scene.add(Polyline(on_surface(np.column_stack([r * np.cos(t), r * np.sin(t)])).tolist()), linecolor=Color(0.90, 0.12, 0.12), linewidth=4.0)
    rr = np.linspace(rad.min(), rad.max(), 80)
    for m in range(4):
        vw.scene.add(Polyline(on_surface(np.column_stack([rr * np.cos(m * np.pi / 2), rr * np.sin(m * np.pi / 2)])).tolist()),
                     linecolor=Color(0.90, 0.12, 0.12), linewidth=3.0)
    png = os.path.join(WORK, "s08_dome_field.png")
    G.grab_fbo(vw, png, 2380, 1860)
    return png


def abc_column(jpg: str, panels: list[tuple[int, str]], rows: list[tuple[int, int]] = ABC_ROWS,
               title: str = "c) Flat tiles at original size, layer 1") -> Image.Image:
    """The slide with its column c redrawn: each row's vault in flat tiles and the column title."""
    render_all([name for _, name in panels])
    src = os.environ.get(f"SLIDE{jpg[:2]}_SRC", os.path.join(G.OUT_CATALAN, jpg))
    cv = Image.open(src).convert("RGB")
    dr = ImageDraw.Draw(cv)
    x0, x1 = 2692, 3786
    dr.rectangle((x0 - 6, 0, W, 2070), fill=(255, 255, 255))
    for row, name in panels:
        meta = json.load(open(os.path.join(WORK, f"{name.replace(':', '_')}.json")))
        iy0, iy1 = rows[row]
        box = G.column_crop_boxes([[meta["png"]]], pad=6)[0]
        G.paste_fit(cv, meta["png"], box, (x0, iy0 + 30, x1 - x0, iy1 - iy0 - 60))
    dr.text((x0 + 8, 82), title, fill=G.RGB_TEXT_BLUE, font=font(44, True), anchor="ls")
    dr.rectangle((0, 2089, W, H), fill=(255, 255, 255))
    return cv


def build_slide08() -> None:
    cv = abc_column("08_freeform_domes_abc.jpg", SLIDE08)
    # column b of the dome follows its four bands
    field = render_slide08_dome_field()
    ImageDraw.Draw(cv).rectangle((1556, 1100, 2660, 2070), fill=(255, 255, 255))
    G.paste_fit(cv, field, G.column_crop_boxes([[field]], pad=6)[0], (1575, ABC_ROWS[1][0] + 30, 1065, ABC_ROWS[1][1] - ABC_ROWS[1][0] - 60))
    cv.save(os.path.join(G.OUT_CATALAN, "08_freeform_domes_abc.jpg"), quality=92)


def build_slide05() -> None:
    abc_column("05_groin_cloister_abc.jpg", SLIDE05).save(os.path.join(G.OUT_CATALAN, "05_groin_cloister_abc.jpg"), quality=92)


ATLAS14 = [("build_01_patent_336047_parabolic_cellular", "1. Parabolic ramp"), ("build_02_st_pauls_lturn_pendentive", "2. L-turn pendentive"),
           ("build_03_second_battery_u_springarch", "3. Three flights, open well"), ("build_04_baker_hall_racetrack_sinuous", "4. Racetrack"),
           ("build_05_batllo_square_pendentive_well", "5. Square well"), ("build_06_union_club_circular_helicoid", "6. Circular helicoid"),
           ("build_07_st_john_tight_spiral_banister", "7. Tight spiral"), ("build_08_buffalo_elliptical_helicoid", "8. Elliptical helicoid"),
           ("build_09_bristol_imperial_bifurcated", "9. Imperial bifurcated")]


def atlas_stair(job: str):
    """One stair of the atlas, every block of it, seen from above (``top``) or from below (``below``): ``<builder>@<side>``."""
    from stereotomy import guastavino_stairs as gs

    builder, _, side = job.partition("@")
    cache = os.path.join(WORK, f"atlas_{builder}.pkl")
    if os.path.exists(cache):
        solids = pickle.load(open(cache, "rb"))
    else:
        stair = getattr(gs, builder)()
        solids = [{"vertices": np.asarray(b.vertices).tolist(), "faces": [list(f) for f in b.faces], "cut": bool(b.clipped), "course": int(b.course_idx)}
                  for b in stair.all_bricks]
        pickle.dump(solids, open(cache, "wb"))
    allv = np.vstack([np.asarray(sd["vertices"]) for sd in solids])
    return groups_of(solids), len(solids), (allv.min(axis=0), allv.max(axis=0)), -50.0, (40.0 if side == "top" else -40.0)


def build_slide14() -> None:
    """The nine stairs of the atlas, each from above and from below, three to a row."""
    names = [f"atlas_stair:{b}@{side}" for b, _ in ATLAS14 for side in ("top", "below")]
    # each stair built once, before its two views are drawn side by side
    for b, _ in ATLAS14:
        atlas_stair(f"{b}@top")
    render_all(names, (1200, 1000))
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(cv)
    cw, rh = (W - 120) // 3, 690
    for k, (b, title) in enumerate(ATLAS14):
        x0, y0 = 60 + (k % 3) * cw, 20 + (k // 3) * rh
        dr.text((x0 + 10, y0 + 46), title, fill=G.RGB_TEXT_BLUE, font=font(40, True), anchor="ls")
        for i, side in enumerate(("top", "below")):
            meta = json.load(open(os.path.join(WORK, f"atlas_stair_{b}@{side}.json")))
            box = G.column_crop_boxes([[meta["png"]]], pad=6)[0]
            G.paste_fit(cv, meta["png"], box, (x0 + i * cw // 2 + 10, y0 + 70, cw // 2 - 20, rh - 90))
    cv.save(os.path.join(G.OUT_CATALAN, "14_guastavino_stairs_atlas_9.jpg"), quality=92)


GALLERY03 = ["build_barrel_lopez", "build_dome_ochsendorf", "build_sail_vault_iwlab", "build_pendentive_dome", "build_cross_groin_vault",
             "build_cloister_vault", "build_gaudi_conoid", "build_helicoidal_stair", "build_funicular_pavilion", "build_gothic_ribbed_catalan",
             "build_herringbone_dome", "build_eth_2011_prototype", "build_medellin_wuf7_funnel", "build_dieste_muncunill_shed",
             "build_vaulted_floor_lunettes", "build_parabolic_stair", "build_uturn_stair"]


def build_slide03() -> None:
    """The 17 gallery vaults in flat tiles, six to a row, with the title."""
    names = [f"gallery_vault:{b}" for b in GALLERY03]
    render_all(names, (1400, 1200))
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(cv)
    dr.text((84, 82), "c) Flat tiles at original size, layer 1", fill=G.RGB_TEXT_BLUE, font=font(44, True), anchor="ls")
    cw, rh, y0 = (W - 120) // 6, 640, 130
    for k, name in enumerate(names):
        meta = json.load(open(os.path.join(WORK, f"{name.replace(':', '_')}.json")))
        box = G.column_crop_boxes([[meta["png"]]], pad=6)[0]
        G.paste_fit(cv, meta["png"], box, (60 + (k % 6) * cw + 20, y0 + (k // 6) * rh + 20, cw - 40, rh - 40))
    cv.save(os.path.join(G.OUT_CATALAN, "03_gallery_tiling.jpg"), quality=92)


SLIDE07 = [(0, "gallery_vault:build_helicoidal_stair@-90,-40"), (1, "gallery_vault:build_parabolic_stair@-90,-40"),
           (2, "gallery_vault:build_uturn_stair@150,-40")]


def build_slide07() -> None:
    cv = abc_column("07_stairs_abc.jpg", SLIDE07, [(104, 740), (760, 1400), (1420, 2070)], "c) Flat tile soffit from below, with the steps")
    cv.save(os.path.join(G.OUT_CATALAN, "07_stairs_abc.jpg"), quality=92)


def build_slide06() -> None:
    abc_column("06_gothic_sail_abc.jpg", SLIDE06).save(os.path.join(G.OUT_CATALAN, "06_gothic_sail_abc.jpg"), quality=92)


def render_panel(job: str, w: int = 2380, h: int = 1860) -> None:
    name, _, arg = job.partition(":")
    groups, n, bbox, az, el = globals()[name](arg) if arg else globals()[name]()
    name = f"{name}_{arg}" if arg else name
    pos, tgt = G.fit_camera_ortho_fixed(bbox[0], bbox[1], az, el, w, h, margin=0.92)
    vw = G.make_ortho_viewer(pos, tgt)
    for meshes, rgb in groups:
        # seen from below, the soffit is lit from below
        G.add_sharp_bricks(vw, meshes, rgb, linewidth=0.0 if rgb == MORTAR_RGB else 1.2, light=LIGHT if el >= 0.0 else LIGHT * np.array([1.0, 1.0, -1.0]))
    png = os.path.join(WORK, f"{name}.png")
    with open(os.path.join(WORK, f"{name}.json"), "w") as fh:
        json.dump({"png": png, "n": n}, fh)
    G.grab_fbo(vw, png, w, h)


def render_all(names: list[str], size: tuple[int, int] = (2380, 1860)) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def one(name: str) -> None:
        subprocess.check_call([sys.executable, os.path.abspath(__file__), "--panel", name, "--size", f"{size[0]}x{size[1]}"])

    with ThreadPoolExecutor(max_workers=3) as ex:
        list(ex.map(one, names))


def compose_grid(panels: list[tuple[str, str]], out: str) -> None:
    cv = Image.new("RGB", (W, H), (255, 255, 255))
    dr = ImageDraw.Draw(cv)
    f_title = font(44, True)
    rows = [(53, 100, 112, 1060), (1084, 1131, 1143, 2070)]
    for k, (name, title) in enumerate(panels):
        meta = json.load(open(os.path.join(WORK, f"{name}.json")))
        x0, x1 = COLS[k % 3]
        ty, _, iy0, iy1 = rows[k // 3]
        dr.text((x0 + 4, ty - 12), title.format(n=f"{meta['n']:,}"), fill=G.RGB_TEXT_BLUE, font=f_title)
        box = G.column_crop_boxes([[meta["png"]]], pad=6)[0]
        G.paste_fit(cv, meta["png"], box, (x0, iy0 + 20, x1 - x0, iy1 - iy0 - 40))
    cv.save(out, quality=92)


def build_slide16() -> None:
    names = [n for n, _ in SLIDE16]
    render_all(names)
    compose_grid(SLIDE16, os.path.join(G.OUT_CATALAN, "16_stereotomy_cpp_family.jpg"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slide", default="")
    ap.add_argument("--panel", default="")
    ap.add_argument("--size", default="2380x1860")
    args = ap.parse_args()
    if args.panel:
        w, h = (int(v) for v in args.size.split("x"))
        render_panel(args.panel, w, h)
        return
    if args.slide == "16":
        build_slide16()
    if args.slide == "08":
        build_slide08()
    if args.slide == "05":
        build_slide05()
    if args.slide == "14":
        build_slide14()
    if args.slide == "03":
        build_slide03()
    if args.slide == "07":
        build_slide07()
    if args.slide == "06":
        build_slide06()
    if args.slide == "10":
        build_slide10()
    if args.slide == "12":
        build_slide12()
    if args.slide == "17":
        build_slide17()
    if args.slide == "20":
        build_gif20()


if __name__ == "__main__":
    main()
