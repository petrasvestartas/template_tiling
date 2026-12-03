import os
import sys

import numpy as np
from shapely.geometry import Polygon, box

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools", "tiling"))

from stereotomy.flat_tiles import CourseChart, GridSurface, cut_at_outline, herringbone, lay, running_bond  # noqa: E402


def plane_chart():
    return CourseChart(GridSurface.from_function(lambda u, v: np.stack([-1 + 2 * u, -1 + 2 * v, 0 * u], axis=-1), 81, 81))


def footprint(s):
    v = np.asarray(s["vertices"])
    return Polygon(v[: len(v) // 2, :2])


def test_running_bond_cut_at_an_outline_with_a_reflex_corner_and_a_tip():
    chart = plane_chart()
    tiles = lay(chart, running_bond(chart, 0.14, 0.065, 0.006), 0.02)
    outline = Polygon([(-0.6, -0.5), (0.6, -0.5), (0.6, 0.1), (0.0, 0.0), (-0.1, 0.55), (-0.6, -0.1)])
    solids = cut_at_outline(tiles, outline)
    laid = sum(Polygon(box(-0.07, -0.0325, 0.07, 0.0325)).area for _ in tiles)
    kept = sum(footprint(s).area for s in solids)
    whole = [s for s in solids if not s["cut"]]
    assert laid > kept > 0.0
    assert all(outline.buffer(1e-9).contains(footprint(s)) for s in solids)
    assert all(abs(footprint(s).area - 0.14 * 0.065) < 1e-9 for s in whole)
    covered = sum(footprint(s).area for s in solids)
    joints = outline.area - covered
    # joints alone are 1 - (140 x 65) / (146 x 71) = 12.2 % of the area; a bare strip at the border would add to it
    assert 0.10 * outline.area < joints < 0.14 * outline.area


def test_herringbone_has_no_overlaps_on_a_plane():
    chart = plane_chart()
    tiles = lay(chart, herringbone(chart, 0.14, 0.065, 0.006), 0.02)
    solids = cut_at_outline(tiles, box(-0.5, -0.5, 0.5, 0.5))
    polys = [footprint(s) for s in solids]
    total = sum(p.area for p in polys)
    from shapely.ops import unary_union

    assert abs(unary_union(polys).area - total) < 1e-6
    assert total > 0.85
