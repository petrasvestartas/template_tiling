"""The MADA C++ engine (_mada_cpp) from Python: its typed API, single tiles, exact GJK distances, and a quad-brick
layer laid on a flat running-bond grid.

    pip install nanobind numpy pytest
    pytest tests/test_mada_cpp.py
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools", "tiling", "mada"))
from cpp_ext import _mada_cpp  # noqa: E402

CELL = 0.073           # half a brick cell: (140 + 6) / 2 along the course, 65 + 8 across
HEIGHT = 0.5           # the flat shell's height (m)
COLUMNS, ROWS = 12, 6  # quads of the grid


def flat_shell():
    """The plane z = HEIGHT as a clamped cubic B-spline over [-0.5, 1.5] x [-0.5, 1.5]."""
    knots = np.concatenate([[-0.5] * 3, np.linspace(-0.5, 1.5, 5), [1.5] * 3])
    return _mada_cpp.SmoothShellCpp(knots, knots, np.full((len(knots) - 4, len(knots) - 4), HEIGHT))


def rectangle(x0, y0, x1, y1):
    """A plan polygon without holes, as the engine takes it: (outer ring (k, 2), [hole rings])."""
    return (np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float), [])


def running_bond():
    """The grid's vertices and its cells: bricks of two quads, every other row shifted by a quad, halves at the ends."""
    X = np.array([[i * CELL, j * CELL, HEIGHT] for j in range(ROWS + 1) for i in range(COLUMNS + 1)])
    index = lambda i, j: j * (COLUMNS + 1) + i  # noqa: E731
    bricks, halves = [], []
    for j in range(ROWS):
        i = j % 2
        if i:
            halves.append([index(0, j), index(1, j), index(1, j + 1), index(0, j + 1)])
        while i + 2 <= COLUMNS:
            # the shared edge first (up the middle), then the left quad's far corners, then the right quad's
            bricks.append([index(i + 1, j), index(i + 1, j + 1), index(i, j + 1), index(i, j), index(i + 2, j),
                           index(i + 2, j + 1)])
            i += 2
        if i < COLUMNS:
            halves.append([index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)])
    brick_template = CELL * np.array([[0, -0.5], [0, 0.5], [-1, 0.5], [-1, -0.5], [1, -0.5], [1, 0.5]])
    half_template = 0.5 * CELL * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    groups = [_mada_cpp.QuadBrickCells("brick", np.array(bricks, dtype=np.int32), brick_template),
              _mada_cpp.QuadBrickCells("half", np.array(halves, dtype=np.int32), half_template)]
    return X, groups, len(bricks), len(halves)


def test_api_documented():
    """Every class and function of the module carries a docstring and a typed signature."""
    names = [n for n in dir(_mada_cpp) if not n.startswith("_")]
    assert "QuadBrickLayer" in names and "lay_quad_bricks_cpp" not in names
    for name in names:
        doc = getattr(_mada_cpp, name).__doc__
        assert doc and doc.strip(), f"{name} has no docstring"
    assert "surf: _mada_cpp.SmoothOffsetGridCpp" in _mada_cpp.QuadBrickLayer.__init__.__doc__


def test_sizes_keywords():
    sizes = _mada_cpp.QuadBrickSizes(tile_l=0.240, tile_w=0.115)
    assert sizes.tile_l == pytest.approx(0.240) and sizes.tile_w == pytest.approx(0.115)
    assert sizes.tile_t == pytest.approx(_mada_cpp.QuadBrickSizes().tile_t)


def test_tile_and_gjk():
    """A whole 140 x 65 x 20 tile, and the exact distance between two tiles 100 mm apart along their length."""
    ez = np.array([0.0, 0.0, 1.0])
    ex = np.array([1.0, 0.0, 0.0])
    ey = np.array([0.0, 1.0, 0.0])
    a = _mada_cpp.make_tile_cpp(np.array([0.5, 0.5, 0.1]), ex, ey, ez, [], clip_wall=False)
    b = _mada_cpp.make_tile_cpp(np.array([0.74, 0.5, 0.1]), ex, ey, ez, [], clip_wall=False)
    assert len(a) == 1 and not a[0].is_cut
    extent = np.ptp(np.asarray(a[0].verts), axis=0)
    assert extent == pytest.approx([0.140, 0.065, 0.020], abs=1e-9)
    assert _mada_cpp.tile_distance_3d(a[0], b[0]) == pytest.approx(0.100, abs=1e-9)
    assert "TileCpp(" in repr(a[0])


def test_quad_brick_layer():
    """A flat running-bond grid laid as tiles: one tile per cell, no clashes, every tile's middle on the surface."""
    shell = flat_shell()
    region = [rectangle(0.0, 0.0, COLUMNS * CELL, ROWS * CELL)]
    surf = _mada_cpp.SmoothOffsetGridCpp.build_cleared(shell, 0.0, [], -0.1, 1.0, -0.1, 0.6, 0.006, region)
    X, groups, n_bricks, n_halves = running_bond()

    layer = _mada_cpp.QuadBrickLayer(X, groups, region, surf, [])
    tiles, kinds = layer.tiles, layer.kinds

    assert len(tiles) == len(kinds)
    assert kinds.count("brick") == n_bricks, f"{kinds.count('brick')} bricks laid of {n_bricks}"
    assert kinds.count("half") >= n_halves
    stats = _mada_cpp.evaluate_tile_set_cpp(tiles, 0.0)
    assert stats.collisions == 0, f"{stats.collisions} clashes"
    assert stats.min_mm > 1.0, f"the tightest joint is {stats.min_mm:.2f} mm"
    for tile in tiles:
        z = np.asarray(tile.verts)[:, 2]
        assert z.min() == pytest.approx(HEIGHT - 0.010, abs=1e-3) and z.max() == pytest.approx(HEIGHT + 0.010, abs=1e-3)
