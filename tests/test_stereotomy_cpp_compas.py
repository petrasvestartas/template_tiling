"""End-to-end verification of the C++23 Laika-kernel `_stereotomy_cpp` nanobind bindings
and COMPAS wrapper (`tools.tiling.stereotomy.compas_bridge`).
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from compas.datastructures import Mesh
from compas.geometry import Plane, Point, Vector

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOLS_TILING = os.path.join(REPO_ROOT, "tools", "tiling")
if TOOLS_TILING not in sys.path:
    sys.path.insert(0, TOOLS_TILING)

from stereotomy import (
    barrel_vault,
    count_compas_brick_collisions,
    cull_compas_bricks,
    load_stereotomy_cpp,
    sample_preset_surface_to_compas,
    tile_compas_nurbs_brick_pattern,
    tile_compas_nurbs_polibrick,
    tile_preset_brick_pattern_to_compas,
    tile_preset_polibrick_to_compas,
)


def test_cpp_pattern_and_table1():
    cpp = load_stereotomy_cpp(auto_build=False)

    # PoliBrick Novi Ligure + Fig. 12 shorthand grammar
    assert cpp.expand_pattern("((A*2+B)*5+AA)*2") == "AABAABAABAABAABAAAABAABAABAABAABAA"
    assert cpp.expand_pattern("((S*2+C)*5+SS)*2") == "SSCSSCSSCSSCSSCSSSSCSSCSSCSSCSSCSS"
    assert cpp.expand_pattern("AB2+S2+A") == "ABABSSA"

    # Rajabzadeh & Sassone (2017) Table 1 (16 neighbors; a = L/2, b = W/2, d = mortar)
    a, b, d = 0.12, 0.0575, 0.010
    tbl = cpp.neighbor_offset_table(a, b, d)
    assert len(tbl) == 16
    assert pytest.approx(tbl[0]["dx"]) == 2.0 * a + d
    assert pytest.approx(tbl[0]["dy"]) == 0.0
    assert pytest.approx(tbl[1]["dx"]) == a + b + d
    assert pytest.approx(tbl[1]["dy"]) == a - b
    assert pytest.approx(tbl[1]["rel_yaw_deg"]) == 90.0
    assert pytest.approx(tbl[2]["dx"]) == a + 0.5 * d
    assert pytest.approx(tbl[2]["dy"]) == 2.0 * b + d
    assert pytest.approx(tbl[4]["dx"]) == 0.0
    assert pytest.approx(tbl[4]["dy"]) == 2.0 * b + d
    assert pytest.approx(tbl[15]["dx"]) == a + b + d
    assert pytest.approx(tbl[15]["dy"]) == -a + b
    assert pytest.approx(tbl[15]["rel_yaw_deg"]) == 90.0

    # Fig. 9 tangent transport orthogonality
    n_out = [0.2, -0.35, math.sqrt(1.0 - 0.04 - 0.1225)]
    proj = cpp.project_direction_to_tangent_plane([0.8, 0.5, 0.3], n_out)
    assert pytest.approx(np.linalg.norm(proj), abs=1e-9) == 1.0
    assert abs(float(np.dot(proj, n_out))) < 1e-9


def test_polibrick_presets_to_compas():
    # 1. Novi Ligure 2-layer barrel vault
    cpp = load_stereotomy_cpp(auto_build=False)
    p1 = cpp.expand_pattern("((A*2+B)*5+AA)*2")
    p2 = cpp.expand_pattern("((S*2+C)*5+SS)*2")
    lib = {
        "A": {"u": 0.25, "v": 0.12, "w": 0.055, "mortar": 0.010},
        "B": {"u": 0.12, "v": 0.12, "w": 0.055, "mortar": 0.010},
        "S": {"u": 0.25, "v": 0.12, "w": 0.055, "mortar": 0.010},
        "C": {"u": 0.12, "v": 0.12, "w": 0.055, "mortar": 0.010},
    }
    res = tile_preset_polibrick_to_compas(
        "barrel",
        preset_params={"span": 2.555, "rise": 0.830, "depth": 2.860},
        curve_mode="parallel",
        curve_params={"direction": "v", "spacing": 0.130, "arclength_spacing": True},
        brick_library=lib,
        layers_cfg=[
            {"layer": 0, "z_offset": 0.0, "patterns": [p1], "stagger_shifts": [0.0, 0.13]},
            {"layer": 1, "z_offset": 0.065, "patterns": [p2], "stagger_shifts": [0.065, 0.195]},
        ],
        cull_mode="bisect",
    )
    assert len(res.brick_meshes) > 200
    assert isinstance(res.brick_meshes[0], Mesh)
    assert isinstance(res.merged_mesh, Mesh)
    assert res.merged_mesh.number_of_faces() >= len(res.brick_meshes) * 6
    assert res.report["remaining_collisions"] == 0
    assert count_compas_brick_collisions(res.brick_meshes) == 0
    assert len(res.curves) > 10

    # 2. 4-web cross groin vault
    res_cross = tile_preset_polibrick_to_compas(
        "cross_vault",
        preset_params={"span": 3.6, "rise": 1.4},
        curve_mode="parallel",
        curve_params={"direction": "v", "spacing": 0.140},
        patterns=["A"],
        brick_library={"A": {"u": 0.24, "v": 0.12, "w": 0.055, "mortar": 0.010}},
        cull_mode="bisect",
    )
    assert len(res_cross.brick_meshes) > 150
    assert res_cross.report["remaining_collisions"] == 0

    # 3. Hemispherical dome (Arsalan Jadheb)
    res_dome = tile_preset_polibrick_to_compas(
        "dome",
        preset_params={"radius": 2.4, "phi_min_deg": 15.0, "phi_max_deg": 75.0},
        curve_mode="parallel",
        curve_params={"direction": "u", "spacing": 0.150, "closed": True},
        patterns=["A"],
        brick_library={"A": {"u": 0.24, "v": 0.12, "w": 0.055, "mortar": 0.012}},
        cull_mode="bisect",
    )
    assert len(res_dome.brick_meshes) > 150
    assert res_dome.report["remaining_collisions"] == 0


def test_compas_nurbs_and_point_grid_to_cpp():
    # Pass our native rational NURBSSurface -> Laika C++ -> COMPAS Meshes
    srf = barrel_vault(span=2.2, rise=0.75, depth=2.0)
    cpp = load_stereotomy_cpp(auto_build=False)
    from stereotomy.compas_bridge import compas_nurbs_to_cpp_args

    srf_args = compas_nurbs_to_cpp_args(srf)
    uv_samples = [(0.15, 0.25), (0.5, 0.5), (0.85, 0.75)]
    eval_cpp = cpp.evaluate_nurbs_surface(
        cvs=srf_args["cvs"],
        nu=srf_args["nu"],
        nv=srf_args["nv"],
        deg_u=srf_args["deg_u"],
        deg_v=srf_args["deg_v"],
        weights=srf_args["weights"],
        knots_u=srf_args["knots_u"],
        knots_v=srf_args["knots_v"],
        mults_u=srf_args["mults_u"],
        mults_v=srf_args["mults_v"],
        uv_list=uv_samples,
        flip_normal=srf_args["flip_normal"],
    )
    for (u, v), pt_cpp in zip(uv_samples, eval_cpp["points"]):
        pt_py = srf.eval(u, v)
        assert np.allclose(pt_cpp, pt_py, atol=1e-6), f"Laika vs Python NURBS mismatch at {(u, v)}: {pt_cpp} vs {pt_py}"

    res = tile_compas_nurbs_polibrick(
        srf,
        curve_mode="diagonal",
        curve_params={"angle_deg": 45.0, "spacing": 0.14},
        patterns=["A"],
        brick_library={"A": {"u": 0.24, "v": 0.12, "w": 0.055, "mortar": 0.010}},
        cull_mode="bisect",
    )
    assert len(res.brick_meshes) > 50
    assert res.report["remaining_collisions"] == 0

    # Pass a 2D grid of COMPAS Points + COMPAS Plane boundary planes
    grid = [
        [Point(x, y, 0.35 * (1.0 - (x / 1.1) ** 2)) for y in np.linspace(0.0, 1.8, 5)]
        for x in np.linspace(-1.0, 1.0, 5)
    ]
    planes = [
        Plane(Point(-1.0, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)),
        Plane(Point(1.0, 0.0, 0.0), Vector(1.0, 0.0, 0.0)),
    ]
    res_bp = tile_compas_nurbs_brick_pattern(
        grid,
        mode="stretcher",
        start_uv=(0.5, 0.5),
        brick_dims=(0.24, 0.115, 0.030),
        mortar=0.010,
        counts={"courses_pos": 4, "courses_neg": 4, "bricks_pos": 4, "bricks_neg": 4},
        boundary_planes=planes,
    )
    assert len(res_bp.brick_meshes) > 25
    assert res_bp.report["remaining_collisions"] == 0


def test_brick_pattern_presets_and_compas_roundtrip_culling(tmp_path: Path):
    res_free = tile_preset_brick_pattern_to_compas(
        "freeform_dome",
        mode="stretcher",
        counts={"courses_pos": 5, "courses_neg": 5, "bricks_pos": 5, "bricks_neg": 5},
    )
    assert len(res_free.brick_meshes) > 35
    assert res_free.report["remaining_collisions"] == 0

    res_hypar = tile_preset_brick_pattern_to_compas(
        "hypar_saddle",
        mode="herringbone",
        yaw_deg=45.0,
        brick_dims=(0.22, 0.105, 0.025),
        counts={"n_rows": 6, "n_cols": 6},
    )
    assert len(res_hypar.brick_meshes) > 25
    assert res_hypar.report["remaining_collisions"] == 0

    # COMPAS Mesh -> C++ R-tree CullIntersection round-trip on two colliding boxes
    b1 = Mesh.from_vertices_and_faces(
        [
            [-0.06, -0.06, 0.0],
            [0.19, -0.06, 0.0],
            [0.19, 0.06, 0.0],
            [-0.06, 0.06, 0.0],
            [-0.06, -0.06, 0.06],
            [0.19, -0.06, 0.06],
            [0.19, 0.06, 0.06],
            [-0.06, 0.06, 0.06],
        ],
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ],
    )
    b1.attributes.update({"dims": [0.25, 0.12, 0.06], "mortar": 0.012, "surface_normal": Vector(0, 0, 1)})
    b2 = Mesh.from_vertices_and_faces(
        [
            [-0.06, -0.06, 0.0],
            [0.06, -0.06, 0.0],
            [0.06, 0.19, 0.0],
            [-0.06, 0.19, 0.0],
            [-0.06, -0.06, 0.06],
            [0.06, -0.06, 0.06],
            [0.06, 0.19, 0.06],
            [-0.06, 0.19, 0.06],
        ],
        [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [1, 2, 6, 5],
            [2, 3, 7, 6],
            [3, 0, 4, 7],
        ],
    )
    b2.attributes.update({"dims": [0.25, 0.12, 0.06], "mortar": 0.012, "surface_normal": Vector(0, 0, 1)})

    assert count_compas_brick_collisions([b1, b2]) == 1
    culled = cull_compas_bricks([b1, b2], mode="bisect", mortar_clearance=0.012)
    assert len(culled.brick_meshes) == 2
    assert culled.report["remaining_collisions"] == 0
    assert count_compas_brick_collisions(culled.brick_meshes) == 0

    # Sample preset surface to COMPAS Mesh + Table 5 exporters
    surf_meshes = sample_preset_surface_to_compas("cross_vault", nu=12, nv=12)
    assert len(surf_meshes) == 4
    assert all(m.number_of_faces() > 20 for m in surf_meshes)

    cpp = load_stereotomy_cpp(auto_build=False)
    la_path = str(tmp_path / "vault_la.txt")
    fem_path = str(tmp_path / "vault_fem.obj")
    dem_path = str(tmp_path / "vault_dem.txt")
    cpp.export_limit_analysis(res_free.raw_bricks, la_path, 0.025)
    cpp.export_fem_obj(res_free.raw_bricks, fem_path)
    cpp.export_dem(res_free.raw_bricks, dem_path)
    assert Path(la_path).stat().st_size > 400
    assert Path(fem_path).stat().st_size > 400
    assert Path(dem_path).stat().st_size > 400
