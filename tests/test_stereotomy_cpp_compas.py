"""End-to-end verification of the C++23 Laika stereotomy engine and COMPAS-style API."""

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
    Brick,
    Layer,
    audit_tiling,
    barrel_vault,
    count_collisions,
    cull_bricks,
    cut_bricks,
    expand_pattern,
    load_stereotomy_cpp,
    surface_mesh,
    tile_abeille,
    tile_bond,
    tile_chain,
    tile_chebyshev,
    tile_courses,
    tile_hexagonal,
    tile_voussoirs,
)
from stereotomy.compas_bridge import _surface_to_cpp_args


def test_grammar_table1_and_plane_transport():
    cpp = load_stereotomy_cpp(auto_build=False)

    assert expand_pattern("((A*2+B)*5+AA)*2") == "AABAABAABAABAABAAAABAABAABAABAABAA"
    assert expand_pattern("((S*2+C)*5+SS)*2") == "SSCSSCSSCSSCSSCSSSSCSSCSSCSSCSSCSS"
    assert expand_pattern("AB2+S2+A") == "ABABSSA"

    # Rajabzadeh & Sassone (2017) Table 1 (a = L/2, b = W/2, d = mortar)
    a, b, d = 0.12, 0.0575, 0.010
    tbl = cpp.neighbor_offset_table(a, b, d)
    assert len(tbl) == 16
    assert pytest.approx(tbl[0]["dx"]) == 2.0 * a + d
    assert pytest.approx(tbl[1]["dx"]) == a + b + d
    assert pytest.approx(tbl[1]["rel_yaw_deg"]) == 90.0
    assert pytest.approx(tbl[2]["dx"]) == a + 0.5 * d
    assert pytest.approx(tbl[2]["dy"]) == 2.0 * b + d
    assert pytest.approx(tbl[4]["dy"]) == 2.0 * b + d

    # Decompiled Brick Pattern.rhp plane-plane intersection transport: zero lateral drift!
    n_tilted = np.array([0.25, 0.30, 0.92])
    n_tilted /= np.linalg.norm(n_tilted)
    t_dir = cpp.transport_direction_plane_intersection([1.0, 0.0, 0.0], [0.0, 0.0, 1.0], n_tilted.tolist())
    assert pytest.approx(np.linalg.norm(t_dir), abs=1e-9) == 1.0
    assert abs(float(np.dot(t_dir, n_tilted))) < 1e-9
    assert abs(t_dir[1]) < 1e-9


def test_tier1_brick_pattern_family():
    # Single brick, line, stack, stretcher, flemish, herringbone, and SmartStain chain
    r_single = tile_bond("freeform_dome", "single")
    assert len(r_single) == 1

    r_line = tile_bond("freeform_dome", "line", n_forward=6, n_backward=2, neighbor_id=1)
    assert len(r_line) >= 7
    assert r_line.count_collisions() == 0

    for bond in ("stack", "stretcher", "flemish"):
        res = tile_bond("freeform_dome", bond, courses_pos=4, courses_neg=4, bricks_pos=4, bricks_neg=4)
        assert len(res) > 30, f"{bond} produced too few bricks"
        assert isinstance(res.bricks[0], Mesh)
        assert res.count_collisions() == 0

    r_herr = tile_bond("hypar_saddle", "herringbone", yaw=45.0, brick=Brick(0.22, 0.105, 0.025), n_rows=6, n_cols=6)
    assert len(r_herr) > 25
    assert r_herr.count_collisions() == 0

    # SmartStain waypoint chain
    srf = barrel_vault(span=2.4, rise=0.8, depth=2.2)
    pts = [Point(*srf.eval(0.15 + 0.10 * i, 0.5)) for i in range(8)]
    r_chain = tile_chain(srf, pts, brick=Brick(0.22, 0.11, 0.025))
    assert len(r_chain) >= 6
    assert r_chain.count_collisions() == 0


def test_tier2_polibrick_courses_and_multilayer():
    # 1. Novi Ligure 2-layer vault (both L0 and L1 populated, 0 collisions!)
    lib = {
        "A": Brick(0.25, 0.12, 0.055, 0.010),
        "B": Brick(0.12, 0.12, 0.055, 0.010),
        "S": Brick(0.25, 0.12, 0.055, 0.010),
        "C": Brick(0.12, 0.12, 0.055, 0.010),
    }
    res = tile_courses(
        "barrel",
        preset_params={"span": 2.555, "rise": 0.830, "depth": 2.860},
        bricks=lib,
        courses="parallel",
        direction="v",
        spacing=0.130,
        layers=[
            Layer("((A*2+B)*5+AA)*2", z_offset=0.0, stagger=(0.0, 0.13), index=0),
            Layer("((S*2+C)*5+SS)*2", z_offset=0.065, stagger=(0.065, 0.195), index=1),
        ],
        cull="bisect",
    )
    n_l0 = sum(1 for m in res.bricks if m.attributes["layer"] == 0)
    n_l1 = sum(1 for m in res.bricks if m.attributes["layer"] == 1)
    assert n_l0 > 200 and n_l1 > 200
    assert res.report["remaining_collisions"] == 0
    assert count_collisions(res.bricks) == 0
    assert len(res.curves) > 10

    # 2. 4-web cross vault, Arsalan Jadheb closed-ring dome, helicoidal skew arch
    r_cross = tile_courses("cross_vault", bricks=Brick(0.24, 0.12, 0.055), spacing=0.140)
    assert len(r_cross) > 150 and r_cross.report["remaining_collisions"] == 0

    r_dome = tile_courses("dome", bricks=Brick(0.24, 0.12, 0.055, 0.012), direction="u", spacing=0.150, closed=True)
    assert len(r_dome) > 150 and r_dome.report["remaining_collisions"] == 0

    r_skew = tile_courses("skew_arch", courses="helicoidal", skew=32.0, bricks=Brick(0.24, 0.12, 0.055), spacing=0.140)
    assert len(r_skew) > 80 and r_skew.report["remaining_collisions"] == 0

    r_rhomb = tile_courses("barrel", courses="rhombus", angle=45.0, bricks=Brick(0.24, 0.12, 0.055), spacing=0.140)
    assert len(r_rhomb) > 60 and r_rhomb.report["remaining_collisions"] == 0


def test_compas_nurbs_equivalence_and_mesh_ops(tmp_path: Path):
    # Exact rational NURBS equivalence: Laika C++ vs Python Cox-de Boor
    srf = barrel_vault(span=2.2, rise=0.75, depth=2.0)
    cpp = load_stereotomy_cpp(auto_build=False)
    args = _surface_to_cpp_args(srf)
    uvs = [(0.15, 0.25), (0.5, 0.5), (0.85, 0.75)]
    ev = cpp.evaluate_nurbs_surface(
        args["cvs"], args["nu"], args["nv"], args["deg_u"], args["deg_v"],
        args["weights"], args["knots_u"], args["knots_v"], args["mults_u"], args["mults_v"],
        uvs, args["flip_normal"],
    )
    for (u, v), pt_cpp in zip(uvs, ev["points"]):
        assert np.allclose(pt_cpp, srf.eval(u, v), atol=1e-6)

    # 2D COMPAS Point grid + COMPAS Plane border clipping
    grid = [
        [Point(x, y, 0.35 * (1.0 - (x / 1.1) ** 2)) for y in np.linspace(0.0, 1.8, 5)]
        for x in np.linspace(-1.0, 1.0, 5)
    ]
    planes = [Plane(Point(-1.0, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)), Plane(Point(1.0, 0.0, 0.0), Vector(1.0, 0.0, 0.0))]
    res = tile_bond(grid, "stretcher", planes=planes, courses_pos=4, courses_neg=4, bricks_pos=4, bricks_neg=4)
    assert len(res) > 25 and res.count_collisions() == 0

    # Standalone cut_bricks & cull_bricks on COMPAS Meshes
    trimmed = cut_bricks(res.bricks, [Plane(Point(0.5, 0.0, 0.0), Vector(1.0, 0.0, 0.0))])
    assert 0 < len(trimmed) < len(res)

    b1 = Mesh.from_vertices_and_faces(
        [[-0.06, -0.06, 0], [0.19, -0.06, 0], [0.19, 0.06, 0], [-0.06, 0.06, 0],
         [-0.06, -0.06, 0.06], [0.19, -0.06, 0.06], [0.19, 0.06, 0.06], [-0.06, 0.06, 0.06]],
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
    )
    b1.attributes.update({"dims": [0.25, 0.12, 0.06], "mortar": 0.012, "surface_normal": Vector(0, 0, 1)})
    b2 = Mesh.from_vertices_and_faces(
        [[-0.06, -0.06, 0], [0.06, -0.06, 0], [0.06, 0.19, 0], [-0.06, 0.19, 0],
         [-0.06, -0.06, 0.06], [0.06, -0.06, 0.06], [0.06, 0.19, 0.06], [-0.06, 0.19, 0.06]],
        [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]],
    )
    b2.attributes.update({"dims": [0.25, 0.12, 0.06], "mortar": 0.012, "surface_normal": Vector(0, 0, 1)})
    assert count_collisions([b1, b2]) == 1
    culled = cull_bricks([b1, b2], mode="bisect", mortar=0.012)
    assert len(culled) == 2 and culled.count_collisions() == 0

    # Preset surface mesh sampling + Table 5 exporters via TilingResult methods
    webs = surface_mesh("cross_vault", nu=12, nv=12)
    assert len(webs) == 4 and all(w.number_of_faces() > 20 for w in webs)

    la = tmp_path / "vault_la.txt"
    obj = tmp_path / "vault.obj"
    dem = tmp_path / "vault_dem.txt"
    res.export_limit_analysis(str(la))
    res.export_obj(str(obj))
    res.export_dem(str(dem))
    assert la.stat().st_size > 400 and obj.stat().st_size > 400 and dem.stat().st_size > 400


def test_tier3_sota_family_and_precision_audit():
    # 1. Tapered cut-stone voussoirs on catenary sail vault
    r_vous = tile_voussoirs("sail_vault", nu=10, nv=10, thickness=0.12, mortar=0.002)
    assert len(r_vous) > 70 and r_vous.count_collisions() == 0
    aud = audit_tiling("sail_vault", r_vous)
    assert aud["collisions"] == 0 and aud["bedding_p95_mm"] < 15.0 and aud["unique_k_types"] >= 1

    # 2. Curved Abeille topological interlocking on barrel vault
    r_abe = tile_abeille("barrel", nu=8, nv=8, thickness=0.09, tilt=18.0, mortar=0.002)
    assert len(r_abe) >= 60 and r_abe.count_collisions() == 0

    # 3. Equal-edge-length Chebyshev net on freeform dome
    r_cheb = tile_chebyshev("freeform_dome", edge_length=0.24, max_steps=7)
    assert len(r_cheb) > 25 and r_cheb.count_collisions() == 0
    assert r_cheb.report["max_edge_error_mm"] < 6.0

    # 4. Curved hexagonal / Lloyd-relaxed Voronoi masonry on mixed-curvature wave shell
    r_hex = tile_hexagonal("wave_shell", radius=0.16, lloyd_iters=4)
    assert len(r_hex) > 50 and r_hex.count_collisions() == 0

    # 5. Asymptotic-curve aligned courses on hyperbolic paraboloid (K < 0)
    r_asym = tile_courses("hypar_saddle", courses="asymptotic_1", bricks=Brick(0.22, 0.11, 0.035), spacing=0.16)
    assert len(r_asym) > 40 and r_asym.count_collisions() == 0
    assert len(r_asym.curves) >= 5

    # 6. Support-anchored start + whole-brick perimeter border_frame (clean flush borders, 0 collisions!)
    r_sup = tile_bond("freeform_dome", "stretcher", anchor="support", border_frame=True)
    frame_bricks = [m for m in r_sup.bricks if m.attributes["brick_type"] == "F"]
    assert len(frame_bricks) >= 30 and len(r_sup) > 150 and r_sup.count_collisions() == 0

    r_herr_f = tile_bond("hypar_saddle", "herringbone", yaw=45.0, border_frame=True, n_rows=14, n_cols=14)
    assert len(r_herr_f) > 80 and r_herr_f.count_collisions() == 0

    r_cheb_f = tile_chebyshev("freeform_dome", edge_length=0.24, max_steps=9, border_frame=True)
    assert len(r_cheb_f) > 80 and r_cheb_f.count_collisions() == 0

