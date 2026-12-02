"""Unit tests for the standalone PoliBrick (2025) & Brick Pattern (2017) stereotomy package."""

from __future__ import annotations

import os
import sys
import tempfile
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOLS_TILING = os.path.join(REPO_ROOT, "tools", "tiling")
if TOOLS_TILING not in sys.path:
    sys.path.insert(0, TOOLS_TILING)

from stereotomy import (
    BrickData,
    BrickPatternMarcher,
    CrvOnSrf,
    CullIntersection,
    Cutter,
    PattGenerator,
    Solver,
    barrel_vault,
    cross_vault_webs,
    export_dem_3dec,
    export_fem_obj,
    export_limit_analysis,
    export_robotic_json,
    freeform_catalan_shell,
    helicoidal_skew_arch,
    hemispherical_dome,
    neighbor_offset_table,
    novi_ligure_barrel_vault,
    project_direction_to_tangent_plane,
)


def test_patt_generator_syntax():
    # PoliBrick Fig. 12: AB2 + S2 + A == ABABSSA
    assert PattGenerator.expand("AB2 + S2 + A") == "ABABSSA"
    # PoliBrick Fig. 19: ((A*2 + B)*5 + AA)*2
    expected = ("AAB" * 5 + "AA") * 2
    assert PattGenerator.expand("((A*2 + B)*5 + AA)*2") == expected
    # PoliBrick Fig. 20: ((S*2 + C)*5 + SS)*2
    expected2 = ("SSC" * 5 + "SS") * 2
    assert PattGenerator.expand("((S*2 + C)*5 + SS)*2") == expected2
    assert PattGenerator.expand("AB", repeat=3, plus="S2") == "ABABABSS"


def test_nurbs_outward_normals_and_closest_point():
    for srf in [
        novi_ligure_barrel_vault(),
        barrel_vault(),
        cross_vault_webs()[0],
        hemispherical_dome(),
        helicoidal_skew_arch(),
        freeform_catalan_shell(),
    ]:
        p, eu, ev, n = srf.frame(0.5, 0.5)
        assert abs(np.linalg.norm(n) - 1.0) < 1e-9
        assert abs(np.dot(eu, n)) < 1e-9
        assert abs(np.dot(ev, n)) < 1e-9
        assert n[2] > 0.0, f"Expected outward +z normal at crown for {srf.name}, got {n}"
        u, v, p_proj = srf.closest_uv(p + 0.05 * n)
        assert np.linalg.norm(p_proj - p) < 2e-3, f"closest_uv drift on {srf.name}"


def test_polibrick_tf_rotation_mask_and_modes():
    srf = barrel_vault(span=2.4, rise=0.7, depth=1.2)
    crvs = CrvOnSrf.parallel_courses(srf, direction="v", spacing=0.28)
    lib = {
        "A": BrickData("A", u=0.20, v=0.10, w=0.05, mortar=0.01, alpha=90.0, alpha_pattern="TF")
    }
    bricks = Solver.solve(crvs[:2], ["A"], lib)
    assert len(bricks) >= 6
    # Verify alternating 0 deg / 90 deg yaw along first course (Fig. 10)
    c0 = [b for b in bricks if b.course_idx == crvs[0].course_idx]
    dot01 = abs(float(np.dot(c0[0].frame[:3, 0], c0[1].frame[:3, 0])))
    assert dot01 < 0.15, f"Expected ~90 deg TF alternation, got |dot|={dot01}"

    # Verify both CullIntersection modes (bisect and priority) produce 0 collisions
    for mode in ("bisect", "priority"):
        resolved, rep = CullIntersection.resolve(bricks, mode=mode, mortar_clearance=0.008)
        assert rep.remaining_collisions == 0, f"mode={mode} left {rep.remaining_collisions} collisions"
        assert len(resolved) > 0


def test_brick_pattern_table1_and_marching():
    tbl = neighbor_offset_table(a=0.12, b=0.0575, d=0.01)
    assert len(tbl) == 16
    assert abs(tbl[1][0] - (0.24 + 0.01)) < 1e-12
    assert abs(tbl[2][2] - 90.0) < 1e-12

    # Tangent projection preserves orthogonality to surface normal
    n = np.array([0.2, -0.3, 0.9327379])
    n /= np.linalg.norm(n)
    d_proj = project_direction_to_tangent_plane(np.array([1.0, 0.0, 0.2]), n)
    assert abs(np.dot(d_proj, n)) < 1e-12
    assert abs(np.linalg.norm(d_proj) - 1.0) < 1e-12

    srf = freeform_catalan_shell()
    marcher = BrickPatternMarcher(srf, brick_dims=(0.24, 0.115, 0.03), mortar=0.01)
    s_bricks, s_rep = marcher.stretcher_bond(courses_pos=4, courses_neg=4, bricks_pos=4, bricks_neg=4)
    assert len(s_bricks) > 30 and s_rep.remaining_collisions == 0

    h_bricks, h_rep = marcher.herringbone_bond(n_rows=6, n_cols=8)
    assert len(h_bricks) > 25 and h_rep.remaining_collisions == 0


def test_exporters():
    srf = barrel_vault(span=2.0, rise=0.6, depth=1.0)
    crvs = CrvOnSrf.parallel_courses(srf, direction="u", spacing=0.14)
    lib = {"A": BrickData("A", u=0.22, v=0.11, w=0.05, mortar=0.01)}
    bricks = Cutter.cut_borders(Solver.solve(crvs, ["A"], lib), srf.boundary_planes)
    bricks, rep = CullIntersection.resolve(bricks, mode="bisect")
    assert rep.remaining_collisions == 0

    with tempfile.TemporaryDirectory() as tmp:
        r_obj = export_fem_obj(bricks, os.path.join(tmp, "m.obj"))
        r_dem = export_dem_3dec(bricks, os.path.join(tmp, "m.dem"))
        r_la = export_limit_analysis(bricks, os.path.join(tmp, "m.la"))
        r_rob = export_robotic_json(bricks, os.path.join(tmp, "m.json"))
        assert r_obj["triangles"] > 0
        assert r_dem["bricks"] == len(bricks)
        assert r_la["elements"] == len(bricks) and r_la["interfaces"] > 0
        assert r_rob["bricks"] == len(bricks)


if __name__ == "__main__":
    test_patt_generator_syntax()
    test_nurbs_outward_normals_and_closest_point()
    test_polibrick_tf_rotation_mask_and_modes()
    test_brick_pattern_table1_and_marching()
    test_exporters()
    print("ALL STEREOTOMY UNIT TESTS PASSED!")
