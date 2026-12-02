"""Unit & integration tests for `tools/tiling/chayou_pattern` (Du, Van Mele & Block, IASS 2023)."""

from __future__ import annotations

import os
import runpy
import sys

import numpy as np
import pytest
from compas.datastructures import Mesh

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TOOLS_TILING = os.path.join(REPO_ROOT, "tools", "tiling")
if TOOLS_TILING not in sys.path:
    sys.path.insert(0, TOOLS_TILING)

from chayou_pattern import (  # noqa: E402
    count_brick_collisions,
    decode_materialisation_gh,
    extrude_paired_bricks,
    extrude_tmesh_bricks,
    load_chayou_benchmark_graphs,
    load_chayou_tmesh,
    load_materialisation_3dm,
    quad_mesh_from_triangles,
    regularize_quad_shell_dr,
    solve_graph_pairing,
    solve_mesh_pairing,
    subdivide_quad_mesh,
    tile_shell_signed_heat,
    tile_shell_stereotomy,
)


def test_tmesh_loaders_and_quad_recovery():
    tm_in = load_chayou_tmesh("tmesh.json")
    assert tm_in.V.shape == (1234, 3)
    assert tm_in.duplicates_removed == 827
    assert len(tm_in.F) == 1109
    assert len(tm_in.dimer_faces) == 206
    assert len(tm_in.monomer_faces) == 1
    assert tm_in.quad_mesh.number_of_faces() == 411
    assert all(len(tm_in.quad_mesh.face_vertices(f)) == 4 for f in tm_in.quad_mesh.faces())
    assert len(tm_in.quad_mesh.vertices_on_boundaries()) == 1

    tm_out = load_chayou_tmesh("tmesh_out.json")
    assert tm_out.V.shape == (1328, 3)
    assert tm_out.duplicates_removed == 0
    assert len(tm_out.dimer_faces) == 218
    assert len(tm_out.monomer_faces) == 5
    assert tm_out.quad_mesh.number_of_faces() == 441
    assert all(len(tm_out.quad_mesh.face_vertices(f)) == 4 for f in tm_out.quad_mesh.faces())

    orig_bricks = extrude_tmesh_bricks(tm_in, thickness=0.025)
    assert len(orig_bricks) == 207
    assert count_brick_collisions(orig_bricks) == 0


def test_gurobi_benchmark_equivalence_highs():
    bench = load_chayou_benchmark_graphs()
    b3 = bench["optimal_bricks3_830"]
    res830 = solve_graph_pairing(
        b3["adj_lists"],
        border_vertices=b3["border_vertices"],
        forced_pairs=b3["forced_pairs"],
        parallel_penalty=0.2,
    )
    # Exact match to Chaoyu's Gurobi Obj = 339.3000 (match_edges.pkl has 389 pairs, HiGHS finds 391 with 2 border pairs)
    assert res830.status == 0
    assert pytest.approx(res830.objective, abs=1e-4) == 339.3000
    assert len(res830.paired_edges) >= 389
    assert res830.parallel_seams == 1

    b2 = bench["optimal_bricks2_498"]
    res498 = solve_graph_pairing(b2["adj_lists"], parallel_penalty=0.5, interior_only_objective=False)
    assert res498.status == 0
    assert len(res498.paired_edges) >= 230


def test_milp_modes_and_zero_collision_extrusion():
    tm_in = load_chayou_tmesh("tmesh.json")
    qmesh = tm_in.quad_mesh

    # Mode 1: Max coverage (411 unique quads -> 205 bricks + 1 parity monomer = 99.76% coverage)
    r_max = solve_mesh_pairing(qmesh, mode="max_coverage")
    assert r_max.status == 0
    assert len(r_max.paired_edges) == 205
    assert len(r_max.monomer_faces) == 1
    assert r_max.coverage_ratio > 0.995
    extrude_paired_bricks(qmesh, r_max, thickness=0.025, mortar=0.007)
    assert len(r_max.bricks) == 206
    assert r_max.collisions == 0

    # Mode 2: Running bond (zero parallel seams, zero interior monomers)
    qmesh_dr = regularize_quad_shell_dr(qmesh, pressure=0.55, steps=4)
    r_run = solve_mesh_pairing(qmesh_dr, mode="running_bond")
    assert r_run.status == 0
    assert r_run.parallel_seams == 0
    assert r_run.interior_monomers == 0
    assert r_run.staggered_pairs >= 250
    extrude_paired_bricks(qmesh_dr, r_run, thickness=0.025, mortar=0.007)
    assert r_run.collisions == 0

    # Mode 3: Herringbone (zero parallel seams, zero inline collinear pairs, zero interior monomers)
    r_herr = solve_mesh_pairing(qmesh_dr, mode="herringbone")
    assert r_herr.status == 0
    assert r_herr.parallel_seams == 0
    assert r_herr.inline_pairs == 0
    assert r_herr.interior_monomers == 0
    assert len(r_herr.paired_edges) >= 190
    extrude_paired_bricks(qmesh_dr, r_herr, thickness=0.025, mortar=0.007)
    assert r_herr.collisions == 0

    # Mode 4: Template-tiling Signed-Heat courses & Stereotomy Chebyshev on Chaoyu's shell
    shm = tile_shell_signed_heat(qmesh, tile_L=0.100, tile_W=0.050, tile_T=0.025, joint_nom=0.007)
    assert len(shm["bricks"]) >= 200
    assert shm["collisions"] == 0

    cheb = tile_shell_stereotomy(qmesh, pattern="chebyshev", edge_length=0.075, thickness=0.025, mortar=0.007)
    assert len(cheb["bricks"]) >= 200
    assert cheb["collisions"] == 0


def test_materialisation_3dm_and_gh_pipeline():
    gh_info = decode_materialisation_gh()
    assert gh_info["decompressed_bytes"] > 80000
    assert len(gh_info["stages"]) == 6
    assert any("mesh_in.dual()" in s for s in gh_info["scripts"])

    mat = load_materialisation_3dm()
    assert mat.funnel_shell.number_of_vertices() == 551
    assert mat.funnel_shell.number_of_faces() == 1009
    assert mat.hypar_quad_mesh.number_of_faces() == 49
    assert len(mat.dual_voussoirs) == 287
    assert isinstance(mat.dual_voussoirs[0], Mesh)

    # Blossom-MILP intrinsic tri->quad pairing + surface-grid quad remeshing + MILP pairing
    q_blossom = quad_mesh_from_triangles(mat.funnel_shell, method="blossom_milp")
    n_quads = sum(1 for f in q_blossom.faces() if len(q_blossom.face_vertices(f)) == 4)
    assert n_quads >= 480

    q_surf = quad_mesh_from_triangles(mat.funnel_shell, method="surface_grid", cell_size=0.12, angle_deg=15.0)
    r_herr = solve_mesh_pairing(q_surf, mode="herringbone")
    extrude_paired_bricks(q_surf, r_herr, thickness=0.045, mortar=0.008)
    assert len(r_herr.paired_edges) >= 120
    assert r_herr.collisions == 0

    hypar_196 = subdivide_quad_mesh(mat.hypar_quad_mesh, factor=2)
    assert hypar_196.number_of_faces() == 196
    r_hypar = solve_mesh_pairing(hypar_196, mode="running_bond")
    extrude_paired_bricks(hypar_196, r_hypar, thickness=0.065, mortar=0.012)
    assert r_hypar.parallel_seams == 0
    assert r_hypar.collisions == 0


def test_examples_run_headless():
    ex1 = os.path.join(REPO_ROOT, "examples", "chayou_pattern", "01_chayou_tiling_pattern_gallery.py")
    ns1 = runpy.run_path(ex1, init_globals={"SHOW": False})
    assert ns1["summary"]["running_bond"][2] == 0
    assert ns1["summary"]["herringbone"][2] == 0

    ex2 = os.path.join(REPO_ROOT, "examples", "chayou_pattern", "02_materialisation_3dm_tiling.py")
    ns2 = runpy.run_path(ex2, init_globals={"SHOW": False})
    assert ns2["summary"]["funnel_milp_herringbone"][2] == 0
    assert ns2["summary"]["funnel_signed_heat"][0] >= 100
    assert ns2["summary"]["funnel_signed_heat"][2] == 0
