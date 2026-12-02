"""Gallery 1: Chaoyu Du (IASS 2023) MILP Tile-Patterning + Template-Tiling on `tmesh.json` & `tmesh_out.json`.

Loads Chaoyu Du's freeform shell T-meshes from `data/chayou_tiling_pattern/`, recovers the underlying
413-quad and 441-quad manifold QuadriFlow shells, solves all three Gurobi-free HiGHS MILP brick-pairing
modes (`max_coverage`, `running_bond`, `herringbone`), extrudes 3D masonry bricks with 0 collisions,
and compares against `template_tiling`'s Signed-Heat course tiler and C++23 Laika stereotomy engine.

    python examples/chayou_pattern/01_chayou_tiling_pattern_gallery.py
"""

from __future__ import annotations

import os
import sys

import numpy as np
from compas.colors import Color
from compas.geometry import Translation

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "tools", "tiling"))
if TOOLS_ROOT not in sys.path:
    sys.path.insert(0, TOOLS_ROOT)

from chayou_pattern import (  # noqa: E402
    extrude_paired_bricks,
    extrude_tmesh_bricks,
    load_chayou_tmesh,
    regularize_quad_shell_dr,
    solve_mesh_pairing,
    tile_shell_signed_heat,
    tile_shell_stereotomy,
)

SHOW = globals().get("SHOW", True)

# 1. Load Chaoyu Du's original & DR-inflated T-meshes
tm_in = load_chayou_tmesh("tmesh.json")
tm_out = load_chayou_tmesh("tmesh_out.json")
qmesh_dr = regularize_quad_shell_dr(tm_in.quad_mesh, pressure=0.55, steps=4)

# 2. Extrude original T-mesh bricks & solve all 3 MILP modes on the recovered quad shells
orig_bricks = extrude_tmesh_bricks(tm_in, thickness=0.025)

res_max = solve_mesh_pairing(tm_in.quad_mesh, mode="max_coverage")
extrude_paired_bricks(tm_in.quad_mesh, res_max, thickness=0.025, mortar=0.007)

res_run = solve_mesh_pairing(qmesh_dr, mode="running_bond")
extrude_paired_bricks(qmesh_dr, res_run, thickness=0.025, mortar=0.007)

res_herr = solve_mesh_pairing(qmesh_dr, mode="herringbone")
extrude_paired_bricks(qmesh_dr, res_herr, thickness=0.025, mortar=0.007)

# 3. Apply `template_tiling` Signed-Heat courses & C++23 Chebyshev stereotomy to Chaoyu's shell
shm = tile_shell_signed_heat(
    tm_in.quad_mesh, tile_L=0.100, tile_W=0.050, tile_T=0.025, joint_nom=0.007, single_front=True
)
cheb = tile_shell_stereotomy(tm_in.quad_mesh, pattern="chebyshev", edge_length=0.075, thickness=0.025, mortar=0.007)

summary = {
    "tmesh_quads": tm_in.quad_mesh.number_of_faces(),
    "tmesh_out_quads": tm_out.quad_mesh.number_of_faces(),
    "orig_bricks": len(orig_bricks),
    "max_coverage": (len(res_max.paired_edges), len(res_max.monomer_faces), res_max.collisions),
    "running_bond": (len(res_run.paired_edges), len(res_run.monomer_faces), res_run.collisions),
    "herringbone": (len(res_herr.paired_edges), len(res_herr.monomer_faces), res_herr.collisions),
    "signed_heat": (len(shm["bricks"]), shm["cut_bricks"], shm["collisions"]),
    "stereotomy_chebyshev": (len(cheb["bricks"]), cheb["cut_bricks"], cheb["collisions"]),
}
print("Chaoyu Du Tiling Pattern Gallery Summary:")
for k, v in summary.items():
    print(f"  {k:22s}: {v}")

if SHOW:
    from compas_viewer import Viewer
    from compas_viewer.config import Config

    cfg = Config()
    cfg.renderer.view = "ortho"
    cfg.renderer.rendermode = "shaded"
    cfg.renderer.show_grid = False
    viewer = Viewer(config=cfg)

    C_A = Color(0.80, 0.45, 0.33)
    C_B = Color(0.88, 0.66, 0.46)
    C_M = Color(0.56, 0.27, 0.20)
    C_EDGE = Color(0.14, 0.10, 0.08)

    cases = [
        ("1_orig_tmesh", orig_bricks, (0.0, 0.0, 0.0)),
        ("2_milp_max_coverage", res_max.bricks, (2.2, 0.0, 0.0)),
        ("3_milp_running_bond", res_run.bricks, (4.4, 0.0, 0.0)),
        ("4_milp_herringbone", res_herr.bricks, (0.0, -2.0, 0.0)),
        ("5_signed_heat_courses", shm["bricks"], (2.2, -2.0, 0.0)),
        ("6_stereotomy_chebyshev", cheb["bricks"], (4.4, -2.0, 0.0)),
    ]
    for name, b_list, shift in cases:
        grp = viewer.scene.add_group(name=name)
        xf = Translation.from_vector(shift)
        for bm in b_list:
            mc = bm.transformed(xf)
            bt = mc.attributes.get("brick_type", "A")
            col = C_M if mc.attributes.get("is_monomer") else (C_A if bt == "A" else C_B)
            grp.add(mc, facecolor=col, linecolor=C_EDGE)

    viewer.show()
