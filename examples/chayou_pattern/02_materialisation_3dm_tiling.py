"""Gallery 2: Applying Chaoyu Du's MILP Tiling & Template-Tiling to `materialisation_cm.3dm` & `materialisation.3dm`.

Inspects the Rhino/Grasshopper materialisation study (`551`-vertex `1009`-triangle funnel shell,
`49`-quad hypar mesh, `10x10` NURBS Brep, and `287` dual hexagonal voussoirs from `materialisation.gh`)
and compares custom dual blocks against standardized 2:1 MILP Running-Bond, MILP Herringbone,
Signed-Heat courses, and C++23 Laika Stereotomy tilings.

    python examples/chayou_pattern/02_materialisation_3dm_tiling.py
"""

from __future__ import annotations

import os
import sys

from compas.colors import Color
from compas.geometry import Translation

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "tools", "tiling"))
if TOOLS_ROOT not in sys.path:
    sys.path.insert(0, TOOLS_ROOT)

from chayou_pattern import (  # noqa: E402
    extrude_paired_bricks,
    load_materialisation_3dm,
    quad_mesh_from_triangles,
    solve_mesh_pairing,
    subdivide_quad_mesh,
    tile_shell_signed_heat,
    tile_shell_stereotomy,
)

SHOW = globals().get("SHOW", True)

mat = load_materialisation_3dm()
print("Decoded materialisation.gh stages:")
for stage in mat.gh_pipeline["stages"]:
    print(" ", stage)

# 1. Funnel shell (3.00 x 3.00 x 1.22 m): surface-grid quad mesh + smooth-normal tapered MILP pairing
funnel_quad = quad_mesh_from_triangles(
    mat.funnel_shell, method="surface_grid", cell_size=0.115, angle_deg=22.0, min_overlap=0.005, smooth_iters=0
)

res_funnel_run = solve_mesh_pairing(funnel_quad, mode="running_bond")
extrude_paired_bricks(funnel_quad, res_funnel_run, thickness=0.036, mortar=0.009, clip_to_domain=True)

res_funnel_herr = solve_mesh_pairing(funnel_quad, mode="herringbone")
extrude_paired_bricks(funnel_quad, res_funnel_herr, thickness=0.036, mortar=0.009, clip_to_domain=True)

# 2. Signed-Heat Continuous Course Tiling on the 3.0 x 3.0 m funnel shell
shm_funnel = tile_shell_signed_heat(
    mat.funnel_shell,
    tile_L=0.160,
    tile_W=0.078,
    tile_T=0.036,
    joint_nom=0.008,
    joint_min=0.002,
    support_z_quantile=0.16,
    smooth_border=0.0,
)

# 3. Hypar 49-quad mesh (`Obj[1]`) subdivided 2x2 (`196` quads) -> MILP Herringbone
hypar_q196 = subdivide_quad_mesh(mat.hypar_quad_mesh, factor=2)
res_hypar_herr = solve_mesh_pairing(hypar_q196, mode="herringbone")
extrude_paired_bricks(hypar_q196, res_hypar_herr, thickness=0.065, mortar=0.012)

# 4. C++23 Stereotomy Herringbone on the funnel shell
stereo_funnel = tile_shell_stereotomy(
    mat.funnel_shell,
    pattern="herringbone",
    brick_L=0.220,
    brick_W=0.105,
    thickness=0.045,
    mortar=0.010,
    yaw=45.0,
    smooth_border=0.010,
)

summary = {
    "reference_dual_voussoirs": len(mat.dual_voussoirs),
    "funnel_quad_faces": funnel_quad.number_of_faces(),
    "funnel_milp_running_bond": (len(res_funnel_run.paired_edges), len(res_funnel_run.monomer_faces), res_funnel_run.collisions),
    "funnel_milp_herringbone": (len(res_funnel_herr.paired_edges), len(res_funnel_herr.monomer_faces), res_funnel_herr.collisions),
    "funnel_signed_heat": (len(shm_funnel["bricks"]), shm_funnel["cut_bricks"], shm_funnel["collisions"]),
    "funnel_stereotomy_herr": (len(stereo_funnel["bricks"]), stereo_funnel["cut_bricks"], stereo_funnel["collisions"]),
    "hypar_196q_herringbone": (len(res_hypar_herr.paired_edges), len(res_hypar_herr.monomer_faces), res_hypar_herr.collisions),
}
print("Materialisation 3DM Tiling Summary:")
for k, v in summary.items():
    print(f"  {k:26s}: {v}")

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
    C_STONE = Color(0.86, 0.82, 0.74)
    C_EDGE = Color(0.14, 0.10, 0.08)

    g0 = viewer.scene.add_group(name="1_dual_voussoirs_287")
    for bm in mat.dual_voussoirs:
        g0.add(bm, facecolor=C_STONE, linecolor=C_EDGE)

    for name, b_list, shift in [
        ("2_milp_running_bond", res_funnel_run.bricks, (3.8, 0.0, 0.0)),
        ("3_milp_herringbone", res_funnel_herr.bricks, (7.6, 0.0, 0.0)),
        ("4_signed_heat_courses", shm_funnel["bricks"], (0.0, -3.8, 0.0)),
        ("5_stereotomy_herringbone", stereo_funnel["bricks"], (3.8, -3.8, 0.0)),
    ]:
        grp = viewer.scene.add_group(name=name)
        xf = Translation.from_vector(shift)
        for bm in b_list:
            mc = bm.transformed(xf)
            bt = mc.attributes.get("brick_type", "A")
            col = C_M if mc.attributes.get("is_monomer") else (C_A if bt == "A" else C_B)
            grp.add(mc, facecolor=col, linecolor=C_EDGE)

    viewer.show()
