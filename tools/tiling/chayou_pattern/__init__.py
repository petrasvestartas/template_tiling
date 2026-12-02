"""Chaoyu Du (IASS 2023) MILP Tile-Patterning & Materialisation Integration for `template_tiling`.

Provides:
- Legacy COMPAS 1.x T-mesh loaders & Union-Find manifold QuadriFlow shell recovery (`load_chayou_tmesh`).
- Rhino `.3dm` & Grasshopper `.gh` materialisation loader & deflate script decoder (`load_materialisation_3dm`).
- Gurobi-free `scipy.optimize.milp` (HiGHS) optimal 2:1 brick-pairing (`solve_graph_pairing`, `solve_mesh_pairing`)
  supporting ``"max_coverage"``, ``"running_bond"``, and ``"herringbone"`` modes.
- Surface quad-remeshing (`quad_mesh_from_triangles`, `subdivide_quad_mesh`) and bug-fixed Dynamic Relaxation
  (`regularize_quad_shell_dr`).
- Solid 3D masonry prism extrusion with 0-collision guarantee (`extrude_paired_bricks`, `extrude_tmesh_bricks`)
  and native bridges to `template_tiling`'s Signed-Heat course tiler (`tile_shell_signed_heat`) and
  C++23 Laika stereotomy engine (`tile_shell_stereotomy`).
"""

from .loaders import (
    DATA_DIR,
    ChayouTMeshData,
    MaterialisationData,
    decode_materialisation_gh,
    load_chayou_benchmark_graphs,
    load_chayou_tmesh,
    load_materialisation_3dm,
)
from .milp_pairing import (
    PairingMode,
    PairingResult,
    quad_mesh_from_triangles,
    regularize_quad_shell_dr,
    solve_graph_pairing,
    solve_mesh_pairing,
    subdivide_quad_mesh,
)
from .extrude_and_bridge import (
    count_brick_collisions,
    extrude_paired_bricks,
    extrude_tmesh_bricks,
    tile_shell_signed_heat,
    tile_shell_stereotomy,
)

__all__ = [
    "DATA_DIR",
    "ChayouTMeshData",
    "MaterialisationData",
    "PairingMode",
    "PairingResult",
    "load_chayou_tmesh",
    "load_chayou_benchmark_graphs",
    "load_materialisation_3dm",
    "decode_materialisation_gh",
    "solve_graph_pairing",
    "solve_mesh_pairing",
    "quad_mesh_from_triangles",
    "subdivide_quad_mesh",
    "regularize_quad_shell_dr",
    "extrude_paired_bricks",
    "extrude_tmesh_bricks",
    "tile_shell_signed_heat",
    "tile_shell_stereotomy",
    "count_brick_collisions",
]
