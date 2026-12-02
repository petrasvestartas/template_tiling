"""Standalone parametric masonry stereotomy package.

Implements two separate surface-tiling algorithms from the literature:
  1. PoliBrick (Pourfouladi, Pingaro & Valente, Computers and Structures 2025)
     — Curve-driven alphabetic grammar + 6 components (CrvOnSrf, PattGenerator,
       BrickData, Solver, Cutter, CullIntersection).
  2. Brick Pattern (Rajabzadeh & Sassone, Nexus Network Journal 2017)
     — Incremental surface-marching bricklaying with 16-neighbor offset lattice,
       tangent-plane direction projection, and Special Bricks cutting.
"""

from .nurbs import (
    NURBSSurface,
    barrel_vault,
    cross_vault_webs,
    freeform_catalan_shell,
    helicoidal_skew_arch,
    hemispherical_dome,
    novi_ligure_barrel_vault,
)
from .polyhedron import (
    AABBTree,
    ConvexBrick,
    clip_brick_halfspace,
    make_box_brick,
    sat_penetration,
)
from .polibrick import (
    BrickData,
    CrvOnSrf,
    CullIntersection,
    CullReport,
    Cutter,
    PattGenerator,
    Solver,
    SurfaceCurve,
)
from .brick_pattern import (
    BrickPatternMarcher,
    MarchingReport,
    neighbor_offset_table,
    project_direction_to_tangent_plane,
    special_brick_cut,
)
from .exporters import (
    export_dem_3dec,
    export_fem_obj,
    export_limit_analysis,
    export_robotic_json,
)
from .guastavino_stairs import (
    GuastavinoStairModel,
    StairPart,
    build_all_guastavino_stairs,
)
from .cpp_ext import is_cpp_available, load_stereotomy_cpp
from .compas_bridge import (
    Brick,
    Layer,
    TilingResult,
    audit_tiling,
    count_collisions,
    cull_bricks,
    cut_bricks,
    expand_pattern,
    surface_mesh,
    tile_abeille,
    tile_bond,
    tile_chain,
    tile_chebyshev,
    tile_courses,
    tile_hexagonal,
    tile_voussoirs,
)

__all__ = [
    "Brick",
    "Layer",
    "TilingResult",
    "tile_bond",
    "tile_chain",
    "tile_courses",
    "tile_voussoirs",
    "tile_abeille",
    "tile_chebyshev",
    "tile_hexagonal",
    "audit_tiling",
    "cull_bricks",
    "cut_bricks",
    "count_collisions",
    "surface_mesh",
    "expand_pattern",
    "is_cpp_available",
    "load_stereotomy_cpp",
    "NURBSSurface",
    "novi_ligure_barrel_vault",
    "barrel_vault",
    "cross_vault_webs",
    "hemispherical_dome",
    "helicoidal_skew_arch",
    "freeform_catalan_shell",
    "ConvexBrick",
    "AABBTree",
    "make_box_brick",
    "clip_brick_halfspace",
    "sat_penetration",
    "SurfaceCurve",
    "CrvOnSrf",
    "PattGenerator",
    "BrickData",
    "Solver",
    "Cutter",
    "CullIntersection",
    "CullReport",
    "BrickPatternMarcher",
    "MarchingReport",
    "neighbor_offset_table",
    "project_direction_to_tangent_plane",
    "special_brick_cut",
    "export_fem_obj",
    "export_dem_3dec",
    "export_limit_analysis",
    "export_robotic_json",
    "GuastavinoStairModel",
    "StairPart",
    "build_all_guastavino_stairs",
]
