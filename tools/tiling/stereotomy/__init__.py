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
    CompasTilingResult,
    brick_dict_to_compas_mesh,
    bricks_to_compas_meshes,
    bricks_to_merged_compas_mesh,
    compas_meshes_to_brick_dicts,
    compas_nurbs_to_cpp_args,
    compas_planes_to_cpp,
    count_compas_brick_collisions,
    cull_compas_bricks,
    sample_preset_surface_to_compas,
    tile_compas_nurbs_brick_pattern,
    tile_compas_nurbs_polibrick,
    tile_preset_brick_pattern_to_compas,
    tile_preset_polibrick_to_compas,
)

__all__ = [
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
    "is_cpp_available",
    "load_stereotomy_cpp",
    "CompasTilingResult",
    "brick_dict_to_compas_mesh",
    "bricks_to_compas_meshes",
    "bricks_to_merged_compas_mesh",
    "compas_meshes_to_brick_dicts",
    "compas_nurbs_to_cpp_args",
    "compas_planes_to_cpp",
    "count_compas_brick_collisions",
    "cull_compas_bricks",
    "sample_preset_surface_to_compas",
    "tile_compas_nurbs_brick_pattern",
    "tile_compas_nurbs_polibrick",
    "tile_preset_brick_pattern_to_compas",
    "tile_preset_polibrick_to_compas",
]
