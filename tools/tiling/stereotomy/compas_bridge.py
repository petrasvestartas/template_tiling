"""COMPAS bridge wrapping the C++23 Laika-kernel `_stereotomy_cpp` nanobind entry functions.

All heavy geometry operations (NURBS evaluation, B-spline curve fitting, Laika SpatialRTree
broad-phase culling, exact 3D convex half-space clipping, PoliBrick Figs. 3-7 bisect cutting,
and Rajabzadeh & Sassone 2017 Table 1 tangent-plane marching) execute in C++23 on `laika_cpp`.
This module converts seamlessly between COMPAS objects (`NurbsSurface`, `Point`, `Plane`,
`Polyline`, `Mesh`) and the simple nanobind entry functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
from compas.datastructures import Mesh
from compas.geometry import Plane, Point, Polyline, Vector

from .cpp_ext import load_stereotomy_cpp


@dataclass
class CompasTilingResult:
    """Structured COMPAS result returned by the C++23 Laika stereotomy engine."""

    brick_meshes: List[Mesh]
    merged_mesh: Mesh
    curves: List[Polyline]
    raw_bricks: List[Dict[str, Any]]
    report: Dict[str, Any]


def _extract_knots_and_mults(knotvector: Sequence[float], tol: float = 1e-10) -> Tuple[List[float], List[int]]:
    """Convert a full non-decreasing knot vector into (distinct_knots, multiplicities)."""
    if knotvector is None or len(knotvector) == 0:
        return [], []
    knots: List[float] = [float(knotvector[0])]
    mults: List[int] = [1]
    for k in knotvector[1:]:
        kf = float(k)
        if abs(kf - knots[-1]) <= tol:
            mults[-1] += 1
        else:
            knots.append(kf)
            mults.append(1)
    return knots, mults


def compas_planes_to_cpp(
    planes: Optional[Sequence[Union[Plane, Tuple[Sequence[float], Sequence[float]], Dict[str, Any]]]]
) -> List[Dict[str, List[float]]]:
    """Convert COMPAS `Plane` objects or `(origin, normal)` pairs to C++ boundary plane dicts."""
    if not planes:
        return []
    out: List[Dict[str, List[float]]] = []
    for pl in planes:
        if isinstance(pl, Plane):
            out.append(
                {
                    "origin": [float(pl.point.x), float(pl.point.y), float(pl.point.z)],
                    "outward_normal": [float(pl.normal.x), float(pl.normal.y), float(pl.normal.z)],
                }
            )
        elif isinstance(pl, dict):
            out.append(
                {
                    "origin": [float(v) for v in pl["origin"]],
                    "outward_normal": [float(v) for v in pl["outward_normal"]],
                }
            )
        else:
            origin, normal = pl
            out.append(
                {
                    "origin": [float(v) for v in origin],
                    "outward_normal": [float(v) for v in normal],
                }
            )
    return out


def compas_nurbs_to_cpp_args(
    surface: Any,
    flip_normal: bool = False,
    boundary_planes: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    """Extract Laika-compatible NURBS arguments from a COMPAS `NurbsSurface`, our `NURBSSurface`,
    or a 2D grid of `compas.geometry.Point` / `(x, y, z)` control points.

    Supports:
      * `compas.geometry.NurbsSurface` (e.g. `compas_occ` / `compas_rhino` / duck-typed)
      * `tools.tiling.stereotomy.nurbs.NURBSSurface`
      * A 2D list/array of control points `pts[iu][iv]` (clamped bicubic by default)
    """
    cvs_flat: List[List[float]] = []
    weights_flat: List[float] = []
    knots_u: List[float] = []
    knots_v: List[float] = []
    mults_u: List[int] = []
    mults_v: List[int] = []
    deg_u = 3
    deg_v = 3
    nu = 0
    nv = 0
    inferred_planes = list(boundary_planes) if boundary_planes is not None else []

    if hasattr(surface, "ctrl") and hasattr(surface, "degree_u") and hasattr(surface, "degree_v"):
        # Our native stereotomy.nurbs.NURBSSurface (shape: (nu, nv, 3))
        cp = np.asarray(surface.ctrl, dtype=float)
        nu, nv = int(cp.shape[0]), int(cp.shape[1])
        deg_u, deg_v = int(surface.degree_u), int(surface.degree_v)
        for iu in range(nu):
            for iv in range(nv):
                cvs_flat.append([float(cp[iu, iv, 0]), float(cp[iu, iv, 1]), float(cp[iu, iv, 2])])
        if getattr(surface, "weights", None) is not None:
            w = np.asarray(surface.weights, dtype=float)
            for iu in range(nu):
                for iv in range(nv):
                    weights_flat.append(float(w[iu, iv]))
        if getattr(surface, "knots_u", None) is not None:
            knots_u, mults_u = _extract_knots_and_mults(surface.knots_u)
        if getattr(surface, "knots_v", None) is not None:
            knots_v, mults_v = _extract_knots_and_mults(surface.knots_v)
        if not inferred_planes and getattr(surface, "boundary_planes", None):
            inferred_planes = list(surface.boundary_planes)
        flip_normal = bool(flip_normal or getattr(surface, "flip_normal", False))

    elif hasattr(surface, "points") and (hasattr(surface, "degree_u") or hasattr(surface, "u_degree")):
        # COMPAS 2.x NurbsSurface (points is 2D grid indexed [iu][iv] or [iv][iu]; COMPAS uses [iu][iv])
        pts = surface.points
        nu = len(pts)
        nv = len(pts[0])
        deg_u = int(getattr(surface, "degree_u", getattr(surface, "u_degree", min(3, nu - 1))))
        deg_v = int(getattr(surface, "degree_v", getattr(surface, "v_degree", min(3, nv - 1))))
        for iu in range(nu):
            for iv in range(nv):
                p = pts[iu][iv]
                cvs_flat.append([float(p[0]), float(p[1]), float(p[2])])
        w_attr = getattr(surface, "weights", None)
        if w_attr is not None:
            for iu in range(nu):
                for iv in range(nv):
                    weights_flat.append(float(w_attr[iu][iv]))
        ku_attr = getattr(surface, "knots_u", getattr(surface, "u_knots", None))
        kv_attr = getattr(surface, "knots_v", getattr(surface, "v_knots", None))
        mu_attr = getattr(surface, "mults_u", getattr(surface, "u_mults", None))
        mv_attr = getattr(surface, "mults_v", getattr(surface, "v_mults", None))
        if ku_attr is not None and mu_attr is not None:
            knots_u = [float(k) for k in ku_attr]
            mults_u = [int(m) for m in mu_attr]
        elif getattr(surface, "knotvector_u", None) is not None:
            knots_u, mults_u = _extract_knots_and_mults(surface.knotvector_u)
        if kv_attr is not None and mv_attr is not None:
            knots_v = [float(k) for k in kv_attr]
            mults_v = [int(m) for m in mv_attr]
        elif getattr(surface, "knotvector_v", None) is not None:
            knots_v, mults_v = _extract_knots_and_mults(surface.knotvector_v)

    else:
        # Plain 2D grid of COMPAS Points or (x, y, z) coordinates
        grid = list(surface)
        nu = len(grid)
        nv = len(grid[0])
        deg_u = min(3, nu - 1)
        deg_v = min(3, nv - 1)
        for iu in range(nu):
            for iv in range(nv):
                p = grid[iu][iv]
                cvs_flat.append([float(p[0]), float(p[1]), float(p[2])])

    return {
        "cvs": cvs_flat,
        "nu": nu,
        "nv": nv,
        "deg_u": deg_u,
        "deg_v": deg_v,
        "weights": weights_flat,
        "knots_u": knots_u,
        "knots_v": knots_v,
        "mults_u": mults_u,
        "mults_v": mults_v,
        "flip_normal": bool(flip_normal),
        "boundary_planes": compas_planes_to_cpp(inferred_planes),
    }


def brick_dict_to_compas_mesh(brick: Dict[str, Any]) -> Mesh:
    """Convert a single C++ brick dictionary into a `compas.datastructures.Mesh` with metadata."""
    mesh = Mesh.from_vertices_and_faces(brick["vertices"], brick["faces"])
    mesh.attributes.update(
        {
            "brick_type": brick.get("brick_type", "A"),
            "layer": int(brick.get("layer", 0)),
            "course_idx": int(brick.get("course_idx", 0)),
            "brick_idx": int(brick.get("brick_idx", 0)),
            "clipped": bool(brick.get("clipped", False)),
            "mortar": float(brick.get("mortar", 0.010)),
            "dims": list(brick.get("dims", [0.25, 0.12, 0.055])),
            "surface_normal": Vector(*brick.get("surface_normal", [0.0, 0.0, 1.0])),
            "volume": float(brick.get("volume", 0.0)),
            "centroid": Point(*brick.get("centroid", [0.0, 0.0, 0.0])),
        }
    )
    return mesh


def bricks_to_compas_meshes(bricks: Sequence[Dict[str, Any]]) -> List[Mesh]:
    """Convert a list of C++ brick dicts into a list of individual COMPAS `Mesh` objects."""
    return [brick_dict_to_compas_mesh(b) for b in bricks]


def bricks_to_merged_compas_mesh(bricks: Sequence[Dict[str, Any]]) -> Mesh:
    """Merge all brick polyhedra into a single COMPAS `Mesh` (fast viewer/export representation)."""
    all_verts: List[List[float]] = []
    all_faces: List[List[int]] = []
    offset = 0
    for b in bricks:
        verts = b["vertices"]
        all_verts.extend(verts)
        for f in b["faces"]:
            all_faces.append([int(i) + offset for i in f])
        offset += len(verts)
    mesh = Mesh.from_vertices_and_faces(all_verts, all_faces)
    mesh.attributes["brick_count"] = len(bricks)
    return mesh


def compas_meshes_to_brick_dicts(meshes: Sequence[Mesh]) -> List[Dict[str, Any]]:
    """Convert COMPAS brick `Mesh` objects back into C++ brick dicts for R-tree culling or export."""
    out: List[Dict[str, Any]] = []
    for idx, mesh in enumerate(meshes):
        vkeys = list(mesh.vertices())
        key_to_idx = {vk: i for i, vk in enumerate(vkeys)}
        verts = [list(mesh.vertex_coordinates(vk)) for vk in vkeys]
        faces = [[key_to_idx[vk] for vk in mesh.face_vertices(fk)] for fk in mesh.faces()]
        sn = mesh.attributes.get("surface_normal", [0.0, 0.0, 1.0])
        if isinstance(sn, Vector):
            sn = [float(sn.x), float(sn.y), float(sn.z)]
        out.append(
            {
                "vertices": verts,
                "faces": faces,
                "surface_normal": [float(sn[0]), float(sn[1]), float(sn[2])],
                "dims": [float(v) for v in mesh.attributes.get("dims", [0.25, 0.12, 0.055])],
                "mortar": float(mesh.attributes.get("mortar", 0.010)),
                "brick_type": str(mesh.attributes.get("brick_type", "A")),
                "layer": int(mesh.attributes.get("layer", 0)),
                "course_idx": int(mesh.attributes.get("course_idx", 0)),
                "brick_idx": int(mesh.attributes.get("brick_idx", idx)),
                "clipped": bool(mesh.attributes.get("clipped", False)),
            }
        )
    return out


def _wrap_result(raw: Dict[str, Any]) -> CompasTilingResult:
    raw_bricks = raw.get("bricks", [])
    brick_meshes = bricks_to_compas_meshes(raw_bricks)
    merged = bricks_to_merged_compas_mesh(raw_bricks)
    curves = [
        Polyline([Point(*p) for p in crv["points"]])
        for crv in raw.get("curves", [])
        if len(crv.get("points", [])) >= 2
    ]
    return CompasTilingResult(
        brick_meshes=brick_meshes,
        merged_mesh=merged,
        curves=curves,
        raw_bricks=raw_bricks,
        report=dict(raw.get("report", {})),
    )


def _normalize_brick_library(brick_library: Optional[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    if not brick_library:
        return {}
    out: Dict[str, Dict[str, Any]] = {}
    for k, v in brick_library.items():
        if isinstance(v, dict):
            out[str(k)] = dict(v)
        else:
            # Support stereotomy.polibrick.BrickData dataclass seamlessly
            out[str(k)] = {
                "name": getattr(v, "name", str(k)),
                "u": float(getattr(v, "u", 0.25)),
                "v": float(getattr(v, "v", 0.12)),
                "w": float(getattr(v, "w", 0.055)),
                "mortar": float(getattr(v, "mortar", 0.010)),
                "alpha": float(getattr(v, "alpha", 0.0)),
                "beta": float(getattr(v, "beta", 0.0)),
                "gamma": float(getattr(v, "gamma", 0.0)),
                "delta": float(getattr(v, "delta", 0.0)),
                "epsilon": float(getattr(v, "epsilon", 0.0)),
                "z_offset": float(getattr(v, "z_offset", 0.0)),
                "alpha_pattern": str(getattr(v, "alpha_pattern", "T")),
                "beta_pattern": str(getattr(v, "beta_pattern", "T")),
                "gamma_pattern": str(getattr(v, "gamma_pattern", "T")),
                "delta_pattern": str(getattr(v, "delta_pattern", "T")),
                "epsilon_pattern": str(getattr(v, "epsilon_pattern", "T")),
                "is_gap": bool(getattr(v, "is_gap", False)),
                "curve_step": float(getattr(v, "curve_step", -1.0) or -1.0),
            }
    return out


# ---------------------------------------------------------------------------
# High-level COMPAS entry functions backed by C++23 Laika kernel
# ---------------------------------------------------------------------------


def tile_compas_nurbs_polibrick(
    surface: Any,
    *,
    curve_mode: str = "parallel",
    curve_params: Optional[Dict[str, Any]] = None,
    patterns: Sequence[str] = ("A",),
    brick_library: Optional[Dict[str, Any]] = None,
    layers_cfg: Optional[Sequence[Dict[str, Any]]] = None,
    cull_mode: str = "bisect",
    mortar_clearance: float = -1.0,
    same_layer_only: bool = True,
    border_inset: float = 0.0,
    min_vol_ratio: float = 0.10,
    z_centered: bool = False,
    flip_normal: bool = False,
    boundary_planes: Optional[Sequence[Any]] = None,
) -> CompasTilingResult:
    """Run the PoliBrick (2025) 6-component pipeline in C++ (Laika) and return COMPAS Meshes."""
    cpp = load_stereotomy_cpp()
    srf_args = compas_nurbs_to_cpp_args(surface, flip_normal=flip_normal, boundary_planes=boundary_planes)
    raw = cpp.polibrick_tile_nurbs(
        **srf_args,
        curve_mode=curve_mode,
        curve_params=dict(curve_params or {}),
        patterns=list(patterns),
        brick_library=_normalize_brick_library(brick_library),
        layers_cfg=list(layers_cfg or []),
        cull_mode=cull_mode,
        mortar_clearance=float(mortar_clearance),
        same_layer_only=bool(same_layer_only),
        border_inset=float(border_inset),
        min_vol_ratio=float(min_vol_ratio),
        z_centered=bool(z_centered),
    )
    return _wrap_result(raw)


def tile_preset_polibrick_to_compas(
    preset_name: str,
    *,
    preset_params: Optional[Dict[str, Any]] = None,
    curve_mode: str = "parallel",
    curve_params: Optional[Dict[str, Any]] = None,
    patterns: Sequence[str] = ("A",),
    brick_library: Optional[Dict[str, Any]] = None,
    layers_cfg: Optional[Sequence[Dict[str, Any]]] = None,
    cull_mode: str = "bisect",
    mortar_clearance: float = -1.0,
    same_layer_only: bool = True,
    border_inset: float = 0.0,
    min_vol_ratio: float = 0.10,
    z_centered: bool = False,
) -> CompasTilingResult:
    """Run PoliBrick (2025) on a built-in Laika NURBS preset and return COMPAS Meshes."""
    cpp = load_stereotomy_cpp()
    raw = cpp.polibrick_tile_preset(
        preset_name=preset_name,
        preset_params=dict(preset_params or {}),
        curve_mode=curve_mode,
        curve_params=dict(curve_params or {}),
        patterns=list(patterns),
        brick_library=_normalize_brick_library(brick_library),
        layers_cfg=list(layers_cfg or []),
        cull_mode=cull_mode,
        mortar_clearance=float(mortar_clearance),
        same_layer_only=bool(same_layer_only),
        border_inset=float(border_inset),
        min_vol_ratio=float(min_vol_ratio),
        z_centered=bool(z_centered),
    )
    return _wrap_result(raw)


def tile_compas_nurbs_brick_pattern(
    surface: Any,
    *,
    mode: str = "stretcher",
    start_uv: Tuple[float, float] = (0.5, 0.5),
    yaw_deg: float = 0.0,
    brick_dims: Tuple[float, float, float] = (0.24, 0.115, 0.025),
    mortar: float = 0.010,
    layer: int = 0,
    z_offset: float = 0.0,
    counts: Optional[Dict[str, int]] = None,
    auto_cut: bool = True,
    border_inset: float = 0.0,
    min_vol_ratio: float = 0.08,
    flip_normal: bool = False,
    boundary_planes: Optional[Sequence[Any]] = None,
) -> CompasTilingResult:
    """Run Rajabzadeh & Sassone (2017) geodesic marching in C++ (Laika) and return COMPAS Meshes."""
    cpp = load_stereotomy_cpp()
    srf_args = compas_nurbs_to_cpp_args(surface, flip_normal=flip_normal, boundary_planes=boundary_planes)
    raw = cpp.brick_pattern_tile_nurbs(
        **srf_args,
        mode=mode,
        start_uv=(float(start_uv[0]), float(start_uv[1])),
        yaw_deg=float(yaw_deg),
        brick_dims=(float(brick_dims[0]), float(brick_dims[1]), float(brick_dims[2])),
        mortar=float(mortar),
        layer=int(layer),
        z_offset=float(z_offset),
        counts=dict(counts or {}),
        auto_cut=bool(auto_cut),
        border_inset=float(border_inset),
        min_vol_ratio=float(min_vol_ratio),
    )
    return _wrap_result(raw)


def tile_preset_brick_pattern_to_compas(
    preset_name: str,
    *,
    preset_params: Optional[Dict[str, Any]] = None,
    mode: str = "stretcher",
    start_uv: Tuple[float, float] = (0.5, 0.5),
    yaw_deg: float = 0.0,
    brick_dims: Tuple[float, float, float] = (0.24, 0.115, 0.025),
    mortar: float = 0.010,
    layer: int = 0,
    z_offset: float = 0.0,
    counts: Optional[Dict[str, int]] = None,
    auto_cut: bool = True,
    border_inset: float = 0.0,
    min_vol_ratio: float = 0.08,
) -> CompasTilingResult:
    """Run Brick Pattern (2017) on a built-in Laika NURBS preset and return COMPAS Meshes."""
    cpp = load_stereotomy_cpp()
    raw = cpp.brick_pattern_tile_preset(
        preset_name=preset_name,
        preset_params=dict(preset_params or {}),
        mode=mode,
        start_uv=(float(start_uv[0]), float(start_uv[1])),
        yaw_deg=float(yaw_deg),
        brick_dims=(float(brick_dims[0]), float(brick_dims[1]), float(brick_dims[2])),
        mortar=float(mortar),
        layer=int(layer),
        z_offset=float(z_offset),
        counts=dict(counts or {}),
        auto_cut=bool(auto_cut),
        border_inset=float(border_inset),
        min_vol_ratio=float(min_vol_ratio),
    )
    return _wrap_result(raw)


def cull_compas_bricks(
    meshes: Sequence[Mesh],
    *,
    mode: str = "bisect",
    mortar_clearance: float = -1.0,
    same_layer_only: bool = True,
    min_volume_ratio: float = 0.10,
    max_iters: int = 4,
) -> CompasTilingResult:
    """Resolve collisions among COMPAS brick Meshes in C++ (Laika SpatialRTree + exact clipping)."""
    cpp = load_stereotomy_cpp()
    raw = cpp.cull_intersections(
        bricks=compas_meshes_to_brick_dicts(meshes),
        mode=mode,
        mortar_clearance=float(mortar_clearance),
        same_layer_only=bool(same_layer_only),
        min_volume_ratio=float(min_volume_ratio),
        max_iters=int(max_iters),
    )
    return _wrap_result(raw)


def count_compas_brick_collisions(
    meshes: Sequence[Mesh],
    *,
    same_layer_only: bool = True,
    tol: float = 1e-4,
) -> int:
    """Count colliding pairs among COMPAS brick Meshes in O(n log n) via Laika SpatialRTree."""
    cpp = load_stereotomy_cpp()
    return int(
        cpp.count_collisions(
            bricks=compas_meshes_to_brick_dicts(meshes),
            same_layer_only=bool(same_layer_only),
            tol=float(tol),
        )
    )


def sample_preset_surface_to_compas(
    preset_name: str,
    *,
    preset_params: Optional[Dict[str, Any]] = None,
    nu: int = 25,
    nv: int = 25,
) -> List[Mesh]:
    """Sample a built-in Laika NURBS preset into COMPAS quad `Mesh` objects."""
    cpp = load_stereotomy_cpp()
    patches = cpp.sample_preset_surface(
        preset_name=preset_name,
        preset_params=dict(preset_params or {}),
        nu=int(nu),
        nv=int(nv),
    )
    meshes: List[Mesh] = []
    for p in patches:
        m = Mesh.from_vertices_and_faces(p["vertices"], p["faces"])
        m.attributes["boundary_planes"] = [
            Plane(Point(*bp["origin"]), Vector(*bp["outward_normal"]))
            for bp in p.get("boundary_planes", [])
        ]
        meshes.append(m)
    return meshes
