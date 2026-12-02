"""COMPAS-style API for C++23 masonry stereotomy backed by the Laika geometry kernel.

Organizes masonry tiling into a clean family from simple to complex:

* **Tier 1 — Direct Surface Marching** (decompiled ``Brick Pattern.rhp`` + Rajabzadeh & Sassone 2017):
  :func:`tile_bond` (``"single"``, ``"line"``, ``"stack"``, ``"stretcher"``, ``"flemish"``, ``"herringbone"``)
  and :func:`tile_chain` (``SmartStain`` waypoint chains) using exact plane-plane intersection transport.
* **Tier 2 — Curve-Driven Stereotomy** (PoliBrick, Pourfouladi et al. 2025):
  :func:`tile_courses` supporting parallel, diagonal, rhombus, and helicoidal courses, alphabetic
  shorthand patterns, 5-DOF brick rotations with ``T/F`` masks, multi-layer offsets, border clipping,
  and exact Figs. 3-7 bisect or Fig. 2b-e priority intersection culling.
* **Mesh & Analysis Utilities**:
  :func:`cull_bricks`, :func:`cut_bricks`, :func:`count_collisions`, :func:`surface_mesh`,
  and :func:`expand_pattern`.

All heavy geometry operations execute in C++23 via ``_stereotomy_cpp`` (``laika_cpp``) and return
native :class:`compas.datastructures.Mesh` and :class:`compas.geometry.Polyline` objects.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence, Tuple, Union

import numpy as np
from compas.datastructures import Mesh
from compas.geometry import Plane, Point, Polyline, Vector

from .cpp_ext import load_stereotomy_cpp

BondType = Literal["single", "line", "stack", "stretcher", "flemish", "herringbone"]
CourseType = Literal[
    "parallel", "diagonal", "rhombus", "helicoidal",
    "principal_1", "principal_2", "asymptotic_1", "asymptotic_2",
]
CullMode = Literal["bisect", "priority", "none"]
SurfaceInput = Union[str, Any]


@dataclass(frozen=True)
class Brick:
    """Brick unit dimensions, mortar thickness, and optional PoliBrick 5-DOF local transforms.

    Parameters
    ----------
    length : float
        Brick dimension along the course direction (m).
    width : float
        Brick dimension across the course direction (m).
    height : float
        Brick thickness along the surface normal (m).
    mortar : float
        Nominal mortar joint clearance (m).
    alpha, beta, gamma : float
        Local Euler rotations (deg) about normal ``z``, lateral ``y``, and tangent ``x``.
    delta, epsilon : float
        Local lateral ``y`` and tangential ``x`` translations (m).
    z_offset : float
        Additional normal offset (m).
    alpha_mask, beta_mask, gamma_mask, delta_mask, epsilon_mask : str
        Cyclic ``T``/``F`` application masks (PoliBrick Fig. 10).
    is_gap : bool
        If ``True``, advances cursor without placing a solid brick.
    step : float
        Explicit arc-length advance along a course (``<= 0`` uses ``length + mortar``).
    """

    length: float = 0.24
    width: float = 0.115
    height: float = 0.025
    mortar: float = 0.010
    alpha: float = 0.0
    beta: float = 0.0
    gamma: float = 0.0
    delta: float = 0.0
    epsilon: float = 0.0
    z_offset: float = 0.0
    alpha_mask: str = "T"
    beta_mask: str = "T"
    gamma_mask: str = "T"
    delta_mask: str = "T"
    epsilon_mask: str = "T"
    is_gap: bool = False
    step: float = -1.0

    @property
    def dims(self) -> Tuple[float, float, float]:
        """Return ``(length, width, height)`` tuple."""
        return (float(self.length), float(self.width), float(self.height))

    def to_cpp_dict(self, name: str = "A") -> dict[str, Any]:
        """Serialize to the dictionary format expected by ``_stereotomy_cpp``."""
        return {
            "name": name,
            "u": float(self.length),
            "v": float(self.width),
            "w": float(self.height),
            "mortar": float(self.mortar),
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "gamma": float(self.gamma),
            "delta": float(self.delta),
            "epsilon": float(self.epsilon),
            "z_offset": float(self.z_offset),
            "alpha_pattern": self.alpha_mask,
            "beta_pattern": self.beta_mask,
            "gamma_pattern": self.gamma_mask,
            "delta_pattern": self.delta_mask,
            "epsilon_pattern": self.epsilon_mask,
            "is_gap": bool(self.is_gap),
            "curve_step": float(self.step),
        }


@dataclass(frozen=True)
class Layer:
    """One masonry layer specification for multi-layer vaults in :func:`tile_courses`.

    Parameters
    ----------
    pattern : str or sequence of str
        PoliBrick pattern expression(s) cycled per course (e.g. ``"((A*2+B)*5+AA)*2"``).
    z_offset : float
        Radial offset along the surface normal (m).
    stagger : sequence of float
        Course-by-course starting shifts along arc length (m).
    index : int
        Layer identifier stored on emitted brick meshes.
    tile_to_end : bool
        Repeat pattern to the end of each course curve.
    """

    pattern: Union[str, Sequence[str]] = "A"
    z_offset: float = 0.0
    stagger: Sequence[float] = (0.0,)
    index: int = 0
    tile_to_end: bool = True

    def to_cpp_dict(self) -> dict[str, Any]:
        """Serialize to the layer dictionary expected by ``_stereotomy_cpp``."""
        patterns = [self.pattern] if isinstance(self.pattern, str) else list(self.pattern)
        return {
            "layer": int(self.index),
            "z_offset": float(self.z_offset),
            "patterns": patterns,
            "stagger_shifts": [float(s) for s in self.stagger],
            "tile_to_curve_end": bool(self.tile_to_end),
        }


@dataclass
class TilingResult:
    """COMPAS-native output of any stereotomy tiling or culling operation.

    Attributes
    ----------
    bricks : list[:class:`compas.datastructures.Mesh`]
        Individual watertight brick meshes with metadata in ``mesh.attributes``.
    mesh : :class:`compas.datastructures.Mesh`
        Single merged COMPAS mesh containing all bricks.
    curves : list[:class:`compas.geometry.Polyline`]
        Base course curves on the surface (empty for curve-free marching bonds).
    report : dict[str, Any]
        Diagnostic counts (bricks placed, cuts, pairs checked, remaining collisions).
    """

    bricks: list[Mesh]
    mesh: Mesh
    curves: list[Polyline]
    report: dict[str, Any]
    _raw_bricks: list[dict[str, Any]]

    def __len__(self) -> int:
        return len(self.bricks)

    def count_collisions(self, same_layer: bool = True, tol: float = 1e-4) -> int:
        """Count colliding brick pairs in O(n log n) via Laika SpatialRTree."""
        return int(load_stereotomy_cpp().count_collisions(self._raw_bricks, same_layer, float(tol)))

    def cull(self, mode: CullMode = "bisect", mortar: Optional[float] = None) -> TilingResult:
        """Resolve any remaining collisions among this result's bricks."""
        return cull_bricks(self.bricks, mode=mode, mortar=mortar)

    def export_obj(self, path: str) -> str:
        """Export triangulated FEM Wavefront OBJ mesh (PoliBrick Table 5)."""
        return str(load_stereotomy_cpp().export_fem_obj(self._raw_bricks, str(path)))

    def export_limit_analysis(self, path: str, interface_tol: float = 0.020) -> str:
        """Export Limit Analysis nodes, elements, and R-tree contact interfaces (PoliBrick Table 5)."""
        return str(load_stereotomy_cpp().export_limit_analysis(self._raw_bricks, str(path), float(interface_tol)))

    def export_dem(self, path: str) -> str:
        """Export 3DEC-compatible DEM rigid blocks (PoliBrick Table 5)."""
        return str(load_stereotomy_cpp().export_dem(self._raw_bricks, str(path)))


# ---------------------------------------------------------------------------
# Internal COMPAS <-> _stereotomy_cpp marshalling helpers
# ---------------------------------------------------------------------------


def _knots_and_mults(knotvector: Optional[Sequence[float]], tol: float = 1e-10) -> Tuple[list[float], list[int]]:
    if knotvector is None or len(knotvector) == 0:
        return [], []
    knots = [float(knotvector[0])]
    mults = [1]
    for k in knotvector[1:]:
        kf = float(k)
        if abs(kf - knots[-1]) <= tol:
            mults[-1] += 1
        else:
            knots.append(kf)
            mults.append(1)
    return knots, mults


def _planes_to_cpp(planes: Optional[Sequence[Any]]) -> list[dict[str, list[float]]]:
    if not planes:
        return []
    out: list[dict[str, list[float]]] = []
    for pl in planes:
        if isinstance(pl, Plane):
            out.append({"origin": list(pl.point), "outward_normal": list(pl.normal)})
        elif isinstance(pl, dict):
            out.append({"origin": [float(v) for v in pl["origin"]], "outward_normal": [float(v) for v in pl["outward_normal"]]})
        else:
            origin, normal = pl
            out.append({"origin": [float(v) for v in origin], "outward_normal": [float(v) for v in normal]})
    return out


def _surface_to_cpp_args(
    surface: Any,
    flip_normal: bool = False,
    planes: Optional[Sequence[Any]] = None,
) -> dict[str, Any]:
    """Extract NURBS control grid, weights, knots, and boundary planes from COMPAS/native surfaces."""
    cvs: list[list[float]] = []
    weights: list[float] = []
    knots_u: list[float] = []
    knots_v: list[float] = []
    mults_u: list[int] = []
    mults_v: list[int] = []
    inferred_planes = list(planes) if planes is not None else []

    if hasattr(surface, "ctrl") and hasattr(surface, "degree_u"):
        cp = np.asarray(surface.ctrl, dtype=float)
        nu, nv = int(cp.shape[0]), int(cp.shape[1])
        deg_u, deg_v = int(surface.degree_u), int(surface.degree_v)
        cvs = [[float(cp[i, j, 0]), float(cp[i, j, 1]), float(cp[i, j, 2])] for i in range(nu) for j in range(nv)]
        if getattr(surface, "weights", None) is not None:
            w = np.asarray(surface.weights, dtype=float)
            weights = [float(w[i, j]) for i in range(nu) for j in range(nv)]
        knots_u, mults_u = _knots_and_mults(getattr(surface, "knots_u", None))
        knots_v, mults_v = _knots_and_mults(getattr(surface, "knots_v", None))
        if not inferred_planes and getattr(surface, "boundary_planes", None):
            inferred_planes = list(surface.boundary_planes)
        flip_normal = bool(flip_normal or getattr(surface, "flip_normal", False))
    elif hasattr(surface, "points") and (hasattr(surface, "degree_u") or hasattr(surface, "u_degree")):
        pts = surface.points
        nu, nv = len(pts), len(pts[0])
        deg_u = int(getattr(surface, "degree_u", getattr(surface, "u_degree", min(3, nu - 1))))
        deg_v = int(getattr(surface, "degree_v", getattr(surface, "v_degree", min(3, nv - 1))))
        cvs = [[float(pts[i][j][0]), float(pts[i][j][1]), float(pts[i][j][2])] for i in range(nu) for j in range(nv)]
        if getattr(surface, "weights", None) is not None:
            weights = [float(surface.weights[i][j]) for i in range(nu) for j in range(nv)]
        ku = getattr(surface, "knots_u", getattr(surface, "u_knots", None))
        mu = getattr(surface, "mults_u", getattr(surface, "u_mults", None))
        kv = getattr(surface, "knots_v", getattr(surface, "v_knots", None))
        mv = getattr(surface, "mults_v", getattr(surface, "v_mults", None))
        if ku is not None and mu is not None:
            knots_u, mults_u = [float(k) for k in ku], [int(m) for m in mu]
        else:
            knots_u, mults_u = _knots_and_mults(getattr(surface, "knotvector_u", None))
        if kv is not None and mv is not None:
            knots_v, mults_v = [float(k) for k in kv], [int(m) for m in mv]
        else:
            knots_v, mults_v = _knots_and_mults(getattr(surface, "knotvector_v", None))
    else:
        grid = list(surface)
        nu, nv = len(grid), len(grid[0])
        deg_u, deg_v = min(3, nu - 1), min(3, nv - 1)
        cvs = [[float(grid[i][j][0]), float(grid[i][j][1]), float(grid[i][j][2])] for i in range(nu) for j in range(nv)]

    return {
        "cvs": cvs,
        "nu": nu,
        "nv": nv,
        "deg_u": deg_u,
        "deg_v": deg_v,
        "weights": weights,
        "knots_u": knots_u,
        "knots_v": knots_v,
        "mults_u": mults_u,
        "mults_v": mults_v,
        "flip_normal": bool(flip_normal),
        "boundary_planes": _planes_to_cpp(inferred_planes),
    }


def _normalize_library(bricks: Optional[Union[Brick, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    if bricks is None:
        return {"A": Brick().to_cpp_dict("A")}
    if isinstance(bricks, Brick):
        return {"A": bricks.to_cpp_dict("A")}
    out: dict[str, dict[str, Any]] = {}
    for k, v in bricks.items():
        if isinstance(v, Brick):
            out[str(k)] = v.to_cpp_dict(str(k))
        elif isinstance(v, dict):
            out[str(k)] = dict(v)
        else:
            # Duck-type compatibility with polibrick.BrickData
            out[str(k)] = Brick(
                length=getattr(v, "u", 0.25),
                width=getattr(v, "v", 0.12),
                height=getattr(v, "w", 0.055),
                mortar=getattr(v, "mortar", 0.010),
                alpha=getattr(v, "alpha", 0.0),
                beta=getattr(v, "beta", 0.0),
                gamma=getattr(v, "gamma", 0.0),
                delta=getattr(v, "delta", 0.0),
                epsilon=getattr(v, "epsilon", 0.0),
                z_offset=getattr(v, "z_offset", 0.0),
                alpha_mask=getattr(v, "alpha_pattern", "T"),
                beta_mask=getattr(v, "beta_pattern", "T"),
                gamma_mask=getattr(v, "gamma_pattern", "T"),
                delta_mask=getattr(v, "delta_pattern", "T"),
                epsilon_mask=getattr(v, "epsilon_pattern", "T"),
                is_gap=bool(getattr(v, "is_gap", False)),
                step=float(getattr(v, "curve_step", -1.0) or -1.0),
            ).to_cpp_dict(str(k))
    return out


def _brick_to_mesh(b: dict[str, Any]) -> Mesh:
    mesh = Mesh.from_vertices_and_faces(b["vertices"], b["faces"])
    mesh.attributes.update(
        {
            "brick_type": b.get("brick_type", "A"),
            "layer": int(b.get("layer", 0)),
            "course_idx": int(b.get("course_idx", 0)),
            "brick_idx": int(b.get("brick_idx", 0)),
            "clipped": bool(b.get("clipped", False)),
            "mortar": float(b.get("mortar", 0.010)),
            "dims": list(b.get("dims", [0.24, 0.115, 0.025])),
            "surface_normal": Vector(*b.get("surface_normal", [0.0, 0.0, 1.0])),
            "volume": float(b.get("volume", 0.0)),
            "centroid": Point(*b.get("centroid", [0.0, 0.0, 0.0])),
        }
    )
    return mesh


def _merge_bricks(raw_bricks: Sequence[dict[str, Any]]) -> Mesh:
    verts: list[list[float]] = []
    faces: list[list[int]] = []
    offset = 0
    for b in raw_bricks:
        bv = b["vertices"]
        verts.extend(bv)
        faces.extend([[int(i) + offset for i in f] for f in b["faces"]])
        offset += len(bv)
    mesh = Mesh.from_vertices_and_faces(verts, faces)
    mesh.attributes["brick_count"] = len(raw_bricks)
    return mesh


def _meshes_to_raw(meshes: Sequence[Mesh]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for idx, mesh in enumerate(meshes):
        vkeys = list(mesh.vertices())
        idx_of = {vk: i for i, vk in enumerate(vkeys)}
        sn = mesh.attributes.get("surface_normal", [0.0, 0.0, 1.0])
        out.append(
            {
                "vertices": [list(mesh.vertex_coordinates(vk)) for vk in vkeys],
                "faces": [[idx_of[vk] for vk in mesh.face_vertices(fk)] for fk in mesh.faces()],
                "surface_normal": [float(sn[0]), float(sn[1]), float(sn[2])],
                "dims": [float(v) for v in mesh.attributes.get("dims", [0.24, 0.115, 0.025])],
                "mortar": float(mesh.attributes.get("mortar", 0.010)),
                "brick_type": str(mesh.attributes.get("brick_type", "A")),
                "layer": int(mesh.attributes.get("layer", 0)),
                "course_idx": int(mesh.attributes.get("course_idx", 0)),
                "brick_idx": int(mesh.attributes.get("brick_idx", idx)),
                "clipped": bool(mesh.attributes.get("clipped", False)),
            }
        )
    return out


def _wrap(raw: dict[str, Any]) -> TilingResult:
    raw_bricks = list(raw.get("bricks", []))
    curves = [
        Polyline([Point(*p) for p in crv["points"]])
        for crv in raw.get("curves", [])
        if len(crv.get("points", [])) >= 2
    ]
    return TilingResult(
        bricks=[_brick_to_mesh(b) for b in raw_bricks],
        mesh=_merge_bricks(raw_bricks),
        curves=curves,
        report=dict(raw.get("report", {})),
        _raw_bricks=raw_bricks,
    )


# ---------------------------------------------------------------------------
# Public COMPAS-style functional entry points
# ---------------------------------------------------------------------------


def expand_pattern(expr: str, repeat: int = 1, suffix: str = "") -> str:
    """Expand a PoliBrick alphabetic shorthand expression (e.g. ``"((A*2+B)*5+AA)*2"``).

    Parameters
    ----------
    expr : str
        Shorthand pattern grammar string.
    repeat : int, optional
        Outer repetition factor.
    suffix : str, optional
        Optional shorthand suffix appended after repetition.

    Returns
    -------
    str
        Fully expanded character sequence.
    """
    return str(load_stereotomy_cpp().expand_pattern(expr, int(repeat), suffix))


def tile_bond(
    surface: SurfaceInput,
    bond: BondType = "stretcher",
    *,
    brick: Optional[Brick] = None,
    start_uv: Optional[Tuple[float, float]] = None,
    anchor: Literal["center", "support"] = "center",
    border_frame: bool = False,
    yaw: float = 0.0,
    z_offset: float = 0.0,
    z_centered: bool = True,
    auto_cut: bool = True,
    planes: Optional[Sequence[Any]] = None,
    preset_params: Optional[dict[str, Any]] = None,
    **counts: int,
) -> TilingResult:
    """Tile a NURBS surface or vault preset with a classic surface-marching bond.

    Implements the decompiled ``Brick Pattern.rhp`` + Rajabzadeh & Sassone (2017) family
    using exact plane-plane intersection parallel transport, RK2 midpoint geodesic steps,
    tangent-overshoot flush border clipping, and optional whole-brick support framing.

    Parameters
    ----------
    surface : str or NURBS surface or 2D grid of Points
        Preset name (``"barrel"``, ``"dome"``, ``"freeform_dome"``, ``"hypar_saddle"``,
        ``"sail_vault"``, ``"wave_shell"``, ``"skew_arch"``) or a COMPAS/native NURBS surface.
    bond : {'single', 'line', 'stack', 'stretcher', 'flemish', 'herringbone'}
        Bond topology to march across the surface.
    brick : :class:`Brick`, optional
        Brick dimensions and mortar clearance (defaults to ``0.24 x 0.115 x 0.025 m``, 10 mm joint).
    start_uv : tuple[float, float], optional
        Seed parameter ``(u, v)`` on ``[0, 1]^2``. Defaults to ``(0.5, 0.03)`` when
        ``anchor="support"`` and ``(0.5, 0.5)`` when ``anchor="center"``.
    anchor : {'center', 'support'}, optional
        Start marching from the vault crown/center or flush along the springing support edge.
    border_frame : bool, optional
        Lay a whole-brick perimeter/support framing ring with 45-deg corner mitres and
        cleanly saw-cut interior courses flush against its inner edge.
    yaw : float, optional
        Initial in-plane orientation angle in degrees.
    z_offset : float, optional
        Normal lift offset from the surface (m).
    z_centered : bool, optional
        Center brick thickness on the surface (``True``, matching ``Brick Pattern.rhp``).
    auto_cut : bool, optional
        Automatically trim colliding neighbors (symmetric bisect on curved domes -> zero holes).
    planes : sequence of :class:`compas.geometry.Plane`, optional
        Optional 3D border clipping planes.
    preset_params : dict, optional
        Optional geometric parameters when ``surface`` is a preset name.
    **counts : int
        Marching extents (e.g. ``courses_pos=6, courses_neg=5, bricks_pos=6, bricks_neg=5``
        or ``n_rows=8, n_cols=8`` or ``n_forward=10, neighbor_id=1``).

    Returns
    -------
    :class:`TilingResult`
    """
    cpp = load_stereotomy_cpp()
    b = brick or Brick()
    suv = start_uv if start_uv is not None else ((0.5, 0.035) if anchor == "support" else (0.5, 0.5))
    cnts: dict[str, Any] = {k: int(v) for k, v in counts.items()}
    if anchor == "support" and bond in ("stretcher", "stack", "flemish"):
        cnts.setdefault("courses_neg", 1)
        cnts.setdefault("courses_pos", 20)
        cnts.setdefault("bricks_pos", 12)
        cnts.setdefault("bricks_neg", 12)
    if border_frame:
        cnts["border_frame"] = True
    common = dict(
        mode=bond,
        start_uv=(float(suv[0]), float(suv[1])),
        yaw_deg=float(yaw),
        brick_dims=b.dims,
        mortar=float(b.mortar),
        z_offset=float(z_offset),
        z_centered=bool(z_centered),
        counts=cnts,
        auto_cut=bool(auto_cut),
    )
    if isinstance(surface, str):
        return _wrap(cpp.brick_pattern_tile_preset(preset_name=surface, preset_params=dict(preset_params or {}), **common))
    return _wrap(cpp.brick_pattern_tile_nurbs(**_surface_to_cpp_args(surface, planes=planes), **common))


def tile_chain(
    surface: SurfaceInput,
    points: Sequence[Sequence[float]],
    *,
    brick: Optional[Brick] = None,
    yaw: float = 0.0,
    z_offset: float = 0.0,
    z_centered: bool = True,
    auto_cut: bool = True,
    planes: Optional[Sequence[Any]] = None,
    preset_params: Optional[dict[str, Any]] = None,
) -> TilingResult:
    """Place a surface-aligned brick chain along arbitrary 3D guide points (decompiled ``SmartStain``).

    Parameters
    ----------
    surface : str or NURBS surface or 2D grid of Points
        Target surface or preset name.
    points : sequence of :class:`compas.geometry.Point` or ``(x, y, z)``
        Ordered 3D guide waypoints projected onto the surface.
    brick : :class:`Brick`, optional
        Brick dimensions and mortar clearance.
    yaw : float, optional
        Initial yaw offset relative to the first guide segment (deg).

    Returns
    -------
    :class:`TilingResult`
    """
    cpp = load_stereotomy_cpp()
    b = brick or Brick()
    pts = [[float(p[0]), float(p[1]), float(p[2])] for p in points]
    common = dict(
        mode="chain",
        yaw_deg=float(yaw),
        brick_dims=b.dims,
        mortar=float(b.mortar),
        z_offset=float(z_offset),
        z_centered=bool(z_centered),
        guide_points=pts,
        auto_cut=bool(auto_cut),
    )
    if isinstance(surface, str):
        return _wrap(cpp.brick_pattern_tile_preset(preset_name=surface, preset_params=dict(preset_params or {}), **common))
    return _wrap(cpp.brick_pattern_tile_nurbs(**_surface_to_cpp_args(surface, planes=planes), **common))


def tile_courses(
    surface: SurfaceInput,
    *,
    pattern: Union[str, Sequence[str]] = "A",
    bricks: Optional[Union[Brick, dict[str, Any]]] = None,
    courses: CourseType = "parallel",
    layers: Optional[Sequence[Layer]] = None,
    cull: CullMode = "bisect",
    spacing: Optional[float] = None,
    direction: str = "v",
    angle: float = 45.0,
    skew: float = 32.0,
    closed: bool = False,
    border_inset: float = 0.0,
    border_frame: bool = False,
    z_centered: bool = False,
    planes: Optional[Sequence[Any]] = None,
    preset_params: Optional[dict[str, Any]] = None,
) -> TilingResult:
    """Tile a NURBS surface or vault preset with curve-driven PoliBrick (2025) stereotomy.

    Parameters
    ----------
    surface : str or NURBS surface or 2D grid of Points
        Preset name (``"barrel"``, ``"cross_vault"``, ``"dome"``, ``"skew_arch"``,
        ``"freeform_dome"``, ``"hypar_saddle"``) or COMPAS/native NURBS surface.
    pattern : str or sequence of str, optional
        Alphabetic shorthand pattern(s) per course (e.g. ``"((A*2+B)*5+AA)*2"``).
    bricks : :class:`Brick` or dict[str, :class:`Brick`], optional
        Single brick or character-keyed brick library.
    courses : {'parallel', 'diagonal', 'rhombus', 'helicoidal'}, optional
        Base curve family generated by ``CrvOnSrf`` on the Laika NURBS surface.
    layers : sequence of :class:`Layer`, optional
        Multi-layer configuration (overrides ``pattern`` when provided).
    cull : {'bisect', 'priority', 'none'}, optional
        Intersection resolution strategy (PoliBrick Figs. 2-7).
    spacing : float, optional
        Center-to-center course spacing (m); defaults to ``brick.width + brick.mortar``.
    direction : {'u', 'v'}, optional
        Iso-parameter direction for ``courses="parallel"``.
    angle : float, optional
        Course angle in degrees for ``courses="diagonal"`` or ``"rhombus"``.
    skew : float, optional
        Skew angle in degrees for ``courses="helicoidal"``.
    closed : bool, optional
        Treat parallel courses as closed loops (e.g. dome rings with distributed seam mortar).

    Returns
    -------
    :class:`TilingResult`
    """
    cpp = load_stereotomy_cpp()
    lib = _normalize_library(bricks)
    first = next(iter(lib.values()))
    eff_spacing = float(spacing) if spacing is not None else float(first["v"] + first["mortar"])

    curve_mode = "diagonal" if courses == "rhombus" else courses
    curve_params: dict[str, Any] = {"spacing": eff_spacing, "border_frame": bool(border_frame)}
    if curve_mode == "parallel":
        curve_params.update({"direction": direction, "closed": bool(closed), "arclength_spacing": True})
    elif curve_mode == "diagonal":
        curve_params.update({"angle_deg": float(angle), "rhombus": courses == "rhombus"})
    elif curve_mode == "helicoidal":
        curve_params.update({"skew_deg": float(skew)})

    patterns = [pattern] if isinstance(pattern, str) else list(pattern)
    layers_cfg = [ly.to_cpp_dict() for ly in layers] if layers else []

    common = dict(
        curve_mode=curve_mode,
        curve_params=curve_params,
        patterns=patterns,
        brick_library=lib,
        layers_cfg=layers_cfg,
        cull_mode=cull,
        border_inset=float(border_inset),
        z_centered=bool(z_centered),
    )
    if isinstance(surface, str):
        return _wrap(cpp.polibrick_tile_preset(preset_name=surface, preset_params=dict(preset_params or {}), **common))
    return _wrap(cpp.polibrick_tile_nurbs(**_surface_to_cpp_args(surface, planes=planes), **common))


def cull_bricks(
    bricks: Sequence[Mesh],
    *,
    mode: Literal["bisect", "priority"] = "bisect",
    mortar: Optional[float] = None,
    same_layer: bool = True,
    min_volume_ratio: float = 0.10,
) -> TilingResult:
    """Resolve 3D collisions among COMPAS brick meshes via Laika SpatialRTree + exact clipping.

    Parameters
    ----------
    bricks : sequence of :class:`compas.datastructures.Mesh`
        Input brick polyhedra.
    mode : {'bisect', 'priority'}, optional
        ``"bisect"`` cuts both bricks symmetrically (PoliBrick Figs. 3-7);
        ``"priority"`` keeps the earlier brick intact and trims the later one (Fig. 2b-e).
    mortar : float, optional
        Target mortar clearance (m). Defaults to the average mortar attribute of colliding pairs.
    same_layer : bool, optional
        Restrict collision checks to bricks sharing the same ``layer`` attribute.
    min_volume_ratio : float, optional
        Discard sliver remnants smaller than this fraction of nominal brick volume.

    Returns
    -------
    :class:`TilingResult`
    """
    cpp = load_stereotomy_cpp()
    raw = cpp.cull_intersections(
        bricks=_meshes_to_raw(bricks),
        mode=mode,
        mortar_clearance=-1.0 if mortar is None else float(mortar),
        same_layer_only=bool(same_layer),
        min_volume_ratio=float(min_volume_ratio),
    )
    return _wrap(raw)


def cut_bricks(
    bricks: Sequence[Mesh],
    planes: Sequence[Any],
    *,
    inset: float = 0.0,
    min_volume_ratio: float = 0.08,
) -> list[Mesh]:
    """Clip COMPAS brick meshes against 3D boundary half-space planes (PoliBrick ``Cutter``).

    Parameters
    ----------
    bricks : sequence of :class:`compas.datastructures.Mesh`
        Input brick polyhedra.
    planes : sequence of :class:`compas.geometry.Plane`
        Outward-pointing boundary planes; geometry on the positive normal side is discarded.
    inset : float, optional
        Additional inward mortar setback (m).

    Returns
    -------
    list[:class:`compas.datastructures.Mesh`]
    """
    cpp = load_stereotomy_cpp()
    clipped = cpp.cut_borders(_meshes_to_raw(bricks), _planes_to_cpp(planes), float(inset), float(min_volume_ratio))
    return [_brick_to_mesh(b) for b in clipped]


def count_collisions(bricks: Sequence[Mesh], *, same_layer: bool = True, tol: float = 1e-4) -> int:
    """Count colliding pairs among COMPAS brick meshes in O(n log n) via Laika SpatialRTree."""
    return int(load_stereotomy_cpp().count_collisions(_meshes_to_raw(bricks), bool(same_layer), float(tol)))


def surface_mesh(preset: str, *, nu: int = 25, nv: int = 25, **params: Any) -> list[Mesh]:
    """Sample a built-in Laika NURBS vault preset into COMPAS quad mesh(es).

    Parameters
    ----------
    preset : {'barrel', 'cross_vault', 'dome', 'skew_arch', 'freeform_dome', 'hypar_saddle'}
        Built-in Laika NURBS vault preset name.
    nu, nv : int, optional
        Surface grid resolution.
    **params : float
        Preset geometry parameters (e.g. ``span=3.6, rise=1.4``).

    Returns
    -------
    list[:class:`compas.datastructures.Mesh`]
    """
    patches = load_stereotomy_cpp().sample_preset_surface(preset, dict(params), int(nu), int(nv))
    meshes: list[Mesh] = []
    for p in patches:
        m = Mesh.from_vertices_and_faces(p["vertices"], p["faces"])
        m.attributes["boundary_planes"] = [
            Plane(Point(*bp["origin"]), Vector(*bp["outward_normal"]))
            for bp in p.get("boundary_planes", [])
        ]
        meshes.append(m)
    return meshes


# ---------------------------------------------------------------------------
# Tier 3 — SOTA Stereotomy Family (Voussoirs, Abeille, Chebyshev, Hexagonal)
# ---------------------------------------------------------------------------


def _run_sota(
    surface: SurfaceInput,
    method: str,
    opts: dict[str, Any],
    planes: Optional[Sequence[Any]] = None,
    preset_params: Optional[dict[str, Any]] = None,
) -> TilingResult:
    cpp = load_stereotomy_cpp()
    if isinstance(surface, str):
        return _wrap(cpp.sota_tile_preset(surface, dict(preset_params or {}), method, opts))
    return _wrap(cpp.sota_tile_nurbs(**_surface_to_cpp_args(surface, planes=planes), method=method, opts=opts))


def tile_voussoirs(
    surface: SurfaceInput,
    *,
    nu: int = 12,
    nv: int = 14,
    thickness: float = 0.12,
    mortar: float = 0.002,
    stagger: float = 0.5,
    closed_u: bool = False,
    z_centered: bool = True,
    planes: Optional[Sequence[Any]] = None,
    preset_params: Optional[dict[str, Any]] = None,
) -> TilingResult:
    """Generate tapered, planar-faced cut-stone voussoirs (Rippmann & Block 2018 / Armadillo Vault)."""
    return _run_sota(
        surface,
        "voussoirs",
        dict(nu=nu, nv=nv, thickness=thickness, mortar=mortar, stagger=stagger, closed_u=closed_u, z_centered=z_centered),
        planes=planes,
        preset_params=preset_params,
    )


def tile_abeille(
    surface: SurfaceInput,
    *,
    nu: int = 10,
    nv: int = 10,
    thickness: float = 0.09,
    tilt: float = 18.0,
    mortar: float = 0.002,
    z_centered: bool = True,
    planes: Optional[Sequence[Any]] = None,
    preset_params: Optional[dict[str, Any]] = None,
) -> TilingResult:
    """Generate curved Abeille topological interlocking blocks (Abeille 1699 / Wang & Pauly 2019)."""
    return _run_sota(
        surface,
        "abeille",
        dict(nu=nu, nv=nv, thickness=thickness, tilt_deg=tilt, mortar=mortar, z_centered=z_centered),
        planes=planes,
        preset_params=preset_params,
    )


def tile_chebyshev(
    surface: SurfaceInput,
    *,
    edge_length: float = 0.22,
    thickness: float = 0.035,
    mortar: float = 0.008,
    start_uv: Tuple[float, float] = (0.5, 0.5),
    yaw: float = 45.0,
    max_steps: int = 12,
    border_frame: bool = False,
    planes: Optional[Sequence[Any]] = None,
    preset_params: Optional[dict[str, Any]] = None,
) -> TilingResult:
    """Generate an equal-edge-length discrete Chebyshev net tiling (Garg et al. 2014 / Adiels & Williams 2021)."""
    return _run_sota(
        surface,
        "chebyshev",
        dict(
            edge_length=edge_length,
            thickness=thickness,
            mortar=mortar,
            start_uv=(float(start_uv[0]), float(start_uv[1])),
            yaw_deg=yaw,
            max_steps=max_steps,
            border_frame=bool(border_frame),
        ),
        planes=planes,
        preset_params=preset_params,
    )


def tile_hexagonal(
    surface: SurfaceInput,
    *,
    radius: float = 0.14,
    thickness: float = 0.045,
    mortar: float = 0.008,
    lloyd_iters: int = 4,
    border_frame: bool = False,
    planes: Optional[Sequence[Any]] = None,
    preset_params: Optional[dict[str, Any]] = None,
) -> TilingResult:
    """Generate curved hexagonal / Lloyd-relaxed Voronoi masonry (Panozzo, Block & Sorkine-Hornung 2013)."""
    return _run_sota(
        surface,
        "hexagonal",
        dict(
            cell_radius=radius,
            thickness=thickness,
            mortar=mortar,
            lloyd_iters=lloyd_iters,
            border_frame=bool(border_frame),
        ),
        planes=planes,
        preset_params=preset_params,
    )


def audit_tiling(
    surface: SurfaceInput,
    result_or_bricks: Union[TilingResult, Sequence[Mesh]],
    *,
    z_centered: bool = True,
    k_set_tol: float = 0.002,
    preset_params: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Audit bedding error (mm), cut fraction, K-set unique tile count, and R-tree collisions."""
    cpp = load_stereotomy_cpp()
    raw = result_or_bricks._raw_bricks if isinstance(result_or_bricks, TilingResult) else _meshes_to_raw(result_or_bricks)
    if isinstance(surface, str):
        return dict(cpp.audit_tiling_preset(surface, dict(preset_params or {}), raw, bool(z_centered), float(k_set_tol)))
    args = _surface_to_cpp_args(surface)
    return dict(
        cpp.audit_tiling_nurbs(
            args["cvs"], args["nu"], args["nv"], args["deg_u"], args["deg_v"],
            args["weights"], args["knots_u"], args["knots_v"], args["mults_u"], args["mults_v"],
            args["flip_normal"], raw, bool(z_centered), float(k_set_tol),
        )
    )
