"""Complete 9-Topology Parametric Atlas of Guastavino & Catalan Timbrel-Vaulted Staircases.

Directly grounded in archival blueprints, patents, and construction photographs from:
  - John Ochsendorf (2010), Guastavino Vaulting: The Art of Structural Tile
  - Janet Parks & Alan Neumann (1996), The Old World Builds the New
  - Salvador Tarrago (ed., 2002), Guastavino Co. (1885-1962): Catalogue of Works
  - Angel Truno (1951/2004), Construccion de bovedas tabicadas & BRG papers
  - Rafael Guastavino U.S. Patents 336,047 (1886) and 430,122 (1890)

All 9 canonical topologies:
  1. patent_336047_parabolic_cellular  — Straight parabolic ramp + hollow cellular diaphragm ribs (1886 Patent)
  2. st_pauls_lturn_pendentive         — L-turn quarter-turn corner pendentive + 45° herringbone & border (1907)
  3. second_battery_u_springarch       — 3-flight rectangular open-well spring-arch + integral tile parapet (1909)
  4. baker_hall_racetrack_sinuous      — Racetrack/rounded-U continuous sinuous + soldier-tile balustrade (1914)
  5. batllo_square_pendentive_well     — 4-quarter-turn open square-well continuous pendentive ribbon (1876/1909)
  6. union_club_circular_helicoid      — Wide-eye 360° circular helicoid + polar-grid soffit & sawtooth steps (1902)
  7. st_john_tight_spiral_banister     — Tight-eye 540° spiral + integral vertical structural tile banister (1910)
  8. buffalo_elliptical_helicoid       — Freestanding elliptical helicoid (walking-line arc-length steps, 1895)
  9. bristol_imperial_bifurcated       — Monumental T/Imperial bifurcated stair + vaulted central landing (1893)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import math
import time
import numpy as np

from .nurbs import NURBSSurface, _fit_bicubic_nurbs
from .polyhedron import (
    AABBTree,
    ConvexBrick,
    clip_brick_halfspace,
    make_box_brick,
    sat_penetration,
)
from .polibrick import BrickData, CrvOnSrf, CullIntersection, Solver


@dataclass
class StairPart:
    """Named structural/architectural sub-assembly of a Guastavino stair."""

    role: str  # 'soffit_l0', 'soffit_l1', 'border', 'spandrel', 'risers', 'treads', 'banister', 'handrail', 'landing'
    bricks: List[ConvexBrick]


@dataclass
class GuastavinoStairModel:
    """Complete parametric 3D NURBS + multi-part masonry model of a Guastavino stair."""

    key: str
    title: str
    reference: str
    topology_family: str
    surfaces: List[NURBSSurface]
    parts: List[StairPart]
    n_steps: int
    total_rise_m: float
    riser_m: float
    tread_walk_m: float
    blondel_m: float
    collisions: int
    elapsed_s: float
    notes: str

    @property
    def all_bricks(self) -> List[ConvexBrick]:
        out: List[ConvexBrick] = []
        for p in self.parts:
            out.extend(p.bricks)
        return out


# ---------------------------------------------------------------------------
# Geometric Primitives: Oriented Prism Builder, Path Sampling, NURBS Fitting
# ---------------------------------------------------------------------------


def _quad_prism_brick(
    quad_xy: np.ndarray,
    z0: float,
    z1: float,
    brick_type: str = "T",
    layer: int = 2,
    course_idx: int = 0,
    brick_idx: int = 0,
    mortar: float = 0.006,
) -> Optional[ConvexBrick]:
    """Build an exact 8-vertex vertical convex prism over a CCW 2D quad in XY."""
    if z1 <= z0 + 1e-4:
        return None
    q = np.asarray(quad_xy, dtype=float)
    # Ensure CCW ordering in XY
    area2 = 0.0
    for i in range(4):
        j = (i + 1) % 4
        area2 += q[i, 0] * q[j, 1] - q[j, 0] * q[i, 1]
    if abs(area2) < 1e-6:
        return None
    if area2 < 0:
        q = q[::-1].copy()

    verts = np.zeros((8, 3), dtype=float)
    verts[:4, :2] = q
    verts[:4, 2] = z0
    verts[4:, :2] = q
    verts[4:, 2] = z1
    faces = [
        [0, 3, 2, 1],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    ex = q[1] - q[0]
    lx = float(np.linalg.norm(ex))
    ex3 = np.array([ex[0] / max(lx, 1e-9), ex[1] / max(lx, 1e-9), 0.0])
    ey3 = np.array([-ex3[1], ex3[0], 0.0])
    frame = np.eye(4, dtype=float)
    frame[:3, 0] = ex3
    frame[:3, 1] = ey3
    frame[:3, 2] = np.array([0.0, 0.0, 1.0])
    frame[:3, 3] = verts.mean(axis=0)
    ly = float(np.linalg.norm(q[3] - q[0]))
    return ConvexBrick(
        vertices=verts,
        faces=faces,
        frame=frame,
        dims=(lx, ly, z1 - z0),
        mortar=mortar,
        brick_type=brick_type,
        layer=layer,
        course_idx=course_idx,
        brick_idx=brick_idx,
        surface_normal=np.array([0.0, 0.0, 1.0]),
        clipped=False,
    )


def _shrink_quad(q: np.ndarray, inset: float) -> np.ndarray:
    """Inset a 2D quad slightly toward its centroid so adjacent steps/blocks have clean mortar joints."""
    c = q.mean(axis=0)
    out = np.empty_like(q)
    for i in range(4):
        v = q[i] - c
        lv = float(np.linalg.norm(v))
        if lv > inset * 2.0:
            out[i] = c + v * ((lv - inset) / lv)
        else:
            out[i] = q[i]
    return out


def _eval_plan_ribbon(
    p_in: Callable[[float], np.ndarray],
    p_out: Callable[[float], np.ndarray],
    z_fn: Callable[[float, float], float],
    nu: int = 19,
    nv: int = 7,
    name: str = "stair_soffit",
) -> NURBSSurface:
    """Build a smooth bicubic NURBS soffit surface S(u, v) guaranteed to have +z outward normals.

    u in [0, 1] runs along the stair ascent; v in [0, 1] runs from inner edge (0) to outer wall (1).
    """

    def fn(u: float, v: float) -> np.ndarray:
        xy = (1.0 - v) * p_in(u) + v * p_out(u)
        return np.array([xy[0], xy[1], z_fn(u, v)], dtype=float)

    srf = _fit_bicubic_nurbs(fn, nu=nu, nv=nv, flip_normal=False, name=name)
    # Guarantee outward (+z) normal at mid-stair regardless of CW vs CCW winding!
    if srf.normal(0.5, 0.5)[2] < 0.0:
        srf.flip_normal = True
    return srf


def _segment_distance_xy(pt: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    """2D point-to-segment distance in XY."""
    ab = b - a
    l2 = float(ab[0] * ab[0] + ab[1] * ab[1])
    if l2 < 1e-12:
        return float(np.linalg.norm(pt - a))
    t = max(0.0, min(1.0, float(np.dot(pt - a, ab)) / l2))
    return float(np.linalg.norm(pt - (a + t * ab)))


def _extend_curve_ends(crv, ext_len: float):
    """Extend a SurfaceCurve linearly along its start/end tangents by `ext_len` so staggered courses
    overshoot both architectural end planes and get saw-cut razor-flush with zero recessed notches."""
    from .polibrick import SurfaceCurve
    pts = np.asarray(crv.points, dtype=float)
    uv = np.asarray(crv.uv, dtype=float)
    if len(pts) < 2 or ext_len <= 1e-6:
        return crv
    t0 = pts[1] - pts[0]
    l0 = float(np.linalg.norm(t0))
    t1 = pts[-1] - pts[-2]
    l1 = float(np.linalg.norm(t1))
    if l0 < 1e-9 or l1 < 1e-9:
        return crv
    t0 /= l0
    t1 /= l1
    n_add = 4
    pre_pts = np.array([pts[0] - ext_len * (k / n_add) * t0 for k in range(n_add, 0, -1)])
    post_pts = np.array([pts[-1] + ext_len * (k / n_add) * t1 for k in range(1, n_add + 1)])
    pre_uv = np.repeat(uv[:1], n_add, axis=0)
    post_uv = np.repeat(uv[-1:], n_add, axis=0)
    all_pts = np.vstack([pre_pts, pts, post_pts])
    all_uv = np.vstack([pre_uv, uv, post_uv])
    seg_l = np.linalg.norm(np.diff(all_pts, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(seg_l)))
    return SurfaceCurve(
        points=all_pts,
        uv=all_uv,
        arc_lengths=arc,
        surface=crv.surface,
        course_idx=crv.course_idx,
        closed=crv.closed,
    )


def _clip_soffit_bricks_to_ribbon_ends(
    bricks: List[ConvexBrick],
    srf: NURBSSurface,
    clip_sides: bool = False,
    clip_floor: bool = True,
) -> List[ConvexBrick]:
    """Clip soffit bricks razor-flush against the exact vertical start (u=0) and end (u=1) planes
    (locally scoped so multi-turn spirals never self-clip!) and optional straight side & floor planes."""
    if not bricks:
        return bricks

    # Exact vertical start plane at u = 0 (OUTWARD normal: keeps (x - p0) . n_out <= 0!)
    a0 = srf.eval(0.0, 0.0)
    b0 = srf.eval(0.0, 1.0)
    m0_in = srf.eval(0.04, 0.5)
    e0 = b0[:2] - a0[:2]
    n0_2 = np.array([-e0[1], e0[0]], dtype=float)
    n0_2 /= max(float(np.linalg.norm(n0_2)), 1e-12)
    # Orient OUTWARD (opposite to m0_in!)
    if float(np.dot(m0_in[:2] - 0.5 * (a0[:2] + b0[:2]), n0_2)) > 0.0:
        n0_2 = -n0_2
    p0_3 = np.array([0.5 * (a0[0] + b0[0]), 0.5 * (a0[1] + b0[1]), 0.5 * (a0[2] + b0[2])])
    n0_3 = np.array([n0_2[0], n0_2[1], 0.0])

    # Exact vertical end plane at u = 1 (OUTWARD normal!)
    a1 = srf.eval(1.0, 0.0)
    b1 = srf.eval(1.0, 1.0)
    m1_in = srf.eval(0.96, 0.5)
    e1 = b1[:2] - a1[:2]
    n1_2 = np.array([-e1[1], e1[0]], dtype=float)
    n1_2 /= max(float(np.linalg.norm(n1_2)), 1e-12)
    # Orient OUTWARD (opposite to m1_in!)
    if float(np.dot(m1_in[:2] - 0.5 * (a1[:2] + b1[:2]), n1_2)) > 0.0:
        n1_2 = -n1_2
    p1_3 = np.array([0.5 * (a1[0] + b1[0]), 0.5 * (a1[1] + b1[1]), 0.5 * (a1[2] + b1[2])])
    n1_3 = np.array([n1_2[0], n1_2[1], 0.0])

    # Optional straight side planes at v = 0 and v = 1 (OUTWARD normals!)
    side_planes: List[Tuple[np.ndarray, np.ndarray]] = []
    if clip_sides:
        for vv, vin in ((0.0, 0.06), (1.0, 0.94)):
            s_a = srf.eval(0.0, vv)[:2]
            s_m = srf.eval(0.5, vv)[:2]
            s_b = srf.eval(1.0, vv)[:2]
            es = s_b - s_a
            ls = float(np.linalg.norm(es))
            if ls > 1e-6:
                ns2 = np.array([-es[1], es[0]], dtype=float) / ls
                # Only add as planar side cut if v-edge is truly straight in plan (< 1.5 cm sag)
                sag = abs(float(np.dot(s_m - s_a, ns2)))
                if sag < 0.015:
                    s_in = srf.eval(0.5, vin)[:2]
                    # Orient OUTWARD (opposite to interior s_in!)
                    if float(np.dot(s_in - 0.5 * (s_a + s_b), ns2)) > 0.0:
                        ns2 = -ns2
                    side_planes.append((
                        np.array([0.5 * (s_a[0] + s_b[0]), 0.5 * (s_a[1] + s_b[1]), 0.0]),
                        np.array([ns2[0], ns2[1], 0.0]),
                    ))

    z0_mid = 0.5 * (a0[2] + b0[2])
    z1_mid = 0.5 * (a1[2] + b1[2])

    kept: List[ConvexBrick] = []
    for b in bricks:
        cur = b
        cen = cur.centroid()
        # Local scoping in XY (< 0.65 m from end segment) AND Z (< 0.70 m) clips every end brick flush
        # while preventing upper/lower turns of 360-540 deg spirals from ever self-clipping!
        if _segment_distance_xy(cen[:2], a0[:2], b0[:2]) < 0.65 and abs(cen[2] - z0_mid) < 0.70:
            cur = clip_brick_halfspace(cur, p0_3, n0_3)
            if cur is None:
                continue
        if _segment_distance_xy(cen[:2], a1[:2], b1[:2]) < 0.65 and abs(cen[2] - z1_mid) < 0.70:
            cur = clip_brick_halfspace(cur, p1_3, n1_3)
            if cur is None:
                continue
        for sp_p, sp_n in side_planes:
            cur = clip_brick_halfspace(cur, sp_p, sp_n)
            if cur is None:
                break
        if cur is None:
            continue
        if clip_floor and float(cur.vertices[:, 2].min()) < -1e-4:
            # Outward normal (0, 0, -1) keeps z >= 0!
            cur = clip_brick_halfspace(cur, np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]))
            if cur is None:
                continue
        kept.append(cur)
    return kept


def _flat_course_bricks(
    curves: Sequence, tile_l: float, tile_w: float, tile_t: float, mortar: float, layer: int, brick_type: str,
    lift: float = 0.0, shift: float = 0.0,
) -> List[ConvexBrick]:
    """Flat whole tiles along the course curves (flat_tiles.along_courses: head joints opened on bends, a tight pair of
    courses turned into headers), each a cuboid tile_t thick standing ``lift`` off the surface on its normal."""
    from scipy.spatial import cKDTree
    from .flat_tiles import along_courses

    curves = [c for c in curves if c is not None and len(c.points) >= 2]
    if not curves:
        return []
    srf = curves[0].surface
    pts = np.vstack([c.points for c in curves])
    uvs = np.vstack([c.uv for c in curves])
    tree = cKDTree(pts)

    def normal_at(p):
        u, v = uvs[tree.query(p)[1]]
        return np.asarray(srf.normal(float(u), float(v)), float)

    courses = [(c.course_idx if c.course_idx is not None else k, c.points) for k, c in enumerate(curves)]
    anchor = curves[len(curves) // 2].points[len(curves[len(curves) // 2].points) // 2]
    tiles = along_courses(courses, normal_at, tile_l, tile_w, mortar, tile_t, anchor, shift=shift, layer=layer)
    bricks = []
    for i, t in enumerate(tiles):
        frame = np.eye(4)
        frame[:3, 0], frame[:3, 1], frame[:3, 2] = t.ex, t.ey, t.ez
        frame[:3, 3] = t.centre + lift * t.ez
        bricks.append(make_box_brick(frame, (t.length, t.width, t.thickness), mortar, brick_type, layer, int(t.course), i, t.ez))
    return bricks


def _flat_herringbone_bricks(
    srf: NURBSSurface, v_start: float, tile_l: float, tile_w: float, tile_t: float, mortar: float, grow: float = 0.12,
) -> List[ConvexBrick]:
    """A 45° herringbone of flat whole tiles on the soffit band v_start <= v <= 1: laid in a conformal chart of the band
    grown ``grow`` (in u and v, the surface carried on by its tangent planes), every tile that crosses the band's plan
    outline cut plumb through its thickness, and at the floor."""
    from shapely.geometry import Polygon
    from .flat_tiles import ConformalChart, GridSurface, cut_solids, herringbone, lay

    us = np.linspace(-grow, 1.0 + grow, 157)
    vs = np.linspace(v_start - grow, 1.0 + grow, 41)
    grid = np.zeros((len(us), len(vs), 3))
    for i, u in enumerate(us):
        for j, v in enumerate(vs):
            uc, vc = float(np.clip(u, 0.0, 1.0)), float(np.clip(v, 0.0, 1.0))
            P, Su, Sv = srf.eval_with_derivatives(uc, vc)
            grid[i, j] = P + (u - uc) * Su + (v - vc) * Sv
    outline = [srf.eval(float(u), v_start) for u in np.linspace(0.0, 1.0, 80)] + [srf.eval(float(u), 1.0) for u in np.linspace(1.0, 0.0, 80)]
    plan = Polygon(np.asarray(outline)[:, :2]).buffer(0)
    chart = ConformalChart(GridSurface(grid), step=2, u_ref=0.5, v_ref=0.5, plan=plan.buffer(tile_l))
    tiles = lay(chart, herringbone(chart, tile_l, tile_w, mortar), tile_t, layer=0)
    floor = (np.zeros(3), np.array([0.0, 0.0, -1.0]))
    bricks = []
    for i, t in enumerate(tiles):
        solids, was_cut = cut_solids(t, plan, [floor])
        for sd in solids:
            frame = np.eye(4)
            frame[:3, 0], frame[:3, 1], frame[:3, 2], frame[:3, 3] = t.ex, t.ey, t.ez, t.centre
            bricks.append(ConvexBrick(vertices=np.asarray(sd["vertices"]), faces=[list(f) for f in sd["faces"]], frame=frame,
                                      dims=(t.length, t.width, t.thickness), mortar=mortar, brick_type=t.kind, layer=0,
                                      course_idx=int(t.course), brick_idx=i, surface_normal=t.ez.copy(), clipped=bool(was_cut)))
    return bricks


def _tile_soffit_shell(
    srf: NURBSSurface,
    bond: str = "longitudinal",
    tile_l: float = 0.24,
    tile_w: float = 0.12,
    tile_t: float = 0.022,
    mortar: float = 0.006,
    two_layer: bool = True,
    border_inner: Optional[str] = None,
) -> Tuple[List[ConvexBrick], List[ConvexBrick], List[ConvexBrick]]:
    """Tile a stair NURBS soffit with authentic Catalan/Guastavino courses, cleanly overshoot-and-cut
    razor-flush on the exact start (u=0), end (u=1), straight side (v=0,1), and floor (z=0) planes.

    Returns (soffit_l0, soffit_l1, inner_border_bricks).
    """
    border_bricks: List[ConvexBrick] = []
    l0_bricks: List[ConvexBrick] = []
    l1_bricks: List[ConvexBrick] = []
    ext_u = 0.75 * tile_l

    # Optional dedicated 1-tile border band along freestanding inner edge (v ~ 0)
    v_start_margin = 0.5
    v_start = 0.0
    if border_inner in ("longitudinal", "soldier"):
        u0, u1 = srf.domain_u
        v0, v1 = srf.domain_v
        mid_u = 0.5 * (u0 + u1)
        w_pts = np.asarray([srf.eval(mid_u, float(v)) for v in np.linspace(v0, v1, 60)])
        w_tot = float(np.sum(np.linalg.norm(np.diff(w_pts, axis=0), axis=1)))
        bw = (tile_w if border_inner == "longitudinal" else 0.15)
        crv_b = CrvOnSrf.parallel_courses(
            srf, direction="u", spacing=bw + mortar, offset_mode="arclength", start_margin=0.5, n_samples=180
        )[:1]
        if crv_b:
            crv_b = [_extend_curve_ends(c, ext_u) for c in crv_b]
            if border_inner == "longitudinal":
                lib_b = {"E": BrickData("E", u=tile_l, v=tile_w, w=tile_t, mortar=mortar)}
            else:
                lib_b = {"E": BrickData("E", u=0.095, v=0.16, w=tile_t, mortar=mortar)}
            border_bricks = _flat_course_bricks(crv_b, lib_b["E"].u, lib_b["E"].v, tile_t, mortar, 0, "E")
        v_start_margin = 1.65
        v_start = (bw + mortar) / w_tot

    if bond == "transverse":
        # Straight transverse courses across flight width (Patent 336,047 / Pujol Fig. 6)
        crvs = CrvOnSrf.parallel_courses(
            srf, direction="v", spacing=tile_w + mortar, offset_mode="arclength", start_margin=0.5, n_samples=48
        )
        crvs = [_extend_curve_ends(c, 0.55 * tile_l) for c in crvs]
        lib0 = {"A": BrickData("A", u=tile_l, v=tile_w, w=tile_t, mortar=mortar)}
        l0_bricks = _flat_course_bricks(crvs, tile_l, tile_w, tile_t, mortar, 0, "A")
        if two_layer:
            # (the backing courses a little wider: lifted a tile off the soffit, twisted courses close up)
            crvs1 = CrvOnSrf.parallel_courses(
                srf, direction="u", spacing=tile_w + 1.5 * mortar, offset_mode="arclength", start_margin=0.5, n_samples=120
            )
            crvs1 = [_extend_curve_ends(c, ext_u) for c in crvs1]
            l1_bricks = _flat_course_bricks(crvs1, tile_l, tile_w, tile_t, mortar, 1, "B", lift=tile_t + 0.008)

    elif bond == "herringbone":
        # 45° herringbone of flat whole tiles (St. Paul's Chapel & Baker Hall), laid in a conformal chart of the
        # soffit past the border band, cut plumb at the soffit's plan outline and at the floor
        l0_bricks = _flat_herringbone_bricks(srf, v_start, tile_l, tile_w, tile_t, mortar)
        if two_layer:
            # (the backing courses a little wider: lifted a tile off the soffit, twisted courses close up)
            crvs1 = CrvOnSrf.parallel_courses(
                srf, direction="u", spacing=tile_w + 2.5 * mortar, offset_mode="arclength", start_margin=0.5, n_samples=160
            )
            crvs1 = [_extend_curve_ends(c, ext_u) for c in crvs1]
            l1_bricks = _flat_course_bricks(crvs1, tile_l, tile_w, tile_t, mortar, 1, "C", lift=tile_t + 0.008)

    else:
        # Longitudinal / concentric helical running-bond courses (Truñó Fig. 1, Union Club, Batlló, Buffalo)
        crvs = CrvOnSrf.parallel_courses(
            srf, direction="u", spacing=tile_w + mortar, offset_mode="arclength", start_margin=v_start_margin, n_samples=180
        )
        if border_inner is not None and len(crvs) > 2:
            crvs = crvs[1:]
        crvs = [_extend_curve_ends(c, ext_u) for c in crvs]
        l0_bricks = _flat_course_bricks(crvs, tile_l, tile_w, tile_t, mortar, 0, "A")
        if two_layer:
            # (the backing courses a little wider: lifted a tile off the soffit, twisted courses close up)
            crvs1 = CrvOnSrf.parallel_courses(
                srf, direction="u", spacing=tile_w + 1.5 * mortar, offset_mode="arclength", start_margin=0.5, n_samples=180
            )
            crvs1 = [_extend_curve_ends(c, ext_u) for c in crvs1]
            l1_bricks = _flat_course_bricks(crvs1, tile_l, tile_w, tile_t, mortar, 1, "B", lift=tile_t + 0.008, shift=0.25)

    # Flush-cut ALL soffit bricks cleanly to exact u=0 start, u=1 end, straight sides, and z=0 floor!
    border_bricks = _clip_soffit_bricks_to_ribbon_ends(border_bricks, srf, clip_sides=True, clip_floor=True)
    if bond != "herringbone":
        l0_bricks = _clip_soffit_bricks_to_ribbon_ends(l0_bricks, srf, clip_sides=True, clip_floor=True)
    l1_bricks = _clip_soffit_bricks_to_ribbon_ends(l1_bricks, srf, clip_sides=True, clip_floor=True)

    # Resolve any tight-radius intrados overlaps cleanly via R-tree bisecting!
    if border_bricks:
        l0_all, _ = CullIntersection.resolve(border_bricks + l0_bricks, mode="priority", mortar_clearance=0.005)
        border_bricks = [b for b in l0_all if b.brick_type == "E"]
        l0_bricks = [b for b in l0_all if b.brick_type != "E"]

    return l0_bricks, l1_bricks, border_bricks


def _build_steps_and_spandrels(
    srf: NURBSSurface,
    u_edges: Sequence[float],
    z_treads: Sequence[float],
    shell_thick: float = 0.056,
    spandrel_mode: str = "solid_sawtooth",
    tread_thick: float = 0.032,
    riser_thick: float = 0.028,
    nosing: float = 0.016,
    landing_indices: Sequence[int] = (),
    slab_subdivs_v: int = 3,
) -> Tuple[List[ConvexBrick], List[ConvexBrick], List[ConvexBrick]]:
    """Build dead-horizontal treads, dead-vertical risers, and clipped masonry spandrel/cellular ribs.

    Every single tread, riser, and spandrel brick is positioned strictly above the
    curved NURBS soffit extrados (z_soffit + shell_thick + 0.006 m bed gap) so there
    are ZERO inter-part collisions.
    """
    treads: List[ConvexBrick] = []
    risers: List[ConvexBrick] = []
    spandrels: List[ConvexBrick] = []
    landing_set = set(landing_indices)

    n_steps = len(u_edges) - 1
    for k in range(n_steps):
        u_a = float(u_edges[k])
        u_b = float(u_edges[k + 1])
        z_top = float(z_treads[k])
        z_prev = float(z_treads[k - 1]) if k > 0 else 0.0
        du = u_b - u_a
        if du <= 1e-6:
            continue

        # Build discrete stone/marble tread slabs across v in [0, 1]
        v_breaks = np.linspace(0.0, 1.0, max(1, slab_subdivs_v) + 1)
        u_nose = max(0.0, u_a - nosing * du / max(np.linalg.norm(srf.eval(u_b, 0.5)[:2] - srf.eval(u_a, 0.5)[:2]), 0.12))
        for si in range(len(v_breaks) - 1):
            va, vb = float(v_breaks[si]), float(v_breaks[si + 1])
            q_tr = np.array([
                srf.eval(u_nose, va)[:2],
                srf.eval(u_b, va)[:2],
                srf.eval(u_b, vb)[:2],
                srf.eval(u_nose, vb)[:2],
            ])
            q_tr = _shrink_quad(q_tr, 0.003)
            # Check local soffit height at 4 corners so tread never touches soffit
            z_soff_max = max(
                srf.eval(u_nose, va)[2], srf.eval(u_b, va)[2], srf.eval(u_b, vb)[2], srf.eval(u_nose, vb)[2]
            ) + shell_thick + 0.005
            z_tr_bot = max(z_top - tread_thick, z_soff_max)
            b_tr = _quad_prism_brick(q_tr, z_tr_bot, z_top, brick_type="T", layer=4, course_idx=k, brick_idx=si)
            if b_tr is not None:
                treads.append(b_tr)

        # Build dead-vertical ceramic/brick riser at u = u_a (skipped on flat landing extensions)
        if k not in landing_set and z_top - z_prev > 0.03:
            # Riser strip occupies [u_a, u_a + riser_u]
            step_len_xy = max(float(np.linalg.norm(srf.eval(u_b, 0.5)[:2] - srf.eval(u_a, 0.5)[:2])), 0.10)
            u_r1 = min(u_b, u_a + (riser_thick / step_len_xy) * du)
            for si in range(len(v_breaks) - 1):
                va, vb = float(v_breaks[si]), float(v_breaks[si + 1])
                q_ri = np.array([
                    srf.eval(u_a, va)[:2],
                    srf.eval(u_r1, va)[:2],
                    srf.eval(u_r1, vb)[:2],
                    srf.eval(u_a, vb)[:2],
                ])
                q_ri = _shrink_quad(q_ri, 0.003)
                z_soff_local = max(srf.eval(u_a, va)[2], srf.eval(u_a, vb)[2], srf.eval(u_r1, va)[2], srf.eval(u_r1, vb)[2]) + shell_thick + 0.006
                z_ri_bot = max(z_prev + 0.004, z_soff_local)
                z_ri_top = z_top - tread_thick - 0.005
                b_ri = _quad_prism_brick(q_ri, z_ri_bot, z_ri_top, brick_type="R", layer=3, course_idx=k, brick_idx=si)
                if b_ri is not None:
                    risers.append(b_ri)

        # Build spandrel masonry between soffit extrados and tread underside!
        u_sp0 = min(u_b - 0.05 * du, u_a + (riser_thick + 0.006) / max(float(np.linalg.norm(srf.eval(u_b, 0.5)[:2] - srf.eval(u_a, 0.5)[:2])), 0.10) * du)
        if u_sp0 >= u_b - 0.02 * du:
            continue

        if spandrel_mode == "cellular_ribs":
            # Guastavino U.S. Patent 336,047: 3 parallel thin vertical longitudinal diaphragm walls (hollow air chambers between!)
            rib_bands = [(0.02, 0.08), (0.47, 0.53), (0.92, 0.98)]
        else:
            # Solid horizontal brick spandrel backing courses (segmented into 3-4 brick courses across width)
            rib_bands = [(float(v_breaks[i]), float(v_breaks[i + 1])) for i in range(len(v_breaks) - 1)]

        brick_h = 0.062
        for ri, (va, vb) in enumerate(rib_bands):
            q_sp = np.array([
                srf.eval(u_sp0, va)[:2],
                srf.eval(u_b, va)[:2],
                srf.eval(u_b, vb)[:2],
                srf.eval(u_sp0, vb)[:2],
            ])
            q_sp = _shrink_quad(q_sp, 0.004)
            z_soff_hi = max(
                srf.eval(u_sp0, va)[2], srf.eval(u_b, va)[2], srf.eval(u_b, vb)[2], srf.eval(u_sp0, vb)[2]
            ) + shell_thick + 0.008
            z_cap = z_top - tread_thick - 0.006
            if z_cap <= z_soff_hi + 0.022:
                continue
            # Stack horizontal brick courses from z_soff_hi up to z_cap
            zc = z_soff_hi
            ci = 0
            while zc < z_cap - 0.018:
                zn = min(z_cap, zc + brick_h)
                b_sp = _quad_prism_brick(q_sp, zc, zn, brick_type="P", layer=2, course_idx=k * 10 + ci, brick_idx=ri)
                if b_sp is not None:
                    spandrels.append(b_sp)
                zc = zn + 0.006
                ci += 1

    return spandrels, risers, treads


def _build_curved_tile_banister(
    srf: NURBSSurface,
    z_step_fn: Callable[[float], float],
    height: float = 0.88,
    wall_thick: float = 0.085,
    soldier_courses: bool = True,
    n_segs: int = 38,
    u_range: Tuple[float, float] = (0.01, 0.99),
) -> Tuple[List[ConvexBrick], List[ConvexBrick]]:
    """Build an integral curved structural vertical tile parapet + ceramic handrail along inner edge v=0.

    Reproduces Baker Hall (CMU, vertical soldier-course buff tiles + red ceramic handrail),
    Cathedral of St. John the Divine (running-bond buff tiles + green glazed handrail), and
    Second Battery Armory (integral solid Guastavino tile parapet).
    """
    banister: List[ConvexBrick] = []
    handrail: List[ConvexBrick] = []

    us = np.linspace(u_range[0], u_range[1], n_segs + 1)
    # Estimate width of ribbon so wall_thick sits cleanly on the inner edge v in [0, v_w]
    w_mid = float(np.linalg.norm(srf.eval(0.5, 1.0)[:2] - srf.eval(0.5, 0.0)[:2]))
    v_w = min(0.14, wall_thick / max(w_mid, 0.5))

    course_h = 0.24 if soldier_courses else 0.135
    n_rows = max(2, int(round((height - 0.08) / (course_h + 0.008))))
    row_pitch = (height - 0.08) / n_rows

    for i in range(n_segs):
        ua, ub = float(us[i]), float(us[i + 1])
        um = 0.5 * (ua + ub)
        # Base sits slightly outside inner step edge at v in [-v_w*0.75, +v_w*0.25] so it never collides with treads!
        p0_a = srf.eval(ua, 0.0)[:2]
        p1_a = srf.eval(ua, 1.0)[:2]
        d_a = (p1_a - p0_a) / max(float(np.linalg.norm(p1_a - p0_a)), 1e-6)
        p0_b = srf.eval(ub, 0.0)[:2]
        p1_b = srf.eval(ub, 1.0)[:2]
        d_b = (p1_b - p0_b) / max(float(np.linalg.norm(p1_b - p0_b)), 1e-6)

        # Place parapet cleanly flanking the inner edge: [-wall_thick - 0.008, -0.008]
        q_par = np.array([
            p0_a - (wall_thick + 0.008) * d_a,
            p0_b - (wall_thick + 0.008) * d_b,
            p0_b - 0.008 * d_b,
            p0_a - 0.008 * d_a,
        ])
        q_par = _shrink_quad(q_par, 0.004)
        z_base = max(srf.eval(um, 0.0)[2], z_step_fn(um) - 0.02)

        for r in range(n_rows):
            z0 = z_base + r * row_pitch + 0.004
            z1 = z_base + (r + 1) * row_pitch - 0.004
            b = _quad_prism_brick(q_par, z0, z1, brick_type="W", layer=5, course_idx=r, brick_idx=i)
            if b is not None:
                banister.append(b)

        # Molded glazed ceramic handrail cap slightly wider than parapet
        q_cap = np.array([
            p0_a - (wall_thick + 0.022) * d_a,
            p0_b - (wall_thick + 0.022) * d_b,
            p0_b + 0.006 * d_b,
            p0_a + 0.006 * d_a,
        ])
        q_cap = _shrink_quad(q_cap, 0.004)
        z_cap0 = z_base + n_rows * row_pitch + 0.004
        b_cap = _quad_prism_brick(q_cap, z_cap0, z_cap0 + 0.068, brick_type="H", layer=6, course_idx=0, brick_idx=i)
        if b_cap is not None:
            handrail.append(b_cap)

    # Cleanly resolve tight inner-turn corners via bisecting so parapet & cap have 0 collisions!
    banister, _ = CullIntersection.resolve(banister, mode="bisect", mortar_clearance=0.004, same_layer_only=True)
    handrail, _ = CullIntersection.resolve(handrail, mode="bisect", mortar_clearance=0.004, same_layer_only=True)
    return banister, handrail


def _audit_stair_collisions(parts: Sequence[StairPart], tol: float = 2e-3) -> int:
    """Count any strict 3D intersections across all bricks in a stair assembly."""
    all_b = [b for p in parts for b in p.bricks]
    if not all_b:
        return 0
    tree = AABBTree([b.aabb() for b in all_b])
    n_col = 0
    for i, bi in enumerate(all_b):
        lo, hi = bi.aabb()
        for j in tree.query(lo, hi, pad=0.0):
            if j <= i:
                continue
            hit, pen, _ = sat_penetration(bi, all_b[j], clearance=0.0)
            if hit and pen > tol:
                n_col += 1
    return n_col


def _resolve_parts_strictly(parts: List[StairPart]) -> List[StairPart]:
    """Ensure 0 collisions inside and across adjacent roles while preserving role tags.
    Treads, risers, and handrails take highest priority so architectural steps are never clipped."""
    role_prio = {
        "treads": 0, "risers": 1, "handrail": 2, "banister": 3,
        "border": 4, "soffit_l0": 5, "soffit_l1": 6, "spandrel": 7, "landing": 0,
    }
    order = sorted(range(len(parts)), key=lambda i: role_prio.get(parts[i].role, 8))
    bricks_flat: List[ConvexBrick] = []
    for p_idx in order:
        for b in parts[p_idx].bricks:
            bc = b.copy()
            bc.layer = p_idx
            bricks_flat.append(bc)
    resolved, _ = CullIntersection.resolve(
        bricks_flat, mode="priority", mortar_clearance=0.003, same_layer_only=False, max_iters=3
    )
    grouped: Dict[int, List[ConvexBrick]] = {i: [] for i in range(len(parts))}
    for b in resolved:
        grouped[b.layer].append(b)
    return [StairPart(role=parts[i].role, bricks=grouped[i]) for i in range(len(parts)) if grouped[i]]


# ---------------------------------------------------------------------------
# 9 Authentic Parametric Guastavino & Catalan Stair Topology Builders
# ---------------------------------------------------------------------------


def build_01_patent_336047_parabolic_cellular() -> GuastavinoStairModel:
    """1. Straight Ramped Parabolic Flight + Hollow Cellular Diaphragm Ribs (US Patent 336,047, 1886)."""
    t0 = time.perf_counter()
    width = 1.35
    run_len = 3.92  # 14 treads * 0.28 m
    landing_len = 0.85
    total_len = run_len + landing_len
    n_steps = 14
    riser = 0.175
    total_rise = n_steps * riser  # 2.45 m

    # Authentic asymmetric parabolic ramp (Patent 336,047 Fig. 1):
    # Steep springing at bottom, horizontal tangency (dz/dx = 0) at upper landing!
    def p_in(u: float) -> np.ndarray:
        return np.array([u * total_len, 0.0])

    def p_out(u: float) -> np.ndarray:
        return np.array([u * total_len, width])

    def z_soffit(u: float, v: float) -> float:
        # Authentic Patent 336,047 concave-downward parabolic arch strictly below the step
        # re-entrant throat line (garganta): steep lower springing, tightest throat (~6 cm)
        # at mid-flight (t=0.55), and deep haunch under the upper landing for hollow cellular ribs!
        x = u * total_len
        if x >= run_len:
            t_l = (x - run_len) / max(landing_len, 1e-6)
            # Shallow concave landing arch seamlessly continuing from upper flight
            z = (total_rise - 0.34) + 0.06 * math.sin(math.pi * t_l)
        else:
            t = x / run_len
            # Step re-entrant corner line z_garganta(t) = total_rise * t - riser
            # Concave-downward arch: drops by 0.24 m at t=0 and t=1 relative to throat line
            z_throat = total_rise * t - riser - 0.11
            # Asymmetric drop: deeper haunch under top landing (Patent Fig. 1)
            arch_drop = 0.28 * (t - 0.48) ** 2 / (0.52 ** 2)
            z = max(0.0, z_throat - arch_drop)
        # Subtle transverse concave camber toward wall (Patent Fig. 5)
        return z + 0.020 * 4.0 * v * (1.0 - v)

    srf = _eval_plan_ribbon(p_in, p_out, z_soffit, nu=15, nv=5, name="patent_336047_soffit")
    l0, l1, _ = _tile_soffit_shell(srf, bond="transverse", tile_l=0.25, tile_w=0.12, tile_t=0.024, two_layer=True)

    u_edges = [k * (run_len / n_steps) / total_len for k in range(n_steps + 1)] + [1.0]
    z_treads = [(k + 1) * riser for k in range(n_steps)] + [total_rise]
    spandrels, risers, treads = _build_steps_and_spandrels(
        srf, u_edges, z_treads, shell_thick=0.062, spandrel_mode="cellular_ribs", landing_indices=[n_steps]
    )

    parts = _resolve_parts_strictly([
        StairPart("soffit_l0", l0),
        StairPart("soffit_l1", l1),
        StairPart("spandrel", spandrels),
        StairPart("risers", risers),
        StairPart("treads", treads),
    ])
    cols = _audit_stair_collisions(parts)
    return GuastavinoStairModel(
        key="01_patent_336047_parabolic_cellular",
        title="Parabolic Ramp + Cellular Ribs",
        reference="Guastavino US Patent 336,047 (1886)",
        topology_family="Straight Ramped Arch",
        surfaces=[srf],
        parts=parts,
        n_steps=n_steps,
        total_rise_m=total_rise,
        riser_m=riser,
        tread_walk_m=0.28,
        blondel_m=2 * riser + 0.28,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="3-ply transverse soffit + 3 hollow longitudinal diaphragm walls (Patent Fig. 1 & 3)",
    )


def build_02_st_pauls_lturn_pendentive() -> GuastavinoStairModel:
    """2. L-Turn Quarter-Turn Corner Pendentive Stair (St. Paul's Chapel, Columbia Univ., 1907)."""
    t0 = time.perf_counter()
    # 90° smooth quarter-turn hugging two orthogonal walls around a rounded freestanding inner eye!
    # Plan: straight lower leg (1.2 m) -> 90° circular arc (r_in=0.55 m, r_out=1.80 m) -> straight upper leg (1.2 m)
    w = 1.25
    r_in = 0.55
    r_out = r_in + w
    l_leg = 1.25
    arc_walk = 0.5 * math.pi * (r_in + 0.45 * w)
    s_tot = 2.0 * l_leg + arc_walk
    n_steps = 14
    riser = 0.172
    total_rise = n_steps * riser

    def _xy_pair(u: float) -> Tuple[np.ndarray, np.ndarray]:
        s = u * s_tot
        if s <= l_leg:
            t = s
            return np.array([r_in, -l_leg + t]), np.array([r_out, -l_leg + t])
        elif s <= l_leg + arc_walk:
            ang = ((s - l_leg) / arc_walk) * (0.5 * math.pi)
            return np.array([r_in * math.cos(ang), r_in * math.sin(ang)]), np.array([r_out * math.cos(ang), r_out * math.sin(ang)])
        else:
            t = s - (l_leg + arc_walk)
            return np.array([-t, r_in]), np.array([-t, r_out])

    def z_soffit(u: float, v: float) -> float:
        # Concave-downward warped pendentive soffit strictly below the step throat line everywhere
        # (zero soffit protrusion into the 90° corner winder treads & risers!)
        z_throat = total_rise * u - 0.25
        arch_drop = 0.14 * ((2.0 * u - 1.0) ** 2)
        return max(0.0, z_throat - arch_drop + 0.025 * 4.0 * v * (1.0 - v))

    srf = _eval_plan_ribbon(
        lambda u: _xy_pair(u)[0], lambda u: _xy_pair(u)[1], z_soffit, nu=21, nv=7, name="st_pauls_lturn_soffit"
    )
    # Authentic St. Paul's Chapel (Ochsendorf Fig. 7.1): 45° herringbone soffit + 1-tile longitudinal border!
    l0, l1, border = _tile_soffit_shell(
        srf, bond="herringbone", tile_l=0.26, tile_w=0.115, tile_t=0.022, two_layer=True, border_inner="longitudinal"
    )

    u_edges = np.linspace(0.0, 1.0, n_steps + 1)
    z_treads = [(k + 1) * riser for k in range(n_steps)]
    spandrels, risers, treads = _build_steps_and_spandrels(
        srf, u_edges, z_treads, shell_thick=0.056, spandrel_mode="solid_sawtooth"
    )
    parts = _resolve_parts_strictly([
        StairPart("border", border),
        StairPart("soffit_l0", l0),
        StairPart("soffit_l1", l1),
        StairPart("spandrel", spandrels),
        StairPart("risers", risers),
        StairPart("treads", treads),
    ])
    cols = _audit_stair_collisions(parts)
    tread_w = s_tot / n_steps
    return GuastavinoStairModel(
        key="02_st_pauls_lturn_pendentive",
        title="L-Turn Corner Pendentive Stair",
        reference="St. Paul's Chapel, Columbia Univ. (1907)",
        topology_family="Quarter-Turn Pendentive",
        surfaces=[srf],
        parts=parts,
        n_steps=n_steps,
        total_rise_m=total_rise,
        riser_m=riser,
        tread_walk_m=tread_w,
        blondel_m=2 * riser + tread_w,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="45° glazed herringbone soffit + longitudinal inner border + marble winders",
    )


def build_03_second_battery_u_springarch() -> GuastavinoStairModel:
    """3. 3-Flight Rectangular Open-Well Spring-Arch Stair + Tile Parapet (Second Battery Armory, 1909)."""
    t0 = time.perf_counter()
    # Authentic plan from Parks & Neumann cat. *130 (p073-01.jpg):
    # Hall width 3.90 m (12'-10"), rectangular open well 1.22 m (4'-0"), flight width 1.34 m.
    # Flight 1 (8 risers) -> Corner Landing 1 -> Short middle flight (4 risers) -> Corner Landing 2 -> Flight 3 (8 risers)
    w = 1.32
    well_w = 1.22  # 4'-0" open well
    leg_l = 2.32   # 8 treads * 0.29 m
    mid_l = well_w # 4 treads across short end
    riser = 0.172
    n1, n2, n3 = 8, 4, 8
    n_steps = n1 + n2 + n3
    total_rise = n_steps * riser  # 3.44 m

    # Build 3 discrete concave spring-arch flights + 2 shallow barrel-vaulted corner landings!
    # Flight 1: x in [0, leg_l], y in [0, w] (inner edge at y = w)
    # Landing 1: x in [leg_l, leg_l + w], y in [0, w]
    # Flight 2 (short transverse): x in [leg_l, leg_l + w], y in [w, w + well_w] (inner edge at x = leg_l)
    # Landing 2: x in [leg_l, leg_l + w], y in [w + well_w, 2*w + well_w]
    # Flight 3 (return): x from leg_l back to 0, y in [w + well_w, 2*w + well_w] (inner edge at y = w + well_w)
    z1 = n1 * riser
    z2 = (n1 + n2) * riser
    z3 = total_rise

    def _spring_arch_z(u: float, v: float, z0_s: float, z1_s: float) -> float:
        # Strictly below step re-entrant corner line with authentic concave-downward arch rise (f/L ~ 1/10)
        h_span = z1_s - z0_s
        z_throat = z0_s + h_span * u - riser - 0.11
        arch_drop = 0.20 * ((u - 0.5) / 0.5) ** 2
        return max(0.0, z_throat - arch_drop) + 0.020 * 4.0 * v * (1.0 - v)

    srf_f1 = _eval_plan_ribbon(
        lambda u: np.array([u * leg_l, w]),
        lambda u: np.array([u * leg_l, 0.0]),
        lambda u, v: _spring_arch_z(u, v, 0.0, z1),
        nu=13, nv=5, name="armory_flight1",
    )
    srf_l1 = _eval_plan_ribbon(
        lambda u: np.array([leg_l + u * w, w]),
        lambda u: np.array([leg_l + u * w, 0.0]),
        lambda u, v: (z1 - 0.30) + 0.055 * 4 * u * (1 - u) + 0.035 * 4 * v * (1 - v),
        nu=7, nv=5, name="armory_landing1",
    )
    srf_f2 = _eval_plan_ribbon(
        lambda u: np.array([leg_l, w + u * mid_l]),
        lambda u: np.array([leg_l + w, w + u * mid_l]),
        lambda u, v: _spring_arch_z(u, v, z1, z2),
        nu=9, nv=5, name="armory_flight2",
    )
    srf_l2 = _eval_plan_ribbon(
        lambda u: np.array([leg_l + u * w, w + well_w]),
        lambda u: np.array([leg_l + u * w, 2 * w + well_w]),
        lambda u, v: (z2 - 0.30) + 0.055 * 4 * u * (1 - u) + 0.035 * 4 * v * (1 - v),
        nu=7, nv=5, name="armory_landing2",
    )
    srf_f3 = _eval_plan_ribbon(
        lambda u: np.array([leg_l * (1.0 - u), w + well_w]),
        lambda u: np.array([leg_l * (1.0 - u), 2 * w + well_w]),
        lambda u, v: _spring_arch_z(u, v, z2, z3),
        nu=13, nv=5, name="armory_flight3",
    )

    surfaces = [srf_f1, srf_l1, srf_f2, srf_l2, srf_f3]
    l0_all, l1_all, sp_all, ri_all, tr_all, ban_all, cap_all = [], [], [], [], [], [], []

    for srf in surfaces:
        a0, a1, _ = _tile_soffit_shell(srf, bond="longitudinal", tile_l=0.25, tile_w=0.12, tile_t=0.024, two_layer=True)
        l0_all.extend(a0)
        l1_all.extend(a1)

    for srf, ns, z0_s in ((srf_f1, n1, 0.0), (srf_f2, n2, z1), (srf_f3, n3, z2)):
        ue = np.linspace(0.0, 1.0, ns + 1)
        zt = [z0_s + (k + 1) * riser for k in range(ns)]
        sp, ri, tr = _build_steps_and_spandrels(srf, ue, zt, shell_thick=0.060, spandrel_mode="solid_sawtooth")
        sp_all.extend(sp); ri_all.extend(ri); tr_all.extend(tr)
        # Integral Guastavino solid tile parapet along freestanding open-well edge (Parks & Neumann cat. *130!)
        bn, cp = _build_curved_tile_banister(
            srf, lambda u, z0_s=z0_s, ns=ns: z0_s + ns * riser * u, height=0.86, wall_thick=0.095, soldier_courses=False, n_segs=max(6, ns * 2)
        )
        ban_all.extend(bn); cap_all.extend(cp)

    # Landing deck slabs + landing spandrels
    for srf_l, zl in ((srf_l1, z1), (srf_l2, z2)):
        sp, _, tr = _build_steps_and_spandrels(
            srf_l, [0.0, 0.5, 1.0], [zl, zl], shell_thick=0.060, spandrel_mode="solid_sawtooth", landing_indices=[0, 1]
        )
        sp_all.extend(sp); tr_all.extend(tr)

    parts = _resolve_parts_strictly([
        StairPart("soffit_l0", l0_all),
        StairPart("soffit_l1", l1_all),
        StairPart("spandrel", sp_all),
        StairPart("risers", ri_all),
        StairPart("treads", tr_all),
        StairPart("banister", ban_all),
        StairPart("handrail", cap_all),
    ])
    cols = _audit_stair_collisions(parts)
    return GuastavinoStairModel(
        key="03_second_battery_u_springarch",
        title="3-Flight Open-Well Spring-Arch",
        reference="Second Battery Armory, Bronx NY (1909)",
        topology_family="Rectangular Open-Well U",
        surfaces=surfaces,
        parts=parts,
        n_steps=n_steps,
        total_rise_m=total_rise,
        riser_m=riser,
        tread_walk_m=0.29,
        blondel_m=2 * riser + 0.29,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="4'-0\" rectangular well · 3 spring-arch flights + 2 barrel landings + integral tile parapet",
    )


def build_04_baker_hall_racetrack_sinuous() -> GuastavinoStairModel:
    """4. Racetrack / Rounded-U Continuous Sinuous Stair + Soldier-Tile Balustrade (Baker Hall, CMU, 1914)."""
    t0 = time.perf_counter()
    # Authentic Baker Hall (Hornbostel, Ochsendorf Figs. 7.2-7.6, Parks & Neumann cat. *163, Block & Rippmann Fig. 9):
    # Parallel straight flights connected by a continuous 180° semicircular turn around a D-shaped open well!
    w = 1.38
    r_in = 0.62
    r_out = r_in + w
    l_leg = 2.05
    arc_walk = math.pi * (r_in + 0.45 * w)
    s_tot = 2.0 * l_leg + arc_walk
    n_steps = 26
    riser = 0.165
    total_rise = n_steps * riser  # 4.29 m (generous Beaux-Arts university hall!)

    def _xy_pair(u: float) -> Tuple[np.ndarray, np.ndarray]:
        s = u * s_tot
        if s <= l_leg:
            return np.array([s, -r_in]), np.array([s, -r_out])
        elif s <= l_leg + arc_walk:
            ang = -0.5 * math.pi + ((s - l_leg) / arc_walk) * math.pi
            cx = l_leg
            return np.array([cx + r_in * math.cos(ang), r_in * math.sin(ang)]), np.array([cx + r_out * math.cos(ang), r_out * math.sin(ang)])
        else:
            t = s - (l_leg + arc_walk)
            return np.array([l_leg - t, r_in]), np.array([l_leg - t, r_out])

    def z_soffit(u: float, v: float) -> float:
        # C2-continuous sculptural sweeping ribbon strictly below step throat line everywhere
        z_throat = total_rise * u - 0.27
        arch_drop = 0.08 * ((2.0 * u - 1.0) ** 2)
        return max(0.0, z_throat - arch_drop + 0.025 * 4.0 * v * (1.0 - v))

    srf = _eval_plan_ribbon(
        lambda u: _xy_pair(u)[0], lambda u: _xy_pair(u)[1], z_soffit, nu=27, nv=7, name="baker_hall_sinuous"
    )
    # Exposed buff 45° herringbone soffit + radial/soldier edge border (Ochsendorf Fig. 7.3 & Block Fig. 9!)
    l0, l1, border = _tile_soffit_shell(
        srf, bond="herringbone", tile_l=0.28, tile_w=0.125, tile_t=0.024, two_layer=True, border_inner="soldier"
    )

    u_edges = np.linspace(0.0, 1.0, n_steps + 1)
    z_treads = [(k + 1) * riser for k in range(n_steps)]
    spandrels, risers, treads = _build_steps_and_spandrels(
        srf, u_edges, z_treads, shell_thick=0.062, spandrel_mode="solid_sawtooth"
    )
    # Signature Baker Hall integral vertical soldier-course glazed tile balustrade + red ceramic handrail!
    banister, handrail = _build_curved_tile_banister(
        srf, lambda u: total_rise * u, height=0.92, wall_thick=0.10, soldier_courses=True, n_segs=42
    )

    parts = _resolve_parts_strictly([
        StairPart("border", border),
        StairPart("soffit_l0", l0),
        StairPart("soffit_l1", l1),
        StairPart("spandrel", spandrels),
        StairPart("risers", risers),
        StairPart("treads", treads),
        StairPart("banister", banister),
        StairPart("handrail", handrail),
    ])
    cols = _audit_stair_collisions(parts)
    tread_w = s_tot / n_steps
    return GuastavinoStairModel(
        key="04_baker_hall_racetrack_sinuous",
        title="Racetrack Sinuous Stair + Balustrade",
        reference="Baker Hall, Carnegie Tech / CMU (1914)",
        topology_family="Racetrack / Rounded-U",
        surfaces=[srf],
        parts=parts,
        n_steps=n_steps,
        total_rise_m=total_rise,
        riser_m=riser,
        tread_walk_m=tread_w,
        blondel_m=2 * riser + tread_w,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="45° herringbone soffit + radial border + upright soldier-tile parapet & ceramic cap",
    )


def build_05_batllo_square_pendentive_well() -> GuastavinoStairModel:
    """5. 4-Quarter-Turn Open Square-Well Continuous Pendentive Ribbon (Batlló Mill 1876 / St. Lawrence 1909)."""
    t0 = time.perf_counter()
    # Full 360° 4-flight wrap-around inside a square tower with rounded inner well corners (Tarragó p. 8, p129-01.jpg)!
    # Superellipse inner well |x/a|^p + |y/a|^p = 1 (p = 4.2 gives crisp square well with smooth rounded fillets!)
    a_in = 0.72
    w = 1.18
    a_out = a_in + w
    p_exp = 4.2
    n_steps = 30
    riser = 0.165
    total_rise = n_steps * riser  # 4.95 m (monumental Batlló factory story height!)

    def _super_xy(theta: float, rad: float, exp_p: float) -> np.ndarray:
        ct, st = math.cos(theta), math.sin(theta)
        denom = (abs(ct) ** exp_p + abs(st) ** exp_p) ** (1.0 / exp_p)
        return np.array([rad * ct / denom, rad * st / denom])

    # Arc-length parameterize along walking line around the 360° rounded-square perimeter!
    thetas_dense = np.linspace(0.0, 2.0 * math.pi, 360)
    walk_pts = np.asarray([0.55 * _super_xy(th, a_in, p_exp) + 0.45 * _super_xy(th, a_out, 6.0) for th in thetas_dense])
    arc_d = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(walk_pts, axis=0), axis=1))))
    s_tot = float(arc_d[-1])

    def _th_of_u(u: float) -> float:
        return float(np.interp(u * s_tot, arc_d, thetas_dense))

    def p_in(u: float) -> np.ndarray:
        return _super_xy(_th_of_u(u), a_in, p_exp)

    def p_out(u: float) -> np.ndarray:
        return _super_xy(_th_of_u(u), a_out, 6.0)

    def z_soffit(u: float, v: float) -> float:
        th = _th_of_u(u)
        # Signature undulating parabolic wall chase & corner pendentive scoops strictly below step throat line
        pendentive_wave = 0.055 * (math.cos(4.0 * th) - 1.0) * (0.35 + 0.65 * v)
        return max(0.0, total_rise * u - 0.24 + pendentive_wave + 0.025 * 4.0 * v * (1.0 - v))

    srf = _eval_plan_ribbon(p_in, p_out, z_soffit, nu=33, nv=7, name="batllo_square_pendentive")
    l0, l1, _ = _tile_soffit_shell(srf, bond="longitudinal", tile_l=0.25, tile_w=0.12, tile_t=0.022, two_layer=True)

    u_edges = np.linspace(0.0, 1.0, n_steps + 1)
    z_treads = [(k + 1) * riser for k in range(n_steps)]
    spandrels, risers, treads = _build_steps_and_spandrels(
        srf, u_edges, z_treads, shell_thick=0.056, spandrel_mode="solid_sawtooth"
    )

    parts = _resolve_parts_strictly([
        StairPart("soffit_l0", l0),
        StairPart("soffit_l1", l1),
        StairPart("spandrel", spandrels),
        StairPart("risers", risers),
        StairPart("treads", treads),
    ])
    cols = _audit_stair_collisions(parts)
    tread_w = s_tot / n_steps
    return GuastavinoStairModel(
        key="05_batllo_square_pendentive_well",
        title="Square-Well Pendentive Ribbon",
        reference="Batlló Mill (1876) & St. Lawrence (1909)",
        topology_family="4-Flight Square Open-Well",
        surfaces=[srf],
        parts=parts,
        n_steps=n_steps,
        total_rise_m=total_rise,
        riser_m=riser,
        tread_walk_m=tread_w,
        blondel_m=2 * riser + tread_w,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="360° rounded-square well · undulating wall chase + corner pendentive scoops + rasilla courses",
    )


def build_06_union_club_circular_helicoid() -> GuastavinoStairModel:
    """6. Wide-Eye Circular Open-Well Helicoidal Stair (Union Club NYC 1902 & First Church 1903)."""
    t0 = time.perf_counter()
    r_in = 0.88
    w = 1.32
    r_out = r_in + w
    sweep = 1.75 * math.pi  # 315° grand sweep
    n_steps = 26
    riser = 0.165
    total_rise = n_steps * riser  # 4.29 m

    def p_in(u: float) -> np.ndarray:
        th = u * sweep
        return np.array([r_in * math.cos(th), r_in * math.sin(th)])

    def p_out(u: float) -> np.ndarray:
        th = u * sweep
        return np.array([r_out * math.cos(th), r_out * math.sin(th)])

    def z_soffit(u: float, v: float) -> float:
        # True annular helicoid with gentle transverse concave camber (f_r ~ 3.5 cm)
        return max(0.0, total_rise * u - 0.22 + 0.035 * 4.0 * v * (1.0 - v))

    srf = _eval_plan_ribbon(p_in, p_out, z_soffit, nu=27, nv=7, name="union_club_helicoid")
    # Authentic Union Club soffit (Tarragó Fig. 23C / Ochsendorf Fig. 5.3): polar-grid concentric helical bands!
    l0, l1, _ = _tile_soffit_shell(srf, bond="polar_grid", tile_l=0.28, tile_w=0.145, tile_t=0.024, two_layer=True)

    u_edges = np.linspace(0.0, 1.0, n_steps + 1)
    z_treads = [(k + 1) * riser for k in range(n_steps)]
    spandrels, risers, treads = _build_steps_and_spandrels(
        srf, u_edges, z_treads, shell_thick=0.060, spandrel_mode="solid_sawtooth"
    )

    parts = _resolve_parts_strictly([
        StairPart("soffit_l0", l0),
        StairPart("soffit_l1", l1),
        StairPart("spandrel", spandrels),
        StairPart("risers", risers),
        StairPart("treads", treads),
    ])
    cols = _audit_stair_collisions(parts)
    tread_w = sweep * (r_in + 0.45 * w) / n_steps
    return GuastavinoStairModel(
        key="06_union_club_circular_helicoid",
        title="Circular Open-Well Helicoid",
        reference="Union Club, NYC (1902)",
        topology_family="Wide-Eye Circular Spiral",
        surfaces=[srf],
        parts=parts,
        n_steps=n_steps,
        total_rise_m=total_rise,
        riser_m=riser,
        tread_walk_m=tread_w,
        blondel_m=2 * riser + tread_w,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="Wide freestanding eye · polar-grid concentric helical soffit + sawtooth brick steps",
    )


def build_07_st_john_tight_spiral_banister() -> GuastavinoStairModel:
    """7. Tight-Eye Multi-Turn Spiral + Structural Tile Banister (Cathedral of St. John the Divine, 1910)."""
    t0 = time.perf_counter()
    # Authentic tight-eye spiral (Ochsendorf Figs. 5.6-5.8): ~2 ft (0.64 m) open eye diameter, zero central newel,
    # 1.5 full 360° revolutions (540°), stiffened by a continuous curved vertical structural tile banister!
    r_in = 0.34
    w = 1.06
    r_out = r_in + w
    sweep = 3.0 * math.pi  # 540° = 1.5 full turns!
    n_steps = 30
    riser = 0.168
    total_rise = n_steps * riser  # 5.04 m

    def p_in(u: float) -> np.ndarray:
        th = u * sweep
        return np.array([r_in * math.cos(th), r_in * math.sin(th)])

    def p_out(u: float) -> np.ndarray:
        th = u * sweep
        return np.array([r_out * math.cos(th), r_out * math.sin(th)])

    def z_soffit(u: float, v: float) -> float:
        return max(0.0, total_rise * u - 0.22 + 0.03 * 4.0 * v * (1.0 - v))

    srf = _eval_plan_ribbon(p_in, p_out, z_soffit, nu=35, nv=6, name="st_john_tight_spiral")
    l0, l1, _ = _tile_soffit_shell(srf, bond="longitudinal", tile_l=0.22, tile_w=0.125, tile_t=0.022, two_layer=True)

    u_edges = np.linspace(0.0, 1.0, n_steps + 1)
    z_treads = [(k + 1) * riser for k in range(n_steps)]
    spandrels, risers, treads = _build_steps_and_spandrels(
        srf, u_edges, z_treads, shell_thick=0.056, spandrel_mode="solid_sawtooth", slab_subdivs_v=2
    )
    # Continuous curved structural vertical tile banister wall + dark-green glazed handrail (Ochsendorf Figs. 5.7-5.8!)
    banister, handrail = _build_curved_tile_banister(
        srf, lambda u: total_rise * u, height=0.88, wall_thick=0.075, soldier_courses=False, n_segs=52
    )

    parts = _resolve_parts_strictly([
        StairPart("soffit_l0", l0),
        StairPart("soffit_l1", l1),
        StairPart("spandrel", spandrels),
        StairPart("risers", risers),
        StairPart("treads", treads),
        StairPart("banister", banister),
        StairPart("handrail", handrail),
    ])
    cols = _audit_stair_collisions(parts)
    tread_w = sweep * (r_in + 0.55 * w) / n_steps
    return GuastavinoStairModel(
        key="07_st_john_tight_spiral_banister",
        title="Tight-Eye Spiral + Tile Banister",
        reference="St. John the Divine, NYC (1910)",
        topology_family="Tight-Eye Multi-Turn Spiral",
        surfaces=[srf],
        parts=parts,
        n_steps=n_steps,
        total_rise_m=total_rise,
        riser_m=riser,
        tread_walk_m=tread_w,
        blondel_m=2 * riser + tread_w,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="540° sweep around 0.68 m open eye (no newel) + integral structural tile banister beam",
    )


def build_08_buffalo_elliptical_helicoid() -> GuastavinoStairModel:
    """8. Freestanding Elliptical Open-Well Helicoid (Buffalo General Hospital 1895, drawn by R. Guastavino I)."""
    t0 = time.perf_counter()
    # Authentic proportions from Parks & Neumann cat. *153 (p083-01.jpg):
    # Flight width 4'-7 1/2" (1.40 m), elliptical open eye (a_in=1.12 m, b_in=0.66 m), full 330° elliptical sweep!
    a_in, b_in = 1.12, 0.66
    w = 1.40
    a_out, b_out = a_in + w, b_in + w
    sweep = 1.85 * math.pi  # 333° sweep
    n_steps = 28
    riser = 0.165
    total_rise = n_steps * riser  # 4.62 m

    # CRITICAL ENGINEERING RULE: parameterize elevation & steps by TRUE ARC LENGTH along walking line
    # (offset 45% from inner rail) so treads maintain ergonomic constant depth around the tight ellipse ends!
    th_dense = np.linspace(0.0, sweep, 360)
    a_w = a_in + 0.45 * w
    b_w = b_in + 0.45 * w
    walk_xy = np.column_stack([a_w * np.cos(th_dense), b_w * np.sin(th_dense)])
    arc_w = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(walk_xy, axis=0), axis=1))))
    s_tot = float(arc_w[-1])

    def _th_of_u(u: float) -> float:
        return float(np.interp(u * s_tot, arc_w, th_dense))

    def p_in(u: float) -> np.ndarray:
        th = _th_of_u(u)
        return np.array([a_in * math.cos(th), b_in * math.sin(th)])

    def p_out(u: float) -> np.ndarray:
        th = _th_of_u(u)
        return np.array([a_out * math.cos(th), b_out * math.sin(th)])

    def z_soffit(u: float, v: float) -> float:
        return max(0.0, total_rise * u - 0.22 + 0.038 * 4.0 * v * (1.0 - v))

    srf = _eval_plan_ribbon(p_in, p_out, z_soffit, nu=29, nv=7, name="buffalo_elliptical_helicoid")
    l0, l1, _ = _tile_soffit_shell(srf, bond="longitudinal", tile_l=0.28, tile_w=0.145, tile_t=0.024, two_layer=True)

    u_edges = np.linspace(0.0, 1.0, n_steps + 1)
    z_treads = [(k + 1) * riser for k in range(n_steps)]
    spandrels, risers, treads = _build_steps_and_spandrels(
        srf, u_edges, z_treads, shell_thick=0.060, spandrel_mode="solid_sawtooth"
    )

    parts = _resolve_parts_strictly([
        StairPart("soffit_l0", l0),
        StairPart("soffit_l1", l1),
        StairPart("spandrel", spandrels),
        StairPart("risers", risers),
        StairPart("treads", treads),
    ])
    cols = _audit_stair_collisions(parts)
    tread_w = s_tot / n_steps
    return GuastavinoStairModel(
        key="08_buffalo_elliptical_helicoid",
        title="Elliptical Open-Well Helicoid",
        reference="Buffalo General Hospital (1895, R. Guastavino I)",
        topology_family="Elliptical Spiral",
        surfaces=[srf],
        parts=parts,
        n_steps=n_steps,
        total_rise_m=total_rise,
        riser_m=riser,
        tread_walk_m=tread_w,
        blondel_m=2 * riser + tread_w,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="Arc-length walking-line ellipse (constant ergonomic tread depth) + glazed risers & marble treads",
    )


def build_09_bristol_imperial_bifurcated() -> GuastavinoStairModel:
    """9. Imperial / Bifurcated Grand Atrium Stair + Vaulted Landing (Bristol County Courthouse 1893)."""
    t0 = time.perf_counter()
    # Symmetrical T/Imperial layout (Ochsendorf Fig. 3.10 & St. Joseph's Seminary cat. *86):
    # Wide central lower parabolic flight (W1 = 2.00 m, 9 risers) -> broad shallow sail-vaulted imperial landing
    # -> twin mirror-symmetric upper parabolic return flights (W2 = 1.25 m each, 9 risers) returning left & right!
    w_center = 2.00
    w_side = 1.25
    gap_well = 0.35
    leg_l = 2.61  # 9 treads * 0.29 m
    land_depth = 1.45
    total_w = w_center + 2.0 * (gap_well + w_side)  # 5.20 m grand atrium width!
    n_low, n_up = 9, 9
    riser = 0.172
    z_mid = n_low * riser
    z_top = (n_low + n_up) * riser  # 3.10 m

    def _imp_arch_z(u: float, v: float, z0_s: float, z1_s: float) -> float:
        h_span = z1_s - z0_s
        z_throat = z0_s + h_span * u - riser - 0.11
        arch_drop = 0.22 * ((u - 0.5) / 0.5) ** 2
        return max(0.0, z_throat - arch_drop) + 0.025 * 4.0 * v * (1.0 - v)

    # 1. Central wide freestanding parabolic flight: x in [0, leg_l], y in [-w_center/2, +w_center/2]
    srf_center = _eval_plan_ribbon(
        lambda u: np.array([u * leg_l, -0.5 * w_center]),
        lambda u: np.array([u * leg_l, +0.5 * w_center]),
        lambda u, v: _imp_arch_z(u, v, 0.0, z_mid),
        nu=13, nv=7, name="imperial_center_flight",
    )
    # 2. Broad shallow sail-vaulted central imperial landing: x in [leg_l, leg_l + land_depth], y in [-total_w/2, +total_w/2]
    srf_land = _eval_plan_ribbon(
        lambda u: np.array([leg_l + u * land_depth, -0.5 * total_w]),
        lambda u: np.array([leg_l + u * land_depth, +0.5 * total_w]),
        lambda u, v: (z_mid - 0.34) + 0.07 * 4 * u * (1 - u) + 0.09 * 4 * v * (1 - v),
        nu=9, nv=13, name="imperial_central_landing",
    )
    # 3. Left upper return flight: x from leg_l back to 0, y in [w_center/2 + gap_well, total_w/2]
    y_l0 = 0.5 * w_center + gap_well
    y_l1 = 0.5 * total_w
    srf_left = _eval_plan_ribbon(
        lambda u: np.array([leg_l * (1.0 - u), y_l0]),
        lambda u: np.array([leg_l * (1.0 - u), y_l1]),
        lambda u, v: _imp_arch_z(u, v, z_mid, z_top),
        nu=13, nv=5, name="imperial_left_flight",
    )
    # 4. Right upper return flight (mirror symmetric): y in [-total_w/2, -(w_center/2 + gap_well)]
    srf_right = _eval_plan_ribbon(
        lambda u: np.array([leg_l * (1.0 - u), -y_l0]),
        lambda u: np.array([leg_l * (1.0 - u), -y_l1]),
        lambda u, v: _imp_arch_z(u, v, z_mid, z_top),
        nu=13, nv=5, name="imperial_right_flight",
    )

    surfaces = [srf_center, srf_land, srf_left, srf_right]
    l0_all, l1_all, sp_all, ri_all, tr_all = [], [], [], [], []
    for srf in surfaces:
        a0, a1, _ = _tile_soffit_shell(srf, bond="longitudinal", tile_l=0.26, tile_w=0.13, tile_t=0.024, two_layer=True)
        l0_all.extend(a0); l1_all.extend(a1)

    # Central flight steps (hollow cellular ribs under wide freestanding flight!)
    ue_c = np.linspace(0.0, 1.0, n_low + 1)
    zt_c = [(k + 1) * riser for k in range(n_low)]
    sp, ri, tr = _build_steps_and_spandrels(srf_center, ue_c, zt_c, shell_thick=0.062, spandrel_mode="cellular_ribs", slab_subdivs_v=4)
    sp_all.extend(sp); ri_all.extend(ri); tr_all.extend(tr)

    # Central vaulted imperial landing deck
    sp, _, tr = _build_steps_and_spandrels(
        srf_land, [0.0, 0.5, 1.0], [z_mid, z_mid], shell_thick=0.062, spandrel_mode="solid_sawtooth", landing_indices=[0, 1], slab_subdivs_v=8
    )
    sp_all.extend(sp); tr_all.extend(tr)

    # Twin upper return flights
    ue_u = np.linspace(0.0, 1.0, n_up + 1)
    zt_u = [z_mid + (k + 1) * riser for k in range(n_up)]
    for srf_u in (srf_left, srf_right):
        sp, ri, tr = _build_steps_and_spandrels(srf_u, ue_u, zt_u, shell_thick=0.060, spandrel_mode="solid_sawtooth", slab_subdivs_v=3)
        sp_all.extend(sp); ri_all.extend(ri); tr_all.extend(tr)

    parts = _resolve_parts_strictly([
        StairPart("soffit_l0", l0_all),
        StairPart("soffit_l1", l1_all),
        StairPart("spandrel", sp_all),
        StairPart("risers", ri_all),
        StairPart("treads", tr_all),
    ])
    cols = _audit_stair_collisions(parts)
    return GuastavinoStairModel(
        key="09_bristol_imperial_bifurcated",
        title="Imperial Bifurcated Atrium Stair",
        reference="Bristol County Courthouse (1893)",
        topology_family="Imperial / Bifurcated T",
        surfaces=surfaces,
        parts=parts,
        n_steps=n_low + n_up,
        total_rise_m=z_top,
        riser_m=riser,
        tread_walk_m=0.29,
        blondel_m=2 * riser + 0.29,
        collisions=cols,
        elapsed_s=time.perf_counter() - t0,
        notes="Wide freestanding central parabolic flight -> sail-vaulted imperial landing -> twin return flights",
    )


def build_all_guastavino_stairs(log=print) -> List[GuastavinoStairModel]:
    builders = [
        build_01_patent_336047_parabolic_cellular,
        build_02_st_pauls_lturn_pendentive,
        build_03_second_battery_u_springarch,
        build_04_baker_hall_racetrack_sinuous,
        build_05_batllo_square_pendentive_well,
        build_06_union_club_circular_helicoid,
        build_07_st_john_tight_spiral_banister,
        build_08_buffalo_elliptical_helicoid,
        build_09_bristol_imperial_bifurcated,
    ]
    out: List[GuastavinoStairModel] = []
    for fn in builders:
        st = fn()
        nb = len(st.all_bricks)
        if log:
            log(
                f"  [{st.key:35s}] {nb:5d} blocks | {st.n_steps:2d} steps "
                f"(2h+t={st.blondel_m*100:.1f} cm) | collisions={st.collisions} | {st.elapsed_s:5.2f}s"
            )
        out.append(st)
    return out
