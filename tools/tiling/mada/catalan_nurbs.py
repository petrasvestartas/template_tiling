"""Generalized 3D Rational NURBS Catalan & Guastavino Vaulting Library (`_mada_cpp` C++20 backend).

Implements authentic historical and contemporary thin-tile (Catalan / timbrel / Guastavino) vault geometries
as exact 3D rational or bicubic tensor-product NURBS surfaces S(u, v), meshed with CGAL Constrained Delaunay
triangulations, guided by geometry-central Signed Heat Method (Feng & Crane, SIGGRAPH 2024) mason course fields,
and tiled in multiple staggered/cross-laminated layers with exact 3D GJK polyhedral clearance (0 collisions):

  1. barrel_lopez         - Catalan Segmental Barrel Vault (Lopez Lopez, Roca, Van Mele & Block 2019; 2.80 x 2.00 m)
  2. dome_ochsendorf      - Guastavino Spherical Dome with Oculus (Ochsendorf 2010, Ch. 4; 5.20 m span, 6"x12" tiles)
  3. sail_vault_iwlab     - Catenary Sail Vault on 4 Corner Piers (Al Asali / IW Lab 2021; 4.20 x 3.30 m, cross-ring L2)
  4. pendentive_dome      - Guastavino Byzantine Pendentive Dome on Square Bay (Ochsendorf 2010; 4.40 x 4.40 m)
  5. cross_groin_vault    - Catalan Cross / Groin Vault, 4 Intersecting NURBS Webs (Ochsendorf 2010; 4.20 x 4.20 m)
  6. cloister_vault       - Catalan Cloister / Pavilion Vault, 4 Hip-Mitred Webs (San Nicolas 1639; 4.00 x 4.00 m)
  7. gaudi_conoid         - Gaudi's Undulating Conoid Catalan Roof (Sagrada Familia Schools 1909; 5.60 x 3.40 m)
  8. helicoidal_stair     - Guastavino Helicoidal Vaulted Staircase (Ochsendorf 2010, Union Club; 3D overhanging NURBS)
  9. funicular_pavilion   - Free-Form 3-Leg Funicular Tile Pavilion with Oculus (Davis/Block 2012 & Lopez Lopez 2013-14)
"""
from contextlib import contextmanager

import numpy as np
from scipy.spatial import cKDTree

from cpp_ext import _mada_cpp
from masonry_tiling import cpp_tile_to_dict


def clamped_uniform_knots(n_ctrl, degree, u0=0.0, u1=1.0):
    """Build a standard clamped uniform NURBS knot vector of length n_ctrl + degree + 1."""
    n_spans = n_ctrl - degree
    assert n_spans >= 1
    interior = np.linspace(u0, u1, n_spans + 1)
    return np.ascontiguousarray(
        np.r_[np.full(degree, u0), interior, np.full(degree, u1)],
        dtype=np.float64,
    )


def fit_bicubic_nurbs_3d(u_grid, v_grid, X_grid, Y_grid, Z_grid, nu=18, nv=18, reg=1e-6):
    """Fit an exact smooth bicubic (p=q=3) 3D NURBS surface S(u, v) to a sampled 3D grid."""
    p = q = 3
    u0, u1 = float(u_grid.min()), float(u_grid.max())
    v0, v1 = float(v_grid.min()), float(v_grid.max())
    ku = clamped_uniform_knots(nu, p, u0, u1)
    kv = clamped_uniform_knots(nv, q, v0, v1)

    # Evaluate 1D cubic B-spline basis matrices Bu (mu, nu) and Bv (mv, nv) via unit SmoothShell probes
    mu, mv = len(u_grid), len(v_grid)

    def basis_1d(knots, n_c, pts):
        kv_dummy = clamped_uniform_knots(4, 3, 0.0, 1.0)
        xy = np.column_stack([pts, np.full_like(pts, 0.5)])
        B = np.zeros((len(pts), n_c))
        for i in range(n_c):
            C = np.zeros((n_c, 4))
            C[i, :] = 1.0
            sh = _mada_cpp.SmoothShellCpp(knots, kv_dummy, C)
            B[:, i] = np.asarray(sh.f(np.ascontiguousarray(xy, dtype=np.float64), 0, 0))
        return B

    Bu = basis_1d(ku, nu, u_grid)
    Bv = basis_1d(kv, nv, v_grid)
    Au = Bu.T @ Bu + reg * np.eye(nu)
    Av = Bv.T @ Bv + reg * np.eye(nv)
    lu_u = np.linalg.solve(Au, Bu.T)
    lu_v = np.linalg.solve(Av, Bv.T)

    Px = np.ascontiguousarray(lu_u @ X_grid @ lu_v.T, dtype=np.float64)
    Py = np.ascontiguousarray(lu_u @ Y_grid @ lu_v.T, dtype=np.float64)
    Pz = np.ascontiguousarray(lu_u @ Z_grid @ lu_v.T, dtype=np.float64)
    W = np.ones((nu, nv), dtype=np.float64)
    return _mada_cpp.NurbsSurface3DCpp(p, q, ku, kv, Px, Py, Pz, W)


def rational_arc_ctrl_1d(radius, half_angle):
    """Exact 3-point degree-2 rational Bezier arc in (x, z) over [-half_angle, +half_angle] (Piegl & Tiller Ch. 7)."""
    w1 = float(np.cos(half_angle))
    s = float(np.sin(half_angle))
    x0, z0 = -radius * s, radius * w1
    x2, z2 = radius * s, radius * w1
    x1, z1 = 0.0, radius / w1
    return (
        np.array([x0, x1, x2], dtype=np.float64),
        np.array([z0, z1, z2], dtype=np.float64),
        np.array([1.0, w1, 1.0], dtype=np.float64),
    )


def solve_boundary_chain_field(V, F, source_polylines_3d, t_coef=2.5, eikonal_iters=3):
    """Snap 3D source polylines to mesh vertices and solve geometry-central Signed Heat Method."""
    tree = cKDTree(V)
    chains = []
    for poly3, sgn in source_polylines_3d:
        _, idxs = tree.query(poly3)
        dedup = []
        for ii in idxs:
            iv = int(ii)
            if not dedup or dedup[-1] != iv:
                dedup.append(iv)
        if len(dedup) >= 2:
            chains.append(dedup if sgn >= 0 else dedup[::-1])

    res = _mada_cpp.solve_signed_heat_curves_gc(
        np.ascontiguousarray(V, dtype=np.float64),
        np.ascontiguousarray(F, dtype=np.int32),
        chains, float(t_coef), True, True, int(eikonal_iters),
    )
    phi = np.asarray(res.phi)
    # Orient sign so phi increases from source curves into the interior
    src_vs = sorted({v for ch in chains for v in ch})
    if phi.mean() < phi[src_vs].mean():
        phi = -phi
    phi = phi - np.percentile(phi[src_vs], 20)
    return _mada_cpp.evaluate_scalar_field_gradients(
        np.ascontiguousarray(V, dtype=np.float64),
        np.ascontiguousarray(F, dtype=np.int32),
        np.ascontiguousarray(phi, dtype=np.float64),
    )


def _tile_patch_layers(
    surf, outer_uv, holes_uv, source_fn,
    tile_L, tile_W, tile_T, joint_nom=0.007, joint_min=0.005, bed=0.010,
    n_layers=2, l2_cross=False, clip_planes=None,
    h_uv=0.025, h_edge_uv=0.018,
    prior_layer_obstacles=None, name="vault"
):
    """Mesh a trimmed 3D NURBS patch, solve Signed Heat field, and tile n_layers with 0 collisions."""
    if clip_planes is None:
        clip_planes = np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float64)
    else:
        clip_planes = np.ascontiguousarray(clip_planes, dtype=np.float64)

    outer_uv = np.ascontiguousarray(outer_uv, dtype=np.float64)
    holes_uv = [np.ascontiguousarray(h, dtype=np.float64) for h in holes_uv]
    md0 = _mada_cpp.mesh_nurbs_uv_cgal(surf, outer_uv, holes_uv, 0.0, float(h_uv), float(h_edge_uv))
    V0 = np.asarray(md0.V)
    UV0 = np.asarray(md0.UV)
    F0 = np.asarray(md0.F, dtype=np.int32)

    field = source_fn(surf, V0, UV0, F0)
    uv_dom = [(outer_uv, holes_uv)]

    layers_cpp = []
    for lid in range(1, n_layers + 1):
        h_off = (lid - 0.5) * tile_T + (lid - 1) * bed
        Vd = surf.eval_offset_points(UV0, float(h_off))
        phase = 0.5 if (lid % 2 == 0 and not l2_cross) else 0.0
        cross = bool(l2_cross and (lid % 2 == 0))
        obs = list(prior_layer_obstacles[lid - 1]) if (prior_layer_obstacles and lid - 1 < len(prior_layer_obstacles)) else []
        low = layers_cpp[-1] if layers_cpp else []

        cts = _mada_cpp.tile_nurbs_courses_cpp(
            surf, float(h_off), Vd, UV0, F0, field, uv_dom, clip_planes,
            float(tile_L), float(tile_W), float(tile_T),
            float(joint_nom), float(joint_min),
            float(phase), cross, obs, low, 0.005, int(lid), f"{name}_L{lid}",
        )
        layers_cpp.append(cts)

    return dict(mesh=md0, field=field, layers_cpp=layers_cpp)


# ============================================================================
# Flat tiles: the gallery's rasilla, 280 x 140 x 15 mm with 7 mm joints and an 11 mm bed, laid past the outline along
# the course field, cut exactly at it
# ============================================================================
FLAT_L, FLAT_W, FLAT_T, FLAT_J, FLAT_BED = 0.280, 0.140, 0.015, 0.007, 0.011


@contextmanager
def _tile_size(length, width, thickness, joint, bed):
    """The flat tiles of one vault at its own published size (tile, joint and bed), the default size after it."""
    global FLAT_L, FLAT_W, FLAT_T, FLAT_J, FLAT_BED
    default = (FLAT_L, FLAT_W, FLAT_T, FLAT_J, FLAT_BED)
    FLAT_L, FLAT_W, FLAT_T, FLAT_J, FLAT_BED = length, width, thickness, joint, bed
    try:
        yield
    finally:
        FLAT_L, FLAT_W, FLAT_T, FLAT_J, FLAT_BED = default


def _flat_h(lid):
    """Height of layer lid's bottom face above the surface."""
    return (lid - 1) * (FLAT_T + FLAT_BED)


def _flat_planes(clip_planes):
    """Rows (nx, ny, nz, d) keeping n . p >= d, as flat_tiles (origin, normal) half-spaces keeping normal . (p - origin) <= 0."""
    out = []
    for row in np.atleast_2d(np.asarray(clip_planes, dtype=np.float64)):
        n = row[:3] / np.linalg.norm(row[:3])
        out.append((n * row[3] / np.linalg.norm(row[:3]), -n))
    return out


def _flat_trim(surf, outer_uv, holes_uv, h):
    """The trim outline of a patch at height h above the surface: its loops in uv, densified, with their points on the
    offset surface, and a grid of the offset surface to start projections from."""
    from shapely.geometry import Polygon

    loops = []
    for uv in [outer_uv] + list(holes_uv):
        uv = np.asarray(uv, dtype=np.float64)
        closed = np.vstack([uv, uv[:1]])
        t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))])
        ts = np.linspace(0.0, t[-1], max(600, len(uv) * 4), endpoint=False)
        dense = np.ascontiguousarray(np.column_stack([np.interp(ts, t, closed[:, 0]), np.interp(ts, t, closed[:, 1])]))
        loops.append((dense, np.asarray(surf.eval_offset_points(dense, float(h)))))
    ku, kv = np.asarray(surf.ku), np.asarray(surf.kv)
    lo, hi = np.array([ku[surf.p], kv[surf.q]]), np.array([ku[-surf.p - 1], kv[-surf.q - 1]])
    gu, gv = np.meshgrid(np.linspace(lo[0], hi[0], 160), np.linspace(lo[1], hi[1], 160))
    grid_uv = np.ascontiguousarray(np.column_stack([gu.ravel(), gv.ravel()]))
    grid = np.asarray(surf.eval_offset_points(grid_uv, float(h)))
    return dict(surf=surf, h=float(h), loops=loops, poly_uv=Polygon(loops[0][0], [lp[0] for lp in loops[1:]]).buffer(0),
                tree=cKDTree(np.vstack([lp[1] for lp in loops])), grid_uv=grid_uv, grid=cKDTree(grid), lo=lo, hi=hi)


def _trim_uv(trim, pts):
    """Points near a trim's offset surface carried onto it: their uv, and the surface's tangents (d/du, d/dv) there."""
    surf, h = trim["surf"], trim["h"]
    uv = trim["grid_uv"][trim["grid"].query(pts)[1]].copy()
    eps = 1e-6
    for _ in range(6):
        S = np.asarray(surf.eval_offset_points(np.ascontiguousarray(uv), h))
        Su = (np.asarray(surf.eval_offset_points(np.ascontiguousarray(uv + [eps, 0.0]), h)) - S) / eps
        Sv = (np.asarray(surf.eval_offset_points(np.ascontiguousarray(uv + [0.0, eps]), h)) - S) / eps
        Jm = np.stack([Su, Sv], axis=2)
        A = np.einsum("nki,nkj->nij", Jm, Jm) + 1e-12 * np.eye(2)
        uv = np.clip(uv + np.linalg.solve(A, np.einsum("nki,nk->ni", Jm, pts - S)[..., None])[..., 0], trim["lo"], trim["hi"] - eps)
    return uv, Su, Sv


def _lift_clear(tile, below):
    """A tile lifted along its normal, 2 mm at a time, until it keeps half a bed from the solids of the layer below."""
    if not below:
        return
    corners = np.array([[x, y, z] for x in (-0.5, 0.5) for y in (-0.5, 0.5) for z in (0.0, 1.0)])
    near = [np.ascontiguousarray(np.asarray(sd["verts"], dtype=np.float64)) for sd in below
            if np.linalg.norm(np.asarray(sd["verts"]).mean(axis=0) - tile.centre) < 0.4]
    for _ in range(50):
        box = tile.centre + (tile.lift + corners[:, 2:] * tile.thickness) * tile.ez + corners[:, :1] * tile.length * tile.ex + corners[:, 1:2] * tile.width * tile.ey
        if all(_mada_cpp.gjk_distance_3d(np.ascontiguousarray(box), low) >= 0.5 * FLAT_BED for low in near):
            return
        tile.lift += 0.002


def _flat_fill_gaps(surf, trim, solids, planes, lid, plan=None, below=()):
    """Cut tiles in every gap a layer leaves inside its trim that is wider than 2 cm (the wedges of a ring at an oculus,
    the open end of a twisted course): a whole tile laid at the gap's most inside point, along the nearest tile, cut a
    joint off the tiles around and at the trim, then the next, until the gap is closed; a piece that would come
    within half a joint of a tile is left out, and one over a layer below is lifted clear of it."""
    from shapely.geometry import MultiPoint, Polygon
    from shapely.ops import polylabel, unary_union
    from stereotomy.flat_tiles import Tile

    verts = [np.ascontiguousarray(np.asarray(sd["verts"], dtype=np.float64)) for sd in solids]
    mids = np.array([v.mean(axis=0) for v in verts])
    axes = [np.linalg.svd(v - v.mean(axis=0))[2] for v in verts]
    uv_mid, Su, Sv = _trim_uv(trim, mids)
    scale = float(np.median(np.sqrt(0.5 * (np.sum(Su * Su, axis=1) + np.sum(Sv * Sv, axis=1)))))

    def footprint(V):
        # a piece's outline in uv, grown by half a joint and a millimetre
        return MultiPoint(_trim_uv(trim, V)[0]).convex_hull.buffer((0.5 * FLAT_J + 0.001) / scale)

    gaps = trim["poly_uv"].difference(unary_union([footprint(V) for V in verts]))
    gaps = [g for g in getattr(gaps, "geoms", [gaps]) if not g.buffer(-0.01 / scale).is_empty]
    filled = []
    for gap in gaps:
        for _ in range(40):
            part = gap.buffer(-0.5 * FLAT_J / scale)
            if part.is_empty or part.buffer(-0.01 / scale).is_empty:
                break
            part = max(getattr(part, "geoms", [part]), key=lambda g: g.area)
            p_uv = np.array(polylabel(part, tolerance=0.002 / scale).coords[0])
            # a whole tile at that point, flat on the surface, along the nearest laid tile
            c = np.asarray(surf.eval_offset_points(np.ascontiguousarray([p_uv]), float(_flat_h(lid))))[0]
            n = np.asarray(surf.eval_offset_normals(np.ascontiguousarray([p_uv]), float(_flat_h(lid))))[0]
            n *= np.sign(n[2] + 1e-12) if abs(n[2]) > 1e-9 else 1.0
            ex = axes[int(cKDTree(mids).query(c)[1])][0]
            ex = ex - (ex @ n) * n
            ex /= np.linalg.norm(ex)
            tile = Tile(c, ex, np.cross(n, ex), n, FLAT_L, FLAT_W, FLAT_T, "F", -1, lid)
            _lift_clear(tile, below)
            # cut to the gap, a joint off the tiles around; where the flat piece still comes too close, a joint more
            placed = []
            for extra in (0.0, 0.5, 1.0, 2.0):
                region = gap.buffer(-(0.5 + extra) * FLAT_J / scale)
                region = [g for g in getattr(region, "geoms", [region]) if g.intersects(part.buffer(1e-9))]
                if not region:
                    break
                region = max(region, key=lambda g: g.area)
                trim_gap = _flat_trim(surf, np.asarray(region.exterior.coords[:-1]), [np.asarray(r.coords[:-1]) for r in region.interiors], trim["h"])
                pieces = [np.ascontiguousarray(np.asarray(sd["verts"], dtype=np.float64)) for sd in _flat_solids([tile], trim_gap, planes, lid, plan)]
                near = [W for W in verts if np.linalg.norm(W.mean(axis=0) - c) < FLAT_L + 0.2]
                if pieces and all(_mada_cpp.gjk_distance_3d(V, W) >= 0.5 * FLAT_J for V in pieces for W in near):
                    placed = _flat_solids([tile], trim_gap, planes, lid, plan)
                    break
            # a piece under 2 cm wide is a sliver no mason would cut: the gap stays mortar
            wide = []
            for sd in placed:
                P = np.asarray(sd["verts"], dtype=np.float64)
                P = P - P.mean(axis=0)
                if np.sort(np.ptp(P @ np.linalg.svd(P)[2].T, axis=0))[1] >= 0.02:
                    wide.append(sd)
            placed = wide
            for sd in placed:
                sd["is_cut"] = True
                filled.append(sd)
                verts.append(np.ascontiguousarray(np.asarray(sd["verts"], dtype=np.float64)))
            gap = gap.difference(footprint(verts[-1]) if placed else part.buffer(0.01 / scale))
            if gap.is_empty:
                break
    return filled


def _flat_solids(tiles, trim, planes, lid, plan=None, near=0.35):
    """Every tile cut at the trim outline (none: only the plan and the planes) and the planes, one solid per kept piece. The outline is carried into the
    tile's plane along its normal: exactly for the trim points within ``near`` of the tile, by the surface's tangent
    map at the tile beyond, so a tile on a steep leg is cut square through its thickness, never plumb."""
    from shapely.geometry import Point, Polygon
    from stereotomy.flat_tiles import cut_solids

    if not tiles:
        return []
    if trim is None:
        out = []
        for tile in tiles:
            solids, was_cut = cut_solids(tile, plan, list(planes) + getattr(tile, "cuts", []))
            out += [dict(verts=np.asarray(sd["vertices"]), faces=sd["faces"], is_cut=bool(was_cut), course=int(tile.course), layer=int(lid)) for sd in solids]
        return out
    surf, h = trim["surf"], trim["h"]
    mids = np.array([t.centre + (t.lift + 0.5 * t.thickness) * t.ez for t in tiles])

    # each tile's middle point on the offset surface: its uv and the surface's tangents there
    uv, Su, Sv = _trim_uv(trim, mids)

    dist = trim["tree"].query(mids)[0]
    out = []
    for i, tile in enumerate(tiles):
        local = None
        if dist[i] > near - 0.1:
            if not trim["poly_uv"].contains(Point(uv[i])):
                continue
        else:
            J = np.array([[tile.ex @ Su[i], tile.ex @ Sv[i]], [tile.ey @ Su[i], tile.ey @ Sv[i]]])
            rings = []
            for duv_loop, pts in trim["loops"]:
                xy = (duv_loop - uv[i]) @ J.T
                d = pts - mids[i]
                close = np.linalg.norm(d, axis=1) < near
                xy[close] = np.column_stack([d[close] @ tile.ex, d[close] @ tile.ey])
                rings.append(xy)
            local = Polygon(rings[0], rings[1:]).buffer(0)
        solids, was_cut = cut_solids(tile, plan, list(planes) + getattr(tile, "cuts", []), local=local)
        for sd in solids:
            out.append(dict(verts=np.asarray(sd["vertices"]), faces=sd["faces"], is_cut=bool(was_cut), course=int(tile.course), layer=int(lid)))
    return out


def _flat_cpp_tile(piece):
    """A flat tile piece as a C++ tile, so the C++ stair blocks keep their bed above it."""
    V = np.ascontiguousarray(np.asarray(piece["verts"], dtype=np.float64))
    _, _, axes = np.linalg.svd(V - V.mean(axis=0))
    tile = _mada_cpp.TileCpp()
    tile.verts, tile.parts, tile.faces = V, [V], [list(f) for f in piece["faces"]]
    tile.c = tile.center = V.mean(axis=0)
    tile.radius = float(np.linalg.norm(V - V.mean(axis=0), axis=1).max())
    tile.ex, tile.ey, tile.ez = axes[0], axes[1], axes[2] * np.sign(axes[2][2] + 1e-12)
    tile.layer = int(piece["layer"])
    return tile


def _flat_course_layer(surf, UV, F, phi, trim, planes, lid, shift=0.0, plan=None, even=False, below=()):
    """Layer lid of flat tiles along the iso-courses of phi (one course every W + J) on the mesh (UV, F) of the
    surface, cut at the plan outline and the planes. With ``even`` phi need not be a distance: each course is put at
    the first level that keeps it W + J from the course before it everywhere inside the trim, widened at each point by
    how far a flat tile strays from the sharper of the two courses there, where they bend inside the surface. A tile that comes
    within a bed's half of a solid ``below`` (the layer under it, where the surface bends sharply) is lifted clear."""
    from stereotomy.flat_tiles import along_courses

    h = _flat_h(lid)
    UV = np.ascontiguousarray(UV, dtype=np.float64)
    V = np.ascontiguousarray(surf.eval_offset_points(UV, float(h)), dtype=np.float64)
    N = np.asarray(surf.eval_offset_normals(UV, float(h)))
    N = N * np.sign(np.sum(N[:, 2]) + 1e-12)
    F = np.ascontiguousarray(F, dtype=np.int32)
    phi = np.ascontiguousarray(phi, dtype=np.float64)
    fld = _mada_cpp.evaluate_scalar_field_gradients(V, F, phi)
    pitch = FLAT_W + FLAT_J
    off = 0.5 if lid % 2 == 0 else 0.0
    tree = cKDTree(V)

    def traced(level):
        return _mada_cpp.extract_course_curves_cpp(V, F, phi, float(level), np.asarray(fld.G), np.asarray(fld.N_f))

    if not even:
        courses = [(k, br) for k in range(int(np.floor(phi.min() / pitch)) - 1, int(np.ceil(phi.max() / pitch)) + 1) for br in traced((k + 0.5 + off) * pitch)]
    else:
        import shapely

        def dense(branches):
            # the course's points every centimetre, which of them lie inside the trim, and at each how far a flat tile
            # strays sideways from the course where it bends inside the surface: the in-surface deviation of the
            # course from the chord of one tile length centred there
            k = int(round(0.5 * FLAT_L / 0.01))
            pts, sag = [], []
            for br in branches:
                br = np.asarray(br)
                P = [br[0:1]] + [a + np.outer(np.linspace(0.0, 1.0, max(int(np.linalg.norm(b - a) / 0.01), 1) + 1)[1:], b - a) for a, b in zip(br[:-1], br[1:])]
                P = np.vstack(P)
                s = np.zeros(len(P))
                if len(P) > 2 * k:
                    dev = P[k:-k] - 0.5 * (P[:-2 * k] + P[2 * k:])
                    n = N[tree.query(P[k:-k])[1]]
                    s[k:-k] = np.linalg.norm(dev - np.sum(dev * n, axis=1)[:, None] * n, axis=1)
                    # where a stretcher strays past one and a half joints along_courses turns the course pair into
                    # headers, whose chord along the course is a tile width: their sag is (W/L)^2 of it
                    s = np.where(s > 1.5 * FLAT_J, s * (FLAT_W / FLAT_L) ** 2, s)
                pts.append(P)
                sag.append(s)
            P, sag = np.vstack(pts), np.concatenate(sag)
            if trim is None:
                return P, sag, np.ones(len(P), dtype=bool)
            uv = UV[tree.query(P)[1]]
            return P, sag, shapely.contains_xy(trim["poly_uv"].buffer(0.02), uv[:, 0], uv[:, 1])

        k0 = max(0, int(np.floor(phi.min() / pitch)))
        while not traced((k0 + 0.5 + off) * pitch) and (k0 + 0.5 + off) * pitch < phi.max():
            k0 += 1
        l0 = (k0 + 0.5 + off) * pitch
        courses = [(k0, br) for br in traced(l0)]
        for d in (1, -1):
            k, (prev, prev_sag, _) = k0, dense(traced(l0))
            level = l0
            while phi.min() < level + d * pitch < phi.max():
                step = d * pitch
                while True:
                    branches = traced(level + step)
                    if not branches:
                        break
                    P, sag, inside = dense(branches)
                    if not inside.any() or abs(step) > 2.0 * pitch:
                        break
                    dist, near = cKDTree(prev).query(P[inside])
                    if np.all(dist >= pitch + np.maximum(sag[inside], prev_sag[near])):
                        break
                    step += d * 0.002
                if not branches:
                    break
                level += step
                k += d
                courses += [(k, br) for br in branches]
                prev, prev_sag, _ = dense(branches)
    anchor = V.mean(axis=0) if trim is None else np.asarray(surf.eval_offset_points(np.asarray([trim["poly_uv"].representative_point().coords[0]]), float(h)))[0]
    tiles = along_courses(courses, lambda c: N[tree.query(c)[1]], FLAT_L, FLAT_W, FLAT_J, FLAT_T, anchor, shift=shift + 0.5 * off, layer=lid)

    # closers: where a bent course opens a head joint wider than three joints and 2 cm, a tile laid across it and cut
    # square a joint off the two tiles' ends fills it, a flat piece of a whole tile
    from dataclasses import replace

    def course_frame(t):
        # the direction a tile runs along its course, its half extent along it and across it (a header course, kind D, is turned)
        return (t.ey, 0.5 * t.width, 0.5 * t.length) if t.kind == "D" else (t.ex, 0.5 * t.length, 0.5 * t.width)

    centres = np.array([t.centre for t in tiles])
    closers = []
    for a, ta in enumerate(tiles):
        da, half_a, side_a = course_frame(ta)
        best, tb = None, None
        for b in cKDTree(centres).query_ball_point(ta.centre, FLAT_L + 0.2):
            t = tiles[b]
            if b == a or t.course != ta.course or t.kind != ta.kind or abs(float(course_frame(t)[0] @ da)) < 0.8 or t.length != ta.length:
                continue
            ahead = float((t.centre - ta.centre) @ da)
            if ahead > 0.0 and abs(float((t.centre - ta.centre) @ np.cross(ta.ez, da))) < side_a and (best is None or ahead < best):
                best, tb = ahead, t
        if tb is None:
            continue
        db, half_b, side_b = course_frame(tb)
        db = db * np.sign(float(db @ da))
        sa, sb = np.cross(ta.ez, da), np.cross(tb.ez, db)
        end_a = ta.centre + half_a * da
        start_b = tb.centre - half_b * db
        gaps = [float(np.linalg.norm((start_b + s * side_b * sb) - (end_a + s * side_a * sa))) for s in (-1.0, 1.0)]
        if max(gaps) < 3.0 * FLAT_J + 0.02:
            continue
        ez = ta.ez + tb.ez
        ez /= np.linalg.norm(ez)
        ex = start_b - end_a
        ex -= (ex @ ez) * ez
        ex /= np.linalg.norm(ex)
        closer = replace(ta, centre=0.5 * (end_a + start_b), ex=ex, ey=np.cross(ez, ex), ez=ez, kind="C", lift=0.5 * (ta.lift + tb.lift))
        # cut a joint off both ends, and inside both tiles' courses
        closer.cuts = [(end_a + FLAT_J * da, -da), (start_b - FLAT_J * db, db)]
        closer.cuts += [(t.centre + s * side * sd, s * sd) for t, side, sd in ((ta, side_a, sa), (tb, side_b, sb)) for s in (-1.0, 1.0)]
        closers.append(closer)
    tiles += closers
    for tile in tiles:
        _lift_clear(tile, below)
    solids = _flat_solids([t for t in tiles if t.kind != "C"], trim, planes, lid, plan)
    # a closer piece that comes within half a joint of another tile (a tight course bending away) is left out
    kept = [np.ascontiguousarray(np.asarray(sd["verts"], dtype=np.float64)) for sd in solids]
    for sd in _flat_solids([t for t in tiles if t.kind == "C"], trim, planes, lid, plan):
        V = np.ascontiguousarray(np.asarray(sd["verts"], dtype=np.float64))
        c = V.mean(axis=0)
        if all(_mada_cpp.gjk_distance_3d(V, W) >= 0.5 * FLAT_J for W in kept if np.linalg.norm(W.mean(axis=0) - c) < 0.5):
            solids.append(sd)
            kept.append(V)
    if trim is not None:
        solids += _flat_fill_gaps(surf, trim, solids, planes, lid, plan, below)
    return solids


def _flat_spine_layer(surf, spine_uv, trim, planes, lid, shift=0.0, plan=None, header=False):
    """Layer lid of flat tiles in one course along a spine (a rib, a band, a border ring), cut at the outline and planes;
    as headers (across the spine) when ``header``."""
    from stereotomy.flat_tiles import along_courses

    h = _flat_h(lid)
    spine_uv = np.ascontiguousarray(spine_uv, dtype=np.float64)
    P = np.asarray(surf.eval_offset_points(spine_uv, float(h)))
    N = np.asarray(surf.eval_offset_normals(spine_uv, float(h)))
    N = N * np.sign(np.sum(N[:, 2]) + 1e-12)
    tree = cKDTree(P)
    # a header course lays each tile across the spine: a rib one tile length wide
    along, across = (FLAT_W, FLAT_L) if header else (FLAT_L, FLAT_W)
    tiles = along_courses([(0, P)], lambda c: N[tree.query(c)[1]], along, across, FLAT_J, FLAT_T, P[len(P) // 2], shift=shift, layer=lid)
    return _flat_solids(tiles, trim, planes, lid, plan)


def _flat_patch_layers(surf, outer_uv, holes_uv, source_fn, clip_planes, n_layers=2, h_uv=0.03, h_edge_uv=0.02, grow=0.30, even=False):
    """A trimmed patch tiled in n_layers of flat tiles: the course field is solved on the patch and on the patch grown
    ``grow`` m past its outer trim (its sources must lie on the patch), the courses laid over the grown patch and every tile cut
    at the trim outline (square through its thickness) and the clip planes. Layer 2 is laid half a course and half a tile across layer 1."""
    from shapely.geometry import LinearRing, Point, Polygon, box

    outer_uv = np.ascontiguousarray(outer_uv, dtype=np.float64)
    holes_uv = [np.ascontiguousarray(hh, dtype=np.float64) for hh in holes_uv]
    md0 = _mada_cpp.mesh_nurbs_uv_cgal(surf, outer_uv, holes_uv, 0.0, float(h_uv), float(h_edge_uv))
    V0, UV0, F0 = np.asarray(md0.V), np.asarray(md0.UV), np.asarray(md0.F, dtype=np.int32)
    field = source_fn(surf, V0, UV0, F0)

    # the grown patch: the outer trim pushed out by `grow` metres (in uv by the mesh's own scale), inside the knots
    e = np.vstack([F0[:, [0, 1]], F0[:, [1, 2]], F0[:, [2, 0]]])
    scale = float(np.median(np.linalg.norm(V0[e[:, 0]] - V0[e[:, 1]], axis=1) / np.maximum(np.linalg.norm(UV0[e[:, 0]] - UV0[e[:, 1]], axis=1), 1e-12)))
    ku, kv = np.asarray(surf.ku), np.asarray(surf.kv)
    knots = box(ku[surf.p], kv[surf.q], ku[-surf.p - 1], kv[-surf.q - 1]).buffer(-1e-4)
    grown = Polygon(outer_uv).buffer(grow / scale, join_style=2).intersection(knots)
    if grown.geom_type != "Polygon":
        grown = max(grown.geoms, key=lambda g: g.area)
    # the holes shrunk by as much, so the courses also run on past an oculus and are cut at it; a hole whose rim
    # holds the field's sources (a funnel, a ring from its oculus) keeps its rim
    phi0 = np.asarray(field.phi, dtype=np.float64)
    holes_x = []
    for hh in holes_uv:
        rim = LinearRing(hh)
        on_rim = np.array([rim.distance(Point(uv)) < 1e-7 for uv in UV0])
        shrunk = Polygon(hh).buffer(-grow / scale, join_style=2)
        if on_rim.any() and phi0[on_rim].min() <= phi0.min() + 1e-9:
            holes_x.append(hh)
        elif not shrunk.is_empty and shrunk.geom_type == "Polygon":
            ring = np.asarray(shrunk.exterior.coords[:-1])
            holes_x.append(np.ascontiguousarray(ring if Polygon(ring).exterior.is_ccw == Polygon(hh).exterior.is_ccw else ring[::-1]))
    mdx = _mada_cpp.mesh_nurbs_uv_cgal(surf, np.asarray(grown.exterior.coords[:-1]), holes_x, 0.0, float(h_uv), float(h_edge_uv))
    UVx, Fx = np.asarray(mdx.UV), np.asarray(mdx.F, dtype=np.int32)

    # the field solved again on the grown patch: its sources are on the patch, so the courses run on past the trim
    Vx = np.asarray(mdx.V)
    phix = np.asarray(source_fn(surf, Vx, UVx, Fx).phi, dtype=np.float64)

    planes = _flat_planes(clip_planes)
    layers = []
    for lid in range(1, n_layers + 1):
        trim = _flat_trim(surf, outer_uv, holes_uv, _flat_h(lid) + 0.5 * FLAT_T)
        layers.append(_flat_course_layer(surf, UVx, Fx, phix, trim, planes, lid, even=even, below=layers[-1] if layers else ()))
    return dict(mesh=md0, field=field, layers=layers)


# ============================================================================
# 9 Historical & Contemporary Catalan / Guastavino NURBS Vault Builders
# ============================================================================

def build_barrel_lopez():
    """1. Catalan Segmental Barrel Vault (Lopez Lopez, Roca, Van Mele & Block 2019, Eng. Struct.):
    Span 2.80 m, Rise 0.28 m (1:10), Length 2.00 m, Rasilla 280 x 140 x 14 mm, 2 staggered layers."""
    span, rise, depth = 2.80, 0.28, 2.00
    R = (0.25 * span ** 2 + rise ** 2) / (2.0 * rise)
    theta = float(np.arcsin(0.5 * span / R))
    # Smooth bicubic NURBS barrel extended slightly beyond springing/ends so exact 3D planes cut every corner cleanly!
    ug = np.linspace(-1.06, 1.06, 35)
    vg = np.linspace(-1.06, 1.06, 21)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    ang = theta * U
    X = R * np.sin(ang)
    Y = 0.5 * depth * Vg
    Z = R * np.cos(ang) + (rise - R)
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=18, nv=10)

    outer_uv = np.array([[-1.04, -1.04], [1.04, -1.04], [1.04, 1.04], [-1.04, 1.04]])

    def src_fn(s, V, UV, F):
        # Exact analytical meridional arc-length from left straight springing edge -> 0.000 deg wiggle, whole border course!
        phi = R * (theta + np.arcsin(np.clip(V[:, 0] / R, -0.9999, 0.9999)))
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -0.5 * span],
        [-1.0, 0.0, 0.0, -0.5 * span],
        [0.0, 1.0, 0.0, -0.5 * depth],
        [0.0, -1.0, 0.0, -0.5 * depth],
    ])
    with _tile_size(0.280, 0.140, 0.014, 0.008, 0.010):
        out = _flat_patch_layers(surf, outer_uv, [], src_fn, planes, h_uv=0.055, h_edge_uv=0.036)
    return _pack_vault_result(
        "01_barrel_lopez",
        "Catalan Segmental Barrel Vault (Lopez Lopez et al. 2019)",
        "Span 2.80 m, rise 0.28 m (1:10), depth 2.00 m | Rasilla 280x140x14 mm (2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers"],
    )


def build_dome_ochsendorf():
    """2. Guastavino Spherical Dome with Oculus (Ochsendorf 2010, Ch. 4):
    Span 5.00 m, Rise 1.45 m, Oculus 1.00 m | Guastavino 305 x 152 x 20 mm (6\"x12\") concentric rings."""
    span, rise, r_oculus = 5.00, 1.45, 0.50
    R = (0.25 * span ** 2 + rise ** 2) / (2.0 * rise)
    r_max = 0.5 * span
    ug = np.linspace(-1.05, 1.05, 45)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X = r_max * U
    Y = r_max * Vg
    # the sphere, continued past r_c = 1.04 r_max by its tangent cone (smooth, so the rim courses do not ripple)
    rr = np.hypot(X, Y)
    r_c = 1.04 * r_max
    z_c = np.sqrt(R ** 2 - r_c ** 2)
    Z = np.where(rr < r_c, np.sqrt(np.clip(R ** 2 - rr ** 2, 0.0, None)), z_c - r_c / z_c * (rr - r_c)) - (R - rise)
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=22, nv=22)

    th = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    outer_uv = np.column_stack([np.cos(th), np.sin(th)])
    hole_uv = np.column_stack([(r_oculus / r_max) * np.cos(th[::-1]), (r_oculus / r_max) * np.sin(th[::-1])])

    def src_fn(s, V, UV, F):
        # Exact smooth analytical meridional arc-length from springing rim to oculus (zero mesh ripples -> 100% whole hoop bricks!)
        r_xy = np.linalg.norm(V[:, :2], axis=1)
        phi_max_arc = R * np.arcsin(np.clip(r_max / R, 0.0, 0.9999))
        phi = phi_max_arc - R * np.arcsin(np.clip(r_xy / R, 0.0, 0.9999))
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    with _tile_size(0.305, 0.152, 0.020, 0.010, 0.013):
        out = _flat_patch_layers(surf, outer_uv, [hole_uv], src_fn, planes, h_uv=0.036, h_edge_uv=0.024, even=True)
    return _pack_vault_result(
        "02_dome_ochsendorf",
        "Guastavino Spherical Dome with Oculus (Ochsendorf 2010)",
        "Span 5.00 m, rise 1.45 m, oculus 1.00 m | Guastavino 305x152x20 mm (6\"x12\", 2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers"],
    )


def build_sail_vault_iwlab():
    """3. Catenary Sail Vault on 4 Corner Piers (Al Asali / IW Lab 2021 & Catalan Boveda Vaida):
    4.20 x 3.30 m rectangular plan, edge arch rise 0.42 m, crown 0.63 m | Razor-flush 45-deg mitred
    perimeter arch border bands + 4 border-parallel Catalan quadrants meeting at tight diagonal mitres."""
    Lx, Ly, edge_r, crown_r, a_cat = 4.20, 3.30, 0.42, 0.63, 1.6
    hx, hy = 0.5 * Lx, 0.5 * Ly
    ug = np.linspace(-1.12, 1.12, 45)
    vg = np.linspace(-1.12, 1.12, 45)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    cu = (np.cosh(a_cat) - np.cosh(a_cat * np.clip(U, -1.14, 1.14))) / (np.cosh(a_cat) - 1.0)
    cv = (np.cosh(a_cat) - np.cosh(a_cat * np.clip(Vg, -1.14, 1.14))) / (np.cosh(a_cat) - 1.0)
    Z = edge_r * cu + edge_r * cv + (crown_r - 2.0 * edge_r) * cu * cv
    surf = fit_bicubic_nurbs_3d(ug, vg, hx * U, hy * Vg, Z, nu=22, nv=22)

    def z_plan(x, y):
        # the sail's height over a plan point
        c_x = (np.cosh(a_cat) - np.cosh(a_cat * np.clip(x / hx, -1.14, 1.14))) / (np.cosh(a_cat) - 1.0)
        c_y = (np.cosh(a_cat) - np.cosh(a_cat * np.clip(y / hy, -1.14, 1.14))) / (np.cosh(a_cat) - 1.0)
        return edge_r * c_x + edge_r * c_y + (crown_r - 2.0 * edge_r) * c_x * c_y

    surfs_all = [surf]
    meshes_all = []
    fields_all = []
    layers_all = [[], []]

    # 1. Flush 2-layer perimeter arch border ring INSIDE [-hx, +hx] x [-hy, +hy], mitred at exact 45 deg at all 4 corners!
    inv_s2 = 1.0 / np.sqrt(2.0)
    b_w = 0.140
    b_in = b_w + 0.007  # inner boundary for quadrant webs (140 mm arch band + 7 mm mortar)
    uv_full = [(np.array([[-1.08, -1.08], [1.08, -1.08], [1.08, 1.08], [-1.08, 1.08]]), [])]
    ts_b = np.linspace(-1.04, 1.04, 84)

    border_specs = [
        ("south", np.column_stack([ts_b, np.full_like(ts_b, -(hy - 0.5 * b_w) / hy)]), np.array([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, -hy],
            [ inv_s2, -inv_s2, 0.0, (hy - hx) * inv_s2 + 0.003],  # SW 45-deg mitre
            [-inv_s2, -inv_s2, 0.0, (hy - hx) * inv_s2 + 0.003],  # SE 45-deg mitre
        ])),
        ("north", np.column_stack([ts_b[::-1], np.full_like(ts_b, +(hy - 0.5 * b_w) / hy)]), np.array([
            [0.0, 0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0, -hy],
            [ inv_s2,  inv_s2, 0.0, (hy - hx) * inv_s2 + 0.003],  # NW 45-deg mitre
            [-inv_s2,  inv_s2, 0.0, (hy - hx) * inv_s2 + 0.003],  # NE 45-deg mitre
        ])),
        ("east", np.column_stack([np.full_like(ts_b, +(hx - 0.5 * b_w) / hx), ts_b]), np.array([
            [0.0, 0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0, -hx],
            [ inv_s2,  inv_s2, 0.0, (hx - hy) * inv_s2 + 0.003],  # SE 45-deg mitre
            [ inv_s2, -inv_s2, 0.0, (hx - hy) * inv_s2 + 0.003],  # NE 45-deg mitre
        ])),
        ("west", np.column_stack([np.full_like(ts_b, -(hx - 0.5 * b_w) / hx), ts_b[::-1]]), np.array([
            [0.0, 0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0, -hx],
            [-inv_s2,  inv_s2, 0.0, (hx - hy) * inv_s2 + 0.003],  # SW 45-deg mitre
            [-inv_s2, -inv_s2, 0.0, (hx - hy) * inv_s2 + 0.003],  # NW 45-deg mitre
        ])),
    ]
    # in flat tiles: each border band is a course of stretchers (a tile width wide) along its edge, in both layers
    # (set in from the edge by the tilt of a tile's half thickness, so the band's tiles stay whole)
    b_w = FLAT_W
    b_e = 0.005
    b_in = b_e + b_w + FLAT_J
    for lid in (1, 2):
        for s_name, sp_uv, pl_b in border_specs:
            inset = sp_uv.copy()
            if s_name in ("south", "north"):
                inset[:, 1] = np.sign(sp_uv[:, 1]) * (hy - b_e - 0.5 * b_w) / hy
            else:
                inset[:, 0] = np.sign(sp_uv[:, 0]) * (hx - b_e - 0.5 * b_w) / hx
            layers_all[lid - 1] += _flat_spine_layer(surf, inset, None, _flat_planes(pl_b), lid, shift=0.5 * (lid - 1))

    # 2. 4 interior Catalan border-parallel quadrants tucked cleanly inside the mitred perimeter arch frame!
    hx_in, hy_in = hx - b_in, hy - b_in
    diag_n = float(np.hypot(hx_in, hy_in))
    g_off = 0.0029
    nx_d, ny_d = hy_in / diag_n, hx_in / diag_n
    quad_defs = [
        ("south",
         np.array([[-1.02, -1.02], [1.02, -1.02], [0.0, 0.14]]),
         np.array([
             [0.0, 0.0, 1.0, 0.0],
             [0.0, 1.0, 0.0, -hy_in - 0.5 * FLAT_J],
             [-nx_d, -ny_d, 0.0, g_off],
             [ nx_d, -ny_d, 0.0, g_off],
         ]),
         lambda V: hy_in + V[:, 1]),
        ("north",
         np.array([[1.02, 1.02], [-1.02, 1.02], [0.0, -0.14]]),
         np.array([
             [0.0, 0.0, 1.0, 0.0],
             [0.0, -1.0, 0.0, -hy_in - 0.5 * FLAT_J],
             [ nx_d,  ny_d, 0.0, g_off],
             [-nx_d,  ny_d, 0.0, g_off],
         ]),
         lambda V: hy_in - V[:, 1]),
        ("east",
         np.array([[1.02, -1.02], [1.02, 1.02], [-0.14, 0.0]]),
         np.array([
             [0.0, 0.0, 1.0, 0.0],
             [-1.0, 0.0, 0.0, -hx_in - 0.5 * FLAT_J],
             [ nx_d, -ny_d, 0.0, g_off],
             [ nx_d,  ny_d, 0.0, g_off],
         ]),
         lambda V: hx_in - V[:, 0]),
        ("west",
         np.array([[-1.02, 1.02], [-1.02, -1.02], [0.14, 0.0]]),
         np.array([
             [0.0, 0.0, 1.0, 0.0],
             [1.0, 0.0, 0.0, -hx_in - 0.5 * FLAT_J],
             [-nx_d,  ny_d, 0.0, g_off],
             [-nx_d, -ny_d, 0.0, g_off],
         ]),
         lambda V: hx_in + V[:, 0]),
    ]

    # each quadrant: courses at a geodesic distance from its border band, laid over the whole bay, cut at the mitres
    for q_name, q_uv, q_planes, q_phi in quad_defs:
        box = np.array([[-1.06, -1.06], [1.06, -1.06], [1.06, 1.06], [-1.06, 1.06]])
        md_q = _mada_cpp.mesh_nurbs_uv_cgal(surf, box, [], 0.0, 0.030, 0.020)
        Vq, UVq, Fq = np.asarray(md_q.V), np.asarray(md_q.UV), np.asarray(md_q.F, dtype=np.int32)
        line = q_phi(Vq)
        # the arc length on the surface along the plumb section square to the border line, so every course is smooth
        g = q_phi(np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])) - q_phi(np.zeros((1, 3)))
        t = np.linspace(0.0, 1.0, 49)
        XY = Vq[:, None, :2] - line[:, None, None] * t[None, :, None] * g[None, None, :]
        Zs = z_plan(XY[..., 0], XY[..., 1])
        phi_q = np.sign(line) * np.sum(np.sqrt(np.sum(np.diff(XY, axis=1) ** 2, axis=2) + np.diff(Zs, axis=1) ** 2), axis=1)
        # layer 1 starts with a whole course at the band (no sliver of a course beyond it), layer 2 with a half one
        layers_all[0] += _flat_course_layer(surf, UVq, Fq, np.maximum(phi_q, -0.25 * (FLAT_W + FLAT_J)), None, _flat_planes(q_planes), 1)
        layers_all[1] += _flat_course_layer(surf, UVq, Fq, phi_q, None, _flat_planes(q_planes), 2)
        fields_all.append(_mada_cpp.evaluate_scalar_field_gradients(np.ascontiguousarray(Vq, dtype=np.float64), Fq, np.ascontiguousarray(phi_q)))

    # Clean exact-bay display mesh & full-bay course visualization mesh
    meshes_all.append(_mada_cpp.mesh_nurbs_uv_cgal(
        surf, np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]), [], 0.0, 0.06, 0.04,
    ))

    return _pack_vault_result(
        "03_sail_vault_iwlab",
        "Catenary Sail Vault with Arch Lips (IW Lab / Al Asali 2021)",
        "Bay 4.20 x 3.30 m, 4 border-parallel Catalan quadrants + mitred arch border | 280x140x15 mm",
        surfs_all, meshes_all, fields_all, layers_all,
    )


def build_pendentive_dome():
    """4. Guastavino Pendentive Byzantine Dome on Square Bay (Ochsendorf 2010, St. Paul's Chapel):
    4.20 x 4.20 m square bay carved from R = 3.05 m sphere, 4 corner pendentives + clean oculus crown -> 2.28 m."""
    bay = 4.20
    half = 0.5 * bay
    R = 3.05
    r_crown_oc = 0.24
    z_corner = np.sqrt(R ** 2 - 2.0 * half ** 2)
    ug = np.linspace(-1.08, 1.08, 45)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X = half * U
    Y = half * Vg
    Z = np.sqrt(np.clip(R ** 2 - X ** 2 - Y ** 2, 0.05, R ** 2)) - z_corner
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=22, nv=22)

    # Extend outer_uv slightly past +-1.0 so exact 3D wall planes cut every tiny pendentive corner segment cleanly!
    outer_uv = np.array([[-1.04, -1.04], [1.04, -1.04], [1.04, 1.04], [-1.04, 1.04]])
    # Clean small crown oculus (eliminates chaotic apex slivers — authentic St. Paul's Chapel lantern opening!)
    th_h = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)[::-1]
    hole_uv = np.column_stack([(r_crown_oc / half) * np.cos(th_h), (r_crown_oc / half) * np.sin(th_h)])

    def src_fn(s, V, UV, F):
        r_xy = np.linalg.norm(V[:, :2], axis=1)
        phi_max_arc = R * np.arcsin(np.clip(np.sqrt(2.0) * half / R, 0.0, 0.9999))
        phi = phi_max_arc - R * np.arcsin(np.clip(r_xy / R, 0.0, 0.9999))
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -half],
        [-1.0, 0.0, 0.0, -half],
        [0.0, 1.0, 0.0, -half],
        [0.0, -1.0, 0.0, -half],
    ])
    with _tile_size(0.280, 0.140, 0.018, 0.010, 0.013):
        out = _flat_patch_layers(surf, outer_uv, [hole_uv], src_fn, planes, h_uv=0.038, h_edge_uv=0.024)
    return _pack_vault_result(
        "04_pendentive_dome",
        "Guastavino Pendentive Dome on Square Bay (Ochsendorf 2010)",
        "Bay 4.20 x 4.20 m, R = 3.05 m, crown 2.28 m w/ oculus | 280x140x18 mm hoop courses",
        [surf], [out["mesh"]], [out["field"]], out["layers"],
    )


def build_cross_groin_vault():
    """5. Catalan Cross / Groin Vault (Ochsendorf 2010, Boston Public Library / Oyster Bar):
    4.00 x 4.00 m square bay, Rise 1.25 m | 4 intersecting NURBS barrel webs with tight 6 mm groin mitres
    and straight border-aligned courses starting whole along each perimeter arch."""
    span, rise = 4.00, 1.25
    half = 0.5 * span
    R = (0.25 * span ** 2 + rise ** 2) / (2.0 * rise)
    theta = float(np.arcsin(half / R))

    # Extended circular barrel cylinder in local (x_loc, y_loc) so BOTH L1 & L2 cross the exact 45 deg groin plane cleanly!
    ug = np.linspace(-1.06, 1.06, 37)
    vg = np.linspace(-0.22, 1.08, 33)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    ang_u = theta * U
    X_loc = R * np.sin(ang_u)
    Y_loc = half * Vg
    Z_loc = R * np.cos(ang_u) + (rise - R)

    surfs, meshes, fields = [], [], []
    layers_all = [[], []]
    g_off = 0.0029

    for rot_k in range(4):
        ang = rot_k * 0.5 * np.pi
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        Xg = ca * X_loc - sa * Y_loc
        Yg = sa * X_loc + ca * Y_loc
        surf = fit_bicubic_nurbs_3d(ug, vg, Xg, Yg, Z_loc, nu=18, nv=14)

        # Extend outer_uv 0.16 past the groin diagonal and 0.06 past the outer arch so exact 3D planes clip L1 & L2 flush!
        us = np.linspace(-1.04, 1.04, 65)
        x_u = R * np.sin(theta * us)
        v_diag = np.clip(np.abs(x_u) / half - 0.16, -0.18, 1.02)
        outer_uv = np.vstack([
            np.column_stack([us, v_diag]),
            np.column_stack([us[::-1], np.full_like(us, 1.05)]),
        ])

        n_g1 = np.array([-ca - sa, -sa + ca, 0.0]) / np.sqrt(2.0)  # local (-x + y)/sqrt(2) >= g_off
        n_g2 = np.array([ ca - sa,  sa + ca, 0.0]) / np.sqrt(2.0)  # local (+x + y)/sqrt(2) >= g_off
        n_wall = np.array([sa, -ca, 0.0])                           # local y <= half -> -y >= -half
        planes = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [n_g1[0], n_g1[1], 0.0, g_off],
            [n_g2[0], n_g2[1], 0.0, g_off],
            [n_wall[0], n_wall[1], 0.0, -half],
        ])

        def make_src(c_a, s_a):
            def _src(s, V, UV, F):
                # Exact analytical distance inward from straight outer arch (y_loc = half -> 0.000 deg wiggle, whole border course!)
                y_l = -s_a * V[:, 0] + c_a * V[:, 1]
                phi = np.ascontiguousarray(half - y_l, dtype=np.float64)
                return _mada_cpp.evaluate_scalar_field_gradients(
                    np.ascontiguousarray(V, dtype=np.float64),
                    np.ascontiguousarray(F, dtype=np.int32),
                    phi,
                )
            return _src

        res_w = _flat_patch_layers(surf, outer_uv, [], make_src(ca, sa), planes, h_uv=0.048, h_edge_uv=0.032)
        # Clean trimmed display mesh exactly along the 45 deg groin diagonals
        us_d = np.linspace(-1.0, 1.0, 41)
        vd_d = np.clip(np.abs(R * np.sin(theta * us_d)) / half, 0.0, 1.0)
        disp_uv = np.vstack([np.column_stack([us_d, vd_d]), np.column_stack([us_d[::-1], np.ones_like(us_d)])])
        surfs.append(surf)
        meshes.append(_mada_cpp.mesh_nurbs_uv_cgal(surf, disp_uv, [], 0.0, 0.06, 0.04))
        fields.append(res_w["field"])
        for lid in range(2):
            layers_all[lid].extend(res_w["layers"][lid])

    return _pack_vault_result(
        "05_cross_groin_vault",
        "Catalan Cross / Groin Vault (Ochsendorf 2010 / Oyster Bar)",
        "Bay 4.00 x 4.00 m, rise 1.25 m | 4 NURBS barrel webs, tight 6 mm groin mitres (2 layers)",
        surfs, meshes, fields, layers_all,
    )


def build_cloister_vault():
    """6. Catalan Cloister / Pavilion Vault - Boveda Esquifada (San Nicolas 1639):
    4.00 x 4.00 m square room, Rise 1.30 m | 4 NURBS arch webs rising level from perimeter walls,
    tight 6 mm hip-mitred seams on BOTH L1 and L2 (zero convex-hip divergence gap!)."""
    span, rise = 4.00, 1.30
    half = 0.5 * span
    R = (half ** 2 + rise ** 2) / (2.0 * rise)
    surfs, meshes, fields = [], [], []
    layers_all = [[], []]

    # Extend barrel cylinder well past hip diagonals and walls so L2 (+26 mm outward offset) crosses exact 45 deg hip planes!
    ug = np.linspace(-1.22, 1.22, 41)
    vg = np.linspace(-0.22, 1.08, 41)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X_loc = half * U
    Y_loc = half * Vg
    Z_loc = np.sqrt(np.clip(R ** 2 - Y_loc ** 2, 0.01, R ** 2)) - (R - rise)
    g_off = 0.0029

    for rot_k in range(4):
        ang = rot_k * 0.5 * np.pi
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        Xg = ca * X_loc - sa * Y_loc
        Yg = sa * X_loc + ca * Y_loc
        surf = fit_bicubic_nurbs_3d(ug, vg, Xg, Yg, Z_loc, nu=18, nv=18)

        outer_uv = np.array([[-1.18, 1.06], [0.0, -0.18], [1.18, 1.06]])

        n_g1 = np.array([-ca - sa, -sa + ca, 0.0]) / np.sqrt(2.0)
        n_g2 = np.array([ ca - sa,  sa + ca, 0.0]) / np.sqrt(2.0)
        n_wall = np.array([sa, -ca, 0.0])
        planes = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [n_g1[0], n_g1[1], 0.0, g_off],
            [n_g2[0], n_g2[1], 0.0, g_off],
            [n_wall[0], n_wall[1], 0.0, -half - 0.03],  # the wall face: tiles bed against it, their thickness lies past the surface line
        ])

        def make_src(c_a, s_a):
            def _src(s, V, UV, F):
                # Exact analytical meridional arc-length rising from straight wall y_loc = half -> 0.000 deg wiggle!
                y_l = -s_a * V[:, 0] + c_a * V[:, 1]
                phi = R * (np.arcsin(np.clip(half / R, -0.9999, 0.9999)) - np.arcsin(np.clip(y_l / R, -0.9999, 0.9999)))
                return _mada_cpp.evaluate_scalar_field_gradients(
                    np.ascontiguousarray(V, dtype=np.float64),
                    np.ascontiguousarray(F, dtype=np.int32),
                    np.ascontiguousarray(phi, dtype=np.float64),
                )
            return _src

        res_w = _flat_patch_layers(surf, outer_uv, [], make_src(ca, sa), planes, h_uv=0.048, h_edge_uv=0.032)
        surfs.append(surf)
        meshes.append(_mada_cpp.mesh_nurbs_uv_cgal(surf, np.array([[-1.0, 1.0], [0.0, 0.0], [1.0, 1.0]]), [], 0.0, 0.06, 0.04))
        fields.append(res_w["field"])
        for lid in range(2):
            layers_all[lid].extend(res_w["layers"][lid])

    return _pack_vault_result(
        "06_cloister_vault",
        "Catalan Cloister / Pavilion Vault (Boveda Esquifada)",
        "Room 4.00 x 4.00 m, rise 1.30 m | 4 NURBS webs rising level from walls, tight 6 mm hip mitres",
        surfs, meshes, fields, layers_all,
    )


def build_gaudi_conoid():
    """7. Gaudi's Undulating Ruled Conoid Catalan Roof (Escoles de la Sagrada Familia, Barcelona, 1909):
    5.60 x 3.40 m bay | Straight transverse rulings through central beam between sinusoidal eaves."""
    Lx, Ly = 5.60, 3.40
    ug = np.linspace(-0.06, 1.06, 55)
    vg = np.linspace(-1.06, 1.06, 37)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X = Lx * (U - 0.5)
    Y = 0.5 * Ly * Vg
    Z = 0.72 - 0.26 * Vg * np.sin(2.0 * np.pi * U) + 0.30 * (1.0 - Vg ** 2)
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=24, nv=16)

    outer_uv = np.array([[-0.03, -1.03], [1.03, -1.03], [1.03, 1.03], [-0.03, 1.03]])

    def src_fn(s, V, UV, F):
        # Exact analytical distance from south straight eave -> laser-straight border-oriented courses!
        phi = np.ascontiguousarray(0.5 * Ly + V[:, 1], dtype=np.float64)
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            phi,
        )

    planes = np.array([
        [1.0, 0.0, 0.0, -0.5 * Lx],
        [-1.0, 0.0, 0.0, -0.5 * Lx],
        [0.0, 1.0, 0.0, -0.5 * Ly],
        [0.0, -1.0, 0.0, -0.5 * Ly],
    ])
    with _tile_size(0.280, 0.140, 0.014, 0.007, 0.010):
        out = _flat_patch_layers(surf, outer_uv, [], src_fn, planes, h_uv=0.034, h_edge_uv=0.024)
    return _pack_vault_result(
        "07_gaudi_conoid",
        "Gaudi's Undulating Conoid Roof (Sagrada Familia Schools 1909)",
        "Bay 5.60 x 3.40 m, sinusoidal conoid shell | Catalan Rasilla 280x140x14 mm (2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers"],
    )


def build_helicoidal_stair():
    """8. Guastavino / Catalan Helicoidal Vaulted Staircase (Ochsendorf 2010 Figs. 5.3, 5.6; Tarrago Figs. 23A-C):
    Authentic 270 deg open-well rising helical Catalan tile vault (R_in = 0.85 m, R_out = 2.05 m, H = 2.88 m)
    with 9 exact whole concentric helical courses in 2 staggered structural tile layers + 16 authentic horizontal
    treads, vertical brick risers, and curved-soffit brick spandrel backing seated cleanly atop Layer 2."""
    R_in, R_out = 0.85, 2.05
    sweep = np.radians(270.0)
    n_steps = 16
    riser_h = 0.180
    H_rise = n_steps * riser_h  # 2.88 m
    camber = 0.045
    ug = np.linspace(-0.08, 1.08, 73)
    vg = np.linspace(-0.08, 1.08, 29)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    ang = sweep * U
    rad = R_out - (R_out - R_in) * Vg
    X = rad * np.cos(ang)
    Y = rad * np.sin(ang)
    Z = H_rise * U + camber * 4.0 * Vg * (1.0 - Vg)
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=34, nv=14)

    outer_uv = np.array([[-0.04, 0.0], [1.04, 0.0], [1.04, 1.0], [-0.04, 1.0]])

    def src_fn(s, V, UV, F):
        # Exact radial arc-length from outer drum (v=0) to inner circular eye (v=1):
        # produces 9 exact whole border-aligned concentric helical courses (Union Club Fig. 5.3 / Tarrago Fig. 23A)!
        phi = (R_out - R_in) * np.asarray(UV[:, 1], dtype=np.float64)
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],          # crisp horizontal springing floor at z >= 0
        [0.0, 1.0, 0.0, -0.005],       # wait: sweep is 270 deg so y goes negative — keep only z>=0 & u-domain end cuts!
    ])[:1]
    # Note: u in [0, 1] outer_uv cleanly clips start (theta=0) and top landing edge (theta=270 deg)
    outer_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    with _tile_size(0.250, 0.125, 0.015, 0.007, 0.010):
        flat = _flat_patch_layers(surf, outer_uv, [], src_fn, planes, h_uv=0.022, h_edge_uv=0.015, even=True)

    # Layer 3: Authentic Catalan stair steps above the 2-layer helical vault (Tarrago Fig. 23A & St. Paul's Fig. 7.1):
    # Each step has: (a) DEAD-HORIZONTAL masonry tread blocks, (b) DEAD-VERTICAL brick riser wall, and
    # (c) horizontal brick spandrel backing resting cleanly on the rising L2 vault extrados (0 collisions!).
    d_ang = sweep / n_steps
    tread_T = 0.036
    riser_T = 0.042
    j_step = 0.007
    l2_all = [_flat_cpp_tile(t) for t in flat["layers"][1]]

    # Offset stair treads cleanly above vault extrados so every horizontal tread clears the curved vault camber
    z_base_off = 0.105
    n_rad_div = 4
    r_edges = np.linspace(R_in, R_out, n_rad_div + 1)

    tread_c, tread_ex, tread_ey, tread_ez, tread_dim, tread_pls = [], [], [], [], [], []
    riser_c, riser_ex, riser_ey, riser_ez, riser_dim, riser_pls = [], [], [], [], [], []
    spand_c, spand_ex, spand_ey, spand_ez, spand_dim, spand_pls = [], [], [], [], [], []

    for k in range(n_steps):
        a0 = k * d_ang
        a1 = (k + 1) * d_ang
        amid = 0.5 * (a0 + a1)
        z_top = z_base_off + (k + 1) * riser_h
        z_tread_bot = z_top - tread_T
        z_prev_top = z_base_off + k * riser_h

        n_a0 = np.array([-np.sin(a0),  np.cos(a0), 0.0])  # points into step from front riser plane theta = a0
        n_a1 = np.array([ np.sin(a1), -np.cos(a1), 0.0])  # points into step from back plane theta = a1
        er_mid = np.array([np.cos(amid), np.sin(amid), 0.0])
        et_mid = np.array([-np.sin(amid), np.cos(amid), 0.0])
        er_0 = np.array([np.cos(a0), np.sin(a0), 0.0])
        et_0 = np.array([-np.sin(a0), np.cos(a0), 0.0])
        ez_up = np.array([0.0, 0.0, 1.0])

        # (a) Dead-horizontal wedge tread slabs (4 radial blocks across [R_in, R_out])
        for ri in range(n_rad_div):
            ra = r_edges[ri] + (0.0 if ri == 0 else 0.5 * j_step)
            rb = r_edges[ri + 1] - (0.0 if ri == n_rad_div - 1 else 0.5 * j_step)
            rm = 0.5 * (ra + rb)
            arc_w = rb * (a1 - a0) + 0.045
            c_b = rm * er_mid + np.array([0.0, 0.0, z_top - 0.5 * tread_T])
            tread_c.append(c_b)
            tread_ex.append(er_mid)
            tread_ey.append(et_mid)
            tread_ez.append(ez_up)
            tread_dim.append([rb - ra, arc_w, tread_T])
            # Trim cleanly by front nosing plane (a0 - 12 mm overhang) and back plane (a1 - 3.5 mm)
            tread_pls.append(np.array([
                [n_a0[0], n_a0[1], 0.0, -0.012],
                [n_a1[0], n_a1[1], 0.0, 0.0035],
            ], dtype=np.float64))

        # (b) Dead-vertical brick riser wall standing at front face theta = a0 (from vault extrados up to tread underside!)
        z_r_lo = max(0.0, z_prev_top - 0.14)
        z_r_hi = z_tread_bot - j_step
        h_riser_box = z_r_hi - z_r_lo
        if h_riser_box > 0.04:
            for ri in range(n_rad_div):
                ra = r_edges[ri] + (0.0 if ri == 0 else 0.5 * j_step)
                rb = r_edges[ri + 1] - (0.0 if ri == n_rad_div - 1 else 0.5 * j_step)
                rm = 0.5 * (ra + rb)
                c_r = rm * er_0 + (0.5 * riser_T + 0.003) * et_0 + np.array([0.0, 0.0, 0.5 * (z_r_lo + z_r_hi)])
                riser_c.append(c_r)
                riser_ex.append(er_0)
                riser_ey.append(et_0)
                riser_ez.append(ez_up)
                riser_dim.append([rb - ra, riser_T, h_riser_box])
                riser_pls.append(np.array([
                    [0.0, 0.0, 1.0, 0.0],
                    [n_a0[0], n_a0[1], 0.0, 0.003],
                    [n_a1[0], n_a1[1], 0.0, 0.0035],
                ], dtype=np.float64))

        # (c) Horizontal brick spandrel backing behind the riser under the horizontal tread (visible along inner eye!)
        z_sp_hi = z_tread_bot - j_step
        z_sp_lo = max(0.0, z_sp_hi - 0.11)
        if z_sp_hi - z_sp_lo > 0.035:
            for ri in range(n_rad_div):
                ra = r_edges[ri] + (0.0 if ri == 0 else 0.5 * j_step)
                rb = r_edges[ri + 1] - (0.0 if ri == n_rad_div - 1 else 0.5 * j_step)
                rm = 0.5 * (ra + rb)
                arc_w = rb * (a1 - a0) + 0.02
                c_s = rm * er_mid + np.array([0.0, 0.0, 0.5 * (z_sp_lo + z_sp_hi)])
                spand_c.append(c_s)
                spand_ex.append(er_mid)
                spand_ey.append(et_mid)
                spand_ez.append(ez_up)
                spand_dim.append([rb - ra, arc_w, z_sp_hi - z_sp_lo])
                spand_pls.append(np.array([
                    [0.0, 0.0, 1.0, 0.0],
                    [n_a0[0], n_a0[1], 0.0, riser_T + j_step + 0.004],
                    [n_a1[0], n_a1[1], 0.0, 0.0035],
                    [0.0, 0.0, -1.0, -z_sp_hi],
                ], dtype=np.float64))

    step_tiles = []
    for grp_name, cc, cx, cy, cz, cd, cpl in [
        ("helicoid_tread", tread_c, tread_ex, tread_ey, tread_ez, tread_dim, tread_pls),
        ("helicoid_riser", riser_c, riser_ex, riser_ey, riser_ez, riser_dim, riser_pls),
        ("helicoid_spandrel", spand_c, spand_ex, spand_ey, spand_ez, spand_dim, spand_pls),
    ]:
        if not cc:
            continue
        cts = _mada_cpp.build_clipped_masonry_blocks_cpp(
            np.ascontiguousarray(cc, dtype=np.float64),
            np.ascontiguousarray(cx, dtype=np.float64),
            np.ascontiguousarray(cy, dtype=np.float64),
            np.ascontiguousarray(cz, dtype=np.float64),
            np.ascontiguousarray(cd, dtype=np.float64),
            cpl, step_tiles, l2_all, 0.0055, 0.0055, 3, grp_name,
        )
        step_tiles.extend(cts)

    return _pack_vault_result(
        "08_helicoidal_stair",
        "Guastavino Helicoidal Vaulted Staircase (Union Club / Tarrago Fig. 23)",
        "R = 0.85..2.05 m, 270 deg spiral, 2.88 m rise | 2-layer helical soffit + 16 horizontal treads, risers & spandrel",
        [surf], [flat["mesh"]], [flat["field"]], [flat["layers"][0], flat["layers"][1], step_tiles],
    )


def build_funicular_pavilion():
    """9. Free-Form 3-Leg Funicular Tile Pavilion with Oculus (Davis/Block 2012 ETH & Lopez Lopez 2013 Brick-topia):
    5.60 x 5.00 m triangular tripod plan, 3 slender floor feet at z = 0, 3 open vaulted arches, crown 2.05 m + oculus."""
    R_foot = 2.95
    ug = np.linspace(-1.05, 1.05, 51)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X = 3.10 * U
    Y = 3.10 * Vg
    R2 = X ** 2 + Y ** 2
    theta = np.arctan2(Y, X)
    r_norm = np.sqrt(R2) / R_foot
    Z = 2.05 * (1.0 - 0.68 * (r_norm ** 2) - 0.32 * (r_norm ** 3) * np.cos(3.0 * theta - 0.5 * np.pi))
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=22, nv=22)

    th_b = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    r_plan = R_foot * (0.72 + 0.33 * np.maximum(0.0, np.cos(1.5 * (th_b - 0.5 * np.pi))) ** 1.6)
    outer_uv = np.column_stack([r_plan * np.cos(th_b) / 3.10, r_plan * np.sin(th_b) / 3.10])

    th_h = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)[::-1]
    hole_uv = np.column_stack([(0.15 + 0.44 * np.cos(th_h)) / 3.10, (-0.10 + 0.44 * np.sin(th_h)) / 3.10])

    def src_fn(s, V, UV, F):
        # Exact intrinsic geodesic compression rings radiating OUTWARD from ONLY the 1D circular oculus boundary vertices:
        # phi == 0 identically on the oculus rim and |grad phi| == 1 everywhere -> full key-ring around oculus, zero broken slivers!
        edge_counts = {}
        for tri in F:
            for k_e in range(3):
                a_e, b_e = int(tri[k_e]), int(tri[(k_e + 1) % 3])
                ek = (min(a_e, b_e), max(a_e, b_e))
                edge_counts[ek] = edge_counts.get(ek, 0) + 1
        bnd_vset = {u_e for (u_e, v_e), cnt in edge_counts.items() if cnt == 1 for u_e in (u_e, v_e)}
        r_oc = np.hypot(V[:, 0] - 0.15, V[:, 1] + 0.10)
        oc_vs = [int(i) for i in sorted(bnd_vset) if r_oc[i] < 0.46]
        if not oc_vs:
            oc_vs = [int(np.argmin(r_oc))]
        d_oc = np.asarray(_mada_cpp.exact_geodesic_distance_gc(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            oc_vs,
        ), dtype=np.float64)
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(d_oc, dtype=np.float64),
        )

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    out = _flat_patch_layers(surf, outer_uv, [hole_uv], src_fn, planes, h_uv=0.028, h_edge_uv=0.018, even=True)
    return _pack_vault_result(
        "09_funicular_pavilion",
        "Free-Form 3-Leg Funicular Pavilion (Map13 Brick-topia 2013)",
        "Span 5.60 m, crown 2.05 m, 3 floor feet + oculus | Smooth level compression courses (2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers"],
    )


def build_gothic_ribbed_catalan():
    """10. Gothic Quadripartite Ribbed Catalan Vault (1382 Jofre Chapel Valencia, Ochsendorf 2010 Ch. 1):
    4.40 x 4.40 m bay, Rise 1.30 m | Razor-flush perimeter wall ribs + diagonal groin ribs +
    4 NURBS barrel webs tucked cleanly inside the wall ribs (zero ragged outer-arch slivers!)."""
    span, rise = 4.40, 1.30
    half = 0.5 * span
    R = (0.25 * span ** 2 + rise ** 2) / (2.0 * rise)
    theta = float(np.arcsin(half / R))

    ug_r = np.linspace(-1.06, 1.06, 45)
    Ur, Vr = np.meshgrid(ug_r, ug_r, indexing="ij")
    X_m, Y_m = half * Ur, half * Vr
    rho = np.minimum(np.abs(X_m), np.abs(Y_m))
    Z_m = np.sqrt(np.clip(R ** 2 - rho ** 2, 0.05, R ** 2)) - (R - rise)
    rib_surf = fit_bicubic_nurbs_3d(ug_r, ug_r, X_m, Y_m, Z_m, nu=22, nv=22)

    # flat tiles: a rib is one course of stretchers (a tile width wide), a web its courses along the arch, both cut plumb;
    # the webs of layer 1 meet at each groin and the diagonal rib runs under the groin: a flat tile laid in the groin's
    # valley would leave its edges below the rising webs and open a slot between rib and web
    rib_half = 0.5 * FLAT_W
    floor = ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
    walls = [((half, 0.0, 0.0), (1.0, 0.0, 0.0)), ((-half, 0.0, 0.0), (-1.0, 0.0, 0.0)),
             ((0.0, half, 0.0), (0.0, 1.0, 0.0)), ((0.0, -half, 0.0), (0.0, -1.0, 0.0))]
    inv_s2 = 1.0 / np.sqrt(2.0)

    def off_diagonal(sign_x, sign_y, gap):
        # keep the side of the diagonal band (x = +-y, half-width gap) facing (sign_x, sign_y)
        n = np.array([sign_x, sign_y, 0.0]) * inv_s2
        return (gap * n, -n)

    def rib(spine_xy, planes, lid=1, drop=0.0):
        # stretchers on the true groined surface (the fitted rib surface rounds the groin): the larger barrel height, and
        # on a groin the mean of the two barrels' normals
        from stereotomy.flat_tiles import along_courses

        x, y = spine_xy[:, 0], spine_xy[:, 1]
        m = np.minimum(np.abs(x), np.abs(y))
        P = np.column_stack([x, y, np.sqrt(R * R - m * m) - (R - rise)])
        n_x = np.column_stack([x, 0.0 * x, P[:, 2] + R - rise]) / R
        n_y = np.column_stack([0.0 * y, y, P[:, 2] + R - rise]) / R
        on_groin = np.abs(np.abs(x) - np.abs(y)) < 1e-9
        N = np.where((np.abs(x) < np.abs(y))[:, None], n_x, n_y)
        N[on_groin] = n_x[on_groin] + n_y[on_groin]
        N /= np.linalg.norm(N, axis=1, keepdims=True)
        P = P - drop * N
        tree = cKDTree(P)
        tiles = along_courses([(0, P)], lambda c: N[tree.query(c)[1]], FLAT_L, FLAT_W, FLAT_J, FLAT_T, P[len(P) // 2], layer=lid)
        return _flat_solids(tiles, None, planes, lid)

    t_s = np.linspace(-1.12, 1.12, 120) * half
    gap = rib_half + FLAT_J
    ribs_l1 = []
    under = FLAT_T + FLAT_J
    ribs_l1 += rib(np.column_stack([t_s, t_s]), [floor] + walls, drop=under)
    for s_side in (-1.0, 1.0):
        part = t_s[t_s * s_side > -0.2]
        ribs_l1 += rib(np.column_stack([part, -part]), [floor] + walls + [off_diagonal(s_side, -s_side, gap)], drop=under)
    wall_c = half - rib_half
    for wx, wy in ((0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0)):
        spine = np.array([wx, wy]) * wall_c + t_s[:, None] * np.array([abs(wy), abs(wx)])
        ends = [off_diagonal(e * abs(wy) + wx, e * abs(wx) + wy, gap) for e in (-1.0, 1.0)]
        ribs_l1 += rib(spine, [floor] + walls + ends)

    # the 4 webs: barrels across the bay, courses along the arch one tile width and a joint apart, cut at the ribs
    ug = np.linspace(-1.06, 1.06, 37)
    vg = np.linspace(-0.22, 1.08, 33)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    ang_u = theta * U
    X_loc = R * np.sin(ang_u)
    Y_loc = half * Vg
    Z_loc = R * np.cos(ang_u) + (rise - R)

    surfs, meshes, fields = [], [], []
    web_l1, web_l2 = list(ribs_l1), []
    for rot_k in range(4):
        ang = rot_k * 0.5 * np.pi
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        Xg = ca * X_loc - sa * Y_loc
        Yg = sa * X_loc + ca * Y_loc
        surf = fit_bicubic_nurbs_3d(ug, vg, Xg, Yg, Z_loc, nu=18, nv=14)
        box_uv = np.array([[-1.04, -0.2], [1.04, -0.2], [1.04, 1.06], [-1.04, 1.06]])
        md_x = _mada_cpp.mesh_nurbs_uv_cgal(surf, box_uv, [], 0.0, 0.048, 0.032)
        Vx, UVx, Fx = np.asarray(md_x.V), np.asarray(md_x.UV), np.asarray(md_x.F, dtype=np.int32)
        phi_x = half - (-sa * Vx[:, 0] + ca * Vx[:, 1])
        wall_dir = np.array([-sa, ca])  # this web's wall is at y_local = +half
        e1 = (np.array([ca, sa]) + wall_dir)
        e2 = (-np.array([ca, sa]) + wall_dir)
        mitre = [off_diagonal(e1[0], e1[1], 0.5 * FLAT_J), off_diagonal(e2[0], e2[1], 0.5 * FLAT_J)]
        wall_in = ((half - 2.0 * rib_half - FLAT_J) * np.array([wall_dir[0], wall_dir[1], 0.0]), np.array([wall_dir[0], wall_dir[1], 0.0]))
        web_l1 += _flat_course_layer(surf, UVx, Fx, phi_x, None, [floor] + walls + mitre + [wall_in], 1)
        web_l2 += _flat_course_layer(surf, UVx, Fx, phi_x, None, [floor] + walls + mitre, 2)

        surfs.append(surf)
        us_d = np.linspace(-1.0, 1.0, 41)
        vd_d = np.clip(np.abs(R * np.sin(theta * us_d)) / half, 0.0, 1.0)
        disp_uv = np.vstack([np.column_stack([us_d, vd_d]), np.column_stack([us_d[::-1], np.ones_like(us_d)])])
        meshes.append(_mada_cpp.mesh_nurbs_uv_cgal(surf, disp_uv, [], 0.0, 0.06, 0.04))
        fields.append(_mada_cpp.evaluate_scalar_field_gradients(np.ascontiguousarray(Vx, dtype=np.float64), Fx, np.ascontiguousarray(phi_x, dtype=np.float64)))

    return _pack_vault_result(
        "10_gothic_ribbed_catalan",
        "Gothic Ribbed Catalan Vault (1382 Jofre Chapel Valencia)",
        "Bay 4.40 x 4.40 m, rise 1.30 m | Wall and diagonal ribs of two courses + webs along the arch, flat tiles",
        surfs, meshes, fields, [web_l1, web_l2],
    )


def build_herringbone_dome():
    """11. Guastavino Banded Chevron / Herringbone Dome (Bronx Zoo Elephant House 1908 / Chapel of Our Lady):
    Span 4.80 m, Rise 1.38 m, Oculus 1.00 m | Crisp springing & oculus border rings + 4 meridional bands +
    chevron herringbone gores (L1) + concentric compression hoops (L2)."""
    span, rise, r_oc = 4.80, 1.38, 0.50
    r_max = 0.5 * span
    R = (r_max ** 2 + rise ** 2) / (2.0 * rise)
    ug = np.linspace(-1.08, 1.08, 65)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X, Y = r_max * U, r_max * Vg
    # C2-smooth quadratic continuation outside r0 = 1.04*r_max (< R) eliminates flat-clamp Gibbs ringing at the rim!
    rad = np.hypot(X, Y)
    r0 = 1.04 * r_max
    s0 = np.sqrt(R ** 2 - r0 ** 2)
    z0 = s0 - (R - rise)
    dz0 = -r0 / s0
    d2z0 = -(R ** 2) / (s0 ** 3)
    Z = np.where(
        rad <= r0,
        np.sqrt(np.maximum(R ** 2 - np.minimum(rad, r0) ** 2, 1e-6)) - (R - rise),
        z0 + dz0 * (rad - r0) + 0.5 * d2z0 * (rad - r0) ** 2,
    )
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=28, nv=28)

    th = np.linspace(0.0, 2.0 * np.pi, 256, endpoint=False)
    outer_uv = np.column_stack([np.cos(th), np.sin(th)])
    hole_uv = np.column_stack([(r_oc / r_max) * np.cos(th[::-1]), (r_oc / r_max) * np.sin(th[::-1])])
    full_dom = [(outer_uv, [hole_uv])]
    md_full = _mada_cpp.mesh_nurbs_uv_cgal(surf, outer_uv, [hole_uv], 0.0, 0.036, 0.022)
    from shapely.geometry import Point, Polygon

    # arc length along a meridian from the rim and from the oculus, and back to a plan radius
    a_rim, a_oc = np.arcsin(r_max / R), np.arcsin(r_oc / R)

    def s_rim(r):
        return R * (a_rim - np.arcsin(np.clip(r / R, 0.0, 0.9999)))

    def r_from_rim(s_m):
        return R * np.sin(a_rim - s_m / R)

    def r_from_oculus(s_m):
        return R * np.sin(a_oc + s_m / R)

    def circle_uv(r, n=361):
        t = np.linspace(0.0, 2.0 * np.pi, n)
        return np.column_stack([r / r_max * np.cos(t), r / r_max * np.sin(t)])

    floor = np.array([[0.0, 0.0, 1.0, 0.0]])
    planes = _flat_planes(floor)
    band = FLAT_W + FLAT_J
    # the collar is a tight ring, so it is laid in headers (a tile length wide); its flat tiles stand a joint proud of the
    # ring at their corners, so the gores start two joints past it
    r_in, r_out = r_from_rim(band), r_from_oculus(FLAT_L + 2.0 * FLAT_J)
    field_ring = Point(0.0, 0.0).buffer(r_in, 256).difference(Point(0.0, 0.0).buffer(r_out, 256))
    UVf, Ff = np.asarray(md_full.UV), np.asarray(md_full.F, dtype=np.int32)
    Vf = np.asarray(md_full.V)
    az_f = np.arctan2(Vf[Ff, 1].mean(axis=1), Vf[Ff, 0].mean(axis=1))

    # layer 1: the springing ring and the oculus collar, a course each, then 4 meridian bands and 8 chevron half-gores (wide, so few tiles are cut)
    trim1 = _flat_trim(surf, outer_uv, [hole_uv], _flat_h(1) + 0.5 * FLAT_T)
    l1_tiles = []
    l1_tiles += _flat_spine_layer(surf, circle_uv(r_from_rim(0.5 * FLAT_W)), trim1, planes, 1)
    l1_tiles += _flat_spine_layer(surf, circle_uv(r_from_oculus(0.5 * FLAT_L)), trim1, planes, 1, header=True)
    n_sec = 4
    big = 10.0
    for m in range(n_sec):
        ang = m * (2.0 * np.pi / n_sec)
        rs = np.linspace(r_out - 0.2, r_in + 0.2, 60) / r_max
        l1_tiles += _flat_spine_layer(surf, np.column_stack([rs * np.cos(ang), rs * np.sin(ang)]), trim1, planes, 1, plan=field_ring)
    for m in range(n_sec):
        a0, a1 = m * (2.0 * np.pi / n_sec), (m + 1) * (2.0 * np.pi / n_sec)
        amid = 0.5 * (a0 + a1)
        for half_id, (a_edge, a_seam, tilt) in enumerate(((a0, amid, 1.0), (a1, amid, -1.0))):
            # the half-gore in plan: between the band on its meridian (half a band and a joint off it) and the chevron seam
            e_edge = np.array([np.cos(a_edge), np.sin(a_edge)])
            e_seam = np.array([np.cos(a_seam), np.sin(a_seam)])
            side = np.sign(e_edge[0] * e_seam[1] - e_edge[1] * e_seam[0])
            n_edge = side * np.array([-e_edge[1], e_edge[0]])
            n_seam = -side * np.array([-e_seam[1], e_seam[0]])
            past_edge = 0.5 * FLAT_W + FLAT_J
            past_seam = 0.5 * FLAT_J
            half_edge = Polygon([past_edge * n_edge - big * e_edge, past_edge * n_edge + big * e_edge,
                                 past_edge * n_edge + big * e_edge + big * n_edge, past_edge * n_edge - big * e_edge + big * n_edge])
            half_seam = Polygon([past_seam * n_seam - big * e_seam, past_seam * n_seam + big * e_seam,
                                 past_seam * n_seam + big * e_seam + big * n_seam, past_seam * n_seam - big * e_seam + big * n_seam])
            gore = field_ring.intersection(half_edge).intersection(half_seam)
            # the chevron field: the distance from the great circle through the half-gore's middle at 36 degrees to its
            # parallel (mirrored across the seam), so the courses are its parallel circles, one tile width and a joint apart
            a_h = 0.5 * (a_edge + a_seam)
            p_mid = np.array([1.5 * np.cos(a_h), 1.5 * np.sin(a_h), np.sqrt(R * R - 2.25) - R + rise])
            centre = np.array([0.0, 0.0, rise - R])
            e_par = np.array([-np.sin(a_h), np.cos(a_h), 0.0])
            e_mer = np.cross((p_mid - centre) / R, e_par)
            course_dir = np.cos(np.radians(36.0)) * e_par + tilt * np.sin(np.radians(36.0)) * e_mer
            n_gc = np.cross(p_mid - centre, course_dir)
            n_gc /= np.linalg.norm(n_gc)
            phi = R * np.arcsin(np.clip((Vf - centre) @ n_gc / np.linalg.norm(Vf - centre, axis=1), -1.0, 1.0))
            near_faces = Ff[np.abs(np.angle(np.exp(1j * (az_f - 0.5 * (a_edge + a_seam))))) < 0.5 * np.pi / n_sec + 0.25]
            l1_tiles += _flat_course_layer(surf, UVf, near_faces, phi - phi.min(), trim1, planes, 1, shift=0.25 * half_id, plan=gore)

    # layer 2: hoops along the parallels over the dome grown past its rim, cut at the rim, the oculus and the floor
    grown_uv = np.column_stack([1.06 * np.cos(th), 1.06 * np.sin(th)])
    md_grown = _mada_cpp.mesh_nurbs_uv_cgal(surf, grown_uv, [hole_uv], 0.0, 0.036, 0.022)
    UVg, Fg = np.asarray(md_grown.UV), np.asarray(md_grown.F, dtype=np.int32)
    phi_g = s_rim(np.linalg.norm(np.asarray(md_grown.V)[:, :2], axis=1))
    trim2 = _flat_trim(surf, outer_uv, [hole_uv], _flat_h(2) + 0.5 * FLAT_T)
    l2_tiles = _flat_course_layer(surf, UVg, Fg, phi_g, trim2, planes, 2)
    fld_f = _mada_cpp.evaluate_scalar_field_gradients(
        np.ascontiguousarray(Vf, dtype=np.float64), Ff, np.ascontiguousarray(s_rim(np.linalg.norm(Vf[:, :2], axis=1)), dtype=np.float64),
    )

    return _pack_vault_result(
        "11_herringbone_dome",
        "Guastavino Banded Herringbone Dome (Bronx Zoo / Chapel of Our Lady)",
        "Span 4.80 m, oculus 1.00 m | Border ring + 4 meridional bands + chevron gores (L1) + hoops (L2)",
        [surf], [md_full], [fld_f], [l1_tiles, l2_tiles],
    )


def build_eth_2011_prototype():
    """12. ETH Zurich 2011 Free-Form Funicular Tile Vault Prototype (Davis, Rippmann & Block 2012):
    Asymmetric 5.60 x 4.20 x 1.75 m shell with structural fold, narrow point support, and 3 open-edge arches."""
    Lx, Ly = 5.60, 4.20
    ug = np.linspace(-1.05, 1.05, 49)
    vg = np.linspace(-1.05, 1.05, 45)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X = 0.5 * Lx * U
    Y = 0.5 * Ly * Vg

    sup_pts = np.array([[-2.45, -1.70], [-2.20, 1.65], [2.55, -0.15]])
    d_min2 = np.minimum.reduce([(X - sx) ** 2 + (Y - sy) ** 2 for sx, sy in sup_pts])
    fold = 0.22 * np.exp(-((0.55 * X - 0.83 * Y - 0.15) / 0.65) ** 2) * (1.0 - 0.12 * (U ** 2 + Vg ** 2))
    Z = 1.75 * (1.0 - np.exp(-d_min2 / 3.2)) - 0.16 * (U ** 2 + Vg ** 2) + fold
    for sx, sy, w_r in [(-2.45, -1.70, 0.85), (-2.20, 1.65, 0.70), (2.55, -0.15, 0.48)]:
        Z -= 0.28 * np.exp(-((X - sx) ** 2 + (Y - sy) ** 2) / (w_r ** 2))
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=22, nv=20)

    th = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    ang_sups = [np.arctan2(-1.70, -2.45), np.arctan2(1.65, -2.20), np.arctan2(-0.15, 2.55)]
    lobe = np.zeros_like(th)
    for a_s, wid in zip(ang_sups, (0.65, 0.55, 0.36)):
        da = np.angle(np.exp(1j * (th - a_s)))
        lobe += np.exp(-0.5 * (da / wid) ** 2)
    r_sc = 0.60 + 0.38 * (lobe / lobe.max())
    outer_uv = np.column_stack([r_sc * np.cos(th), r_sc * np.sin(th)])

    def src_fn(s, V, UV, F):
        # the west open arch, from the south-west foot round to the north-west foot: courses run along it
        a_sw = np.linspace(ang_sups[0], ang_sups[1] - 2.0 * np.pi, 64)
        uv_sw = np.column_stack([0.96 * np.interp(a_sw % (2 * np.pi), th, r_sc) * np.cos(a_sw),
                                 0.96 * np.interp(a_sw % (2 * np.pi), th, r_sc) * np.sin(a_sw)])
        return solve_boundary_chain_field(V, F, [(s.eval_points(uv_sw), 1.0)], t_coef=8.0, eikonal_iters=2)

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    with _tile_size(0.280, 0.140, 0.016, 0.007, 0.012):
        out = _flat_patch_layers(surf, outer_uv, [], src_fn, planes, h_uv=0.040, h_edge_uv=0.024, even=True)
    return _pack_vault_result(
        "12_eth_2011_prototype",
        "ETH 2011 Free-Form Funicular Prototype (Davis, Rippmann & Block 2012)",
        "5.60 x 4.20 x 1.75 m | Structural thrust fold + East point support + 3 open arches",
        [surf], [out["mesh"]], [out["field"]], out["layers"],
    )


def build_medellin_wuf7_funnel():
    """13. Medellin WUF7 Thin-Tile Vault with Central Funnel Column (Lopez Lopez et al. 2014):
    5.60 x 4.60 m semi-buried green-roof shell | Smooth analytical concentric rings radiating from central funnel."""
    Rx, Ry = 2.80, 2.30
    ug = np.linspace(-1.05, 1.05, 51)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X, Y = Rx * U, Ry * Vg
    r_c = np.sqrt((X - 0.15) ** 2 + (Y + 0.10) ** 2)
    funnel = 1.95 * (1.0 - np.exp(-((r_c - 0.26) / 0.85) ** 2))
    berm_drop = 1.55 * np.maximum(0.0, 0.55 * (-U + 0.35 * Vg) - 0.10) ** 2
    rim_drop = 0.55 * (U ** 2 + Vg ** 2)
    Z = np.where(r_c < 0.26, -0.04, funnel - rim_drop - berm_drop + 0.12)
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=24, nv=24)

    th = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    r_p = 0.92 + 0.06 * np.cos(2.0 * th)
    outer_uv = np.column_stack([r_p * np.cos(th), r_p * np.sin(th)])
    th_h = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)[::-1]
    hole_uv = np.column_stack([(0.15 + 0.28 * np.cos(th_h)) / Rx, (-0.10 + 0.28 * np.sin(th_h)) / Ry])

    def src_fn(s, V, UV, F):
        # the geodesic distance on the surface from the funnel's rim (the hole's boundary vertices)
        from shapely.geometry import LinearRing, Point
        rim = LinearRing(hole_uv)
        sources = [i for i, uv in enumerate(np.asarray(UV)) if rim.distance(Point(uv)) < 1e-7]
        phi = np.asarray(_mada_cpp.exact_geodesic_distance_gc(np.ascontiguousarray(V, dtype=np.float64), np.ascontiguousarray(F, dtype=np.int32), sources), dtype=np.float64)
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64), np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    with _tile_size(0.280, 0.140, 0.018, 0.008, 0.012):
        out = _flat_patch_layers(surf, outer_uv, [hole_uv], src_fn, planes, h_uv=0.040, h_edge_uv=0.024, even=True)
    return _pack_vault_result(
        "13_medellin_wuf7_funnel",
        "Medellin WUF7 Funnel-Column Catalan Shell (Lopez Lopez et al. 2014)",
        "5.60 x 4.60 m | Open park arches + central compression funnel column at z=0",
        [surf], [out["mesh"]], [out["field"]], out["layers"],
    )


def build_dieste_muncunill_shed():
    """14. Muncunill / Dieste Doubly-Curved Catenary-Gaussian Shed Vault (Terrassa 1907 & Lopez Lopez SAHC 2016):
    5.20 x 3.20 m | Catenary arch rising asymmetrically from 0.48 m to 1.48 m clerestory, straight border courses."""
    Lx, Ly, a_c = 5.20, 3.20, 1.75
    ug = np.linspace(-1.06, 1.06, 49)
    vg = np.linspace(-0.06, 1.06, 37)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X = 0.5 * Lx * U
    Y = Ly * (Vg - 0.5)
    cat_u = (np.cosh(a_c) - np.cosh(a_c * np.clip(U, -1.08, 1.08))) / (np.cosh(a_c) - 1.0)
    s_v = 3.0 * np.clip(Vg, 0.0, 1.0) ** 2 - 2.0 * np.clip(Vg, 0.0, 1.0) ** 3
    Z = (0.48 + 1.00 * s_v) * cat_u
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=22, nv=16)

    outer_uv = np.array([[-1.04, -0.04], [1.04, -0.04], [1.04, 1.04], [-1.04, 1.04]])

    def src_fn(s, V, UV, F):
        # Exact analytical distance from left straight springing wall -> laser-straight border-oriented courses!
        # the arc length from the left wall along each vertex's own catenary section, so the pitch is even at every height
        u_v = np.clip(UV[:, 0], -1.05, 1.05)
        v_v = np.clip(UV[:, 1], 0.0, 1.0)
        rise = 0.48 + 1.00 * (3.0 * v_v ** 2 - 2.0 * v_v ** 3)
        t = np.linspace(0.0, 1.0, 129)
        u_s = -1.05 + (u_v[:, None] + 1.05) * t[None, :]
        z_s = rise[:, None] * (np.cosh(a_c) - np.cosh(a_c * u_s)) / (np.cosh(a_c) - 1.0)
        phi = np.sum(np.hypot(0.5 * Lx * np.diff(u_s, axis=1), np.diff(z_s, axis=1)), axis=1)
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -0.5 * Lx],
        [-1.0, 0.0, 0.0, -0.5 * Lx],
        [0.0, 1.0, 0.0, -0.5 * Ly],
        [0.0, -1.0, 0.0, -0.5 * Ly],
    ])
    with _tile_size(0.280, 0.140, 0.015, 0.007, 0.011):
        out = _flat_patch_layers(surf, outer_uv, [], src_fn, planes, h_uv=0.042, h_edge_uv=0.026, even=True)
    return _pack_vault_result(
        "14_dieste_muncunill_shed",
        "Muncunill / Dieste Gaussian Catenary Vault (Lopez Lopez SAHC 2016)",
        "Span 5.20 m, depth 3.20 m, rise 0.48->1.48 m clerestory | Rasilla 260x130x14 mm (2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers"],
    )


def build_vaulted_floor_lunettes():
    """15. Ultra-Thin Corner-Supported Vaulted Floor with Edge Lunettes (Lopez Lopez et al. 2014 / SUDU 2010):
    3.80 x 3.80 m square bay, 0.52 m crown rise, 4 stiffening edge lunettes | 4 border-parallel Catalan quadrants
    starting straight along all 4 perimeter beams and meeting cleanly on the 45 deg diagonals."""
    bay = 3.80
    half = 0.5 * bay
    ug = np.linspace(-1.12, 1.12, 45)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X, Y = half * U, half * Vg
    dome_z = 0.52 * (1.0 - 0.5 * (U ** 2 + Vg ** 2))
    lunette = 0.14 * (
        np.exp(-((U - 1.0) / 0.35) ** 2) * np.maximum(0.0, 1.0 - Vg ** 2) ** 2
        + np.exp(-((U + 1.0) / 0.35) ** 2) * np.maximum(0.0, 1.0 - Vg ** 2) ** 2
        + np.exp(-((Vg - 1.0) / 0.35) ** 2) * np.maximum(0.0, 1.0 - U ** 2) ** 2
        + np.exp(-((Vg + 1.0) / 0.35) ** 2) * np.maximum(0.0, 1.0 - U ** 2) ** 2
    )
    Z = dome_z + lunette
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=22, nv=22)

    meshes_all, fields_all = [], []
    layers_all = [[], []]
    inv_s2 = 1.0 / np.sqrt(2.0)
    g_off = 0.0029
    quad_defs = [
        ("south", np.array([[-1.08, -1.06], [1.08, -1.06], [0.0, 0.14]]),
         np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, -half],
                   [-inv_s2, -inv_s2, 0.0, g_off], [inv_s2, -inv_s2, 0.0, g_off]]),
         lambda V: half + V[:, 1]),
        ("north", np.array([[1.08, 1.06], [-1.08, 1.06], [0.0, -0.14]]),
         np.array([[0.0, 0.0, 1.0, 0.0], [0.0, -1.0, 0.0, -half],
                   [inv_s2, inv_s2, 0.0, g_off], [-inv_s2, inv_s2, 0.0, g_off]]),
         lambda V: half - V[:, 1]),
        ("east", np.array([[1.06, -1.08], [1.06, 1.08], [-0.14, 0.0]]),
         np.array([[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, -half],
                   [inv_s2, -inv_s2, 0.0, g_off], [inv_s2, inv_s2, 0.0, g_off]]),
         lambda V: half - V[:, 0]),
        ("west", np.array([[-1.06, 1.08], [-1.06, -1.08], [0.14, 0.0]]),
         np.array([[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, -half],
                   [-inv_s2, inv_s2, 0.0, g_off], [-inv_s2, -inv_s2, 0.0, g_off]]),
         lambda V: half + V[:, 0]),
    ]
    for q_name, q_uv, q_planes, q_phi in quad_defs:
        def make_src(phi_fn):
            def _src(s, V, UV, F):
                return _mada_cpp.evaluate_scalar_field_gradients(
                    np.ascontiguousarray(V, dtype=np.float64),
                    np.ascontiguousarray(F, dtype=np.int32),
                    np.ascontiguousarray(phi_fn(V), dtype=np.float64),
                )
            return _src

        with _tile_size(0.260, 0.130, 0.014, 0.007, 0.011):
            out_q = _flat_patch_layers(surf, q_uv, [], make_src(q_phi), q_planes, h_uv=0.048, h_edge_uv=0.032, even=True)
        fields_all.append(out_q["field"])
        for lid in range(2):
            layers_all[lid].extend(out_q["layers"][lid])

    meshes_all.append(_mada_cpp.mesh_nurbs_uv_cgal(
        surf, np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]), [], 0.0, 0.06, 0.04,
    ))
    return _pack_vault_result(
        "15_vaulted_floor_lunettes",
        "Funicular Vaulted Floor with Edge Lunettes (Lopez Lopez et al. 2014)",
        "Bay 3.80 x 3.80 m, crown 0.52 m + 4 lunettes | 4 border-parallel Catalan quadrants (6 mm mitres)",
        [surf], meshes_all, fields_all, layers_all,
    )


def build_parabolic_stair():
    """16. Guastavino Parabolic Catalan Stair Vault (US Patent No. 336,047 (1886) Fig. 1; Cassinello Fig. 21;
    Bogota Observatory 1803): Single flight (3.60 m run + 0.70 m upper landing, width 1.30 m, 2.52 m rise)
    carried on a concave-downward rising parabolic Catalan tile arch (2 staggered layers) with horizontal brick
    spandrel courses, vertical brick risers, and dead-horizontal masonry treads."""
    L_run, L_land, width = 3.60, 0.70, 1.30
    L_tot = L_run + L_land
    n_steps = 14
    riser_h = 0.180
    tread_d = L_run / n_steps  # 0.2571 m
    slope = riser_h / tread_d  # 0.70
    x_waist = 2.05
    k_arch = 0.095
    # Center around x = 0 so gallery grid spacing stays uniform with all other vaults
    x_ctr = 0.5 * L_tot
    ug = np.linspace(-0.04, 1.04, 55)
    vg = np.linspace(-0.06, 1.06, 19)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X_raw = L_tot * U
    X = X_raw - x_ctr
    Y = width * (Vg - 0.5)
    Z = slope * X_raw - 0.095 - k_arch * (X_raw - x_waist) ** 2
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=24, nv=8)

    outer_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    def src_fn(s, V, UV, F):
        # Exact analytical distance from straight side edge y = -width/2 -> 10 whole border-aligned longitudinal courses!
        phi = np.ascontiguousarray(0.5 * width + V[:, 1], dtype=np.float64)
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            phi,
        )

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -x_ctr],
        [-1.0, 0.0, 0.0, -x_ctr],
        [0.0, 1.0, 0.0, -0.5 * width],
        [0.0, -1.0, 0.0, -0.5 * width],
    ])
    with _tile_size(0.250, 0.123, 0.015, 0.007, 0.010):
        flat = _flat_patch_layers(surf, outer_uv, [], src_fn, planes, h_uv=0.032, h_edge_uv=0.022, even=True)

    # Layer 3: Authentic Guastavino Patent No. 336,047 horizontal treads, vertical risers, and horizontal brick spandrel courses!
    l2_all = [_flat_cpp_tile(t) for t in flat["layers"][1]]
    tread_T = 0.036
    riser_T = 0.042
    j_step = 0.007
    n_y = 4
    y_edges = np.linspace(-0.5 * width, 0.5 * width, n_y + 1)
    ex_x = np.array([1.0, 0.0, 0.0])
    ey_y = np.array([0.0, 1.0, 0.0])
    ez_z = np.array([0.0, 0.0, 1.0])

    tr_c, tr_x, tr_y, tr_z, tr_d, tr_p = [], [], [], [], [], []
    ri_c, ri_x, ri_y, ri_z, ri_d, ri_p = [], [], [], [], [], []
    sp_c, sp_x, sp_y, sp_z, sp_d, sp_p = [], [], [], [], [], []

    for k in range(n_steps + 1):
        is_land = (k == n_steps)
        x0 = k * tread_d - x_ctr
        x1 = (L_tot if is_land else (k + 1) * tread_d) - x_ctr
        z_top = (n_steps if is_land else (k + 1)) * riser_h
        z_tbot = z_top - tread_T

        # Horizontal tread slabs (or upper landing slabs)
        nx_sub = 3 if is_land else 1
        x_subs = np.linspace(x0 - (0.0 if is_land else 0.012), x1 - (0.0 if is_land else j_step), nx_sub + 1)
        for ix in range(nx_sub):
            xa = x_subs[ix] + (0.0 if ix == 0 else 0.5 * j_step)
            xb = x_subs[ix + 1] - (0.0 if ix == nx_sub - 1 else 0.5 * j_step)
            for iy in range(n_y):
                ya = y_edges[iy] + (0.0 if iy == 0 else 0.5 * j_step)
                yb = y_edges[iy + 1] - (0.0 if iy == n_y - 1 else 0.5 * j_step)
                tr_c.append([0.5 * (xa + xb), 0.5 * (ya + yb), z_top - 0.5 * tread_T])
                tr_x.append(ex_x); tr_y.append(ey_y); tr_z.append(ez_z)
                tr_d.append([xb - xa, yb - ya, tread_T])
                tr_p.append(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float64))

        # Vertical brick riser at x = x0 (steps 0..n_steps-1)
        if not is_land:
            z_r_lo = max(0.0, k * riser_h - 0.04)
            z_r_hi = z_tbot - j_step
            if z_r_hi - z_r_lo > 0.03:
                for iy in range(n_y):
                    ya = y_edges[iy] + (0.0 if iy == 0 else 0.5 * j_step)
                    yb = y_edges[iy + 1] - (0.0 if iy == n_y - 1 else 0.5 * j_step)
                    ri_c.append([x0 + 0.5 * riser_T, 0.5 * (ya + yb), 0.5 * (z_r_lo + z_r_hi)])
                    ri_x.append(ex_x); ri_y.append(ey_y); ri_z.append(ez_z)
                    ri_d.append([riser_T, yb - ya, z_r_hi - z_r_lo])
                    ri_p.append(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float64))

        # Horizontal brick spandrel courses filling the haunch between the rising parabolic vault and step underside!
        x_sp0 = x0 + (0.0 if is_land else riser_T + j_step)
        x_sp1 = x1 - (0.0 if is_land else j_step)
        z_sp_hi = z_tbot - j_step
        course_h = 0.072
        for ix in range(nx_sub):
            xa = x_sp0 + (x_sp1 - x_sp0) * (ix / nx_sub) + (0.0 if ix == 0 else 0.5 * j_step)
            xb = x_sp0 + (x_sp1 - x_sp0) * ((ix + 1) / nx_sub) - (0.0 if ix == nx_sub - 1 else 0.5 * j_step)
            if xb - xa < 0.03:
                continue
            # Evaluate exact parabolic vault extrados at this sub-block's x so no brick ever spawns below the soffit!
            x_sub_raw = 0.5 * (xa + xb) + x_ctr
            z_v_sub = slope * x_sub_raw - 0.095 - k_arch * (x_sub_raw - x_waist) ** 2
            dz_dx = slope - 2.0 * k_arch * (x_sub_raw - x_waist)
            n_v = np.array([-dz_dx, 0.0, 1.0])
            n_v /= np.linalg.norm(n_v)
            p_ext_sub = np.array([0.5 * (xa + xb), 0.0, z_v_sub]) + 0.044 * n_v
            d_ext_sub = float(n_v @ p_ext_sub)
            z_cur = max(0.0, float(p_ext_sub[2]) - 0.03)
            n_rows = int(np.ceil(max(0.0, z_sp_hi - z_cur) / (course_h + j_step)))
            for row_i in range(n_rows):
                z_hi_r = z_sp_hi - row_i * (course_h + j_step)
                z_lo_r = max(0.0, z_hi_r - course_h)
                if z_hi_r - z_lo_r < 0.020 or z_hi_r <= float(p_ext_sub[2]) + 0.006:
                    continue
                for iy in range(n_y):
                    ya = y_edges[iy] + (0.0 if iy == 0 else 0.5 * j_step)
                    yb = y_edges[iy + 1] - (0.0 if iy == n_y - 1 else 0.5 * j_step)
                    sp_c.append([0.5 * (xa + xb), 0.5 * (ya + yb), 0.5 * (z_lo_r + z_hi_r)])
                    sp_x.append(ex_x); sp_y.append(ey_y); sp_z.append(ez_z)
                    sp_d.append([xb - xa, yb - ya, z_hi_r - z_lo_r])
                    sp_p.append(np.array([
                        [0.0, 0.0, 1.0, 0.0],
                        [n_v[0], 0.0, n_v[2], d_ext_sub],
                    ], dtype=np.float64))

    step_tiles = []
    for grp_name, cc, cx, cy, cz, cd, cpl in [
        ("parab_tread", tr_c, tr_x, tr_y, tr_z, tr_d, tr_p),
        ("parab_riser", ri_c, ri_x, ri_y, ri_z, ri_d, ri_p),
        ("parab_spandrel", sp_c, sp_x, sp_y, sp_z, sp_d, sp_p),
    ]:
        if not cc:
            continue
        cts = _mada_cpp.build_clipped_masonry_blocks_cpp(
            np.ascontiguousarray(cc, dtype=np.float64),
            np.ascontiguousarray(cx, dtype=np.float64),
            np.ascontiguousarray(cy, dtype=np.float64),
            np.ascontiguousarray(cz, dtype=np.float64),
            np.ascontiguousarray(cd, dtype=np.float64),
            cpl, step_tiles, l2_all, 0.0055, 0.0055, 3, grp_name,
        )
        step_tiles.extend(cts)

    return _pack_vault_result(
        "16_parabolic_stair",
        "Guastavino Parabolic Catalan Stair (US Patent 336,047 / 1886)",
        "Run 3.60 m + landing, rise 2.52 m | Rising parabolic tile arch (2 layers) + spandrel, risers & treads",
        [surf], [flat["mesh"]], [flat["field"]], [flat["layers"][0], flat["layers"][1], step_tiles],
    )


def build_uturn_stair():
    """17. Guastavino 180-deg U-Turn Vaulted Staircase (St. Paul's Chapel / Carnegie Tech, Ochsendorf Figs. 7.1-7.6):
    Two straight flights joined by a smooth semicircular open-well vaulted turn (R_in = 0.55 m, width 1.20 m,
    H = 3.24 m) | 2-layer continuous border-aligned soffit vault + 18 horizontal treads, risers & spandrel."""
    L_flt = 1.50
    R_in, width = 0.55, 1.20
    R_out = R_in + width
    R_mid = R_in + 0.5 * width
    arc_turn = np.pi * R_mid  # 3.613 m
    S_tot = 2.0 * L_flt + arc_turn
    n_flt, n_turn = 6, 6
    n_steps = 2 * n_flt + n_turn  # 18 steps
    riser_h = 0.180
    H_rise = n_steps * riser_h  # 3.24 m

    x_off_u = -1.60  # center the U-turn staircase around x = 0 for clean gallery layout!

    def eval_path_frame(s_arr):
        """Return centerline (x, y), inward normal (nx, ny) pointing outer->inner so Su x Sv = +Z!"""
        x = np.zeros_like(s_arr)
        y = np.zeros_like(s_arr)
        tx = np.zeros_like(s_arr)
        ty = np.zeros_like(s_arr)
        z = np.zeros_like(s_arr)
        for i, sv in enumerate(s_arr):
            if sv <= L_flt:
                x[i] = sv + x_off_u
                y[i] = -R_mid
                tx[i], ty[i] = 1.0, 0.0
                z[i] = (n_flt * riser_h) * (sv / L_flt)
            elif sv <= L_flt + arc_turn:
                frac = (sv - L_flt) / arc_turn
                ang = -0.5 * np.pi + np.pi * frac
                x[i] = L_flt + x_off_u + R_mid * np.cos(ang)
                y[i] = R_mid * np.sin(ang)
                tx[i], ty[i] = -np.sin(ang), np.cos(ang)
                z[i] = n_flt * riser_h + (n_turn * riser_h) * frac
            else:
                su = sv - (L_flt + arc_turn)
                x[i] = L_flt + x_off_u - su
                y[i] = R_mid
                tx[i], ty[i] = -1.0, 0.0
                z[i] = (n_flt + n_turn) * riser_h + (n_flt * riser_h) * (su / L_flt)
        nx_in, ny_in = -ty, tx
        return x, y, nx_in, ny_in, z

    ug = np.linspace(-0.04, 1.04, 91)
    vg = np.linspace(-0.06, 1.06, 21)
    cx, cy, nx, ny, cz = eval_path_frame(ug * S_tot)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    off_w = (Vg - 0.5) * width
    X = cx[:, None] + off_w * nx[:, None]
    Y = cy[:, None] + off_w * ny[:, None]
    Z = cz[:, None] + 0.035 * 4.0 * Vg * (1.0 - Vg)
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=42, nv=12)

    outer_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    def src_fn(s, V, UV, F):
        # Continuous border-aligned longitudinal courses wrapping seamlessly around the entire U-turn eye!
        phi = width * np.asarray(UV[:, 1], dtype=np.float64)
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    with _tile_size(0.250, 0.125, 0.015, 0.007, 0.010):
        flat = _flat_patch_layers(surf, outer_uv, [], src_fn, planes, h_uv=0.022, h_edge_uv=0.016, even=True)

    # Layer 3: 18 authentic horizontal treads + vertical risers + spandrel backing (6 straight + 6 curved winders + 6 straight)
    l2_all = [_flat_cpp_tile(t) for t in flat["layers"][1]]
    tread_T, riser_T, j_step = 0.036, 0.042, 0.007
    z_base_off = 0.095
    n_w = 4
    ez_up = np.array([0.0, 0.0, 1.0])

    tr_c, tr_x, tr_y, tr_z, tr_d, tr_p = [], [], [], [], [], []
    ri_c, ri_x, ri_y, ri_z, ri_d, ri_p = [], [], [], [], [], []
    sp_c, sp_x, sp_y, sp_z, sp_d, sp_p = [], [], [], [], [], []

    w_edges = np.linspace(0.0, width, n_w + 1)

    def add_straight_step(k, x0, x1, y_out, y_in, dir_x):
        z_top = z_base_off + (k + 1) * riser_h
        z_tbot = z_top - tread_T
        ex = np.array([dir_x, 0.0, 0.0])
        ey = np.array([0.0, np.sign(y_in - y_out), 0.0])
        # Tread
        xa = min(x0, x1) + (0.0 if dir_x > 0 else j_step) - (0.012 if dir_x > 0 else 0.0)
        xb = max(x0, x1) - (j_step if dir_x > 0 else 0.0) + (0.0 if dir_x > 0 else 0.012)
        for iy in range(n_w):
            fa = w_edges[iy] + (0.0 if iy == 0 else 0.5 * j_step)
            fb = w_edges[iy + 1] - (0.0 if iy == n_w - 1 else 0.5 * j_step)
            ym = y_out + 0.5 * (fa + fb) * ey[1]
            tr_c.append([0.5 * (xa + xb), ym, z_top - 0.5 * tread_T])
            tr_x.append(ex); tr_y.append(ey); tr_z.append(ez_up)
            tr_d.append([xb - xa, fb - fa, tread_T])
            tr_p.append(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float64))
        # Riser
        z_r_lo = max(0.0, z_base_off + k * riser_h - 0.14)
        z_r_hi = z_tbot - j_step
        if z_r_hi - z_r_lo > 0.035:
            xr = x0 + dir_x * (0.5 * riser_T + 0.003)
            for iy in range(n_w):
                fa = w_edges[iy] + (0.0 if iy == 0 else 0.5 * j_step)
                fb = w_edges[iy + 1] - (0.0 if iy == n_w - 1 else 0.5 * j_step)
                ym = y_out + 0.5 * (fa + fb) * ey[1]
                ri_c.append([xr, ym, 0.5 * (z_r_lo + z_r_hi)])
                ri_x.append(ex); ri_y.append(ey); ri_z.append(ez_up)
                ri_d.append([riser_T, fb - fa, z_r_hi - z_r_lo])
                ri_p.append(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float64))
        # Spandrel backing
        z_sp_hi = z_tbot - j_step
        z_sp_lo = max(0.0, z_sp_hi - 0.11)
        x_sp0 = x0 + dir_x * (riser_T + j_step + 0.004)
        x_sp1 = x1 - dir_x * j_step
        if abs(x_sp1 - x_sp0) > 0.04 and z_sp_hi - z_sp_lo > 0.03:
            for iy in range(n_w):
                fa = w_edges[iy] + (0.0 if iy == 0 else 0.5 * j_step)
                fb = w_edges[iy + 1] - (0.0 if iy == n_w - 1 else 0.5 * j_step)
                ym = y_out + 0.5 * (fa + fb) * ey[1]
                sp_c.append([0.5 * (x_sp0 + x_sp1), ym, 0.5 * (z_sp_lo + z_sp_hi)])
                sp_x.append(ex); sp_y.append(ey); sp_z.append(ez_up)
                sp_d.append([abs(x_sp1 - x_sp0), fb - fa, z_sp_hi - z_sp_lo])
                sp_p.append(np.array([[0.0, 0.0, 1.0, 0.0]], dtype=np.float64))

    # Lower straight flight (steps 0..5)
    dx_f = L_flt / n_flt
    for k in range(n_flt):
        add_straight_step(k, x_off_u + k * dx_f, x_off_u + (k + 1) * dx_f, -R_out, -R_in, 1.0)

    # 180-deg curved turn winders (steps 6..11, centered at (L_flt + x_off_u, 0))
    d_ang = np.pi / n_turn
    r_edges = np.linspace(R_in, R_out, n_w + 1)
    ctr = np.array([L_flt + x_off_u, 0.0, 0.0])
    for j in range(n_turn):
        k = n_flt + j
        a0 = -0.5 * np.pi + j * d_ang
        a1 = -0.5 * np.pi + (j + 1) * d_ang
        amid = 0.5 * (a0 + a1)
        z_top = z_base_off + (k + 1) * riser_h
        z_tbot = z_top - tread_T
        n_a0 = np.array([-np.sin(a0),  np.cos(a0), 0.0])
        n_a1 = np.array([ np.sin(a1), -np.cos(a1), 0.0])
        d_a0 = float(n_a0[:2] @ ctr[:2])
        d_a1 = float(n_a1[:2] @ ctr[:2])
        er_m = np.array([np.cos(amid), np.sin(amid), 0.0])
        et_m = np.array([-np.sin(amid), np.cos(amid), 0.0])
        er_0 = np.array([np.cos(a0), np.sin(a0), 0.0])
        et_0 = np.array([-np.sin(a0), np.cos(a0), 0.0])

        for ri in range(n_w):
            ra = r_edges[ri] + (0.0 if ri == 0 else 0.5 * j_step)
            rb = r_edges[ri + 1] - (0.0 if ri == n_w - 1 else 0.5 * j_step)
            rm = 0.5 * (ra + rb)
            arc_w = rb * (a1 - a0) + 0.05
            tr_c.append(ctr + rm * er_m + np.array([0.0, 0.0, z_top - 0.5 * tread_T]))
            tr_x.append(er_m); tr_y.append(et_m); tr_z.append(ez_up)
            tr_d.append([rb - ra, arc_w, tread_T])
            tr_p.append(np.array([
                [n_a0[0], n_a0[1], 0.0, d_a0 - 0.012],
                [n_a1[0], n_a1[1], 0.0, d_a1 + 0.0035],
            ], dtype=np.float64))

            z_r_lo = max(0.0, z_base_off + k * riser_h - 0.14)
            z_r_hi = z_tbot - j_step
            if z_r_hi - z_r_lo > 0.035:
                ri_c.append(ctr + rm * er_0 + (0.5 * riser_T + 0.003) * et_0 + np.array([0.0, 0.0, 0.5 * (z_r_lo + z_r_hi)]))
                ri_x.append(er_0); ri_y.append(et_0); ri_z.append(ez_up)
                ri_d.append([rb - ra, riser_T, z_r_hi - z_r_lo])
                ri_p.append(np.array([
                    [0.0, 0.0, 1.0, 0.0],
                    [n_a0[0], n_a0[1], 0.0, d_a0 + 0.003],
                    [n_a1[0], n_a1[1], 0.0, d_a1 + 0.0035],
                ], dtype=np.float64))

            z_sp_hi = z_tbot - j_step
            z_sp_lo = max(0.0, z_sp_hi - 0.11)
            if z_sp_hi - z_sp_lo > 0.035:
                sp_c.append(ctr + rm * er_m + np.array([0.0, 0.0, 0.5 * (z_sp_lo + z_sp_hi)]))
                sp_x.append(er_m); sp_y.append(et_m); sp_z.append(ez_up)
                sp_d.append([rb - ra, arc_w, z_sp_hi - z_sp_lo])
                sp_p.append(np.array([
                    [0.0, 0.0, 1.0, 0.0],
                    [n_a0[0], n_a0[1], 0.0, d_a0 + riser_T + j_step + 0.004],
                    [n_a1[0], n_a1[1], 0.0, d_a1 + 0.0035],
                    [0.0, 0.0, -1.0, -z_sp_hi],
                ], dtype=np.float64))

    # Upper straight flight (steps 12..17)
    for j in range(n_flt):
        k = n_flt + n_turn + j
        add_straight_step(k, x_off_u + L_flt - j * dx_f, x_off_u + L_flt - (j + 1) * dx_f, R_out, R_in, -1.0)

    step_tiles = []
    for grp_name, cc, cx, cy, cz, cd, cpl in [
        ("uturn_tread", tr_c, tr_x, tr_y, tr_z, tr_d, tr_p),
        ("uturn_riser", ri_c, ri_x, ri_y, ri_z, ri_d, ri_p),
        ("uturn_spandrel", sp_c, sp_x, sp_y, sp_z, sp_d, sp_p),
    ]:
        if not cc:
            continue
        cts = _mada_cpp.build_clipped_masonry_blocks_cpp(
            np.ascontiguousarray(cc, dtype=np.float64),
            np.ascontiguousarray(cx, dtype=np.float64),
            np.ascontiguousarray(cy, dtype=np.float64),
            np.ascontiguousarray(cz, dtype=np.float64),
            np.ascontiguousarray(cd, dtype=np.float64),
            cpl, step_tiles, l2_all, 0.0055, 0.0055, 3, grp_name,
        )
        step_tiles.extend(cts)

    return _pack_vault_result(
        "17_uturn_stair",
        "Guastavino 180-deg U-Turn Vaulted Stair (St. Paul's Chapel 1907)",
        "Two flights + 180 deg vaulted turn, rise 3.24 m | 2-layer soffit + 18 treads, risers & spandrel",
        [surf], [flat["mesh"]], [flat["field"]], [flat["layers"][0], flat["layers"][1], step_tiles],
    )


def _pack_vault_result(key, title, subtitle, surfs, meshes, fields, layers_cpp):
    layers_py = {}
    audit = {}
    flat = any(isinstance(t, dict) for cts in layers_cpp for t in cts)
    for idx, cts in enumerate(layers_cpp):
        lid = idx + 1
        if flat:
            # flat tiles: whole and cut counts, and the pairs of tiles that touch (GJK distance under 0.1 mm)
            layers_py[lid] = [t if isinstance(t, dict) else cpp_tile_to_dict(t) for t in cts]
            n_cut = sum(bool(t["is_cut"]) for t in layers_py[lid])
            verts = [np.ascontiguousarray(np.asarray(t["verts"], dtype=np.float64)) for t in layers_py[lid]]
            centres = np.array([v.mean(axis=0) for v in verts]) if verts else np.zeros((0, 3))
            touching = sum(1 for i, j in cKDTree(centres).query_pairs(0.17) if _mada_cpp.gjk_distance_3d(verts[i], verts[j]) < 1e-4)
            audit[lid] = dict(total=len(cts), whole=len(cts) - n_cut, cut=n_cut, collisions=touching)
            continue
        layers_py[lid] = [cpp_tile_to_dict(ct) for ct in cts]
        st = _mada_cpp.evaluate_tile_set_cpp(cts, 0.0)
        audit[lid] = dict(
            total=int(st.total),
            whole=int(st.whole),
            outline_cut=int(st.outline_cut),
            floor_cut=int(st.floor_cut),
            collisions=int(st.collisions),
            min_gap_mm=float(st.min_mm),
            p50_mm=float(st.p50_mm),
            p90_mm=float(st.p90_mm),
        )
    inter = [] if flat else _mada_cpp.audit_multi_layers_cpp(layers_cpp)
    audit["inter_layer"] = [
        dict(pair=(k + 1, k + 2), min_bed_mm=float(d_mm), collisions=int(cols))
        for k, (d_mm, cols) in enumerate(inter)
    ]
    return dict(
        key=key,
        title=title,
        subtitle=subtitle,
        surfs=surfs,
        meshes=meshes,
        fields=fields,
        layers=layers_py,
        layers_cpp=layers_cpp,
        audit=audit,
    )


def build_all_catalan_vaults(log=print):
    """Build and 3D-GJK audit all 17 historical and contemporary Catalan/Guastavino NURBS vaults & stair topologies."""
    builders = [
        build_barrel_lopez,
        build_dome_ochsendorf,
        build_sail_vault_iwlab,
        build_pendentive_dome,
        build_cross_groin_vault,
        build_cloister_vault,
        build_gaudi_conoid,
        build_helicoidal_stair,
        build_funicular_pavilion,
        build_gothic_ribbed_catalan,
        build_herringbone_dome,
        build_eth_2011_prototype,
        build_medellin_wuf7_funnel,
        build_dieste_muncunill_shed,
        build_vaulted_floor_lunettes,
        build_parabolic_stair,
        build_uturn_stair,
    ]
    vaults = []
    for fn in builders:
        v = fn()
        vaults.append(v)
        if log:
            l1 = v["audit"][1]
            l2 = v["audit"][2]
            il = v["audit"]["inter_layer"][0]
            l3_str = ""
            if 3 in v["audit"]:
                l3 = v["audit"][3]
                il2 = v["audit"]["inter_layer"][1]
                l3_str = (
                    f" | L3: {l3['total']:4d} ({l3['collisions']} col, min {l3['min_gap_mm']:.1f} mm, "
                    f"bed23 {il2['min_bed_mm']:.1f} mm/{il2['collisions']} col)"
                )
            log(
                f"  {v['key']:24s} | L1: {l1['total']:4d} ({l1['whole']:4d} whole, {l1['collisions']} col, min {l1['min_gap_mm']:.1f} mm) "
                f"| L2: {l2['total']:4d} ({l2['whole']:4d} whole, {l2['collisions']} col, min {l2['min_gap_mm']:.1f} mm) "
                f"| bed {il['min_bed_mm']:.1f} mm ({il['collisions']} col){l3_str}"
            )
    return vaults
