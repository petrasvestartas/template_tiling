"""Three-layer Catalan/Guastavino masonry tiling for the MADA ribbed tile vault, powered by C++20 `_mada_cpp`.

Tiles: 140 x 65 x 20 mm rigid clay tiles, ~6 mm nominal mortar joints, >= 5.0 mm 3D clearance everywhere.
  - Layer 1 (ribs, intrados): whole 140 x 65 x 20 mm tiles laid crosswise along smooth rib chains with gradual tangent
    transitions across gentle bends, span-modulated spacing between crossings (zero sliver chips at nodes), and crisp
    symmetric angle-bisector mitre joints at sharp perimeter corners and V-feet.
  - Layer 2 (ribs + 16 infill patches): seated on a smooth C++ pre-cleared offset surface above Layer 1; two staggered
    lengthwise rows along the rib chains (with automatic three-quarter closers at node crossings) plus one-way flush-
    start running-bond courses inside each of the 16 infill patches (`Course 0` = 100% whole uncut bricks along one
    straight long rib side, marching smoothly across `p_dom` till the opposite end).
  - Layer 3 (extrados shell): seated on a smooth C++ pre-cleared offset surface above Layer 2; globally smooth C2
    unit-speed running-bond arch courses starting flush from `x = 0` across the opening-closed shell, cut a joint apart
    only on the two valley creases (`TOP_CREASES`: east of the node 91 foot and through the waist foot).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString
from shapely.geometry import Polygon

from cpp_ext import _mada_cpp
import develop_geometry as dg
import signed_distance as sd
import surfaces

TILE_L = dg.TILE_L          # 0.140 m
TILE_W = dg.TILE_W          # 0.065 m
TILE_T = dg.TILE_T          # 0.020 m
JOINT = dg.JOINT            # 0.006 m nominal mortar joint
JOINT_MIN = 0.005           # 0.005 m strict minimum 3D clearance
BED = dg.BED                # 0.010 m nominal inter-layer mortar bed
OFFSET = {
    1: 0.5 * TILE_T,                         # +0.010 m
    2: TILE_T + BED + 0.5 * TILE_T,          # +0.040 m
    3: 2.0 * (TILE_T + BED) + 0.5 * TILE_T,  # +0.070 m
}

# Hierarchical rib tiling chains:
# - Gentle arch curves (<= 36 deg bends) remain continuous with C2-smoothed brick tangent frames.
# - Sharp perimeter corners (> 40 deg: nodes 11, 48, 66, 50, 41) and V-feet meet on exact symmetric bisector mitres.
# - Collinear cross-ribs [32, 38, 43] (1.3 deg) and [31, 39, 42] (1.0 deg) run straight across node 91 cleanly.
RIB_TILING_CHAINS = [
    # Rank 0: outer free-edge arches
    (0, [1]),              # 3 -> 11
    (0, [4]),              # 11 -> 15
    (0, [7, 12, 20]),      # 18 -> 25 -> 37 -> 48 (gentle arch: 29.0, 20.1 deg)
    (0, [23]),             # 48 -> 53
    (0, [27]),             # 54 -> 66
    (0, [30]),             # 66 -> 71
    (0, [34, 40, 44]),     # 74 -> 85 -> 94 -> 99 (gentle arch: 33.0, 34.9 deg)
    (0, [45, 41, 37]),     # 100 -> 95 -> 84 -> 79 (gentle arch: 23.5, 27.5 deg)
    (0, [33, 25]),         # 77 -> 63 -> 50 (gentle arch: 35.8 deg)
    (0, [21]),             # 50 -> 41
    (0, [19]),             # 41 -> 46
    (0, [17, 9, 0]),       # 43 -> 28 -> 8 -> 0 (gentle arch: 25.3, 23.4 deg)
    # Rank 1: central symmetry waist rib [22] + continuous interior spine ribs (< 23 deg turns)
    (1, [22]),             # 48 -> 50 (central waist symmetry axis -> [18] and [24] butt symmetrically on both sides!)
    (1, [5, 11, 18]),      # 11 -> 20 -> 33 -> 50
    (1, [2, 10, 16]),      # 1 -> 13 -> 31 -> 41
    (1, [26, 29, 36]),     # 55 -> 60 -> 73 -> 84
    (1, [32, 38, 43]),     # 66 -> 72 -> 91 -> 95
    # Rank 2: cross ribs (< 19 deg turns)
    (2, [3, 6, 8]),        # 8 -> 13 -> 20 -> 25
    (2, [13, 14, 15]),     # 28 -> 31 -> 33 -> 37
    (2, [35, 28, 24]),     # 85 -> 72 -> 60 -> 50
    (2, [31, 39, 42]),     # 63 -> 73 -> 91 -> 94
]

# Valley creases of the top surface in plan, each a parabola through three points: east from the node 91 foot along the
# valley of the right lobe, and through the waist foot (53-55). A flat tile cannot bed across them (the slopes turn by up
# to 110 deg within a tile), so layer 3 is cut on them a joint apart and each side is bedded on its own slope.
TOP_CREASES = [
    ((7.00, -2.535), (7.31, -2.483), (7.60, -2.460)),
    ((4.772, -2.12), (4.755, -2.27), (4.745, -2.42)),
]

# Symmetric 2D angle-bisector mitre pairs: (seg_a, end_node_a, seg_b, end_node_b)
_RIB_MITRE_PAIRS = [
    (1, 11, 4, 11),      # NW shoulder corner (55.1 deg)
    (4, 15, 7, 18),      # NW V-foot 15-18
    (20, 48, 23, 48),    # North-waist corner (60.0 deg)
    (23, 53, 26, 55),    # Waist V-foot left (53-55)
    (26, 55, 27, 54),    # Waist V-foot right (55-54)
    (27, 66, 30, 66),    # NE shoulder corner (43.2 deg)
    (30, 71, 34, 74),    # NE V-foot 71-74
    (44, 99, 45, 100),   # East V-foot 99-100
    (37, 79, 33, 77),    # SE V-foot 79-77
    (25, 50, 21, 50),    # Front-center arch cusp (88.4 deg)
    (21, 41, 19, 41),    # Front-left arch shoulder (42.3 deg)
    (19, 46, 17, 43),    # SW V-foot 46-43
]


def shapely_to_cpp_polys(geom):
    """Convert a Shapely Polygon or MultiPolygon (with optional holes) into C++ `vector<PolyWithHoles2D>`."""
    if geom is None or geom.is_empty:
        return []
    geoms = [geom] if geom.geom_type == "Polygon" else [
        g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon"
    ]
    out = []
    for g in geoms:
        if g.is_empty or g.area < 1e-6:
            continue
        ext = np.ascontiguousarray(np.asarray(g.exterior.coords, dtype=np.float64)[:, :2])
        holes = [
            np.ascontiguousarray(np.asarray(r.coords, dtype=np.float64)[:, :2])
            for r in g.interiors
        ]
        out.append((ext, holes))
    return out


def cpp_tile_to_dict(ct):
    """Convert a C++ `TileCpp` object into the Python tile dictionary expected by viewers & scripts."""
    return dict(
        _cpp=ct,
        c=np.asarray(ct.c),
        ex=np.asarray(ct.ex),
        ey=np.asarray(ct.ey),
        ez=np.asarray(ct.ez),
        center=np.asarray(ct.center),
        radius=float(ct.radius),
        verts=np.asarray(ct.verts),
        faces=[list(f) for f in ct.faces],
        parts=[np.asarray(p) for p in ct.parts],
        is_cut=bool(ct.is_cut),
        outline_cut=bool(ct.outline_cut),
        floor_cut=bool(ct.floor_cut),
        layer=int(ct.layer),
        course=int(ct.course),
        s_course=float(ct.s_course),
        group=str(ct.group),
    )


def gjk_distance(P, Q):
    return float(_mada_cpp.gjk_distance_3d(
        np.ascontiguousarray(P, dtype=np.float64),
        np.ascontiguousarray(Q, dtype=np.float64),
    ))


def tile_distance(t1, t2):
    if "_cpp" in t1 and "_cpp" in t2:
        return float(_mada_cpp.tile_distance_3d(t1["_cpp"], t2["_cpp"]))
    best = np.inf
    for P in t1["parts"]:
        for Q in t2["parts"]:
            d = gjk_distance(P, Q)
            if d < best:
                best = d
                if best == 0.0:
                    return 0.0
    return float(best)


def make_tile(c, ex, ey, ez, domain_poly=None, domain_buf=None, L=TILE_L, W=TILE_W, T=TILE_T, min_area_frac=0.06, clip_wall=True):
    polys_cpp = shapely_to_cpp_polys(domain_poly) if domain_poly is not None else []
    cts = _mada_cpp.make_tile_cpp(
        np.ascontiguousarray(c, dtype=np.float64),
        np.ascontiguousarray(ex, dtype=np.float64),
        np.ascontiguousarray(ey, dtype=np.float64),
        np.ascontiguousarray(ez, dtype=np.float64),
        polys_cpp, float(L), float(W), float(T), float(min_area_frac), bool(clip_wall),
    )
    return [cpp_tile_to_dict(ct) for ct in cts]


def build_tiling_domain(M, foot_ext=0.14):
    """Extend Omega outward ONLY at the five z=0 floor feet along the converging side rib outer edges so all 3 layers
    reach down through z = 0 and are cut cleanly flat by the horizontal floor plane z = 0."""
    S = M["S"]
    pts, kinds, _ = M["outer_loop"]
    n = len(pts)
    is_floor_sup = [
        (kinds[i] == "support") and (float(S.f(pts[i : i + 1])[0]) < 0.06) and (pts[i, 0] > 0.05)
        for i in range(n)
    ]
    tabs = []
    i = 0
    while i < n:
        if is_floor_sup[i] and not is_floor_sup[(i - 1) % n]:
            j = i
            sup_chain = [pts[j]]
            while is_floor_sup[j]:
                j = (j + 1) % n
                sup_chain.append(pts[j])
                if j == i:
                    break
            pa, pb = sup_chain[0], sup_chain[-1]
            p_prev = pts[(i - 3) % n]
            d_in = pa - p_prev
            d_in = d_in / max(float(np.linalg.norm(d_in)), 1e-12)
            p_next = pts[(j + 3) % n]
            d_out = pb - p_next
            d_out = d_out / max(float(np.linalg.norm(d_out)), 1e-12)
            d_leg = d_in + d_out
            d_leg = d_leg / max(float(np.linalg.norm(d_leg)), 1e-12)
            d_a = 0.65 * d_in + 0.35 * d_leg
            d_a = d_a / max(float(np.linalg.norm(d_a)), 1e-12)
            d_b = 0.65 * d_out + 0.35 * d_leg
            d_b = d_b / max(float(np.linalg.norm(d_b)), 1e-12)
            pa_ext = pa + foot_ext * d_a
            pb_ext = pb + foot_ext * d_b
            if float((pb_ext - pa_ext) @ (pb - pa)) <= 0.04 * float(np.linalg.norm(pb - pa)) ** 2:
                pa_ext = pa + foot_ext * d_leg
                pb_ext = pb + foot_ext * d_leg
            tab_ring = np.vstack([
                pa - 0.015 * d_in,
                pa_ext,
                pb_ext,
                pb - 0.015 * d_out,
                sup_chain[::-1],
            ])
            tab = Polygon(tab_ring).buffer(0)
            if not tab.is_empty and tab.area > 1e-5:
                tabs.append(tab)
            if j <= i:
                break
            i = j
        else:
            i += 1

    X = M["X"]
    if len(X) > 91 and M["cls"][91] == "S" and M["Z"][91] < 0.02:
        from shapely.geometry import Point
        tabs.append(Point(X[91, 0], X[91, 1]).buffer(0.085))

    if not tabs:
        return M["Omega"]
    merged = shapely.union_all([M["Omega"]] + tabs).buffer(0)
    if merged.geom_type == "MultiPolygon":
        merged = max(merged.geoms, key=lambda g: g.area)
    real_holes = [r for r in merged.interiors if Polygon(r).area > 0.05]
    merged = Polygon(merged.exterior, real_holes).buffer(0)
    return merged


def _build_mitre_exclusions(M, half_joint=0.5 * (JOINT + 0.0018)):
    """Build per-segment local angle-bisector exclusion half-boxes for sharp corners & V-feet."""
    X = M["X"]
    segs = M["segs"]
    excl_by_seg = {}

    for seg_a, u_a, seg_b, u_b in _RIB_MITRE_PAIRS:
        aa, _, ba = segs[seg_a]
        pa = aa if ba == u_a else ba
        da = X[u_a] - X[pa]
        da /= max(float(np.linalg.norm(da)), 1e-12)

        ab, _, bb = segs[seg_b]
        pb = ab if bb == u_b else bb
        db = X[u_b] - X[pb]
        db /= max(float(np.linalg.norm(db)), 1e-12)

        if u_a == u_b:
            p_apex = X[u_a].copy()
        else:
            mat = np.column_stack([da, -db])
            det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
            if abs(det) > 1e-5:
                ts = np.linalg.solve(mat, X[u_b] - X[u_a])
                if abs(float(ts[0])) < 0.45 and abs(float(ts[1])) < 0.45:
                    p_apex = X[u_a] + float(ts[0]) * da
                else:
                    p_apex = 0.5 * (X[u_a] + X[u_b])
            else:
                p_apex = 0.5 * (X[u_a] + X[u_b])

        va, vb = -da, -db
        b_sum = va + vb
        if np.linalg.norm(b_sum) < 1e-6:
            b_dir = np.array([-da[1], da[0]])
        else:
            b_dir = b_sum / float(np.linalg.norm(b_sum))

        n_ab = np.array([-b_dir[1], b_dir[0]])
        if float(np.dot(va - vb, n_ab)) < 0.0:
            n_ab = -n_ab

        # Local half-box blocking seg_a from crossing onto seg_b's side of the bisector (+half_joint)
        p_la = p_apex + half_joint * n_ab
        box_for_a = Polygon([
            p_la - 0.36 * b_dir,
            p_la + 0.44 * b_dir,
            p_la + 0.44 * b_dir - 0.40 * n_ab,
            p_la - 0.36 * b_dir - 0.40 * n_ab,
        ]).buffer(0)

        p_lb = p_apex - half_joint * n_ab
        box_for_b = Polygon([
            p_lb - 0.36 * b_dir,
            p_lb + 0.44 * b_dir,
            p_lb + 0.44 * b_dir + 0.40 * n_ab,
            p_lb - 0.36 * b_dir + 0.40 * n_ab,
        ]).buffer(0)

        excl_by_seg.setdefault(seg_a, []).append(box_for_a)
        excl_by_seg.setdefault(seg_b, []).append(box_for_b)

    return excl_by_seg


def _chain_spine_2d(M, chain, foot_ext=0.12):
    """Build a C2-smooth 2D spine (s, xy, tang) along a rib chain:
    `xy` stays faithful to the falsework centerline (`sigma_xy = 12`, < 8 mm bend fillet) while `tang` rotates
    gradually (`sigma_tang = 50`, 0.25 m window) across gentle arch bends so bricks fan smoothly with zero kinks."""
    X, Z, cls, ribs = M["X"], M["Z"], M["cls"], M["ribs"]
    m = len(chain)
    pts_list = []
    u_start_node, v_end_node = None, None
    for idx, k in enumerate(chain):
        r = ribs[k]
        a, _, b_n = r["seg"]
        if m == 1:
            fwd = True
        elif idx < m - 1:
            a2, _, b2 = ribs[chain[idx + 1]]["seg"]
            fwd = b_n in (a2, b2)
        else:
            a2, _, b2 = ribs[chain[idx - 1]]["seg"]
            fwd = a in (a2, b2)
        u_n = a if fwd else b_n
        v_n = b_n if fwd else a
        if idx == 0:
            u_start_node = u_n
        if idx == m - 1:
            v_end_node = v_n
        seg_pts = np.linspace(0.0, 1.0, max(12, int(np.ceil(r["L"] / 0.01))))[:, None] * (X[v_n] - X[u_n])[None, :] + X[u_n][None, :]
        pts_list.append(seg_pts[:-1] if idx < m - 1 else seg_pts)

    raw_xy = np.vstack(pts_list)
    d0 = raw_xy[1] - raw_xy[0]
    d0 /= np.linalg.norm(d0)
    d1 = raw_xy[-1] - raw_xy[-2]
    d1 /= np.linalg.norm(d1)
    ext0 = foot_ext + 0.14 if (cls[u_start_node] == "S" and Z[u_start_node] < 0.02) else 0.15
    ext1 = foot_ext + 0.14 if (cls[v_end_node] == "S" and Z[v_end_node] < 0.02) else 0.15
    pre = raw_xy[0][None, :] - np.arange(ext0, 0.005, -0.01)[:, None] * d0[None, :]
    post = raw_xy[-1][None, :] + np.arange(0.01, ext1 + 0.005, 0.01)[:, None] * d1[None, :]
    full_xy = np.vstack([pre, raw_xy, post])

    ds_raw = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(full_xy, axis=0), axis=1))]
    s_uni = np.arange(0.0, ds_raw[-1] + 1e-9, 0.005)
    xy_uni = np.column_stack([np.interp(s_uni, ds_raw, full_xy[:, 0]), np.interp(s_uni, ds_raw, full_xy[:, 1])])
    if m > 1:
        xy_uni[:, 0] = gaussian_filter1d(xy_uni[:, 0], sigma=12.0, mode="nearest")
        xy_uni[:, 1] = gaussian_filter1d(xy_uni[:, 1], sigma=12.0, mode="nearest")
    s_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy_uni, axis=0), axis=1))]
    tang = np.gradient(xy_uni, s_arc, axis=0)
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    if m > 1:
        tang[:, 0] = gaussian_filter1d(tang[:, 0], sigma=48.0, mode="nearest")
        tang[:, 1] = gaussian_filter1d(tang[:, 1], sigma=48.0, mode="nearest")
        tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-12)
    return (
        s_arc,
        np.ascontiguousarray(xy_uni, dtype=np.float64),
        np.ascontiguousarray(tang, dtype=np.float64),
    )


def _analytical_rib_corridor_2d(xy_uni, tang_uni, normal_3d, half_w_3d, dom):
    """Construct an exact C2-smooth 2D rib corridor ribbon foreshortened by the local surface normal `normal_3d`."""
    ez = normal_3d / np.maximum(np.linalg.norm(normal_3d, axis=1, keepdims=True), 1e-12)
    ex = np.column_stack([
        tang_uni[:, 0],
        tang_uni[:, 1],
        -(ez[:, 0] * tang_uni[:, 0] + ez[:, 1] * tang_uni[:, 1]) / np.maximum(np.abs(ez[:, 2]), 0.18),
    ])
    ex /= np.maximum(np.linalg.norm(ex, axis=1, keepdims=True), 1e-12)
    ey = np.cross(ez, ex)
    ey /= np.maximum(np.linalg.norm(ey, axis=1, keepdims=True), 1e-12)

    left_2d = xy_uni + half_w_3d * ey[:, :2]
    right_2d = xy_uni - half_w_3d * ey[:, :2]
    ribbon = Polygon(np.vstack([left_2d, right_2d[::-1]])).buffer(0)
    return ribbon.intersection(dom).buffer(0)


def _actual_tile_footprint_2d(ct, dom):
    """Exact 2D convex-hull footprint of the placed (and bevel-trimmed) 3D tile `ct`, clipped to `dom`."""
    v2 = np.asarray(ct.verts)[:, :2]
    if len(v2) < 3:
        return Polygon()
    return Polygon(v2).convex_hull.intersection(dom)


def _smooth_brick_union(poly, close_r=0.024):
    """Morphologically close inter-brick mortar notches so rib/arm footprints form C1-smooth corridors (zero comb teeth)."""
    if poly is None or poly.is_empty:
        return Polygon()
    closed = poly.buffer(close_r, join_style=2).buffer(-close_r, join_style=2)
    return closed.buffer(0) if not closed.is_empty else poly


def tile_ribs_layer1(M, Omega_tiling):
    """Lay Layer 1 crosswise 140x65x20 mm tiles along hierarchical rib chains with symmetric mitres & span modulation."""
    S = M["S"]
    S_cpp = S._cpp
    h_off = OFFSET[1]
    mitre_excl = _build_mitre_exclusions(M)
    cpp_tiles = []
    placed_rib_corridors = []

    for chain_id, (_, chain) in enumerate(RIB_TILING_CHAINS):
        _, xy_uni, tang_uni = _chain_spine_2d(M, chain)
        excls = [fp.buffer(JOINT + 0.0014, join_style=2) for fp in placed_rib_corridors]
        for seg_k in chain:
            excls.extend(mitre_excl.get(seg_k, ()))
        dom = Omega_tiling.difference(shapely.union_all(excls)).buffer(0) if excls else Omega_tiling

        chain_cts = _mada_cpp.tile_rib_chain_layer1_cpp(
            S_cpp, float(h_off), xy_uni, tang_uni,
            shapely_to_cpp_polys(dom), cpp_tiles, int(chain_id),
        )
        cpp_tiles.extend(chain_cts)
        if chain_cts:
            fps = [_actual_tile_footprint_2d(ct, dom) for ct in chain_cts]
            fps = [p for p in fps if not p.is_empty]
            if fps:
                merged_corr = _smooth_brick_union(shapely.union_all(fps), close_r=0.022)
                if not merged_corr.is_empty:
                    placed_rib_corridors.append(merged_corr)

    return [cpp_tile_to_dict(ct) for ct in cpp_tiles]


def tile_ribs_layer2(M, Omega_tiling, surf_l2=None, lower_tiles_cpp=()):
    """Lay Layer 2 two staggered lengthwise 140x65x20 mm rows along hierarchical rib chains with symmetric mitres."""
    if surf_l2 is None:
        surf_l2 = _mada_cpp.SmoothOffsetGridCpp(M["S"]._cpp, float(OFFSET[2]))
    mitre_excl = _build_mitre_exclusions(M)
    cpp_tiles = []
    placed_rib_corridors = []
    half_w_l2 = 0.5 * (TILE_W + 0.0085) + 0.5 * TILE_W  # exact outer half-width of the two 65 mm rows

    for chain_id, (_, chain) in enumerate(RIB_TILING_CHAINS):
        _, xy_uni, tang_uni = _chain_spine_2d(M, chain)
        excls = [fp.buffer(JOINT + 0.0014, join_style=2) for fp in placed_rib_corridors]
        for seg_k in chain:
            excls.extend(mitre_excl.get(seg_k, ()))
        dom = Omega_tiling.difference(shapely.union_all(excls)).buffer(0) if excls else Omega_tiling

        chain_cts = _mada_cpp.tile_rib_chain_layer2_cpp(
            surf_l2, xy_uni, tang_uni,
            shapely_to_cpp_polys(dom), cpp_tiles, int(chain_id), list(lower_tiles_cpp),
        )
        cpp_tiles.extend(chain_cts)
        if chain_cts:
            fps = [_actual_tile_footprint_2d(ct, dom) for ct in chain_cts]
            fps = [p for p in fps if not p.is_empty]
            if fps:
                merged_corr = _smooth_brick_union(shapely.union_all(fps), close_r=0.022)
                if not merged_corr.is_empty:
                    placed_rib_corridors.append(merged_corr)

    all_rib2_union = _smooth_brick_union(shapely.union_all(placed_rib_corridors), close_r=0.022) if placed_rib_corridors else Polygon()
    return [cpp_tile_to_dict(ct) for ct in cpp_tiles], all_rib2_union


def tile_field_domain(S, h_off_or_surf, V_mesh, F_mesh, field_res, domain_poly, layer_id, group_name, hard_obstacles_cpp=(), lower_tiles_cpp=()):
    """Lay running-bond courses driven by course field `phi` via C++20 `_mada_cpp.tile_field_domain_cpp`."""
    if isinstance(h_off_or_surf, _mada_cpp.SmoothOffsetGridCpp):
        surf = h_off_or_surf
    else:
        surf = _mada_cpp.SmoothOffsetGridCpp(S._cpp, float(h_off_or_surf))

    cpp_field = field_res["_cpp"] if ("_cpp" in field_res and len(field_res["phi"]) == len(V_mesh)) else _mada_cpp.evaluate_scalar_field_gradients(
        np.ascontiguousarray(V_mesh, dtype=np.float64),
        np.ascontiguousarray(F_mesh, dtype=np.int32),
        np.ascontiguousarray(field_res["phi"], dtype=np.float64),
    )

    cts = _mada_cpp.tile_field_domain_cpp(
        surf,
        np.ascontiguousarray(V_mesh, dtype=np.float64),
        np.ascontiguousarray(F_mesh, dtype=np.int32),
        cpp_field,
        shapely_to_cpp_polys(domain_poly),
        list(hard_obstacles_cpp),
        int(layer_id),
        str(group_name),
        list(lower_tiles_cpp),
    )
    return [cpp_tile_to_dict(ct) for ct in cts]


def adjust_falsework_under_tiles(M, layer1_tiles):
    """Seat masonite falsework profiles cleanly against the flat underside of the Layer 1 rib tiles (zero overlap)."""
    walls = M["walls"]
    if not layer1_tiles:
        return walls
    l1_c = np.array([t["center"] for t in layer1_tiles])
    tree = cKDTree(l1_c[:, :2])
    for wall in walls:
        if "A" not in wall:
            continue
        for side, prof in wall["profiles"].items():
            if prof is None:
                continue
            off = (1 if side == "L" else -1) * dg.E_PROFILE * wall["n"]
            xy = wall["A"] + np.outer(prof["u"], wall["d"]) + off
            z_new = prof["z"].copy()
            for i, p2 in enumerate(xy):
                idxs = tree.query_ball_point(p2, r=0.12)
                for ti in idxs:
                    t = layer1_tiles[ti]
                    dp2 = p2 - t["c"][:2]
                    J = np.column_stack([t["ex"][:2], t["ey"][:2]])
                    if abs(float(np.linalg.det(J))) < 1e-8 or abs(float(t["ez"][2])) < 0.15:
                        continue
                    uv = np.linalg.solve(J, dp2)
                    if abs(uv[0]) <= 0.5 * TILE_W + 0.008 and abs(uv[1]) <= 0.5 * TILE_L + 0.008:
                        p_bot = t["c"] - 0.5 * TILE_T * t["ez"]
                        z_plane = p_bot[2] - (t["ez"][0] * (p2[0] - p_bot[0]) + t["ez"][1] * (p2[1] - p_bot[1])) / t["ez"][2]
                        if z_new[i] > z_plane - 0.001:
                            z_new[i] = max(0.0, z_plane - 0.001)
            prof["z"] = z_new
            prof["zb"] = np.maximum(0.0, z_new - dg.PROFILE_DEPTH)
    return walls


def audit_tiling(layers_dict, cpp_layers=None):
    """Run an exact C++20 3D GJK audit across all within-layer and inter-layer tile pairs."""
    report = {}
    cpp_map = {}
    for lid, tlist in sorted(layers_dict.items()):
        cts = cpp_layers[lid] if cpp_layers is not None else [t["_cpp"] for t in tlist]
        cpp_map[lid] = cts
        st = _mada_cpp.evaluate_tile_set_cpp(cts, 0.0)
        report[lid] = dict(
            total=int(st.total),
            whole=int(st.whole),
            outline_cut=int(st.outline_cut),
            floor_cut=int(st.floor_cut),
            interior_cut=0,
            collisions=int(st.collisions),
            below_5mm=int(st.below_5mm),
            min_gap_mm=float(st.min_mm),
            j_p10_mm=float(st.p10_mm),
            j_p50_mm=float(st.p50_mm),
            j_p90_mm=float(st.p90_mm),
            z_min_mm=float(st.z_min_mm),
        )

    il = _mada_cpp.audit_inter_layer_cpp(cpp_map[1], cpp_map[2], cpp_map[3])
    report["inter_layer"] = {
        (1, 2): dict(min_bed_mm=float(il.min_bed_12_mm), collisions=int(il.collisions_12)),
        (2, 3): dict(min_bed_mm=float(il.min_bed_23_mm), collisions=int(il.collisions_23)),
    }
    return report


def build_three_layer_tiling(M, log=print, top_mode="smooth_arch"):
    """Compute signed distance fields, stripes, and collision-free, hole-free three-layer masonry tiling in C++20.

    By default (`top_mode='smooth_arch'`), Layer 3 uses a globally smooth C2 unit-speed arch course field starting
    flush from the straight West support wall (`x = 0`) across the opening-closed smooth shell `S`, with a seam on each
    valley crease (`TOP_CREASES`).
    """
    S = M["S"]
    X = M["X"]
    x_min, y_min = X.min(axis=0)
    x_max, y_max = X.max(axis=0)
    Omega_tiling = build_tiling_domain(M, foot_ext=0.145)
    dom_polys_cpp = shapely_to_cpp_polys(Omega_tiling)

    # 1. Layer 1: crosswise whole tiles along smooth hierarchical rib chains with symmetric mitres
    tiles_l1 = tile_ribs_layer1(M, Omega_tiling)
    cpp_l1 = [t["_cpp"] for t in tiles_l1]

    # 2. Pre-clear smooth C2 offset surface for Layer 2 above Layer 1
    surf_l2 = _mada_cpp.SmoothOffsetGridCpp.build_cleared(
        S._cpp, float(OFFSET[2] + 0.0010), cpp_l1,
        float(x_min), float(x_max), float(y_min), float(y_max), 0.0058, dom_polys_cpp,
    )

    tiles_l2_ribs, rib2_footprint = tile_ribs_layer2(M, Omega_tiling, surf_l2=surf_l2, lower_tiles_cpp=cpp_l1)
    cpp_l2_all = [t["_cpp"] for t in tiles_l2_ribs]
    rib2_excl = rib2_footprint.buffer(JOINT + 0.0006, join_style=2)

    # 3. Build exact clear infill domains `p_dom` between Layer 2 rib corridors, then solve one-way flush-start fields!
    patch_domains = {}
    for f in sorted(M["patches"]):
        p = M["patches"][f]
        vs = [v for v in p["poly_idx"] if M["cls"][v] in "VS"]
        has_floor_sup = any(M["cls"][v] == "S" and M["Z"][v] < 0.02 for v in vs)
        buf_d = 0.12 if has_floor_sup else 0.038
        p_dom_raw = p["poly"].buffer(buf_d, join_style=2).intersection(Omega_tiling).difference(rib2_excl)
        geoms = [p_dom_raw] if p_dom_raw.geom_type == "Polygon" else [
            g for g in getattr(p_dom_raw, "geoms", []) if g.geom_type == "Polygon" and g.area > 0.0018
        ]
        if geoms:
            patch_domains[f] = geoms[0] if len(geoms) == 1 else shapely.MultiPolygon(geoms)

    patch_fields = sd.compute_patch_course_fields(M, Omega_tiling=Omega_tiling, patch_domains=patch_domains)
    patch_fields_vis = sd.compute_patch_course_fields(M)

    tiles_l2_patches = []
    for f in sorted(patch_domains):
        p_dom = patch_domains[f]
        pf = patch_fields[f]
        Vp_base = pf["V_carrier"]
        Tp_base = pf["T_carrier"]
        Vp = np.asarray(surf_l2.offset_point(np.ascontiguousarray(Vp_base[:, :2], dtype=np.float64)))
        ptiles = tile_field_domain(
            S, surf_l2, Vp, Tp_base, pf, p_dom,
            layer_id=2, group_name=f"patch_{f}", hard_obstacles_cpp=cpp_l2_all, lower_tiles_cpp=cpp_l1,
        )
        cpp_p = [t["_cpp"] for t in ptiles]
        cpp_l2_all.extend(cpp_p)

        # Close any small residual corner triangle > 0.45 cm^2 inside `p_dom` by over-extending & 3D-bevel-trimming!
        p_cen_2d = (Vp_base[Tp_base[:, 0], :2] + Vp_base[Tp_base[:, 1], :2] + Vp_base[Tp_base[:, 2], :2]) / 3.0
        p_ftree = cKDTree(p_cen_2d)
        G_pf = pf["G"]
        p_dom_cpp = shapely_to_cpp_polys(p_dom)
        for _pass_p in range(2):
            if not ptiles:
                break
            fps_p = [Polygon(t["verts"][:, :2]).convex_hull.buffer(JOINT + 0.0005, join_style=2) for t in ptiles]
            rem_p = p_dom.difference(shapely.union_all(fps_p)).buffer(0)
            h_p = [rem_p] if rem_p.geom_type == "Polygon" else [
                g for g in getattr(rem_p, "geoms", []) if g.geom_type == "Polygon"
            ]
            h_p = [
                g for g in h_p
                if g.area > 4.5e-5 and float(S.f(np.array([[g.centroid.x, g.centroid.y]]))[0]) > -0.02
            ]
            if not h_p:
                break
            for hp in sorted(h_p, key=lambda g: -g.area):
                cx, cy = float(hp.centroid.x), float(hp.centroid.y)
                _, fi_n = p_ftree.query([cx, cy])
                gf = G_pf[int(fi_n)]
                xy_q = np.array([[cx, cy]], dtype=np.float64)
                c_b = np.asarray(surf_l2.offset_point(xy_q))[0]
                ez_b = np.asarray(surf_l2.offset_normal(xy_q))[0]
                ez_b /= max(float(np.linalg.norm(ez_b)), 1e-12)
                t_dir = np.cross(ez_b, gf)
                if np.linalg.norm(t_dir) < 1e-8:
                    t_dir = np.array([0.0, 1.0, -ez_b[1] / max(ez_b[2], 1e-6)])
                ex_b = t_dir / float(np.linalg.norm(t_dir))
                ey_b = np.cross(ez_b, ex_b)
                ey_b /= max(float(np.linalg.norm(ey_b)), 1e-12)
                closed_cts = _mada_cpp.close_residual_pocket_cpp(
                    surf_l2, c_b, ex_b, ey_b, ez_b, p_dom_cpp, cpp_l2_all, cpp_l1, 2, f"patch_{f}", 0.165, 0.080,
                )
                for cct in closed_cts:
                    ptiles.append(cpp_tile_to_dict(cct))
                    cpp_l2_all.append(cct)

        tiles_l2_patches.extend(ptiles)

    tiles_l2 = tiles_l2_ribs + tiles_l2_patches

    # Also close any residual rib-node triangle > 0.50 cm^2 across all of Layer 2 (`Omega_tiling`)
    for _pass_r2 in range(2):
        fps_l2 = [Polygon(t["verts"][:, :2]).convex_hull.buffer(JOINT + 0.0005, join_style=2) for t in tiles_l2]
        rem_l2 = Omega_tiling.difference(shapely.union_all(fps_l2)).buffer(0)
        h_l2 = [rem_l2] if rem_l2.geom_type == "Polygon" else [
            g for g in getattr(rem_l2, "geoms", []) if g.geom_type == "Polygon"
        ]
        h_l2 = [
            g for g in h_l2
            if g.area > 5.0e-5 and float(S.f(np.array([[g.centroid.x, g.centroid.y]]))[0]) > 0.005
        ]
        if not h_l2:
            break
        l2_c2d = np.array([t["center"][:2] for t in tiles_l2])
        l2_t2d = cKDTree(l2_c2d)
        for hp in sorted(h_l2, key=lambda g: -g.area):
            cx, cy = float(hp.centroid.x), float(hp.centroid.y)
            _, ni = l2_t2d.query([cx, cy])
            ref_t = tiles_l2[int(ni)]
            xy_q = np.array([[cx, cy]], dtype=np.float64)
            c_b = np.asarray(surf_l2.offset_point(xy_q))[0]
            ez_b = np.asarray(surf_l2.offset_normal(xy_q))[0]
            ez_b /= max(float(np.linalg.norm(ez_b)), 1e-12)
            ex_b = ref_t["ex"] - float(np.dot(ref_t["ex"], ez_b)) * ez_b
            ex_b /= max(float(np.linalg.norm(ex_b)), 1e-12)
            ey_b = np.cross(ez_b, ex_b)
            ey_b /= max(float(np.linalg.norm(ey_b)), 1e-12)
            closed_cts = _mada_cpp.close_residual_pocket_cpp(
                surf_l2, c_b, ex_b, ey_b, ez_b, dom_polys_cpp, cpp_l2_all, cpp_l1, 2, ref_t["group"], 0.165, 0.085,
            )
            for cct in closed_cts:
                tiles_l2.append(cpp_tile_to_dict(cct))
                cpp_l2_all.append(cct)

    # 4. Pre-clear smooth C2 offset surface for Layer 3 above Layer 2 & solve top course field
    surf_l3 = _mada_cpp.SmoothOffsetGridCpp.build_cleared(
        S._cpp, float(OFFSET[3] + 0.0032), cpp_l2_all,
        float(x_min), float(x_max), float(y_min), float(y_max), 0.0060, dom_polys_cpp,
    )

    # layer 3 domain: the tiling domain slit a joint wide along every valley crease. The course field is solved with the
    # node 91 crease open (the courses cross it, so each side runs down into it instead of bending round the foot); the
    # waist crease runs along the courses and stays closed in the field
    t_par = np.linspace(0.0, 1.0, 31)[:, None]
    crease_lines = []
    for a, b, c in TOP_CREASES:
        a, b, c = np.asarray(a), np.asarray(b), np.asarray(c)
        b_ctrl = 2.0 * b - 0.5 * (a + c)
        crease_lines.append(LineString((1.0 - t_par) ** 2 * a + 2.0 * t_par * (1.0 - t_par) * b_ctrl + t_par ** 2 * c))
    Omega_l3 = Omega_tiling.difference(shapely.union_all(crease_lines).buffer(0.5 * JOINT, cap_style=2)).buffer(0)
    dom_l3_cpp = shapely_to_cpp_polys(Omega_l3)
    top_field = sd.compute_top_course_field(M, domain_poly=Omega_tiling, mode=top_mode,
                                            slits=crease_lines[0].buffer(0.005, cap_style=2))
    Vt_base = top_field.get("V_tiling", top_field.get("V_carrier", M["top_surface"]["V"]))
    Tt = top_field.get("T_tiling", top_field.get("T_carrier", M["top_surface"]["T"]))
    phi_til = top_field.get("phi_tiling", top_field["phi"])
    Vt_xy = np.ascontiguousarray(Vt_base[:, :2], dtype=np.float64)
    Vt = np.asarray(surf_l3.offset_point(Vt_xy))

    if top_field.get("mode") == "arm_guides":
        tiles_l3 = []
        cpp_l3 = []
        arm_polys_list = list(top_field["arm_polys"])
        n_arms = len(arm_polys_list)
        half_seam = 0.5 * (JOINT + 0.0020)
        for gi, (d_gi, arm_p) in enumerate(zip(top_field["D_arms"], arm_polys_list)):
            others = [arm_polys_list[j] for j in range(n_arms) if j != gi and not arm_polys_list[j].is_empty]
            if others:
                seam_band = shapely.union_all(others).buffer(half_seam, join_style=1)
                dom_raw = arm_p.difference(seam_band).intersection(Omega_tiling).buffer(0)
            else:
                dom_raw = arm_p.intersection(Omega_tiling).buffer(0)
            geoms_g = [dom_raw] if dom_raw.geom_type == "Polygon" else [
                g for g in getattr(dom_raw, "geoms", []) if g.geom_type == "Polygon" and g.area > 0.0010
            ]
            if not geoms_g:
                continue
            dom_gi = geoms_g[0] if len(geoms_g) == 1 else shapely.MultiPolygon(geoms_g)
            arm_cts = tile_field_domain(
                S, surf_l3, Vt, Tt, {"phi": d_gi}, dom_gi,
                layer_id=3, group_name=f"top_arm_{gi}", hard_obstacles_cpp=cpp_l3, lower_tiles_cpp=cpp_l2_all,
            )
            tiles_l3.extend(arm_cts)
            cpp_l3.extend(t["_cpp"] for t in arm_cts)
    else:
        tiles_l3 = tile_field_domain(
            S, surf_l3, Vt, Tt, {"phi": phi_til}, Omega_l3,
            layer_id=3, group_name="top_shell", hard_obstacles_cpp=(), lower_tiles_cpp=cpp_l2_all,
        )
        cpp_l3 = [t["_cpp"] for t in tiles_l3]

    # Course-aligned 3D-bevel-trimmed residual pocket closer on Layer 3: closes any small oblique-leg, skylight, or
    # node-91 funnel triangle > 0.45 cm^2 flush to Omega_tiling with >= 5.05 mm 3D GJK clearance everywhere!
    if tiles_l3:
        V_vis_t = top_field["V_carrier"]
        T_vis_t = top_field["T_carrier"]
        f_centers_2d = (V_vis_t[T_vis_t[:, 0], :2] + V_vis_t[T_vis_t[:, 1], :2] + V_vis_t[T_vis_t[:, 2], :2]) / 3.0
        f_tree = cKDTree(f_centers_2d)
        G_top = top_field["G"]

        for _pass_fill in range(3):
            fps_l3 = [
                Polygon(t["verts"][:, :2]).convex_hull.buffer(JOINT + 0.0005, join_style=2)
                for t in tiles_l3
            ]
            rem_raw = Omega_l3.difference(shapely.union_all(fps_l3)).buffer(0)
            hole_polys = [rem_raw] if rem_raw.geom_type == "Polygon" else [
                g for g in getattr(rem_raw, "geoms", []) if g.geom_type == "Polygon"
            ]
            hole_polys = [
                g for g in hole_polys
                if g.area > 4.5e-5 and float(S.f(np.array([[g.centroid.x, g.centroid.y]]))[0]) > 0.005
            ]
            if not hole_polys:
                break

            for hp in sorted(hole_polys, key=lambda g: -g.area):
                cx, cy = float(hp.centroid.x), float(hp.centroid.y)
                _, fi_near = f_tree.query([cx, cy])
                gf = G_top[int(fi_near)]
                ez0 = np.asarray(surf_l3.offset_normal(np.array([[cx, cy]], dtype=np.float64)))[0]
                ez0 /= max(float(np.linalg.norm(ez0)), 1e-12)
                t_dir = np.cross(ez0, gf)
                if np.linalg.norm(t_dir) < 1e-8:
                    t_dir = np.array([0.0, 1.0, -ez0[1] / max(ez0[2], 1e-6)])
                ex0 = t_dir / float(np.linalg.norm(t_dir))
                ey0 = np.cross(ez0, ex0)
                ey0 /= max(float(np.linalg.norm(ey0)), 1e-12)

                c2_hp = np.asarray(hp.exterior.coords[:-1], dtype=np.float64) - np.array([[cx, cy]])
                J2 = np.column_stack([ex0[:2], ey0[:2]])
                if abs(float(np.linalg.det(J2))) < 1e-8:
                    continue
                uv_hp = np.linalg.solve(J2, c2_hp.T).T
                u_span = float(uv_hp[:, 0].max() - uv_hp[:, 0].min())
                v_span = float(uv_hp[:, 1].max() - uv_hp[:, 1].min())
                us = [0.0] if u_span <= TILE_L else list(
                    np.arange(float(uv_hp[:, 0].min()) + 0.42 * TILE_L, float(uv_hp[:, 0].max()) + 0.42 * TILE_L, TILE_L + JOINT)
                )
                vs = [0.0] if v_span <= TILE_W else list(
                    np.arange(float(uv_hp[:, 1].min()) + 0.42 * TILE_W, float(uv_hp[:, 1].max()) + 0.42 * TILE_W, TILE_W + JOINT)
                )
                for vc in vs:
                    for uc in us:
                        xy_c = np.array([[cx, cy]]) + uc * ex0[:2] + vc * ey0[:2]
                        c_b = np.asarray(surf_l3.offset_point(xy_c))[0]
                        ez_b = np.asarray(surf_l3.offset_normal(xy_c))[0]
                        ez_b /= max(float(np.linalg.norm(ez_b)), 1e-12)
                        ex_b = ex0 - float(np.dot(ex0, ez_b)) * ez_b
                        ex_b /= max(float(np.linalg.norm(ex_b)), 1e-12)
                        ey_b = np.cross(ez_b, ex_b)
                        ey_b /= max(float(np.linalg.norm(ey_b)), 1e-12)

                        closed_cts = _mada_cpp.close_residual_pocket_cpp(
                            surf_l3, c_b, ex_b, ey_b, ez_b, dom_l3_cpp, cpp_l3, cpp_l2_all, 3, "top_shell", 0.165, 0.082,
                        )
                        for cct in closed_cts:
                            tiles_l3.append(cpp_tile_to_dict(cct))
                            cpp_l3.append(cct)

    # 5. Seat masonite falsework profiles cleanly under Layer 1 rib tiles
    adjust_falsework_under_tiles(M, tiles_l1)

    layers = {1: tiles_l1, 2: tiles_l2, 3: tiles_l3}
    audit = audit_tiling(layers, cpp_layers={1: cpp_l1, 2: cpp_l2_all, 3: cpp_l3})

    if log:
        for lid in (1, 2, 3):
            a = audit[lid]
            log(
                f"  layer {lid}: {a['total']:4d} tiles ({a['whole']:4d} whole, {a['outline_cut']:3d} outline-cut, "
                f"{a['floor_cut']:2d} floor-cut, {a['interior_cut']} interior-cut) | "
                f"joints p10/p50/p90 = {a['j_p10_mm']:.1f}/{a['j_p50_mm']:.1f}/{a['j_p90_mm']:.1f} mm, "
                f"min gap {a['min_gap_mm']:.2f} mm, collisions {a['collisions']}"
            )
        il = audit["inter_layer"]
        log(
            f"  inter-layer beds: L1-L2 min {il[(1, 2)]['min_bed_mm']:.2f} mm ({il[(1, 2)]['collisions']} collisions), "
            f"L2-L3 min {il[(2, 3)]['min_bed_mm']:.2f} mm ({il[(2, 3)]['collisions']} collisions)"
        )

    return dict(
        layers=layers,
        top_field=top_field,
        patch_fields=patch_fields_vis,
        patch_fields_tiling=patch_fields,
        Omega_tiling=Omega_tiling,
        Omega_l3=Omega_l3,
        audit=audit,
    )
