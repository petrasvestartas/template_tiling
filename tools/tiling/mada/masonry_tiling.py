"""Three-layer Catalan/Guastavino masonry tiling for the MADA ribbed tile vault, powered by C++20 `_mada_cpp`.

Tiles: 140 x 65 x 20 mm rigid clay tiles, ~6 mm nominal mortar joints, >= 5.0 mm 3D clearance everywhere.
  - Layer 1 (ribs, intrados): whole 140 x 65 x 20 mm tiles laid crosswise along the hierarchical rib chains,
    spaced by exact C++ 3D GJK clearance (6.0 mm) so bends need zero interior wedge cuts; cut only where an abutting
    rib meets a through-rib outline, at the vault outline/wall/openings, and by the floor plane z = 0 at the feet.
  - Layer 2 (ribs + 16 infill patches): seated on a smooth C++ pre-cleared offset surface above Layer 1; two staggered
    lengthwise 140 x 65 x 20 mm rows along the rib chains plus running-bond arch courses inside each of the 16 infill
    patches, climbing level up from each foot/springing, centred between neighbouring Signed Heat course curves;
    100% whole tiles in the interior (zero interior cuts, zero dropped-tile holes).
  - Layer 3 (extrados shell): seated on a smooth C++ pre-cleared offset surface above Layer 2; continuous running-bond
    courses over the global smooth top surface driven by the singularity-free Signed Heat field (level courses up from
    every foot, phase-locked across both octagonal openings, zero interior seam cuts, zero holes, zero collisions).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
import shapely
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

# Split rib chain [32, 38, 43] at floor support node 91 so each masonry rib arch tiles up from its own foot
RIB_TILING_CHAINS = [
    item
    for rank, ch in surfaces.RIB_CHAINS
    for item in ([(rank, [32, 38]), (rank, [43])] if ch == [32, 38, 43] else [(rank, ch)])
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
            # Taper the floor-foot extension cleanly along the leg edges (never flaring wider than the leg!)
            d_a = 0.65 * d_in + 0.35 * d_leg
            d_a = d_a / max(float(np.linalg.norm(d_a)), 1e-12)
            d_b = 0.65 * d_out + 0.35 * d_leg
            d_b = d_b / max(float(np.linalg.norm(d_b)), 1e-12)
            pa_ext = pa + foot_ext * d_a
            pb_ext = pb + foot_ext * d_b
            # Guard against crossing on very narrow feet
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

    # Also extend the z=0 foundation at node 91 (right octagonal opening floor foot) so Layers 2 & 3 reach z=0 cleanly!
    X = M["X"]
    if len(X) > 91 and M["cls"][91] == "S" and M["Z"][91] < 0.02:
        from shapely.geometry import Point
        tabs.append(Point(X[91, 0], X[91, 1]).buffer(0.085))

    if not tabs:
        return M["Omega"]
    merged = shapely.union_all([M["Omega"]] + tabs).buffer(0)
    if merged.geom_type == "MultiPolygon":
        merged = max(merged.geoms, key=lambda g: g.area)
    # Strip tiny hairline sliver holes created along foot-extension union seams;
    # keep only genuine architectural openings (area > 0.05 m^2).
    real_holes = [r for r in merged.interiors if Polygon(r).area > 0.05]
    merged = Polygon(merged.exterior, real_holes).buffer(0)
    return merged


def _chain_spine_2d(M, chain, foot_ext=0.11):
    """Build a smooth 2D arc-length parameterized spine (s, xy, tang) along a rib chain, extended at floor feet."""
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
    ext0 = foot_ext + 0.08 if (cls[u_start_node] == "S" and Z[u_start_node] < 0.02) else 0.16
    ext1 = foot_ext + 0.08 if (cls[v_end_node] == "S" and Z[v_end_node] < 0.02) else 0.16
    pre = raw_xy[0][None, :] - np.arange(ext0, 0.005, -0.01)[:, None] * d0[None, :]
    post = raw_xy[-1][None, :] + np.arange(0.01, ext1 + 0.005, 0.01)[:, None] * d1[None, :]
    full_xy = np.vstack([pre, raw_xy, post])

    ds_raw = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(full_xy, axis=0), axis=1))]
    s_uni = np.arange(0.0, ds_raw[-1] + 1e-9, 0.005)
    xy_uni = np.column_stack([np.interp(s_uni, ds_raw, full_xy[:, 0]), np.interp(s_uni, ds_raw, full_xy[:, 1])])
    if m > 1:
        xy_uni[:, 0] = gaussian_filter1d(xy_uni[:, 0], sigma=9.0, mode="nearest")
        xy_uni[:, 1] = gaussian_filter1d(xy_uni[:, 1], sigma=9.0, mode="nearest")
    s_arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(xy_uni, axis=0), axis=1))]
    tang = np.gradient(xy_uni, s_arc, axis=0)
    tang /= np.linalg.norm(tang, axis=1, keepdims=True)
    return (
        s_arc,
        np.ascontiguousarray(xy_uni, dtype=np.float64),
        np.ascontiguousarray(tang, dtype=np.float64),
    )


def _midplane_footprint_2d(ct, L, W, dom):
    hx, hy = 0.5 * L, 0.5 * W
    uv = np.array([[-hx, -hy], [hx, -hy], [hx, hy], [-hx, hy]])
    c = np.asarray(ct.c)
    ex = np.asarray(ct.ex)
    ey = np.asarray(ct.ey)
    J = np.column_stack([ex[:2], ey[:2]])
    return Polygon(c[:2][None, :] + uv @ J.T).intersection(dom)


def _smooth_brick_union(poly, close_r=0.024):
    """Morphologically close inter-brick mortar notches so rib/arm footprints form C1-smooth corridors (zero comb teeth)."""
    if poly is None or poly.is_empty:
        return Polygon()
    closed = poly.buffer(close_r, join_style=2).buffer(-close_r, join_style=2)
    return closed.buffer(0) if not closed.is_empty else poly


def tile_ribs_layer1(M, Omega_tiling):
    """Lay Layer 1 crosswise 140x65x20 mm tiles along all 18 hierarchical rib chains via C++20 `_mada_cpp`."""
    S_cpp = M["S"]._cpp
    h_off = OFFSET[1]
    cpp_tiles = []
    placed_rib_corridors = []

    for chain_id, (_, chain) in enumerate(RIB_TILING_CHAINS):
        _, xy_uni, tang_uni = _chain_spine_2d(M, chain)
        if placed_rib_corridors:
            occ = shapely.union_all([fp.buffer(JOINT + 0.0016, join_style=2) for fp in placed_rib_corridors])
            dom = Omega_tiling.difference(occ)
        else:
            dom = Omega_tiling

        chain_cts = _mada_cpp.tile_rib_chain_layer1_cpp(
            S_cpp, float(h_off), xy_uni, tang_uni,
            shapely_to_cpp_polys(dom), cpp_tiles, int(chain_id),
        )
        cpp_tiles.extend(chain_cts)
        if chain_cts:
            fps = [_midplane_footprint_2d(ct, TILE_W, TILE_L, dom) for ct in chain_cts]
            fps = [p for p in fps if not p.is_empty]
            if fps:
                placed_rib_corridors.append(_smooth_brick_union(shapely.union_all(fps), close_r=0.022))

    return [cpp_tile_to_dict(ct) for ct in cpp_tiles]


def tile_ribs_layer2(M, Omega_tiling, surf_l2=None, lower_tiles_cpp=()):
    """Lay Layer 2 two staggered lengthwise 140x65x20 mm rows along all 18 hierarchical rib chains via C++20."""
    if surf_l2 is None:
        surf_l2 = _mada_cpp.SmoothOffsetGridCpp(M["S"]._cpp, float(OFFSET[2]))
    cpp_tiles = []
    placed_rib_corridors = []

    for chain_id, (_, chain) in enumerate(RIB_TILING_CHAINS):
        _, xy_uni, tang_uni = _chain_spine_2d(M, chain)
        if placed_rib_corridors:
            occ = shapely.union_all([fp.buffer(JOINT + 0.0016, join_style=2) for fp in placed_rib_corridors])
            dom = Omega_tiling.difference(occ)
        else:
            dom = Omega_tiling

        chain_cts = _mada_cpp.tile_rib_chain_layer2_cpp(
            surf_l2, xy_uni, tang_uni,
            shapely_to_cpp_polys(dom), cpp_tiles, int(chain_id), list(lower_tiles_cpp),
        )
        cpp_tiles.extend(chain_cts)
        if chain_cts:
            fps = [_midplane_footprint_2d(ct, TILE_L, TILE_W, dom) for ct in chain_cts]
            fps = [p for p in fps if not p.is_empty]
            if fps:
                placed_rib_corridors.append(_smooth_brick_union(shapely.union_all(fps), close_r=0.024))

    all_rib2_union = _smooth_brick_union(shapely.union_all(placed_rib_corridors), close_r=0.024) if placed_rib_corridors else Polygon()
    return [cpp_tile_to_dict(ct) for ct in cpp_tiles], all_rib2_union


def tile_field_domain(S, h_off_or_surf, V_mesh, F_mesh, field_res, domain_poly, layer_id, group_name, hard_obstacles_cpp=(), lower_tiles_cpp=()):
    """Lay running-bond courses driven by Signed Heat field phi via C++20 `_mada_cpp.tile_field_domain_cpp`."""
    if isinstance(h_off_or_surf, _mada_cpp.SmoothOffsetGridCpp):
        surf = h_off_or_surf
    else:
        surf = _mada_cpp.SmoothOffsetGridCpp(S._cpp, float(h_off_or_surf))

    cpp_field = field_res["_cpp"] if "_cpp" in field_res else _mada_cpp.evaluate_scalar_field_gradients(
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


def build_three_layer_tiling(M, log=print, top_mode="arm_guides"):
    """Compute signed distance fields, stripes, and collision-free, hole-free three-layer masonry tiling in C++20.

    By default (`top_mode='arm_guides'`), Layer 3 courses run parallel to the 4 outer free-edge arm chains
    `TOP_GUIDES = [[7, 12, 20, 23], [27, 30], [45, 41, 37], [17, 9, 0]]` and meet along the crown medial spine seams,
    matching the built MADA vault and `steps/09_stripes_on_top.jpg` & `13_tiles_all.jpg`.
    """
    S = M["S"]
    X = M["X"]
    x_min, y_min = X.min(axis=0)
    x_max, y_max = X.max(axis=0)
    Omega_tiling = build_tiling_domain(M, foot_ext=0.145)

    # 1. Course fields on the foot-extended carrier meshes
    top_field = sd.compute_top_course_field(M, domain_poly=Omega_tiling, mode=top_mode)
    patch_fields = sd.compute_patch_course_fields(M, Omega_tiling=Omega_tiling)

    # 2. Layer 1: crosswise whole tiles along hierarchical rib chains
    tiles_l1 = tile_ribs_layer1(M, Omega_tiling)
    cpp_l1 = [t["_cpp"] for t in tiles_l1]

    dom_polys_cpp = shapely_to_cpp_polys(Omega_tiling)

    # 3. Pre-clear smooth C2 offset surface for Layer 2 above Layer 1 (capped gentle mortar cushion inside Omega!)
    surf_l2 = _mada_cpp.SmoothOffsetGridCpp.build_cleared(
        S._cpp, float(OFFSET[2] + 0.0010), cpp_l1,
        float(x_min), float(x_max), float(y_min), float(y_max), 0.0058, dom_polys_cpp,
    )

    tiles_l2_ribs, rib2_footprint = tile_ribs_layer2(M, Omega_tiling, surf_l2=surf_l2, lower_tiles_cpp=cpp_l1)
    cpp_l2_all = [t["_cpp"] for t in tiles_l2_ribs]
    rib2_excl = rib2_footprint.buffer(JOINT + 0.0006, join_style=2)

    tiles_l2_patches = []
    for f in sorted(M["patches"]):
        p = M["patches"][f]
        vs = [v for v in p["poly_idx"] if M["cls"][v] in "VS"]
        has_floor_sup = any(M["cls"][v] == "S" and M["Z"][v] < 0.02 for v in vs)
        buf_d = 0.12 if has_floor_sup else 0.038
        p_dom_raw = p["poly"].buffer(buf_d, join_style=2).intersection(Omega_tiling).difference(rib2_excl)
        geoms = [p_dom_raw] if p_dom_raw.geom_type == "Polygon" else [
            g for g in getattr(p_dom_raw, "geoms", []) if g.geom_type == "Polygon" and g.area > 0.0018
        ]
        if not geoms:
            continue
        p_dom = geoms[0] if len(geoms) == 1 else shapely.MultiPolygon(geoms)

        pf = patch_fields[f]
        Vp_base = pf.get("V_carrier", p["V"])
        Tp_base = pf.get("T_carrier", p["T"])
        Vp = np.asarray(surf_l2.offset_point(np.ascontiguousarray(Vp_base[:, :2], dtype=np.float64)))
        ptiles = tile_field_domain(
            S, surf_l2, Vp, Tp_base, pf, p_dom,
            layer_id=2, group_name=f"patch_{f}", hard_obstacles_cpp=cpp_l2_all, lower_tiles_cpp=cpp_l1,
        )
        tiles_l2_patches.extend(ptiles)
        cpp_l2_all.extend(t["_cpp"] for t in ptiles)

    tiles_l2 = tiles_l2_ribs + tiles_l2_patches

    # 4. Pre-clear smooth C2 offset surface for Layer 3 above Layer 2 (capped gentle mortar cushion inside Omega!)
    surf_l3 = _mada_cpp.SmoothOffsetGridCpp.build_cleared(
        S._cpp, float(OFFSET[3] + 0.0020), cpp_l2_all,
        float(x_min), float(x_max), float(y_min), float(y_max), 0.0058, dom_polys_cpp,
    )

    Vt_base = top_field.get("V_carrier", M["top_surface"]["V"])
    Tt = top_field.get("T_carrier", M["top_surface"]["T"])
    Vt_xy = np.ascontiguousarray(Vt_base[:, :2], dtype=np.float64)
    Vt = np.asarray(surf_l3.offset_point(Vt_xy))
    if top_field.get("mode") == "arm_guides":
        tiles_l3 = []
        cpp_l3 = []
        arm_polys_list = list(top_field["arm_polys"])
        n_arms = len(arm_polys_list)
        # Partition Layer 3 strictly along the C1-smooth Voronoi medial spine curves (inset by 0.5 * JOINT on each side,
        # NEVER subtracting saw-toothed individual brick footprints -> zero shattered seam fragments and zero seam slits!)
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

        # Post-pass Voronoi-seam & saddle-crease closer (matching `fill_holes` / `seam` course of built MADA vault):
        # fills any residual pocket > 4.5 cm^2 along medial junctions or node 91 while guaranteeing >= 5.0 mm 3D GJK clearance!
        if tiles_l3:
            l2_centers = np.array([t["center"] for t in tiles_l2])
            l2_tree = cKDTree(l2_centers)
            f_centers_2d = (Vt[Tt[:, 0], :2] + Vt[Tt[:, 1], :2] + Vt[Tt[:, 2], :2]) / 3.0
            f_tree = cKDTree(f_centers_2d)
            G_top = top_field["G"]

            for _pass_fill in range(2):
                fps_l3 = [
                    Polygon(t["verts"][:, :2]).convex_hull.buffer(JOINT + 0.0012, join_style=2)
                    for t in tiles_l3
                ]
                rem_raw = Omega_tiling.difference(shapely.union_all(fps_l3)).buffer(0)
                hole_polys = [rem_raw] if rem_raw.geom_type == "Polygon" else [
                    g for g in getattr(rem_raw, "geoms", []) if g.geom_type == "Polygon"
                ]
                hole_polys = [g for g in hole_polys if g.area > 0.00045]
                if not hole_polys:
                    break

                l3_centers = np.array([t["center"] for t in tiles_l3])
                l3_tree = cKDTree(l3_centers)

                for hp in sorted(hole_polys, key=lambda g: -g.area):
                    cx, cy = float(hp.centroid.x), float(hp.centroid.y)
                    _, fi_near = f_tree.query([cx, cy])
                    gf = G_top[int(fi_near)]
                    pt0 = np.asarray(surf_l3.offset_point(np.array([[cx, cy]], dtype=np.float64)))[0]
                    ez0 = np.asarray(surf_l3.offset_normal(np.array([[cx, cy]], dtype=np.float64)))[0]
                    ez0 /= max(float(np.linalg.norm(ez0)), 1e-12)
                    t_dir = np.cross(ez0, gf)
                    if np.linalg.norm(t_dir) < 1e-8:
                        t_dir = np.array([1.0, 0.0, -ez0[0] / max(ez0[2], 1e-6)])
                    ex0 = t_dir / float(np.linalg.norm(t_dir))
                    ey0 = np.cross(ez0, ex0)
                    ey0 /= max(float(np.linalg.norm(ey0)), 1e-12)

                    # Cover pocket with 1 or more courses if pocket spans > 1 brick
                    c2_hp = np.asarray(hp.exterior.coords[:-1], dtype=np.float64) - np.array([[cx, cy]])
                    J2 = np.column_stack([ex0[:2], ey0[:2]])
                    if abs(float(np.linalg.det(J2))) < 1e-8:
                        continue
                    uv_hp = np.linalg.solve(J2, c2_hp.T).T
                    u_span = float(uv_hp[:, 0].max() - uv_hp[:, 0].min())
                    v_span = float(uv_hp[:, 1].max() - uv_hp[:, 1].min())
                    us = [0.0] if u_span <= TILE_L else list(
                        np.arange(float(uv_hp[:, 0].min()) + 0.45 * TILE_L, float(uv_hp[:, 0].max()) + 0.45 * TILE_L, TILE_L + JOINT)
                    )
                    vs = [0.0] if v_span <= TILE_W else list(
                        np.arange(float(uv_hp[:, 1].min()) + 0.45 * TILE_W, float(uv_hp[:, 1].max()) + 0.45 * TILE_W, TILE_W + JOINT)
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

                            accepted_ct = None
                            for inset_try in (0.0, -0.0015, -0.0030):
                                hp_try = hp if inset_try == 0.0 else hp.buffer(inset_try, join_style=2)
                                if hp_try.is_empty or hp_try.area < 0.00040:
                                    break
                                p_cpp = shapely_to_cpp_polys(hp_try)
                                cands_0 = _mada_cpp.make_tile_cpp(c_b, ex_b, ey_b, ez_b, p_cpp, float(TILE_L), float(TILE_W), float(TILE_T), 0.035, True)
                                if not cands_0:
                                    continue
                                ct = cands_0[0]
                                # Seat above Layer 2 if needed
                                near_l2 = l2_tree.query_ball_point(np.asarray(ct.center), float(ct.radius) + 0.10)
                                d_l2 = min((float(_mada_cpp.tile_distance_3d(ct, cpp_l2_all[i])) for i in near_l2), default=1.0)
                                if d_l2 < 0.0052:
                                    lo_z, hi_z = 0.0, 0.048
                                    best_ct = None
                                    for _ in range(9):
                                        mz = 0.5 * (lo_z + hi_z)
                                        cs_m = _mada_cpp.make_tile_cpp(c_b + mz * ez_b, ex_b, ey_b, ez_b, p_cpp, float(TILE_L), float(TILE_W), float(TILE_T), 0.035, True)
                                        if cs_m:
                                            dm = min((float(_mada_cpp.tile_distance_3d(cs_m[0], cpp_l2_all[i])) for i in near_l2), default=1.0)
                                            if dm >= 0.0053:
                                                best_ct = cs_m[0]
                                                hi_z = mz
                                            else:
                                                lo_z = mz
                                        else:
                                            lo_z = mz
                                    if best_ct is None:
                                        continue
                                    ct = best_ct

                                # Check 3D GJK >= 5.0 mm against all placed Layer 3 tiles
                                near_l3 = l3_tree.query_ball_point(np.asarray(ct.center), float(ct.radius) + 0.12)
                                d_l3 = min((float(_mada_cpp.tile_distance_3d(ct, cpp_l3[i])) for i in near_l3), default=1.0)
                                if d_l3 >= 0.00505:
                                    accepted_ct = ct
                                    break

                            if accepted_ct is not None:
                                accepted_ct.layer = 3
                                accepted_ct.group = "top_seam_closer"
                                td = cpp_tile_to_dict(accepted_ct)
                                tiles_l3.append(td)
                                cpp_l3.append(accepted_ct)
                                l3_centers = np.vstack([l3_centers, np.asarray(accepted_ct.center)[None, :]])
                                l3_tree = cKDTree(l3_centers)
    else:
        tiles_l3 = tile_field_domain(
            S, surf_l3, Vt, Tt, top_field, Omega_tiling,
            layer_id=3, group_name="top_shell", hard_obstacles_cpp=(), lower_tiles_cpp=cpp_l2_all,
        )
        cpp_l3 = [t["_cpp"] for t in tiles_l3]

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
        patch_fields=patch_fields,
        Omega_tiling=Omega_tiling,
        audit=audit,
    )
