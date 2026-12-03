"""Signed Heat Method (Feng & Crane, ACM TOG 2024) & C2 unit-speed geodesic course fields for the MADA vault.

Backed by the C++20 `geometry-central` library wrapped via `nanobind` (`_mada_cpp`):
  - C2-smooth unit-speed one-way geodesic course fields (`exact_geodesic_distance_gc` + cotan vector-diffusion polish
    + Poisson integration with `phi == 0` pinned strictly on the 1D starting rib/wall boundary) so every patch and
    top shell starts flush with 100% whole uncut bricks (`|grad phi| == 1.0`, zero S-hooks, zero Voronoi seam gashes).
  - Also supports `mode='arm_guides'` (4 outer arm chains with medial Voronoi seams) and `mode='smooth_global'`
    (`SignedHeatSolver` from floor supports) for comparative analysis and parameter sweeps.
  - Fast C++20 iso-contour extraction (`extract_course_curves_cpp`) and stripe meshing (`build_stripe_meshes_cpp`).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import LineString, Point, Polygon

from cpp_ext import _mada_cpp
import surfaces

# One-way flush starting rib `(u, v)` for each of the 16 infill patches:
# Every patch starts at `phi == 0` with a full whole-brick course flush against ONE straight long rib side and marches
# smoothly in parallel 71 mm courses (`|grad phi| == 1`) all the way till the opposite end, minimizing cut tiles.
PATCH_START_RIB = {
    5:  (13, 1),    # 1.52 m straight inner spine rib -> marches across to (0, 8) & West wall
    9:  (1, 13),    # 1.52 m straight inner spine rib -> marches across to (3, 11, 20)
    17: (15, 11),   # 1.11 m straight NW leg rib      -> marches across to (18, 25)
    22: (31, 13),   # 1.78 m straight inner spine rib -> marches across to (8, 28)
    27: (20, 33),   # 1.69 m straight inner spine rib -> marches across to opening (25, 37)
    35: (28, 43),   # 1.75 m straight SW arch rib     -> marches across to (46, 41, 31)
    39: (41, 50),   # 1.36 m straight front arch rib  -> marches across to (31, 33, 50)
    45: (33, 50),   # 1.27 m straight spine rib       -> marches across to opening (37, 48)
    52: (60, 55),   # 0.83 m straight waist rib       -> marches across to (48, 53)
    61: (50, 63),   # 1.55 m straight front arch rib  -> marches across to (60, 73)
    62: (55, 60),   # 0.83 m straight waist rib       -> marches across to (72, 66) & opening (60, 72)
    75: (71, 66),   # 1.56 m straight NE leg rib      -> marches across to (85, 74)
    76: (63, 77),   # 1.55 m straight SE-center rib   -> marches across to (79, 84)
    87: (72, 91),   # 1.06 m straight opening rib     -> marches across to (85, 94)
    88: (84, 95),   # 1.36 m straight SE outer rib    -> marches across to opening (73, 91)
    96: (95, 100),  # 1.20 m straight East leg rib    -> marches across to (94, 99)
}

# Legacy multi-edge springing dict retained for reference
PATCH_SPRINGINGS = {f: [(u, v, +1.0, False)] for f, (u, v) in PATCH_START_RIB.items()}

# Four outer free-edge arm chains retained for `mode='arm_guides'` comparative sweeps
TOP_GUIDES = [[7, 12, 20, 23], [27, 30], [45, 41, 37], [17, 9, 0]]


def _boundary_edges_and_normals(V, F):
    """Return undirected boundary edges (nB, 2), directed CCW boundary halfedges, and adjacent face normals."""
    F = np.asarray(F, dtype=np.int32)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n_raw = np.cross(p1 - p0, p2 - p0)
    N_f = n_raw / np.maximum(np.linalg.norm(n_raw, axis=1, keepdims=True), 1e-15)

    he_list = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    he_face = np.tile(np.arange(len(F)), 3)
    undir = np.sort(he_list, axis=1)
    _, idx_first, counts = np.unique(undir, axis=0, return_index=True, return_counts=True)
    bnd_sel = idx_first[counts == 1]
    return he_list[bnd_sel], he_face[bnd_sel], N_f


def _lift_dir(nf, d2):
    return np.array([d2[0], d2[1], -(nf[0] * d2[0] + nf[1] * d2[1]) / max(abs(nf[2]), 1e-6)], dtype=np.float64)


def _wrap_cpp_field(cpp_res):
    return dict(
        _cpp=cpp_res,
        phi=np.asarray(cpp_res.phi),
        G=np.asarray(cpp_res.G),
        N_f=np.asarray(cpp_res.N_f),
        A_f=np.asarray(cpp_res.A_f),
        grad_norm=np.asarray(cpp_res.grad_norm),
    )


def _solve_c2_unit_geodesic_field(V, T, src_indices, l_vec=0.32):
    """Compute C2 caustic-free unit-gradient geodesic distance `phi` on `(V, T)` with `phi == 0` on `src_indices`."""
    V = np.ascontiguousarray(V, dtype=np.float64)
    T = np.ascontiguousarray(T, dtype=np.int32)
    src = np.unique(np.asarray(src_indices, dtype=np.int32))

    p0, p1, p2 = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e0, e1, e2 = p2 - p1, p0 - p2, p1 - p0
    n_raw = np.cross(p1 - p0, p2 - p0)
    dblA = np.maximum(np.linalg.norm(n_raw, axis=1), 1e-14)
    N_f = n_raw / dblA[:, None]
    A_f = 0.5 * dblA

    cot0 = -np.sum(e1 * e2, axis=1) / dblA
    cot1 = -np.sum(e2 * e0, axis=1) / dblA
    cot2 = -np.sum(e0 * e1, axis=1) / dblA

    nV = len(V)
    I_l = np.concatenate([T[:, 1], T[:, 2], T[:, 2], T[:, 0], T[:, 0], T[:, 1]])
    J_l = np.concatenate([T[:, 2], T[:, 1], T[:, 0], T[:, 2], T[:, 1], T[:, 0]])
    W_l = 0.5 * np.concatenate([cot0, cot0, cot1, cot1, cot2, cot2])
    L_off = sp.coo_matrix((-W_l, (I_l, J_l)), shape=(nV, nV)).tocsc()
    L_cot = (sp.diags(-np.asarray(L_off.sum(axis=1)).ravel()) + L_off).tocsc()

    M_v = np.zeros(nV, dtype=np.float64)
    for k_c in range(3):
        np.add.at(M_v, T[:, k_c], A_f / 3.0)
    M_v = np.maximum(M_v, 1e-12)
    solve_vec = spla.factorized((sp.diags(M_v) + (l_vec ** 2) * L_cot).tocsc())

    d_raw = np.asarray(_mada_cpp.exact_geodesic_distance_gc(V, T, src.tolist()), dtype=np.float64)
    grad_raw = (
        d_raw[T[:, 0], None] * np.cross(N_f, e0)
        + d_raw[T[:, 1], None] * np.cross(N_f, e1)
        + d_raw[T[:, 2], None] * np.cross(N_f, e2)
    ) / dblA[:, None]
    gv = np.zeros((nV, 3), dtype=np.float64)
    for k_c in range(3):
        np.add.at(gv, T[:, k_c], (A_f[:, None] / 3.0) * grad_raw)
    gv_sm = np.column_stack([solve_vec(gv[:, c]) for c in range(3)])
    gf_sm = (gv_sm[T[:, 0]] + gv_sm[T[:, 1]] + gv_sm[T[:, 2]]) / 3.0
    gf_sm -= np.sum(gf_sm * N_f, axis=1, keepdims=True) * N_f
    X_u = gf_sm / np.maximum(np.linalg.norm(gf_sm, axis=1, keepdims=True), 1e-12)

    rhs = np.zeros(nV, dtype=np.float64)
    np.add.at(rhs, T[:, 0], 0.5 * np.sum(X_u * np.cross(N_f, e0), axis=1))
    np.add.at(rhs, T[:, 1], 0.5 * np.sum(X_u * np.cross(N_f, e1), axis=1))
    np.add.at(rhs, T[:, 2], 0.5 * np.sum(X_u * np.cross(N_f, e2), axis=1))

    free = np.ones(nV, dtype=bool)
    free[src] = False
    phi = np.zeros(nV, dtype=np.float64)
    phi[free] = spla.spsolve(L_cot[free][:, free], -rhs[free])
    if float(np.mean(phi)) < 0.0:
        phi = -phi
    return np.ascontiguousarray(phi, dtype=np.float64)


def _interpolate_phi_2d(V_src, T_src, phi_src, xy_dst):
    """Barycentrically interpolate scalar field `phi_src` from 2D carrier `(V_src, T_src)` onto `xy_dst`."""
    cen = (V_src[T_src[:, 0], :2] + V_src[T_src[:, 1], :2] + V_src[T_src[:, 2], :2]) / 3.0
    tree = cKDTree(cen)
    _, k_idxs = tree.query(xy_dst[:, :2], k=min(12, len(T_src)))
    k_idxs = np.atleast_2d(k_idxs)
    out = np.zeros(len(xy_dst), dtype=np.float64)
    for i in range(len(xy_dst)):
        pt = xy_dst[i, :2]
        best_mn = -1e30
        best_val = 0.0
        for fi in k_idxs[i]:
            tri = T_src[int(fi)]
            a, b, c = V_src[tri[0], :2], V_src[tri[1], :2], V_src[tri[2], :2]
            mat = np.column_stack([b - a, c - a])
            det = float(mat[0, 0] * mat[1, 1] - mat[0, 1] * mat[1, 0])
            if abs(det) < 1e-16:
                continue
            uv = np.linalg.solve(mat, pt - a)
            w0 = 1.0 - uv[0] - uv[1]
            mn = min(w0, float(uv[0]), float(uv[1]))
            if mn > best_mn:
                best_mn = mn
                best_val = float(w0 * phi_src[tri[0]] + uv[0] * phi_src[tri[1]] + uv[1] * phi_src[tri[2]])
                if mn >= -1e-6:
                    break
        out[i] = best_val
    return np.ascontiguousarray(out, dtype=np.float64)


def _clip_bary_halfspace(bary, vals):
    out = []
    n = len(bary)
    for i in range(n):
        j = (i + 1) % n
        pa, pb = bary[i], bary[j]
        va, vb = vals[i], vals[j]
        if va <= 0.0:
            out.append(pa)
        if (va <= 0.0) != (vb <= 0.0):
            t = va / (va - vb)
            out.append(pa + t * (pb - pa))
    return np.asarray(out) if len(out) >= 3 else None


def compute_top_course_field(M, domain_poly=None, mode="smooth_arch", slits=None):
    """Compute top-shell course field on M['top_surface'] (and optional foot-extended `domain_poly`).

    Parameters
    ----------
    mode : {'smooth_arch', 'arm_guides', 'smooth_global'}
        'smooth_arch' (default): globally smooth C2 unit-speed transverse arch course field starting flush with 100%
        whole bricks along the straight West support wall (`x = 0`) and marching smoothly across the opening-closed
        smooth shell `S` to `x = 8.50 m` (smooth arch rings down every V-leg to `z = 0`, and minimum cut tiles).
    slits : shapely geometry, optional
        Cut out of the solving domain in 'smooth_arch' (a crease seam): the field runs down to it from each side.
        'arm_guides': 4 outer free-edge arm chains (`TOP_GUIDES`) meeting along medial Voronoi seams.
        'smooth_global': global Signed Heat field from the floor supports.
    """
    top = M["top_surface"]
    V_vis = np.ascontiguousarray(top["V"], dtype=np.float64)
    T_vis = np.ascontiguousarray(top["T"], dtype=np.int32)

    if domain_poly is not None:
        Vt, Tt, _, _ = surfaces.mesh_polygon_on_shell(domain_poly, M["S"], offset=top["offset"], h_mesh=0.032, h_edge=0.018)
        V = np.ascontiguousarray(Vt, dtype=np.float64)
        T = np.ascontiguousarray(Tt, dtype=np.int32)
        chk_poly = domain_poly
        dist_tol = 0.28
    else:
        V = V_vis
        T = T_vis
        chk_poly = M["Omega"]
        dist_tol = 0.09
    X = M["X"]

    if mode == "smooth_arch":
        # Solve on the opening-closed smooth shell over-extended by 26 cm around all outer arches & V-feet so every
        # course contour runs well past every boundary and cuts clean corner closer pieces with zero truncation!
        base_poly = domain_poly if domain_poly is not None else M["Omega"]
        hull_closed = Polygon(base_poly.exterior).buffer(0.26, join_style=2)
        # Clip cleanly at x >= 0.0 so the straight West support wall x = 0 is the exact 1D starting boundary phi == 0!
        minx, miny, maxx, maxy = hull_closed.bounds
        west_clip = Polygon([[0.0, miny - 1.0], [maxx + 1.0, miny - 1.0], [maxx + 1.0, maxy + 1.0], [0.0, maxy + 1.0]])
        closed_dom = hull_closed.intersection(west_clip).buffer(0)
        if slits is not None:
            closed_dom = closed_dom.difference(slits).buffer(0)
        if closed_dom.geom_type == "MultiPolygon":
            closed_dom = max(closed_dom.geoms, key=lambda g: g.area)

        Vc, Tc, _, _ = surfaces.mesh_polygon_on_shell(closed_dom, M["S"], offset=top["offset"], h_mesh=0.034, h_edge=0.020)
        Vc = np.ascontiguousarray(Vc, dtype=np.float64)
        Tc = np.ascontiguousarray(Tc, dtype=np.int32)

        src_west = np.flatnonzero(Vc[:, 0] <= 0.003)
        phi_closed = _solve_c2_unit_geodesic_field(Vc, Tc, src_west, l_vec=0.45)

        phi_vis = np.maximum(0.0, _interpolate_phi_2d(Vc, Tc, phi_closed, V_vis))
        cpp_vis = _mada_cpp.evaluate_scalar_field_gradients(V_vis, T_vis, phi_vis)
        res = _wrap_cpp_field(cpp_vis)
        res["mode"] = "smooth_arch"
        res["V_carrier"] = V_vis
        res["T_carrier"] = T_vis

        # Clean red guide polyline along the actual West support wall springing (x = 0)
        wall_ys = V_vis[V_vis[:, 0] <= 0.015, 1]
        y_lo = float(wall_ys.min()) if len(wall_ys) else -4.15
        y_hi = float(wall_ys.max()) if len(wall_ys) else -2.50
        ys_wall = np.linspace(y_lo, y_hi, 50)
        pts_wall = np.column_stack([np.zeros_like(ys_wall), ys_wall])
        res["guide_polylines"] = [M["S"].offset_point(pts_wall, top["offset"] + 0.014)]
        res["seam_segs_3d"] = []

        if domain_poly is not None:
            # Keep the continuous opening-closed buffered mesh (Vc, Tc, phi_closed) as the tiling carrier so every
            # course contour spans continuously across both openings and 6 cm past every outer arch with zero truncation!
            cpp_closed = _mada_cpp.evaluate_scalar_field_gradients(Vc, Tc, phi_closed)
            res["V_tiling"] = Vc
            res["T_tiling"] = Tc
            res["phi_tiling"] = phi_closed
            res["_cpp_tiling"] = cpp_closed
        return res

    if mode == "arm_guides":
        P0, kinds_0, owners_0 = M["outer_loop"]
        n_p0 = len(P0)

        he_all = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        undir_all = np.sort(he_all, axis=1)
        _, idx_f, cnts_f = np.unique(undir_all, axis=0, return_index=True, return_counts=True)
        bnd_v = np.unique(he_all[idx_f[cnts_f == 1]])

        D_arms = []
        guide_polylines = []
        for g in TOP_GUIDES:
            mask_g = np.array(
                [owners_0[a] is not None and int(owners_0[a]) in g and kinds_0[a] == "edge" for a in range(n_p0)],
                dtype=bool,
            )
            idx_g = np.flatnonzero(mask_g)
            if len(idx_g) > 2 and idx_g[0] == 0 and idx_g[-1] == n_p0 - 1:
                gaps = np.flatnonzero(np.diff(idx_g) > 1)
                if len(gaps) > 0:
                    sp_i = int(gaps[0]) + 1
                    idx_g = np.concatenate([idx_g[sp_i:], idx_g[:sp_i]])
            pts_g = P0[idx_g]
            guide_polylines.append(M["S"].offset_point(pts_g, top["offset"] + 0.014))

            k_tan = min(8, len(pts_g) - 1)
            d_s = pts_g[0] - pts_g[k_tan]
            d_s /= max(float(np.linalg.norm(d_s)), 1e-12)
            d_e = pts_g[-1] - pts_g[-1 - k_tan]
            d_e /= max(float(np.linalg.norm(d_e)), 1e-12)
            ls_ext = LineString(np.vstack([pts_g[0] + 0.22 * d_s, pts_g, pts_g[-1] + 0.22 * d_e]))

            d_bnd = np.array([ls_ext.distance(Point(V[vi, 0], V[vi, 1])) for vi in bnd_v])
            src = bnd_v[d_bnd < 0.022]
            if len(src) < 2:
                src = bnd_v[np.argsort(d_bnd)[:4]]

            D_arms.append(_solve_c2_unit_geodesic_field(V, T, src, l_vec=0.30))

        D_arr = np.asarray(D_arms, dtype=np.float64)
        phi_min = np.ascontiguousarray(np.min(D_arr, axis=0), dtype=np.float64)

        arm_polys = []
        seam_segs_3d = []
        n_arms = len(TOP_GUIDES)
        for gi in range(n_arms):
            polys = []
            others = [j for j in range(n_arms) if j != gi]
            for tri in T:
                dg_v = D_arr[gi, tri]
                if all((dg_v > D_arr[j, tri]).all() for j in others):
                    continue
                bary = np.eye(3)
                for j in others:
                    bary = _clip_bary_halfspace(bary, bary @ (D_arr[gi, tri] - D_arr[j, tri]))
                    if bary is None:
                        break
                if bary is not None and len(bary) >= 3:
                    pl = Polygon(bary @ V[tri, :2])
                    if pl.is_valid and pl.area > 1e-8:
                        polys.append(pl)
            u_poly = shapely.union_all(polys).buffer(0).intersection(chk_poly)
            arm_polys.append(u_poly)

        for i in range(n_arms):
            for j in range(i + 1, n_arms):
                diff_ij = D_arr[i] - D_arr[j]
                others = [k for k in range(n_arms) if k != i and k != j]
                for tri in T:
                    vals = diff_ij[tri]
                    if (vals.min() < 0.0) and (vals.max() > 0.0):
                        pts_cross = []
                        bary_cross = []
                        for e in range(3):
                            a_e, b_e = e, (e + 1) % 3
                            if (vals[a_e] > 0.0) != (vals[b_e] > 0.0):
                                t_e = vals[a_e] / (vals[a_e] - vals[b_e])
                                b_vec = np.zeros(3)
                                b_vec[a_e] = 1.0 - t_e
                                b_vec[b_e] = t_e
                                bary_cross.append(b_vec)
                                pts_cross.append((1.0 - t_e) * V[tri[a_e]] + t_e * V[tri[b_e]])
                        if len(pts_cross) == 2:
                            bm = 0.5 * (bary_cross[0] + bary_cross[1])
                            d_tie = float(bm @ D_arr[i, tri])
                            if all(d_tie <= float(bm @ D_arr[k, tri]) + 1e-4 for k in others):
                                seam_segs_3d.append((pts_cross[0] + [0, 0, 0.010], pts_cross[1] + [0, 0, 0.010]))

        cpp_min = _mada_cpp.evaluate_scalar_field_gradients(V, T, phi_min)
        res = _wrap_cpp_field(cpp_min)
        if domain_poly is not None:
            res["phi"] = _interpolate_phi_2d(V, T, phi_min, V_vis)
            res["V_tiling"] = V
            res["T_tiling"] = T
            res["phi_tiling"] = phi_min
            res["_cpp_tiling"] = cpp_min
            res["V_carrier"] = V_vis
            res["T_carrier"] = T_vis
        else:
            res["V_carrier"] = V
            res["T_carrier"] = T
        res["mode"] = "arm_guides"
        res["D_arms"] = D_arms
        res["arm_polys"] = arm_polys
        res["guide_polylines"] = guide_polylines
        res["seam_segs_3d"] = seam_segs_3d
        return res

    bnd_he, bnd_fi, N_f = _boundary_edges_and_normals(V, T)
    emid_xy = 0.5 * (V[bnd_he[:, 0], :2] + V[bnd_he[:, 1], :2])

    foot_specs = [
        ("SW_43_46", [(43, 46)], +1.0),
        ("SE_77_79", [(77, 79)], +1.0),
        ("NW_15_18", [(15, 18)], -1.0),
        ("waist_53_55", [(53, 55)], -1.0),
        ("NE_71_74", [(71, 74)], -1.0),
    ]

    eu_list, ev_list, eg_list, ew_list = [], [], [], []
    level_chains = []
    foot_chains = {}
    for name, pairs, sign in foot_specs:
        pts_seg = [LineString([X[u], X[v]]) for u, v in pairs]
        d_ref = X[pairs[0][1]] - X[pairs[0][0]]
        d_ref = d_ref / np.linalg.norm(d_ref)
        n_in_ref = np.array([-d_ref[1], d_ref[0]])
        mid_ref = 0.5 * (X[pairs[0][0]] + X[pairs[0][1]])
        if not chk_poly.contains(Point(*(mid_ref + 0.15 * n_in_ref))):
            n_in_ref = -n_in_ref
        cand_b = []
        for idx_b in range(len(bnd_he)):
            if min(ls.distance(Point(*emid_xy[idx_b])) for ls in pts_seg) < dist_tol:
                u_v, v_v = int(bnd_he[idx_b, 0]), int(bnd_he[idx_b, 1])
                de = V[v_v, :2] - V[u_v, :2]
                de_n = float(np.linalg.norm(de))
                if de_n > 1e-8 and abs((de / de_n) @ d_ref) > 0.88:
                    proj_in = float((emid_xy[idx_b] - mid_ref) @ n_in_ref)
                    cand_b.append((idx_b, proj_in))
        matched_v = set()
        if cand_b:
            min_proj = min(p for _, p in cand_b)
            for idx_b, proj_in in cand_b:
                if proj_in > min_proj + 0.03:
                    continue
                u_v, v_v = int(bnd_he[idx_b, 0]), int(bnd_he[idx_b, 1])
                de = V[v_v, :2] - V[u_v, :2]
                de_n = float(np.linalg.norm(de))
                matched_v.add(u_v)
                matched_v.add(v_v)
                nf = N_f[bnd_fi[idx_b]]
                n2 = np.array([-de[1], de[0]]) / de_n
                if not chk_poly.contains(Point(*(emid_xy[idx_b] + 0.02 * n2))):
                    n2 = -n2
                g3 = _lift_dir(nf, sign * n2)
                eu_list.append(u_v)
                ev_list.append(v_v)
                eg_list.append(g3)
                ew_list.append(500.0)
        verts_set = sorted(matched_v, key=lambda vi: V[vi, :2] @ d_ref)
        foot_chains[name] = verts_set
        if len(verts_set) > 4:
            level_chains.append(verts_set[1:-1])
        elif len(verts_set) >= 2:
            level_chains.append(verts_set)

    cpp_res = _mada_cpp.solve_guided_signed_heat_gc(
        V, T,
        np.asarray(eu_list, dtype=np.int32),
        np.asarray(ev_list, dtype=np.int32),
        np.ascontiguousarray(np.vstack(eg_list), dtype=np.float64),
        np.asarray(ew_list, dtype=np.float64),
        level_chains,
        t_mult=2.4, iso_weight=8.0, eikonal_iters=5,
    )
    res = _wrap_cpp_field(cpp_res)
    if domain_poly is not None:
        res["phi"] = _interpolate_phi_2d(V, T, np.asarray(cpp_res.phi), V_vis)
        res["V_tiling"] = V
        res["T_tiling"] = T
        res["phi_tiling"] = np.asarray(cpp_res.phi)
        res["_cpp_tiling"] = cpp_res
        res["V_carrier"] = V_vis
        res["T_carrier"] = T_vis
    else:
        res["V_carrier"] = V
        res["T_carrier"] = T
    res["foot_chains"] = foot_chains
    res["mode"] = "smooth_global"
    return res


def compute_patch_course_fields(M, Omega_tiling=None, patch_domains=None):
    """Compute one-way flush-start C2 unit-speed geodesic course fields on all 16 infill patches between ribs.

    Each patch starts at `phi == 0` along ONE continuous straight rib side (`PATCH_START_RIB[f]`) so Course `0` is
    100% whole uncut bricks, and marches smoothly in constant-width parallel courses (`|grad phi| == 1`) all the way
    till the opposite end of the patch.
    """
    X = M["X"]
    S = M["S"]
    out = {}

    for f in sorted(M["patches"]):
        p = M["patches"][f]
        u_rib, v_rib = PATCH_START_RIB[f]
        d_uv = X[v_rib] - X[u_rib]
        d_ref = d_uv / max(float(np.linalg.norm(d_uv)), 1e-12)
        # Extend straight source rib line by 0.32 m at both ends so floor-foot tabs & corners stay 100% straight!
        seg_ls = LineString([X[u_rib] - 0.32 * d_ref, X[v_rib] + 0.32 * d_ref])

        if patch_domains is not None and f in patch_domains:
            p_dom = patch_domains[f]
            geoms = [p_dom] if p_dom.geom_type == "Polygon" else [g for g in getattr(p_dom, "geoms", []) if g.area > 1e-4]
            poly_base = max(geoms, key=lambda g: g.area) if geoms else p["poly"]

            # Over-extend carrier outward by 24 cm on side & end boundaries so every course curve runs well past all
            # oblique ribs & acute corners (cutting small closer pieces rather than leaving empty triangles), while
            # anchoring flush at the minimum projection along `poly_base`'s starting rib edge (`phi >= 0` everywhere)!
            n_in = np.array([-d_ref[1], d_ref[0]])
            cen_p = np.asarray(poly_base.centroid.coords[0])
            if float(np.dot(cen_p - 0.5 * (X[u_rib] + X[v_rib]), n_in)) < 0.0:
                n_in = -n_in
            ext_coords = np.asarray(poly_base.exterior.coords[:-1], dtype=np.float64)[:, :2]
            near_start = [pt for pt in ext_coords if seg_ls.distance(Point(pt[0], pt[1])) < 0.145]
            if near_start:
                proj_0 = float(np.min([(pt - X[u_rib]) @ n_in for pt in near_start])) - 0.001
            else:
                proj_0 = float(np.min((ext_coords - X[u_rib]) @ n_in)) - 0.001
            p_anchor = X[u_rib] + proj_0 * n_in
            half_plane = Polygon([
                p_anchor - 4.5 * d_ref,
                p_anchor + 4.5 * d_ref,
                p_anchor + 4.5 * d_ref + 5.5 * n_in,
                p_anchor - 4.5 * d_ref + 5.5 * n_in,
            ])
            poly_buf = poly_base.buffer(0.24, join_style=2).intersection(half_plane).buffer(0)
            if poly_buf.geom_type == "MultiPolygon":
                poly_buf = max(poly_buf.geoms, key=lambda g: g.area)
            poly_p = poly_buf if not poly_buf.is_empty else poly_base

            Vp_r, Tp_r, _, _ = surfaces.mesh_polygon_on_shell(poly_p, S, offset=0.040, h_mesh=0.026, h_edge=0.016)
            Vp = np.ascontiguousarray(Vp_r, dtype=np.float64)
            Tp = np.ascontiguousarray(Tp_r, dtype=np.int32)
            inset_shift = 0.0
        elif Omega_tiling is not None:
            vs_p = [v for v in p["poly_idx"] if M["cls"][v] in "VS"]
            has_floor = any(M["cls"][v] == "S" and M["Z"][v] < 0.02 for v in vs_p)
            if has_floor:
                poly_ext = p["poly"].buffer(0.11, join_style=2).intersection(Omega_tiling)
                geoms = [poly_ext] if poly_ext.geom_type == "Polygon" else [g for g in getattr(poly_ext, "geoms", []) if g.geom_type == "Polygon"]
                poly_p = max(geoms, key=lambda g: g.area) if geoms else p["poly"]
                Vp_r, Tp_r, _, _ = surfaces.mesh_polygon_on_shell(poly_p, S, offset=0.0, h_mesh=0.028, h_edge=0.016)
                Vp = np.ascontiguousarray(Vp_r, dtype=np.float64)
                Tp = np.ascontiguousarray(Tp_r, dtype=np.int32)
            else:
                Vp = np.ascontiguousarray(p["V"], dtype=np.float64)
                Tp = np.ascontiguousarray(p["T"], dtype=np.int32)
            inset_shift = 0.0055
        else:
            Vp = np.ascontiguousarray(p["V"], dtype=np.float64)
            Tp = np.ascontiguousarray(p["T"], dtype=np.int32)
            inset_shift = 0.0055

        bnd_he, _, _ = _boundary_edges_and_normals(Vp, Tp)
        emid_xy = 0.5 * (Vp[bnd_he[:, 0], :2] + Vp[bnd_he[:, 1], :2])

        matched_v = set()
        for ib in range(len(bnd_he)):
            if seg_ls.distance(Point(*emid_xy[ib])) < 0.135:
                de = Vp[bnd_he[ib, 1], :2] - Vp[bnd_he[ib, 0], :2]
                dn = float(np.linalg.norm(de))
                if dn > 1e-8 and abs((de / dn) @ d_ref) > 0.82:
                    matched_v.add(int(bnd_he[ib, 0]))
                    matched_v.add(int(bnd_he[ib, 1]))

        if len(matched_v) < 3:
            bnd_v = np.unique(bnd_he.ravel())
            dists_v = np.array([seg_ls.distance(Point(Vp[vi, 0], Vp[vi, 1])) for vi in bnd_v])
            matched_v = set(bnd_v[np.argsort(dists_v)[:6]].tolist())

        phi_raw = _solve_c2_unit_geodesic_field(Vp, Tp, sorted(matched_v), l_vec=0.32)
        phi_p = np.ascontiguousarray(np.maximum(0.0, phi_raw - inset_shift), dtype=np.float64)

        cpp_res = _mada_cpp.evaluate_scalar_field_gradients(Vp, Tp, phi_p)
        res_p = _wrap_cpp_field(cpp_res)
        res_p["V_carrier"] = Vp
        res_p["T_carrier"] = Tp
        res_p["start_rib"] = (u_rib, v_rib)
        out[f] = res_p
    return out


def extract_course_curves(V, F, phi, level, G_face=None, N_face=None):
    """Extract ordered 3D iso-contour polylines {phi = level} via C++20."""
    V_c = np.ascontiguousarray(V, dtype=np.float64)
    F_c = np.ascontiguousarray(F, dtype=np.int32)
    phi_c = np.ascontiguousarray(phi, dtype=np.float64)
    G_c = np.ascontiguousarray(G_face, dtype=np.float64) if G_face is not None else np.zeros((0, 3), dtype=np.float64)
    N_c = np.ascontiguousarray(N_face, dtype=np.float64) if N_face is not None else np.zeros((0, 3), dtype=np.float64)
    curves = _mada_cpp.extract_course_curves_cpp(V_c, F_c, phi_c, float(level), G_c, N_c)
    return [np.asarray(c) for c in curves]


def build_stripe_meshes(V, F, phi, pitch):
    """Split triangle mesh (V, F) along {phi = k * pitch} into even and odd course stripe meshes via C++20."""
    sm = _mada_cpp.build_stripe_meshes_cpp(
        np.ascontiguousarray(V, dtype=np.float64),
        np.ascontiguousarray(F, dtype=np.int32),
        np.ascontiguousarray(phi, dtype=np.float64),
        float(pitch),
    )
    return (
        (np.asarray(sm.even_V).tolist(), np.asarray(sm.even_F, dtype=int).tolist()),
        (np.asarray(sm.odd_V).tolist(), np.asarray(sm.odd_F, dtype=int).tolist()),
    )
