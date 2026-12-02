"""Signed Heat Method (Feng & Crane, ACM TOG 2024) course fields, iso-contours, and stripes for the MADA vault.

Backed by the C++20 `geometry-central` library wrapped via `nanobind` (`_mada_cpp`):
  - `geometrycentral::surface::SignedHeatSolver` (`preserveSourceNormals=true`, `LevelSetConstraint::Multiple`) and
    Crouzeix-Raviart connection-Laplacian vector heat diffusion (`crouzeixRaviartConnectionLaplacian`, `cotanLaplacian`)
    + screened-eikonal gradient-curl polishing so |grad phi| ~ 1 smoothly without interior Voronoi seams or border hooks.
  - Fast C++20 iso-contour extraction (`extract_course_curves_cpp`) and stripe meshing (`build_stripe_meshes_cpp`).
"""
import numpy as np
from shapely.geometry import LineString, Point

from cpp_ext import _mada_cpp
import surfaces

# Explicit architectural springing specification for all 16 infill patches (matching Block et al. 2014 Fig. 9):
# Each entry is [(u, v, sign, is_support_foot), ...].
# On V-roofed foot patches (17, 52, 75, 96), guiding ONLY the horizontal foot springing with free covariant Neumann
# boundary conditions on the converging ribs keeps courses 100% horizontal and spanwise between the side ribs.
PATCH_SPRINGINGS = {
    5:  [(4, 1, +1.0, False), (8, 13, -1.0, False)],
    9:  [(11, 3, +1.0, False), (13, 20, -1.0, False)],
    17: [(18, 15, +1.0, True)],
    22: [(28, 31, +1.0, False), (13, 8, -1.0, False)],
    27: [(25, 20, +1.0, False), (33, 37, -1.0, False)],
    35: [(43, 46, +1.0, True), (31, 28, -1.0, False)],
    39: [(41, 50, +1.0, False), (33, 31, -1.0, False)],
    45: [(50, 48, +1.0, False), (37, 33, -1.0, False)],
    52: [(55, 53, +1.0, True)],
    61: [(63, 73, +1.0, False), (60, 50, -1.0, False)],
    62: [(54, 55, +1.0, True), (60, 72, -1.0, False)],
    75: [(74, 71, +1.0, True)],
    76: [(77, 79, +1.0, True), (73, 63, -1.0, False)],
    87: [(91, 94, +1.0, False), (85, 72, -1.0, False)],
    88: [(95, 91, +1.0, False), (73, 84, -1.0, False)],
    96: [(100, 99, +1.0, True)],
}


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


# Four outer free-edge arm chains for Layer 3 ("one edge per arm" from construction photos & steps/09_stripes_on_top.jpg):
# Courses run parallel to each arm's outer perimeter arch as exact intrinsic-Delaunay geodesic offsets and meet cleanly
# along the medial Voronoi spine seams on the crown.
TOP_GUIDES = [[7, 12, 20, 23], [27, 30], [45, 41, 37], [17, 9, 0]]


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


def compute_top_course_field(M, domain_poly=None, mode="arm_guides"):
    """Compute top-shell course field on M['top_surface'] (or foot-extended domain_poly).

    Parameters
    ----------
    mode : {'arm_guides', 'smooth_global'}
        'arm_guides' (default): exact intrinsic-Delaunay geodesic distance from the 4 outer free-edge arm chains
        `TOP_GUIDES = [[7, 12, 20, 23], [27, 30], [45, 41, 37], [17, 9, 0]]`, matching the built MADA vault and
        `steps/09_stripes_on_top.jpg` (`phi = min_i D_i`, with smooth medial Voronoi arm territories & seam lines).
        'smooth_global': single global Signed Heat field climbing from floor feet without interior seams.
    """
    import shapely
    from shapely.geometry import Polygon
    import geodesic

    top = M["top_surface"]
    if domain_poly is not None:
        Vt, Tt, _, _ = surfaces.mesh_polygon_on_shell(domain_poly, M["S"], offset=top["offset"], h_mesh=0.032, h_edge=0.018)
        V = np.ascontiguousarray(Vt, dtype=np.float64)
        T = np.ascontiguousarray(Tt, dtype=np.int32)
        chk_poly = domain_poly
        dist_tol = 0.28
    else:
        V = np.ascontiguousarray(top["V"], dtype=np.float64)
        T = np.ascontiguousarray(top["T"], dtype=np.int32)
        chk_poly = M["Omega"]
        dist_tol = 0.09
    X = M["X"]

    if mode == "arm_guides":
        import scipy.sparse as sp
        import scipy.sparse.linalg as spla

        P0, kinds_0, owners_0 = M["outer_loop"]
        n_p0 = len(P0)

        # Boundary vertices of carrier mesh (V, T)
        he_all = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        undir_all = np.sort(he_all, axis=1)
        _, idx_f, cnts_f = np.unique(undir_all, axis=0, return_index=True, return_counts=True)
        bnd_v = np.unique(he_all[idx_f[cnts_f == 1]])

        # Intrinsic 3D cotan Laplacian & vector-diffusion operator on (V, T) for C2 caustic-free unit-gradient offsets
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
        l_vec = 0.30
        solve_vec = spla.factorized((sp.diags(M_v) + (l_vec ** 2) * L_cot).tocsc())

        D_arms = []
        guide_polylines = []
        for g in TOP_GUIDES:
            mask_g = np.array(
                [owners_0[a] is not None and int(owners_0[a]) in g and kinds_0[a] == "edge" for a in range(n_p0)],
                dtype=bool,
            )
            idx_g = np.flatnonzero(mask_g)
            # Handle potential cyclic wrap on outer_loop
            if len(idx_g) > 2 and idx_g[0] == 0 and idx_g[-1] == n_p0 - 1:
                gaps = np.flatnonzero(np.diff(idx_g) > 1)
                if len(gaps) > 0:
                    sp_i = int(gaps[0]) + 1
                    idx_g = np.concatenate([idx_g[sp_i:], idx_g[:sp_i]])
            pts_g = P0[idx_g]
            guide_polylines.append(M["S"].offset_point(pts_g, top["offset"] + 0.014))

            # Extend guide tangent straight by 0.22 m at both ends so floor-foot tabs on Omega_tiling stay 100% straight
            k_tan = min(8, len(pts_g) - 1)
            d_s = pts_g[0] - pts_g[k_tan]
            d_s /= max(float(np.linalg.norm(d_s)), 1e-12)
            d_e = pts_g[-1] - pts_g[-1 - k_tan]
            d_e /= max(float(np.linalg.norm(d_e)), 1e-12)
            ls_ext = LineString(np.vstack([pts_g[0] + 0.22 * d_s, pts_g, pts_g[-1] + 0.22 * d_e]))

            # Seed strictly on 1D outer boundary vertices (zero interior plateau -> |grad phi| == 1 right from the arch!)
            d_bnd = np.array([ls_ext.distance(Point(V[vi, 0], V[vi, 1])) for vi in bnd_v])
            src = bnd_v[d_bnd < 0.022]
            if len(src) < 2:
                src = bnd_v[np.argsort(d_bnd)[:4]]

            d_raw = np.asarray(_mada_cpp.exact_geodesic_distance_gc(V, T, src.tolist()), dtype=np.float64)

            # C2 eikonal polish: diffuse face gradients across reflex caustics (nodes 84, 95, 91), renormalize to unit
            # surface-tangent speed |X| == 1, and integrate via cotan Poisson with d_gi == 0 pinned strictly on src.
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
            d_gi = np.zeros(nV, dtype=np.float64)
            d_gi[free] = spla.spsolve(L_cot[free][:, free], -rhs[free])
            if float(np.mean(d_gi)) < 0.0:
                d_gi = -d_gi
            D_arms.append(np.ascontiguousarray(d_gi, dtype=np.float64))
        D_arr = np.asarray(D_arms, dtype=np.float64)
        phi_min = np.ascontiguousarray(np.min(D_arr, axis=0), dtype=np.float64)

        # Exact barycentric half-space clipping for C1-smooth Voronoi arm territories & medial seam segments
        arm_polys = []
        seam_segs_3d = []
        n_arms = len(TOP_GUIDES)
        for gi in range(n_arms):
            polys = []
            others = [j for j in range(n_arms) if j != gi]
            for tri in T:
                dg = D_arr[gi, tri]
                if all((dg > D_arr[j, tri]).all() for j in others):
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

        # Extract exact 3D medial seam segments where two winning arm distances tie: D_i == D_j <= D_k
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
        res["mode"] = "arm_guides"
        res["D_arms"] = D_arms
        res["arm_polys"] = arm_polys
        res["guide_polylines"] = guide_polylines
        res["seam_segs_3d"] = seam_segs_3d
        res["V_carrier"] = V
        res["T_carrier"] = T
        return res

    bnd_he, bnd_fi, N_f = _boundary_edges_and_normals(V, T)
    emid_xy = 0.5 * (V[bnd_he[:, 0], :2] + V[bnd_he[:, 1], :2])

    # South feet (+1 inward = northward climb); North/waist supports (-1 outward = northward arrival, zero seam!).
    # East tip (99-100, 11 cm wide along x=8.50) uses covariant free Neumann like the x=0 west wall so east-west
    # courses flow smoothly around the east opening and node 91 with zero 90-degree stagnation kink!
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
        # Collect candidate boundary edges parallel to the foot line near the original segment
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
            # Keep only the outermost straight foot edge (minimum inward projection, within 3 cm)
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
    res["foot_chains"] = foot_chains
    res["V_carrier"] = V
    res["T_carrier"] = T
    return res


def compute_patch_course_fields(M, Omega_tiling=None):
    """C++ `geometry-central` Guided Signed Heat course fields on all 16 infill patches between ribs:
    courses start level at each foot (or lower transverse rib) and climb upward across every patch."""
    X = M["X"]
    out = {}

    for f in sorted(M["patches"]):
        p = M["patches"][f]
        vs_p = [v for v in p["poly_idx"] if M["cls"][v] in "VS"]
        has_floor = any(M["cls"][v] == "S" and M["Z"][v] < 0.02 for v in vs_p)
        if Omega_tiling is not None and has_floor:
            poly_ext = p["poly"].buffer(0.11, join_style=2).intersection(Omega_tiling)
            geoms = [poly_ext] if poly_ext.geom_type == "Polygon" else [g for g in getattr(poly_ext, "geoms", []) if g.geom_type == "Polygon"]
            poly_p = max(geoms, key=lambda g: g.area) if geoms else p["poly"]
            Vp_r, Tp_r, _, _ = surfaces.mesh_polygon_on_shell(poly_p, M["S"], offset=0.0, h_mesh=0.030, h_edge=0.018)
            Vp = np.ascontiguousarray(Vp_r, dtype=np.float64)
            Tp = np.ascontiguousarray(Tp_r, dtype=np.int32)
        else:
            Vp = np.ascontiguousarray(p["V"], dtype=np.float64)
            Tp = np.ascontiguousarray(p["T"], dtype=np.int32)
            poly_p = p["poly"]

        bnd_he, bnd_fi, N_f = _boundary_edges_and_normals(Vp, Tp)
        emid_xy = 0.5 * (Vp[bnd_he[:, 0], :2] + Vp[bnd_he[:, 1], :2])

        eu_list, ev_list, eg_list, ew_list = [], [], [], []
        level_chains = []

        specs = PATCH_SPRINGINGS[f]
        for u, v, sign, is_sup in specs:
            d_uv = X[v] - X[u]
            d_ref = d_uv / np.linalg.norm(d_uv)
            seg_ls = LineString([X[u], X[v]])

            if is_sup:
                n_foot = np.array([-d_ref[1], d_ref[0]])
                p_cen2 = np.asarray(poly_p.centroid.coords[0])
                if n_foot @ (p_cen2 - 0.5 * (X[u] + X[v])) < 0:
                    n_foot = -n_foot
                g2 = sign * n_foot
                dists = np.array([seg_ls.distance(Point(*xy)) for xy in emid_xy])
                near_idx = np.flatnonzero(dists < max(float(dists.min()) + 0.16, 0.20))
                for ib in near_idx:
                    nf = N_f[bnd_fi[ib]]
                    eu_list.append(int(bnd_he[ib, 0]))
                    ev_list.append(int(bnd_he[ib, 1]))
                    eg_list.append(_lift_dir(nf, g2))
                    ew_list.append(420.0)
                direct = [
                    ib for ib in near_idx
                    if dists[ib] < 0.09
                    and abs(((Vp[bnd_he[ib, 1], :2] - Vp[bnd_he[ib, 0], :2]) / max(float(np.linalg.norm(Vp[bnd_he[ib, 1], :2] - Vp[bnd_he[ib, 0], :2])), 1e-12)) @ d_ref) > 0.85
                ]
                if len(direct) >= 2:
                    v_ch = sorted(set(bnd_he[direct].ravel().tolist()), key=lambda vi: Vp[vi, :2] @ d_ref)
                    level_chains.append(v_ch[1:-1] if len(v_ch) > 4 else v_ch)
            else:
                matched_ib = []
                for ib in range(len(bnd_he)):
                    if seg_ls.distance(Point(*emid_xy[ib])) < 0.115:
                        de = Vp[bnd_he[ib, 1], :2] - Vp[bnd_he[ib, 0], :2]
                        de_n = float(np.linalg.norm(de))
                        if de_n > 1e-8 and abs((de / de_n) @ d_ref) > 0.80:
                            matched_ib.append(ib)
                            n2 = np.array([-de[1], de[0]]) / de_n
                            if not poly_p.contains(Point(*(emid_xy[ib] + 0.015 * n2))):
                                n2 = -n2
                            g2 = sign * n2
                            eu_list.append(int(bnd_he[ib, 0]))
                            ev_list.append(int(bnd_he[ib, 1]))
                            eg_list.append(_lift_dir(N_f[bnd_fi[ib]], g2))
                            ew_list.append(420.0)
                if sign > 0 and len(matched_ib) >= 3:
                    v_ch = sorted(set(bnd_he[matched_ib].ravel().tolist()), key=lambda vi: Vp[vi, :2] @ d_ref)
                    level_chains.append(v_ch[1:-1] if len(v_ch) > 4 else v_ch)

        cpp_res = _mada_cpp.solve_guided_signed_heat_gc(
            Vp, Tp,
            np.asarray(eu_list, dtype=np.int32),
            np.asarray(ev_list, dtype=np.int32),
            np.ascontiguousarray(np.vstack(eg_list), dtype=np.float64),
            np.asarray(ew_list, dtype=np.float64),
            level_chains,
            t_mult=3.0, iso_weight=8.0, eikonal_iters=4,
        )
        res_p = _wrap_cpp_field(cpp_res)
        res_p["V_carrier"] = Vp
        res_p["T_carrier"] = Tp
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
