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


def compute_top_course_field(M, domain_poly=None):
    """Global C++ `geometry-central` Signed Heat Method course field on M['top_surface'] (or foot-extended domain_poly):
    level courses climbing smoothly up from all floor feet and supports with zero interior Voronoi seams."""
    top = M["top_surface"]
    if domain_poly is not None:
        Vt, Tt, _, _ = surfaces.mesh_polygon_on_shell(domain_poly, M["S"], offset=top["offset"], h_mesh=0.035, h_edge=0.02)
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
        matched_v = set()
        for idx_b in range(len(bnd_he)):
            if min(ls.distance(Point(*emid_xy[idx_b])) for ls in pts_seg) < dist_tol:
                u_v, v_v = int(bnd_he[idx_b, 0]), int(bnd_he[idx_b, 1])
                de = V[v_v, :2] - V[u_v, :2]
                de_n = float(np.linalg.norm(de))
                if de_n > 1e-8 and abs((de / de_n) @ d_ref) > 0.85:
                    matched_v.add(u_v)
                    matched_v.add(v_v)
                    n2 = np.array([-de[1], de[0]]) / de_n
                    if not chk_poly.contains(Point(*(emid_xy[idx_b] + 0.02 * n2))):
                        n2 = -n2
                    g2 = sign * n2
                    eu_list.append(u_v)
                    ev_list.append(v_v)
                    eg_list.append(_lift_dir(N_f[bnd_fi[idx_b]], g2))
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


def compute_patch_course_fields(M):
    """C++ `geometry-central` Guided Signed Heat course fields on all 16 infill patches between ribs:
    courses start level at each foot (or lower transverse rib) and climb upward across every patch."""
    X = M["X"]
    out = {}

    for f in sorted(M["patches"]):
        p = M["patches"][f]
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
                near_idx = np.flatnonzero(dists < max(float(dists.min()) + 0.16, 0.16))
                for ib in near_idx:
                    eu_list.append(int(bnd_he[ib, 0]))
                    ev_list.append(int(bnd_he[ib, 1]))
                    eg_list.append(_lift_dir(N_f[bnd_fi[ib]], g2))
                    ew_list.append(400.0)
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
        out[f] = _wrap_cpp_field(cpp_res)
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
