"""Boundary First Flattening (Sawhney & Crane, ACM TOG 2017) and 2D-to-3D running-bond tiling comparison.

Provides both:
- Upstream C++ `boundary-first-flattening` (`bff::BFF` & `bff::Distortion`) and C++20 2D->3D inverse
  barycentric / GJK mapper wrapped via `nanobind` (`flatten_patch_bff`, `tile_patch_via_bff`), and
- Pure numpy / scipy disk flattening (`boundary_loop`, `corner_angles`, `cotan_laplacian`, `flatten`)
  used by `05_sdf_vs_bff.py`.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from shapely.geometry import Polygon

from cpp_ext import _mada_cpp
import masonry_tiling as mt


def flatten_patch_bff(V, F):
    """Flatten disk-topology triangle mesh (V, F) via upstream C++ `bff::BFF` (`u|_dM = 0`)."""
    cpp_bff = _mada_cpp.flatten_patch_bff_cpp(
        np.ascontiguousarray(V, dtype=np.float64),
        np.ascontiguousarray(F, dtype=np.int32),
    )
    dist = dict(
        qc_face=np.asarray(cpp_bff.qc_face),
        log_scale_face=np.asarray(cpp_bff.log_scale_face),
        mean_qc=float(cpp_bff.mean_qc),
        max_qc=float(cpp_bff.max_qc),
        rms_log_scale=float(cpp_bff.rms_log_scale),
        linear_scale_p5=float(cpp_bff.linear_scale_p5),
        linear_scale_p95=float(cpp_bff.linear_scale_p95),
        flipped_triangles=int(cpp_bff.flipped_triangles),
    )
    return dict(
        UV=np.asarray(cpp_bff.UV),
        b_verts=np.asarray(cpp_bff.b_verts, dtype=np.int64),
        A_3d=np.asarray(cpp_bff.A_3d),
        distortion=dist,
    )


def tile_patch_via_bff(S, h_off, patch_dict, field_res, domain_poly):
    """Flatten patch via C++ BFF, align 2D running-bond grid with mason's upward direction, and map back to 3D in C++."""
    V3 = S.offset_point(patch_dict["V"][:, :2], h_off)
    F = np.ascontiguousarray(patch_dict["T"], dtype=np.int32)
    bff_res = flatten_patch_bff(V3, F)
    UV = bff_res["UV"]

    # Align UV +y axis with the patch's area-weighted upward Signed Heat gradient
    G3 = field_res["G"]
    p0, p1, p2 = V3[F[:, 0]], V3[F[:, 1]], V3[F[:, 2]]
    q0, q1, q2 = UV[F[:, 0]], UV[F[:, 1]], UV[F[:, 2]]
    g_uv_sum = np.zeros(2)
    for fi in range(len(F)):
        E3 = np.column_stack([p1[fi] - p0[fi], p2[fi] - p0[fi]])
        E2 = np.column_stack([q1[fi] - q0[fi], q2[fi] - q0[fi]])
        coeffs, _, _, _ = np.linalg.lstsq(E3, G3[fi], rcond=None)
        g_uv_sum += (E2 @ coeffs) * bff_res["A_3d"][fi]
    up_uv = g_uv_sum / max(float(np.linalg.norm(g_uv_sum)), 1e-12)
    right_uv = np.array([up_uv[1], -up_uv[0]])
    R_align = np.column_stack([right_uv, up_uv])
    UV_al = np.ascontiguousarray(UV @ R_align, dtype=np.float64)

    b_uv = UV_al[bff_res["b_verts"]]
    uv_poly = Polygon(b_uv).buffer(0.09)

    step_u = mt.TILE_L + mt.JOINT
    step_v = mt.TILE_W + mt.JOINT
    u_min, v_min = b_uv.min(axis=0) - np.array([step_u, step_v])
    u_max, v_max = b_uv.max(axis=0) + np.array([step_u, step_v])

    cand_uv = []
    cand_boxes_2d = []
    vs = np.arange(v_min + 0.5 * mt.TILE_W, v_max, step_v)
    for r_idx, v_c in enumerate(vs):
        stag = 0.5 * step_u if (r_idx % 2 == 1) else 0.0
        us = np.arange(u_min + stag, u_max, step_u)
        for u_c in us:
            box2 = Polygon([
                (u_c - 0.5 * mt.TILE_L, v_c - 0.5 * mt.TILE_W),
                (u_c + 0.5 * mt.TILE_L, v_c - 0.5 * mt.TILE_W),
                (u_c + 0.5 * mt.TILE_L, v_c + 0.5 * mt.TILE_W),
                (u_c - 0.5 * mt.TILE_L, v_c + 0.5 * mt.TILE_W),
            ])
            if uv_poly.intersects(box2):
                cand_uv.append([u_c, v_c])
                cand_boxes_2d.append(box2)

    if not cand_uv:
        return dict(tiles_3d=[], uv_mesh=(UV_al, F), uv_bnd=b_uv, uv_tiles=[], bff=bff_res)

    cts, kept_encoded = _mada_cpp.map_bff_grid_to_3d_cpp(
        S._cpp, float(h_off),
        UV_al, F,
        np.ascontiguousarray(patch_dict["V"][:, :2], dtype=np.float64),
        np.ascontiguousarray(np.array(cand_uv), dtype=np.float64),
        mt.shapely_to_cpp_polys(domain_poly),
    )
    tiles_3d = [mt.cpp_tile_to_dict(ct) for ct in cts]
    uv_tiles_kept = [(cand_boxes_2d[enc >> 1], bool(enc & 1)) for enc in kept_encoded]
    return dict(tiles_3d=tiles_3d, uv_mesh=(UV_al, F), uv_bnd=b_uv, uv_tiles=uv_tiles_kept, bff=bff_res)


def boundary_loop(T):
    """Boundary vertices of a disk mesh in the order of its triangles' boundary edges (counter-clockwise when the
    triangles are)."""
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    inner = set(map(tuple, E.tolist()))
    nxt = {}
    for a, b in E.tolist():
        if (b, a) not in inner:
            nxt[a] = b
    start = min(nxt)
    loop = [start]
    while nxt[loop[-1]] != start:
        loop.append(nxt[loop[-1]])
    return np.array(loop)


def corner_angles(V, T):
    """Angle at every corner of every triangle (nf x 3)."""
    A = np.zeros(T.shape)
    for i in range(3):
        a = V[T[:, (i + 1) % 3]] - V[T[:, i]]
        b = V[T[:, (i + 2) % 3]] - V[T[:, i]]
        cos = np.einsum('ij,ij->i', a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        A[:, i] = np.arccos(np.clip(cos, -1.0, 1.0))
    return A


def cotan_laplacian(V, T, angles):
    """Positive semi-definite cotan Laplacian (plus 1e-8 I, as the reference)."""
    n = len(V)
    I, J, W = [], [], []
    for i in range(3):
        a, b = T[:, (i + 1) % 3], T[:, (i + 2) % 3]
        w = 0.5 / np.tan(angles[:, i])
        I += [a, b, a, b]; J += [a, b, b, a]; W += [w, w, -w, -w]
    A = sp.csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    return (A + 1e-8 * sp.identity(n)).tocsc()


def flatten(V, T, straight=None):
    V = np.asarray(V, float); T = np.asarray(T, int)
    n = len(V)
    B = boundary_loop(T)
    nb = len(B)
    is_b = np.zeros(n, bool); is_b[B] = True
    Iv = np.flatnonzero(~is_b)
    angles = corner_angles(V, T)

    # angle sums: K = 2 pi - sum inside, k = pi - sum on the boundary
    angle_sum = np.bincount(T.ravel(), angles.ravel(), minlength=n)
    K = 2 * np.pi - angle_sum[Iv]
    k = np.pi - angle_sum[B]

    # Laplacian blocks, the boundary in loop order
    A = cotan_laplacian(V, T, angles)
    Aii = A[Iv][:, Iv].tocsc(); Aib = A[Iv][:, B].tocsc(); Abb = A[B][:, B].tocsc()
    solve_ii = spla.factorized(Aii)
    order = np.concatenate([Iv, B])
    Afull = A[order][:, order].tocsc()
    solve_full = spla.factorized(Afull)

    # boundary edge lengths: edge i from B[i] to B[i + 1]
    l = np.linalg.norm(V[np.roll(B, -1)] - V[B], axis=1)

    # target boundary scale factors u = 0, their compatible curvatures k~ = k - du/dn (Dirichlet to Neumann)
    u_b = np.zeros(nb)
    a = solve_ii(-K - Aib @ u_b)
    dudn = -(Aib.T @ a + Abb @ u_b)
    kt = k - dudn

    if straight is not None:
        # the run straight: no turning at its inner vertices; the turning moves to its two ends (total stays 2 pi)
        pos = {v: i for i, v in enumerate(B.tolist())}
        run = [pos[v] for v in straight]
        inner = run[1:-1]
        moved = kt[inner].sum()
        kt[inner] = 0.0
        kt[run[0]] += 0.5 * moved
        kt[run[-1]] += 0.5 * moved
        # the scale factors these curvatures ask for (Neumann to Dirichlet), shifted to mean zero
        sol = solve_full(np.concatenate([-K, -(k - kt)]))
        u_b = sol[len(Iv):] - sol[len(Iv):].mean()

    # target lengths, the best-fit closed curve: tangents from the cumulative turning, lengths closed in the l-weighted sense
    # (turning at B[i] comes before edge i)
    lstar = np.exp(0.5 * (u_b + np.roll(u_b, -1))) * l
    phi = np.cumsum(kt)
    Tt = np.vstack([np.cos(phi), np.sin(phi)])
    Ninv = l
    m = (Tt * Ninv) @ Tt.T
    lt = lstar - Ninv * (Tt.T @ (np.linalg.solve(m, Tt @ lstar)))
    gamma = np.vstack([np.zeros(2), np.cumsum((lt * Tt).T, axis=0)[:-1]])

    # extend: real part harmonic, imaginary part its conjugate harmonic
    re = np.zeros(n); re[B] = gamma[:, 0]
    re[Iv] = solve_ii(-(Aib @ gamma[:, 0]))
    h = np.zeros(n)
    h[B] = 0.5 * (re[np.roll(B, -1)] - re[np.roll(B, 1)])
    sol = solve_full(np.concatenate([h[Iv], h[B]]))
    im = np.zeros(n); im[Iv] = sol[:len(Iv)]; im[B] = sol[len(Iv):]

    # orientation: the conjugate follows the curve's imaginary part up to sign; triangles come out counter-clockwise
    uv = np.column_stack([re, im])
    d1 = uv[T[:, 1]] - uv[T[:, 0]]; d2 = uv[T[:, 2]] - uv[T[:, 0]]
    if np.median(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) < 0:
        uv[:, 1] *= -1
    uv -= uv.mean(0)

    # the scale factor per vertex the map ended with: area in the plane over area on the surface, per vertex
    a3 = 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    d1 = uv[T[:, 1]] - uv[T[:, 0]]; d2 = uv[T[:, 2]] - uv[T[:, 0]]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    A3 = np.bincount(T.ravel(), np.repeat(a3, 3), minlength=n)
    A2 = np.bincount(T.ravel(), np.repeat(a2, 3), minlength=n)
    u = 0.5 * np.log(A2 / A3)
    return uv, u
