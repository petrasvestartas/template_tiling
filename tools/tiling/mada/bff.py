"""Boundary First Flattening (Sawhney & Crane, ACM TOG 2017) and 2D-to-3D running-bond tiling comparison.

Directly calls GeometryCollective's upstream C++ `boundary-first-flattening` library (`bff::BFF` & `bff::Distortion`)
and C++20 2D->3D inverse barycentric / GJK mapper wrapped via `nanobind` (`_mada_cpp`).
"""
import numpy as np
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
