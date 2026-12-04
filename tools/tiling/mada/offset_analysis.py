"""Quantitative analysis & test for Deliverable 5, powered by C++20 `geometry-central` & `_mada_cpp`:
  1. Why plain geodesic offset curves on doubly curved surfaces fail to produce a clean masonry tile pattern
     (exact MMP polyhedral geodesics via `geometrycentral::surface::GeodesicAlgorithmExact` -> Jacobi/Riccati curvature
     focusing d(kappa_g)/du = -kappa_g^2 - K -> cut-locus shocks/kinks, plus finite rigid 140x65x20 mm chord sagitta
     L^2|kappa_g|/8 and normal-curvature thickness tilt T*P|kappa_n|/2).
  2. Whether tiles should sit CENTRED ON a course curve (gamma_k) or CENTRED BETWEEN two neighbouring course curves
     ([gamma_k, gamma_{k+1}]): controlled comparison across the doubly curved MADA vault patches & shell.
"""
import numpy as np
import shapely
from shapely.geometry import Polygon

from cpp_ext import _mada_cpp
import masonry_tiling as mt
import signed_distance as sd


def exact_mmp_geodesic_distance(V, F, source_verts):
    """Exact polyhedral MMP geodesic distance on mesh (V, F) via C++ `geometry-central` GeodesicAlgorithmExact."""
    return np.asarray(_mada_cpp.exact_geodesic_distance_gc(
        np.ascontiguousarray(V, dtype=np.float64),
        np.ascontiguousarray(F, dtype=np.int32),
        [int(sv) for sv in source_verts],
    ))


def measure_contour_kinks_deg(polylines, step_m=0.035):
    """Measure turning angles (deg) at tile-width scale along extracted iso-contour polylines."""
    angles = []
    for pts in polylines:
        if len(pts) < 4:
            continue
        s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        if s[-1] < 3.0 * step_m:
            continue
        su = np.arange(0.0, s[-1], step_m)
        if len(su) < 3:
            continue
        pu = np.column_stack([np.interp(su, s, pts[:, k]) for k in range(3)])
        segs = np.diff(pu, axis=0)
        lens = np.linalg.norm(segs, axis=1, keepdims=True)
        valid = lens[:, 0] > 1e-6
        segs = segs[valid] / lens[valid]
        if len(segs) >= 2:
            dots = np.clip(np.einsum("ij,ij->i", segs[:-1], segs[1:]), -1.0, 1.0)
            angles.extend(np.degrees(np.arccos(dots)).tolist())
    if not angles:
        return dict(p50_deg=0.0, p95_deg=0.0, max_deg=0.0)
    arr = np.array(angles)
    return dict(
        p50_deg=float(np.median(arr)),
        p95_deg=float(np.percentile(arr, 95)),
        max_deg=float(np.max(arr)),
    )


def evaluate_tile_set(tiles, domain_poly=None):
    """Compute exact C++20 3D GJK joint/collision statistics, cut counts, starter half-slice counts, and coverage."""
    if not tiles:
        return dict(
            total=0, whole=0, cut=0, starter_sliced=0,
            collisions=0, below_5mm=0, min_mm=0.0, p10_mm=0.0, p50_mm=0.0, p90_mm=0.0, max_mm=0.0,
            coverage_pct=0.0, clashing_indices=set(),
        )
    cts = [t["_cpp"] for t in tiles]
    st = _mada_cpp.evaluate_tile_set_cpp(cts, float(domain_poly.area) if domain_poly is not None else 0.0)
    cov_pct = 100.0
    if domain_poly is not None and domain_poly.area > 1e-6:
        u_fp = shapely.union_all([Polygon(t["verts"][:, :2]).convex_hull for t in tiles])
        cov_pct = float(100.0 * u_fp.intersection(domain_poly).area / domain_poly.area)
    return dict(
        total=int(st.total),
        whole=int(st.whole),
        cut=int(st.cut),
        starter_sliced=int(st.starter_sliced),
        collisions=int(st.collisions),
        below_5mm=int(st.below_5mm),
        min_mm=float(st.min_mm),
        p10_mm=float(st.p10_mm),
        p50_mm=float(st.p50_mm),
        p90_mm=float(st.p90_mm),
        max_mm=float(st.max_mm),
        coverage_pct=cov_pct,
        clashing_indices=set(st.clashing_indices),
    )


def _lay_naive_along_curves(S, h_off, V_mesh, F_mesh, field_cpp, domain_poly, mode="on_curve"):
    cts = _mada_cpp.lay_naive_along_curves_cpp(
        S._cpp, float(h_off),
        np.ascontiguousarray(V_mesh, dtype=np.float64),
        np.ascontiguousarray(F_mesh, dtype=np.int32),
        field_cpp,
        mt.shapely_to_cpp_polys(domain_poly),
        str(mode),
    )
    return [mt.cpp_tile_to_dict(ct) for ct in cts]


def run_offset_and_centering_study(M):
    """Run controlled C++20 experiments on:
      (A) Global top shell: Exact MMP Geodesic Offsets from feet vs Signed Heat Method + Curvature-Seated Courses;
      (B) Doubly curved infill patches: Centred ON Course Curve vs Centred BETWEEN Neighbouring Curves.
    """
    S = M["S"]
    Omega_tiling = mt.build_tiling_domain(M, foot_ext=0.14)
    top_shm = sd.compute_top_course_field(M, mode="smooth_global")
    patch_shm = sd.compute_patch_course_fields(M)

    Vt = np.ascontiguousarray(M["top_surface"]["V"], dtype=np.float64)
    Tt = np.ascontiguousarray(M["top_surface"]["T"], dtype=np.int32)
    foot_sources = sorted({v for ch in top_shm["foot_chains"].values() for v in ch})

    d_geo_top = exact_mmp_geodesic_distance(Vt, Tt, foot_sources)
    geo_field_cpp = _mada_cpp.evaluate_scalar_field_gradients(Vt, Tt, d_geo_top)
    G_geo_top = np.asarray(geo_field_cpp.G)
    N_f_top = np.asarray(geo_field_cpp.N_f)

    pitch = mt.TILE_W + mt.JOINT
    geo_contours_top = []
    for lv in np.arange(pitch, float(d_geo_top.max()), pitch):
        geo_contours_top.extend(sd.extract_course_curves(Vt, Tt, d_geo_top, float(lv), G_geo_top, N_f_top))
    shm_contours_top = []
    for lv in np.arange(pitch, float(top_shm["phi"].max()), pitch):
        shm_contours_top.extend(sd.extract_course_curves(Vt, Tt, top_shm["phi"], float(lv), top_shm["G"], top_shm["N_f"]))

    kinks_geo_top = measure_contour_kinks_deg(geo_contours_top)
    kinks_shm_top = measure_contour_kinks_deg(shm_contours_top)

    tiles_top_plain = _lay_naive_along_curves(
        S, mt.OFFSET[3], Vt, Tt, geo_field_cpp, M["Omega"], mode="plain_offset_between"
    )
    tiles_top_on_curve = _lay_naive_along_curves(
        S, mt.OFFSET[3], Vt, Tt, top_shm["_cpp"], M["Omega"], mode="on_curve"
    )
    tiles_top_between = mt.tile_field_domain(
        S, mt.OFFSET[3], Vt, Tt, top_shm, M["Omega"], layer_id=3, group_name="top_between"
    )

    stats_top_plain = evaluate_tile_set(tiles_top_plain, M["Omega"])
    stats_top_on = evaluate_tile_set(tiles_top_on_curve, M["Omega"])
    stats_top_between = evaluate_tile_set(tiles_top_between, M["Omega"])

    _, rib2_fp = mt.tile_ribs_layer2(M, Omega_tiling)
    rib2_excl = rib2_fp.buffer(mt.JOINT + 0.0030, join_style=2)

    agg_on, agg_between = [], []
    patch_examples = {}
    for f in sorted(M["patches"]):
        p = M["patches"][f]
        p_dom = p["poly"].difference(rib2_excl)
        Vp = S.offset_point(p["V"][:, :2], mt.OFFSET[2])
        pf = patch_shm[f]
        t_on = _lay_naive_along_curves(S, mt.OFFSET[2], Vp, p["T"], pf["_cpp"], p_dom, mode="on_curve")
        t_bw = mt.tile_field_domain(S, mt.OFFSET[2], Vp, p["T"], pf, p_dom, layer_id=2, group_name=f"p_{f}")
        agg_on.extend(t_on)
        agg_between.extend(t_bw)
        if f in (27, 35):
            patch_examples[f] = dict(on=t_on, between=t_bw, V=Vp, T=p["T"], pf=pf, dom=p_dom)

    return dict(
        kinks_geo_top=kinks_geo_top,
        kinks_shm_top=kinks_shm_top,
        geo_contours_top=geo_contours_top,
        shm_contours_top=shm_contours_top,
        top_plain=(tiles_top_plain, stats_top_plain),
        top_on_curve=(tiles_top_on_curve, stats_top_on),
        top_between=(tiles_top_between, stats_top_between),
        patches_on_stats=evaluate_tile_set(agg_on),
        patches_between_stats=evaluate_tile_set(agg_between),
        patch_examples=patch_examples,
    )
