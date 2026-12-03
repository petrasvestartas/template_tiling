"""3D solid masonry brick extrusion and bridges to `template_tiling` (`mada` SHM & `stereotomy`)."""

from __future__ import annotations

import os
import sys
from typing import Any, Literal, Optional, Sequence

import numpy as np
from compas.datastructures import Mesh
from compas.geometry import Point, Vector
from scipy.interpolate import RBFInterpolator
from shapely.geometry import Polygon

from .loaders import ChayouTMeshData
from .milp_pairing import PairingResult

TOOLS_TILING_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MADA_DIR = os.path.join(TOOLS_TILING_DIR, "mada")
if TOOLS_TILING_DIR not in sys.path:
    sys.path.insert(0, TOOLS_TILING_DIR)
if MADA_DIR not in sys.path:
    sys.path.insert(0, MADA_DIR)

_MADA_CACHE: dict[str, Any] = {}


def _get_mada_modules():
    """Import `mada/catalan_nurbs.py` and `mada/masonry_tiling.py` without `cpp_ext` name clash."""
    if _MADA_CACHE:
        return _MADA_CACHE["catalan_nurbs"], _MADA_CACHE["masonry_tiling"]
    import importlib.util

    prev_cpp_ext = sys.modules.get("cpp_ext")
    spec = importlib.util.spec_from_file_location("_mada_cpp_ext_isolated", os.path.join(MADA_DIR, "cpp_ext.py"))
    mada_cpp_ext = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(mada_cpp_ext)
    sys.modules["cpp_ext"] = mada_cpp_ext
    try:
        import catalan_nurbs
        import masonry_tiling
    finally:
        if prev_cpp_ext is not None:
            sys.modules["cpp_ext"] = prev_cpp_ext
    _MADA_CACHE["catalan_nurbs"] = catalan_nurbs
    _MADA_CACHE["masonry_tiling"] = masonry_tiling
    return catalan_nurbs, masonry_tiling


def _polygon_to_prism_mesh(
    pts_2d: np.ndarray,
    origin: np.ndarray,
    ex: np.ndarray,
    ey: np.ndarray,
    ez: np.ndarray,
    thickness: float,
    attrs: dict[str, Any],
) -> Optional[Mesh]:
    """Lift a counter-clockwise 2D convex/simple polygon into a closed 3D right prism COMPAS `Mesh`."""
    if len(pts_2d) < 3:
        return None
    poly = Polygon(pts_2d)
    if not poly.is_valid:
        poly = poly.buffer(0.0)
    if poly.is_empty or poly.area < 1e-8:
        return None
    # Use convex hull so C++ convex-polyhedron SAT / GJK collision queries remain exact
    hull = poly.convex_hull
    if hull.geom_type != "Polygon" or hull.area < 1e-8:
        return None
    coords = np.asarray(hull.exterior.coords[:-1], dtype=np.float64)
    # Ensure counter-clockwise orientation in (ex, ey) so outward face normals point away from interior
    signed_a = 0.5 * float(np.sum(coords[:, 0] * np.roll(coords[:, 1], -1) - np.roll(coords[:, 0], -1) * coords[:, 1]))
    if signed_a < 0.0:
        coords = coords[::-1]

    k = len(coords)
    if k < 3:
        return None
    p_mid = origin[None, :] + coords[:, 0:1] * ex[None, :] + coords[:, 1:2] * ey[None, :]
    p_bot = p_mid - 0.5 * float(thickness) * ez[None, :]
    p_top = p_mid + 0.5 * float(thickness) * ez[None, :]
    verts = np.vstack([p_bot, p_top]).tolist()

    faces: list[list[int]] = [
        list(range(k - 1, -1, -1)),       # bottom face (-ez outward)
        list(range(k, 2 * k)),            # top face (+ez outward)
    ]
    for i in range(k):
        j = (i + 1) % k
        faces.append([i, j, k + j, k + i])

    m = Mesh.from_vertices_and_faces(verts, faces)
    c3 = origin + float(hull.centroid.x) * ex + float(hull.centroid.y) * ey
    bmin, bmax = coords.min(axis=0), coords.max(axis=0)
    dims = [float(bmax[0] - bmin[0]), float(bmax[1] - bmin[1]), float(thickness)]
    m.attributes.update(attrs)
    m.attributes.update(
        {
            "dims": dims,
            "surface_normal": Vector(*ez.tolist()),
            "volume": float(hull.area * thickness),
            "centroid": Point(*c3.tolist()),
        }
    )
    return m


def _principal_grid_angle(mesh: Mesh) -> float:
    """Estimate dominant quad-edge tangent azimuth in XY (rad) so A/B herringbone families split cleanly."""
    angs = []
    for u, v in mesh.edges():
        d = np.asarray(mesh.vertex_coordinates(v), dtype=np.float64) - np.asarray(mesh.vertex_coordinates(u), dtype=np.float64)
        if np.hypot(d[0], d[1]) > 1e-6:
            # 4-fold directional average (mod pi/2)
            angs.append(4.0 * float(np.arctan2(d[1], d[0])))
    if not angs:
        return 0.0
    mean_4 = float(np.arctan2(np.mean(np.sin(angs)), np.mean(np.cos(angs))))
    return 0.25 * mean_4


def count_brick_collisions(bricks: Sequence[Mesh], tol: float = 1e-4) -> int:
    """Count colliding 3D brick pairs via C++23 Laika `SpatialRTree` SAT engine."""
    if not bricks:
        return 0
    from stereotomy import count_collisions

    return int(count_collisions(bricks, same_layer=False, tol=float(tol)))


def extrude_paired_bricks(
    mesh: Mesh,
    pairing: PairingResult,
    thickness: float = 0.025,
    mortar: float = 0.007,
    cull_collisions: bool = True,
    clip_to_domain: bool = False,
) -> list[Mesh]:
    """Extrude MILP-paired 2:1 dimers and 1:1 monomer half-bricks into solid 3D COMPAS `Mesh` prisms."""
    vcoords = {int(v): np.asarray(mesh.vertex_coordinates(v), dtype=np.float64) for v in mesh.vertices()}
    ref_ang = _principal_grid_angle(mesh)
    bricks: list[Mesh] = []
    brick_idx = 0

    # 1. Extrude matched 2:1 full bricks
    for f1, f2 in pairing.paired_edges:
        fv1 = [int(v) for v in mesh.face_vertices(f1)]
        fv2 = [int(v) for v in mesh.face_vertices(f2)]
        shared = set(fv1) & set(fv2)
        n1, n2 = len(fv1), len(fv2)
        i1 = next((i for i in range(n1) if fv1[i] in shared and fv1[(i + 1) % n1] in shared), None)
        if i1 is None:
            continue
        u_sh, v_sh = fv1[i1], fv1[(i1 + 1) % n1]
        if v_sh not in fv2:
            continue
        j2 = fv2.index(v_sh)
        merged_v = (
            [fv1[(i1 + k) % n1] for k in range(1, n1)]
            + [u_sh]
            + [fv2[(j2 + k) % n2] for k in range(2, n2)]
        )
        pts3 = np.array([vcoords[u] for u in merged_v], dtype=np.float64)
        origin = pts3.mean(axis=0)

        nf1 = np.asarray(mesh.face_normal(f1), dtype=np.float64) * float(mesh.face_area(f1))
        nf2 = np.asarray(mesh.face_normal(f2), dtype=np.float64) * float(mesh.face_area(f2))
        ez = nf1 + nf2
        ez_norm = float(np.linalg.norm(ez))
        if ez_norm < 1e-12:
            continue
        ez /= ez_norm

        c1 = np.asarray(mesh.face_centroid(f1), dtype=np.float64)
        c2 = np.asarray(mesh.face_centroid(f2), dtype=np.float64)
        ex = (c2 - c1) - float(np.dot(c2 - c1, ez)) * ez
        if np.linalg.norm(ex) < 1e-12:
            ex = pts3[1] - pts3[0] - float(np.dot(pts3[1] - pts3[0], ez)) * ez
        ex /= max(float(np.linalg.norm(ex)), 1e-12)
        ey = np.cross(ez, ex)
        ey /= max(float(np.linalg.norm(ey)), 1e-12)

        rel = pts3 - origin[None, :]
        pts2 = np.column_stack([rel @ ex, rel @ ey])
        poly2 = Polygon(pts2)
        if not poly2.is_valid:
            poly2 = poly2.buffer(0.0)
        if mortar > 0.0:
            inset = poly2.buffer(-0.5 * float(mortar), join_style=2)
            if not inset.is_empty and inset.area > 0.15 * poly2.area:
                if inset.geom_type == "MultiPolygon":
                    inset = max(inset.geoms, key=lambda g: g.area)
                poly2 = inset

        # Intrinsic orientation family ("A" vs "B"): use annular ring/meridian topology if present, else XY grid angle
        nth_ann = mesh.attributes.get("n_theta")
        if nth_ann:
            same_ring = (int(f1) // int(nth_ann)) == (int(f2) // int(nth_ann))
            if pairing.mode == "running_bond":
                btype = "A" if ((int(f1) // int(nth_ann)) % 2 == 0) else "B"
            else:
                btype = "A" if same_ring else "B"
        else:
            ang_xy = (float(np.arctan2(ex[1], ex[0])) - ref_ang) % np.pi
            btype = "A" if (ang_xy < 0.25 * np.pi or ang_xy >= 0.75 * np.pi) else "B"

        bm = _polygon_to_prism_mesh(
            np.asarray(poly2.exterior.coords[:-1], dtype=np.float64),
            origin,
            ex,
            ey,
            ez,
            thickness=thickness,
            attrs={
                "brick_type": btype,
                "is_monomer": False,
                "layer": 0,
                "course_idx": 0,
                "brick_idx": brick_idx,
                "clipped": False,
                "mortar": float(mortar),
                "source_faces": [int(f1), int(f2)],
            },
        )
        if bm is not None:
            bricks.append(bm)
            brick_idx += 1

    # 2. Extrude unmatched 1:1 monomer half-bricks
    for f in pairing.monomer_faces:
        fv = [int(v) for v in mesh.face_vertices(f)]
        pts3 = np.array([vcoords[u] for u in fv], dtype=np.float64)
        origin = pts3.mean(axis=0)
        ez = np.asarray(mesh.face_normal(f), dtype=np.float64)
        if np.linalg.norm(ez) < 1e-12:
            continue
        ez /= float(np.linalg.norm(ez))
        ex = pts3[1] - pts3[0] - float(np.dot(pts3[1] - pts3[0], ez)) * ez
        ex /= max(float(np.linalg.norm(ex)), 1e-12)
        ey = np.cross(ez, ex)
        ey /= max(float(np.linalg.norm(ey)), 1e-12)

        rel = pts3 - origin[None, :]
        pts2 = np.column_stack([rel @ ex, rel @ ey])
        poly2 = Polygon(pts2)
        if not poly2.is_valid:
            poly2 = poly2.buffer(0.0)
        if mortar > 0.0:
            inset = poly2.buffer(-0.5 * float(mortar), join_style=2)
            if not inset.is_empty and inset.area > 0.15 * poly2.area:
                if inset.geom_type == "MultiPolygon":
                    inset = max(inset.geoms, key=lambda g: g.area)
                poly2 = inset

        bm = _polygon_to_prism_mesh(
            np.asarray(poly2.exterior.coords[:-1], dtype=np.float64),
            origin,
            ex,
            ey,
            ez,
            thickness=thickness,
            attrs={
                "brick_type": "M",
                "is_monomer": True,
                "layer": 0,
                "course_idx": 0,
                "brick_idx": brick_idx,
                "clipped": True,
                "mortar": float(mortar),
                "source_faces": [int(f)],
            },
        )
        if bm is not None:
            bricks.append(bm)
            brick_idx += 1

    domain_poly = mesh.attributes.get("domain_polygon") if clip_to_domain else None
    surf_rbf = mesh.attributes.get("surface_rbf") if clip_to_domain else None
    if domain_poly is not None and surf_rbf is not None:
        # Exact smooth-surface vertex-normal tapered extrusion & razor-flush domain clipping:
        # eliminates chord-sagitta jumps between orthogonal 2:1 bricks on steeply inclined funnels!
        def _eval_surf_and_normal(xy_q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            eps = 1e-3
            z_q = surf_rbf(xy_q)
            zx = (surf_rbf(xy_q + [eps, 0.0]) - surf_rbf(xy_q - [eps, 0.0])) / (2.0 * eps)
            zy = (surf_rbf(xy_q + [0.0, eps]) - surf_rbf(xy_q - [0.0, eps])) / (2.0 * eps)
            n_q = np.column_stack([-zx, -zy, np.ones_like(z_q)])
            n_q /= np.maximum(np.linalg.norm(n_q, axis=1, keepdims=True), 1e-12)
            return np.column_stack([xy_q, z_q]), n_q

        # Estimate characteristic quad edge length so boundary-facing brick edges extend cleanly across arch margins
        sample_elens = [
            float(np.linalg.norm(vcoords[int(u)][:2] - vcoords[int(v)][:2]))
            for u, v in list(mesh.edges())[:64]
        ]
        ext_reach = 0.82 * float(np.median(sample_elens)) if sample_elens else 0.09
        bnd_edge_set: set[tuple[int, int]] = set()
        for u_e, v_e in mesh.edges():
            if mesh.is_edge_on_boundary((u_e, v_e)):
                bnd_edge_set.add((min(int(u_e), int(v_e)), max(int(u_e), int(v_e))))

        bricks = []
        items: list[tuple[list[int], bool, str]] = []
        for f1, f2 in pairing.paired_edges:
            fv1 = [int(v) for v in mesh.face_vertices(f1)]
            fv2 = [int(v) for v in mesh.face_vertices(f2)]
            shared = set(fv1) & set(fv2)
            n1, n2 = len(fv1), len(fv2)
            i1 = next((i for i in range(n1) if fv1[i] in shared and fv1[(i + 1) % n1] in shared), None)
            if i1 is None:
                continue
            u_sh, v_sh = fv1[i1], fv1[(i1 + 1) % n1]
            if v_sh not in fv2:
                continue
            j2 = fv2.index(v_sh)
            mv = [fv1[(i1 + k) % n1] for k in range(1, n1)] + [u_sh] + [fv2[(j2 + k) % n2] for k in range(2, n2)]
            c1 = np.asarray(mesh.face_centroid(f1), dtype=np.float64)
            c2 = np.asarray(mesh.face_centroid(f2), dtype=np.float64)
            ang_xy = (float(np.arctan2(c2[1] - c1[1], c2[0] - c1[0])) - ref_ang) % np.pi
            bt = "A" if (ang_xy < 0.25 * np.pi or ang_xy >= 0.75 * np.pi) else "B"
            items.append((mv, False, bt))
        for f in pairing.monomer_faces:
            items.append(([int(v) for v in mesh.face_vertices(f)], True, "M"))

        from shapely.geometry import Point as ShPoint, box as sh_box
        from shapely.ops import unary_union

        mesh_faces_union = unary_union(
            [Polygon([vcoords[int(v)][:2] for v in mesh.face_vertices(fk)]) for fk in mesh.faces()]
        ).buffer(1e-4)
        bnd_curve = domain_poly.boundary

        def _grad_z_at(xy_pt: np.ndarray) -> np.ndarray:
            eps = 1e-3
            q = np.asarray(xy_pt, dtype=np.float64).reshape(1, 2)
            zx = float((surf_rbf(q + [eps, 0.0])[0] - surf_rbf(q - [eps, 0.0])[0]) / (2.0 * eps))
            zy = float((surf_rbf(q + [0.0, eps])[0] - surf_rbf(q - [0.0, eps])[0]) / (2.0 * eps))
            return np.array([zx, zy], dtype=np.float64)

        def _densify_ring_with_bnd_flags(c2: np.ndarray, max_seg: float = 0.045) -> tuple[np.ndarray, np.ndarray]:
            pts_out: list[np.ndarray] = []
            on_bnd_out: list[bool] = []
            k0 = len(c2)
            v_bnd = [bool(bnd_curve.distance(ShPoint(float(p[0]), float(p[1]))) < 1.8e-3) for p in c2]
            for i in range(k0):
                pa, pb = c2[i], c2[(i + 1) % k0]
                ba, bb = v_bnd[i], v_bnd[(i + 1) % k0]
                seg_len = float(np.linalg.norm(pb - pa))
                n_sub = max(1, int(np.ceil(seg_len / max_seg)))
                mid_p = 0.5 * (pa + pb)
                edge_is_bnd = ba and bb and (bnd_curve.distance(ShPoint(float(mid_p[0]), float(mid_p[1]))) < 2.5e-3)
                for s_i in range(n_sub):
                    t = s_i / float(n_sub)
                    pt = (1.0 - t) * pa + t * pb
                    pts_out.append(pt)
                    on_bnd_out.append(ba if s_i == 0 else edge_is_bnd)
            return np.asarray(pts_out, dtype=np.float64), np.asarray(on_bnd_out, dtype=bool)

        poly_records: list[dict[str, Any]] = []
        for mv, is_mono, bt in items:
            xy_raw = np.array([vcoords[u][:2] for u in mv], dtype=np.float64)
            raw_poly = Polygon(xy_raw)
            if not raw_poly.is_valid:
                raw_poly = raw_poly.buffer(0.0)
            if raw_poly.is_empty or raw_poly.area < 1e-8:
                continue
            sa_mv = 0.5 * float(
                np.sum(xy_raw[:, 0] * np.roll(xy_raw[:, 1], -1) - np.roll(xy_raw[:, 0], -1) * xy_raw[:, 1])
            )
            mv_ccw = list(mv) if sa_mv >= 0.0 else list(mv)[::-1]
            xy_ccw = xy_raw if sa_mv >= 0.0 else xy_raw[::-1]
            m_v = len(mv_ccw)
            poly_in = sh_box(
                float(xy_ccw[:, 0].min() - 0.5),
                float(xy_ccw[:, 1].min() - 0.5),
                float(xy_ccw[:, 0].max() + 0.5),
                float(xy_ccw[:, 1].max() + 0.5),
            )
            for ke in range(m_v):
                ua, ub = int(mv_ccw[ke]), int(mv_ccw[(ke + 1) % m_v])
                pa, pb = xy_ccw[ke], xy_ccw[(ke + 1) % m_v]
                de = pb - pa
                le = float(np.linalg.norm(de))
                if le < 1e-9:
                    continue
                t_hat = de / le
                n_in = np.array([-t_hat[1], t_hat[0]], dtype=np.float64)
                is_bnd_e = (min(ua, ub), max(ua, ub)) in bnd_edge_set
                if is_bnd_e:
                    probe = 0.5 * (pa + pb) - 0.004 * n_in
                    pt_p = ShPoint(float(probe[0]), float(probe[1]))
                    needs_ext = domain_poly.contains(pt_p) and not mesh_faces_union.contains(pt_p)
                    off_e = -0.5 * ext_reach if needs_ext else 0.0
                elif mortar > 0.0:
                    # Exact 3D tangent-plane foreshortening: delta_xy = (0.5 * mortar) / sqrt(1 + (grad_z . n_in)^2)
                    # + small concave normal-convergence margin so 3D joints stay uniform & collision-free everywhere!
                    gz = _grad_z_at(0.5 * (pa + pb))
                    nz_e = 1.0 / float(np.sqrt(1.0 + float(gz @ gz)))
                    off_e = (0.58 * float(mortar)) / max(nz_e, 0.35)
                else:
                    off_e = 0.0
                p0_hp = pa + off_e * n_in
                hp = Polygon(
                    [
                        p0_hp - 2.0 * t_hat,
                        p0_hp + 2.0 * t_hat,
                        p0_hp + 2.0 * t_hat + 2.0 * n_in,
                        p0_hp - 2.0 * t_hat + 2.0 * n_in,
                    ]
                )
                poly_in = poly_in.intersection(hp)
                if poly_in.is_empty:
                    break
            if poly_in.is_empty:
                continue
            inter = domain_poly.intersection(poly_in)
            if inter.is_empty:
                continue
            # Mark `clipped` strictly when sliced by the boundary polygon (never cut interior bricks!)
            was_clipped = inter.area < 0.965 * poly_in.area
            geoms = list(inter.geoms) if inter.geom_type == "MultiPolygon" else [inter]
            for g in geoms:
                if g.area >= 1.2e-5:
                    poly_records.append({"poly": g, "bt": bt, "is_mono": bool(is_mono), "clipped": bool(was_clipped)})

        def _build_tapered_brick(rec: dict[str, Any], b_idx: int) -> Optional[Mesh]:
            g = rec["poly"]
            g_clean = g.simplify(7e-4, preserve_topology=True)
            if g_clean.geom_type != "Polygon" or g_clean.area < 1.2e-5:
                g_clean = g.convex_hull
            if g_clean.geom_type != "Polygon" or g_clean.area < 1.2e-5:
                return None
            c2_raw = np.asarray(g_clean.exterior.coords[:-1], dtype=np.float64)
            if len(c2_raw) >= 3:
                keep = np.linalg.norm(np.roll(c2_raw, -1, axis=0) - c2_raw, axis=1) > 1e-5
                c2_raw = c2_raw[keep]
            sa = 0.5 * float(
                np.sum(c2_raw[:, 0] * np.roll(c2_raw[:, 1], -1) - np.roll(c2_raw[:, 0], -1) * c2_raw[:, 1])
            )
            if sa < 0.0:
                c2_raw = c2_raw[::-1]
            if len(c2_raw) < 3:
                return None

            c2, on_bnd = _densify_ring_with_bnd_flags(c2_raw, max_seg=0.048)
            k = len(c2)
            p_mid, nrm = _eval_surf_and_normal(c2)
            p_bot = p_mid - 0.5 * float(thickness) * nrm
            p_top = p_mid + 0.5 * float(thickness) * nrm
            # Enforce exact PLUMB VERTICAL cut walls (`dx=0, dy=0`) along every boundary-polygon cut vertex!
            if np.any(on_bnd):
                vz = 0.5 * float(thickness) / np.maximum(nrm[on_bnd, 2], 0.42)
                p_bot[on_bnd, 0] = c2[on_bnd, 0]
                p_bot[on_bnd, 1] = c2[on_bnd, 1]
                p_bot[on_bnd, 2] = p_mid[on_bnd, 2] - vz
                p_top[on_bnd, 0] = c2[on_bnd, 0]
                p_top[on_bnd, 1] = c2[on_bnd, 1]
                p_top[on_bnd, 2] = p_mid[on_bnd, 2] + vz

            faces = [list(range(k - 1, -1, -1)), list(range(k, 2 * k))] + [
                [i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)
            ]
            bm = Mesh.from_vertices_and_faces(np.vstack([p_bot, p_top]).tolist(), faces)
            rp = g_clean.representative_point()
            c3, nc3 = _eval_surf_and_normal(np.array([[float(rp.x), float(rp.y)]]))
            bm.attributes.update(
                {
                    "brick_type": rec["bt"],
                    "is_monomer": rec["is_mono"],
                    "layer": 0,
                    "course_idx": 0,
                    "brick_idx": b_idx,
                    "clipped": rec["clipped"],
                    "mortar": float(mortar),
                    "dims": [0.22, 0.11, float(thickness)],
                    "surface_normal": Vector(*nc3[0].tolist()),
                    "volume": float(g_clean.area * thickness / max(float(nc3[0, 2]), 0.35)),
                    "centroid": Point(*c3[0].tolist()),
                }
            )
            return bm

        active_recs: list[dict[str, Any]] = []
        for rec in poly_records:
            bm = _build_tapered_brick(rec, len(bricks))
            if bm is not None:
                bricks.append(bm)
                active_recs.append(rec)

        # If any 3D convex-hull pair still grazes at a sharp arch inflection, adjust ONLY along grid-aligned
        # joint directions (never diagonal corner chops, and never marking interior bricks as clipped!)
        if cull_collisions and count_brick_collisions(bricks) > 0:
            from stereotomy import count_collisions

            ang_g = _principal_grid_angle(mesh)
            g_axes = [
                np.array([np.cos(ang_g), np.sin(ang_g)], dtype=np.float64),
                np.array([-np.sin(ang_g), np.cos(ang_g)], dtype=np.float64),
            ]
            for _it in range(6):
                if count_brick_collisions(bricks) == 0:
                    break
                cens = np.array([np.array([m.vertex_coordinates(vk) for vk in m.vertices()]).mean(axis=0) for m in bricks])
                changed: set[int] = set()
                for i in range(len(bricks)):
                    for j in range(i + 1, len(bricks)):
                        if np.linalg.norm(cens[i, :2] - cens[j, :2]) < 0.38:
                            if count_collisions([bricks[i], bricks[j]], same_layer=False, tol=1e-4) > 0:
                                pi, pj = active_recs[i]["poly"], active_recs[j]["poly"]
                                ci_p, cj_p = pi.centroid, pj.centroid
                                dv = np.array([cj_p.x - ci_p.x, cj_p.y - ci_p.y], dtype=np.float64)
                                # Snap separation axis strictly to the dominant grid axis (zero 45-deg diagonal corner cuts!)
                                best_ax = max(g_axes, key=lambda ga: abs(float(np.dot(dv, ga))))
                                ax = best_ax if float(np.dot(dv, best_ax)) >= 0.0 else -best_ax
                                perp = np.array([-ax[1], ax[0]], dtype=np.float64)
                                ci_c = np.asarray(pi.exterior.coords[:-1], dtype=np.float64)
                                cj_c = np.asarray(pj.exterior.coords[:-1], dtype=np.float64)
                                s_i = float(np.max(ci_c @ ax))
                                s_j = float(np.min(cj_c @ ax))
                                shave = 0.0022
                                p_i = (s_i - shave) * ax
                                p_j = (s_j + shave) * ax
                                hp_i = Polygon([p_i - 3.0 * perp, p_i + 3.0 * perp, p_i + 3.0 * perp - 3.0 * ax, p_i - 3.0 * perp - 3.0 * ax])
                                hp_j = Polygon([p_j - 3.0 * perp, p_j + 3.0 * perp, p_j + 3.0 * perp + 3.0 * ax, p_j - 3.0 * perp + 3.0 * ax])
                                ni_p = pi.intersection(hp_i)
                                nj_p = pj.intersection(hp_j)
                                if ni_p.area > 0.35 * pi.area and nj_p.area > 0.35 * pj.area:
                                    if ni_p.geom_type == "MultiPolygon":
                                        ni_p = max(ni_p.geoms, key=lambda g: g.area)
                                    if nj_p.geom_type == "MultiPolygon":
                                        nj_p = max(nj_p.geoms, key=lambda g: g.area)
                                    active_recs[i]["poly"] = ni_p
                                    active_recs[j]["poly"] = nj_p
                                    changed.add(i)
                                    changed.add(j)
                if not changed:
                    break
                for idx_c in changed:
                    nbm = _build_tapered_brick(active_recs[idx_c], idx_c)
                    if nbm is not None:
                        bricks[idx_c] = nbm
        pairing.bricks = bricks
        pairing.collisions = count_brick_collisions(bricks)
        return bricks
    elif domain_poly is not None:
        trimmed: list[Mesh] = []
        for bm in bricks:
            v_arr = np.array([bm.vertex_coordinates(v) for v in bm.vertices()], dtype=np.float64)
            fp_xy = Polygon(v_arr[:, :2]).convex_hull
            if not domain_poly.intersects(fp_xy):
                continue
            inter = domain_poly.intersection(fp_xy)
            if inter.is_empty or inter.area < 0.10 * fp_xy.area:
                continue
            if inter.area >= 0.985 * fp_xy.area:
                bm.attributes["brick_idx"] = len(trimmed)
                trimmed.append(bm)
                continue
            if inter.geom_type == "MultiPolygon":
                inter = max(inter.geoms, key=lambda g: g.area)
            ez = np.asarray(bm.attributes.get("surface_normal", [0.0, 0.0, 1.0]), dtype=np.float64)
            ez /= max(float(np.linalg.norm(ez)), 1e-12)
            if abs(ez[2]) < 0.15:
                bm.attributes["brick_idx"] = len(trimmed)
                trimmed.append(bm)
                continue
            origin = v_arr.mean(axis=0)
            ex = np.array([1.0, 0.0, 0.0]) - ez[0] * ez
            if np.linalg.norm(ex) < 1e-6:
                ex = np.array([0.0, 1.0, 0.0]) - ez[1] * ez
            ex /= float(np.linalg.norm(ex))
            ey = np.cross(ez, ex)
            ey /= float(np.linalg.norm(ey))
            xy_c = np.asarray(inter.exterior.coords[:-1], dtype=np.float64)
            z_c = origin[2] - ((xy_c[:, 0] - origin[0]) * ez[0] + (xy_c[:, 1] - origin[1]) * ez[1]) / ez[2]
            rel = np.column_stack([xy_c, z_c]) - origin[None, :]
            cm_new = _polygon_to_prism_mesh(
                np.column_stack([rel @ ex, rel @ ey]),
                origin,
                ex,
                ey,
                ez,
                thickness=thickness,
                attrs={
                    "brick_type": str(bm.attributes.get("brick_type", "A")),
                    "is_monomer": bool(bm.attributes.get("is_monomer", False)),
                    "layer": 0,
                    "course_idx": 0,
                    "brick_idx": len(trimmed),
                    "clipped": True,
                    "mortar": float(mortar),
                },
            )
            if cm_new is not None:
                trimmed.append(cm_new)
        bricks = trimmed

    if cull_collisions and count_brick_collisions(bricks) > 0:
        from stereotomy import cull_bricks

        meta_by_idx = {int(m.attributes["brick_idx"]): dict(m.attributes) for m in bricks}
        res_cull = cull_bricks(bricks, mode="bisect", mortar=0.002, same_layer=False, min_volume_ratio=0.01)
        bricks = []
        for cm in res_cull.bricks:
            bi = int(cm.attributes.get("brick_idx", -1))
            if bi in meta_by_idx:
                saved = meta_by_idx[bi]
                cm.attributes["brick_type"] = saved["brick_type"]
                cm.attributes["is_monomer"] = saved["is_monomer"]
                cm.attributes["clipped"] = saved.get("clipped", False)
            bricks.append(cm)
        if count_brick_collisions(bricks) > 0:
            meta2 = {int(m.attributes["brick_idx"]): dict(m.attributes) for m in bricks}
            res_c2 = cull_bricks(bricks, mode="bisect", mortar=0.002, same_layer=False, min_volume_ratio=0.01)
            bricks = []
            for cm in res_c2.bricks:
                bi = int(cm.attributes.get("brick_idx", -1))
                if bi in meta2:
                    saved = meta2[bi]
                    cm.attributes["brick_type"] = saved["brick_type"]
                    cm.attributes["is_monomer"] = saved["is_monomer"]
                    cm.attributes["clipped"] = saved.get("clipped", False)
                bricks.append(cm)

    pairing.bricks = bricks
    pairing.collisions = count_brick_collisions(bricks)
    return bricks


def extrude_tmesh_bricks(
    tmesh_data: ChayouTMeshData,
    thickness: float = 0.025,
    mortar_extra: float = 0.0,
    cull_collisions: bool = True,
) -> list[Mesh]:
    """Directly extrude the pre-existing `deg >= 6` dimers and `deg == 4` monomers of a Chaoyu T-mesh."""
    V = tmesh_data.V
    F = tmesh_data.F
    ref_ang = _principal_grid_angle(tmesh_data.quad_mesh)
    bricks: list[Mesh] = []
    brick_idx = 0

    for fi in sorted(tmesh_data.dimer_faces + tmesh_data.monomer_faces):
        fv = F[fi]
        is_mono = fi in tmesh_data.monomer_faces
        pts3 = V[fv]
        origin = pts3.mean(axis=0)
        ez = np.zeros(3, dtype=np.float64)
        for k in range(len(pts3)):
            ez += np.cross(pts3[k] - origin, pts3[(k + 1) % len(pts3)] - origin)
        if np.linalg.norm(ez) < 1e-12:
            continue
        ez /= float(np.linalg.norm(ez))

        # PCA in tangent plane to find brick major axis ex
        rel = pts3 - origin[None, :]
        rel_tan = rel - np.outer(rel @ ez, ez)
        _, _, vt = np.linalg.svd(rel_tan, full_matrices=False)
        ex = vt[0] - float(np.dot(vt[0], ez)) * ez
        ex /= max(float(np.linalg.norm(ex)), 1e-12)
        ey = np.cross(ez, ex)
        ey /= max(float(np.linalg.norm(ey)), 1e-12)

        pts2 = np.column_stack([rel @ ex, rel @ ey])
        poly2 = Polygon(pts2)
        if not poly2.is_valid:
            poly2 = poly2.buffer(0.0)
        if mortar_extra > 0.0:
            inset = poly2.buffer(-0.5 * float(mortar_extra), join_style=2)
            if not inset.is_empty and inset.area > 0.2 * poly2.area:
                poly2 = inset

        ang_xy = (float(np.arctan2(ex[1], ex[0])) - ref_ang) % np.pi
        btype = "M" if is_mono else ("A" if (ang_xy < 0.25 * np.pi or ang_xy >= 0.75 * np.pi) else "B")

        bm = _polygon_to_prism_mesh(
            np.asarray(poly2.exterior.coords[:-1], dtype=np.float64),
            origin,
            ex,
            ey,
            ez,
            thickness=thickness,
            attrs={
                "brick_type": btype,
                "is_monomer": bool(is_mono),
                "layer": 0,
                "course_idx": 0,
                "brick_idx": brick_idx,
                "clipped": bool(is_mono),
                "mortar": max(float(mortar_extra), 0.006),
            },
        )
        if bm is not None:
            bricks.append(bm)
            brick_idx += 1

    if cull_collisions and count_brick_collisions(bricks) > 0:
        from stereotomy import cull_bricks

        meta_by_idx = {int(m.attributes["brick_idx"]): dict(m.attributes) for m in bricks}
        res_cull = cull_bricks(bricks, mode="bisect", mortar=0.005, same_layer=False)
        bricks = []
        for cm in res_cull.bricks:
            bi = int(cm.attributes.get("brick_idx", -1))
            if bi in meta_by_idx:
                cm.attributes["brick_type"] = meta_by_idx[bi]["brick_type"]
                cm.attributes["is_monomer"] = meta_by_idx[bi]["is_monomer"]
            bricks.append(cm)

    return bricks


def _shell_domain_and_nurbs(shell_mesh: Mesh, smooth_border: float = 0.0):
    """Extract 2D outer/hole boundary polygons and fit a high-resolution 3D bicubic NURBS surface to `shell_mesh`."""
    catalan_nurbs, _ = _get_mada_modules()

    vkeys = sorted(int(v) for v in shell_mesh.vertices())
    pts = np.array([shell_mesh.vertex_coordinates(v) for v in vkeys], dtype=np.float64)
    rbf = RBFInterpolator(pts[:, :2], pts[:, 2], kernel="thin_plate_spline", smoothing=1e-6)

    span_xy = pts[:, :2].max(axis=0) - pts[:, :2].min(axis=0)
    pad = 0.22 * float(max(span_xy))
    x0, x1 = float(pts[:, 0].min()) - pad, float(pts[:, 0].max()) + pad
    y0, y1 = float(pts[:, 1].min()) - pad, float(pts[:, 1].max()) + pad
    ng = 64
    ug = np.linspace(0.0, 1.0, ng)
    vg = np.linspace(0.0, 1.0, ng)
    Xg = x0 + ug[:, None] * (x1 - x0) + 0.0 * vg[None, :]
    Yg = y0 + 0.0 * ug[:, None] + vg[None, :] * (y1 - y0)
    Zg = rbf(np.column_stack([Xg.ravel(), Yg.ravel()])).reshape(ng, ng)
    surf = catalan_nurbs.fit_bicubic_nurbs_3d(ug, vg, Xg, Yg, Zg, nu=30, nv=30)

    loops = shell_mesh.vertices_on_boundaries()
    loop_polys = []
    for lp in loops:
        lp_clean = lp[:-1] if lp[0] == lp[-1] else lp
        xy = np.array([shell_mesh.vertex_coordinates(v)[:2] for v in lp_clean], dtype=np.float64)
        if len(xy) >= 3:
            p = Polygon(xy)
            if smooth_border > 0.0:
                p = p.buffer(smooth_border, join_style=1).buffer(-0.85 * smooth_border, join_style=1).simplify(0.002)
            loop_polys.append(p)
    loop_polys.sort(key=lambda p: p.area, reverse=True)
    from shapely.geometry.polygon import orient

    outer_poly = loop_polys[0]
    hole_polys = loop_polys[1:]
    domain = orient(Polygon(outer_poly.exterior.coords, [list(h.exterior.coords) for h in hole_polys]).buffer(0.0), sign=1.0)
    if domain.geom_type == "MultiPolygon":
        domain = orient(max(domain.geoms, key=lambda g: g.area), sign=1.0)

    def _to_uv(xy_arr: np.ndarray) -> np.ndarray:
        return np.column_stack([(xy_arr[:, 0] - x0) / (x1 - x0), (xy_arr[:, 1] - y0) / (y1 - y0)])

    # Densify outer_xy slightly so narrow corner piers always have >= 4 vertices for Signed Heat sources
    raw_ext = np.asarray(domain.exterior.coords[:-1], dtype=np.float64)
    dense_ext = []
    for k in range(len(raw_ext)):
        p_a, p_b = raw_ext[k], raw_ext[(k + 1) % len(raw_ext)]
        n_sub = max(1, int(np.ceil(np.linalg.norm(p_b - p_a) / 0.05)))
        for s in range(n_sub):
            dense_ext.append((1.0 - s / n_sub) * p_a + (s / n_sub) * p_b)
    outer_xy = np.asarray(dense_ext, dtype=np.float64)
    outer_uv = _to_uv(outer_xy)
    holes_uv = [_to_uv(np.asarray(r.coords[:-1], dtype=np.float64)) for r in domain.interiors]
    grid_pts = [[[float(Xg[i, j]), float(Yg[i, j]), float(Zg[i, j])] for j in range(0, ng, 2)] for i in range(0, ng, 2)]
    return surf, rbf, domain, outer_xy, outer_uv, holes_uv, grid_pts


def tile_shell_signed_heat(
    shell_mesh: Mesh,
    tile_L: float = 0.100,
    tile_W: float = 0.050,
    tile_T: float = 0.025,
    joint_nom: float = 0.007,
    joint_min: float = 0.004,
    support_z_quantile: float = 0.22,
    smooth_border: float = 0.0,
    single_front: bool = False,
) -> dict[str, Any]:
    """Apply `template_tiling`'s Signed-Heat Continuous Course Tiling (`_mada_cpp`) to `shell_mesh`."""
    catalan_nurbs, masonry_tiling = _get_mada_modules()
    cpp_tile_to_dict = masonry_tiling.cpp_tile_to_dict

    eff_smooth = 0.016 if (smooth_border <= 0.0 and len(shell_mesh.vertices_on_boundaries()) <= 1) else float(smooth_border)
    surf, rbf, domain, outer_xy, outer_uv, holes_uv, _ = _shell_domain_and_nurbs(
        shell_mesh, smooth_border=eff_smooth
    )
    ext_z = rbf(outer_xy)
    z_thresh = float(np.quantile(ext_z, support_z_quantile))
    hole_rings_xy = [np.asarray(r.coords[:-1], dtype=np.float64) for r in domain.interiors]

    def _source_fn(srf, V0, UV0, F0):
        from cpp_ext import _mada_cpp

        if hole_rings_xy and not single_front:
            # Exact intrinsic geodesic distance from ONLY the 1D boundary ring vertices of the inner opening (phi == 0 identically on rim!)
            from shapely.geometry import LinearRing, Point as ShpPoint

            edge_counts: dict[tuple[int, int], int] = {}
            for tri in F0:
                for k_e in range(3):
                    a_e, b_e = int(tri[k_e]), int(tri[(k_e + 1) % 3])
                    ek = (min(a_e, b_e), max(a_e, b_e))
                    edge_counts[ek] = edge_counts.get(ek, 0) + 1
            bnd_vset = {u_e for (u_e, v_e), cnt in edge_counts.items() if cnt == 1 for u_e in (u_e, v_e)}
            h_ring = LinearRing(hole_rings_xy[0])
            oc_vs = [i for i in sorted(bnd_vset) if h_ring.distance(ShpPoint(float(V0[i, 0]), float(V0[i, 1]))) < 0.025]
            if not oc_vs:
                oc_vs = [min(bnd_vset, key=lambda i: h_ring.distance(ShpPoint(float(V0[i, 0]), float(V0[i, 1]))))]
            phi = np.asarray(
                _mada_cpp.exact_geodesic_distance_gc(
                    np.ascontiguousarray(V0, dtype=np.float64),
                    np.ascontiguousarray(F0, dtype=np.int32),
                    oc_vs,
                ),
                dtype=np.float64,
            )
            return _mada_cpp.evaluate_scalar_field_gradients(
                np.ascontiguousarray(V0, dtype=np.float64),
                np.ascontiguousarray(F0, dtype=np.int32),
                np.ascontiguousarray(phi, dtype=np.float64),
            )

        ext3 = np.column_stack([outer_xy, ext_z])
        if single_front:
            # Smooth monotone single-wavefront springing along the primary lower-left boundary edge
            score = outer_xy[:, 1] + 0.35 * outer_xy[:, 0]
            low = score <= float(np.quantile(score, 0.28))
        else:
            low = ext_z <= z_thresh
        chains = []
        n = len(ext3)
        i = 0
        while i < n:
            if low[i] and not low[(i - 1) % n]:
                ch = []
                j = i
                while low[j]:
                    ch.append(ext3[j])
                    j = (j + 1) % n
                    if j == i:
                        break
                if len(ch) >= 2:
                    chains.append((np.asarray(ch, dtype=np.float64), 1))
                i = j if j > i else n
            else:
                i += 1
        if single_front and len(chains) > 1:
            chains = [max(chains, key=lambda c: len(c[0]))]
        if not chains:
            idx_min = int(np.argmin(ext_z))
            ch = np.array([ext3[(idx_min - 1) % n], ext3[idx_min], ext3[(idx_min + 1) % n]])
            chains.append((ch, 1))
        fld = catalan_nurbs.solve_boundary_chain_field(V0, F0, chains)
        phi = np.asarray(fld.phi, dtype=np.float64)
        if np.isfinite(phi).all() and phi.min() < 0.005:
            phi = phi - float(phi.min()) + 0.005
            fld = _mada_cpp.evaluate_scalar_field_gradients(
                np.ascontiguousarray(V0, dtype=np.float64),
                np.ascontiguousarray(F0, dtype=np.int32),
                np.ascontiguousarray(phi, dtype=np.float64),
            )
        return fld

    clip_planes = np.array([[0.0, 0.0, 1.0, -50.0]], dtype=np.float64)
    res = catalan_nurbs._tile_patch_layers(
        surf,
        outer_uv,
        holes_uv,
        _source_fn,
        tile_L=float(tile_L),
        tile_W=float(tile_W),
        tile_T=float(tile_T),
        joint_nom=float(joint_nom),
        joint_min=float(joint_min),
        n_layers=1,
        clip_planes=clip_planes,
        h_uv=0.015,
        h_edge_uv=0.010,
        name="chayou_shm",
    )
    tile_dicts = [cpp_tile_to_dict(ct) for ct in res["layers_cpp"][0]]
    bricks: list[Mesh] = []
    for idx, td in enumerate(tile_dicts):
        bm = Mesh.from_vertices_and_faces(td["verts"].tolist(), td["faces"])
        bm.attributes.update(
            {
                "brick_type": "B" if (td["course"] % 2 == 1) else "A",
                "is_cut": bool(td["is_cut"]),
                "course_idx": int(td["course"]),
                "layer": 0,
                "brick_idx": idx,
                "clipped": bool(td["is_cut"]),
                "mortar": float(joint_nom),
                "dims": [float(tile_L), float(tile_W), float(tile_T)],
                "surface_normal": Vector(*td["ez"].tolist()),
            }
        )
        bricks.append(bm)

    return {
        "bricks": bricks,
        "tile_dicts": tile_dicts,
        "domain": domain,
        "collisions": count_brick_collisions(bricks),
        "cut_bricks": sum(1 for td in tile_dicts if td["is_cut"]),
    }


def tile_shell_stereotomy(
    shell_mesh: Mesh,
    pattern: Literal["chebyshev", "herringbone", "stretcher", "flemish"] = "chebyshev",
    edge_length: float = 0.078,
    brick_L: float = 0.120,
    brick_W: float = 0.056,
    thickness: float = 0.025,
    mortar: float = 0.007,
    yaw: float = 45.0,
    smooth_border: float = 0.0,
) -> dict[str, Any]:
    """Apply `template_tiling`'s C++23 Laika Stereotomy engine to `shell_mesh` with razor-flush border clipping."""
    from stereotomy import Brick, cull_bricks, tile_bond, tile_chebyshev

    _, rbf, domain, _, _, _, grid_pts = _shell_domain_and_nurbs(shell_mesh, smooth_border=smooth_border)
    if pattern == "chebyshev":
        raw_res = tile_chebyshev(
            grid_pts,
            edge_length=float(edge_length),
            thickness=float(thickness),
            mortar=float(mortar),
            max_steps=46,
            border_frame=False,
        )
    else:
        b_unit = Brick(float(brick_L), float(brick_W), float(thickness), float(mortar))
        raw_res = tile_bond(
            grid_pts,
            pattern,
            start_uv=(0.5, 0.5),
            yaw=float(yaw),
            brick=b_unit,
            courses_pos=54,
            courses_neg=54,
            bricks_pos=54,
            bricks_neg=54,
            n_rows=86,
            n_cols=86,
            border_frame=False,
        )

    clipped_bricks: list[Mesh] = []
    cut_count = 0
    for idx, bm in enumerate(raw_res.bricks):
        v_arr = np.array([bm.vertex_coordinates(v) for v in bm.vertices()], dtype=np.float64)
        ez = np.asarray(bm.attributes.get("surface_normal", [0.0, 0.0, 1.0]), dtype=np.float64)
        ez /= max(float(np.linalg.norm(ez)), 1e-12)
        origin = v_arr.mean(axis=0)
        # Extract midsurface footprint by un-offsetting top vertices (-0.5 * t * ez) so steep inclination never skews 2D clip
        lz = (v_arr - origin[None, :]) @ ez
        top_mask = lz >= 0.0
        pts_top = v_arr[top_mask] if np.sum(top_mask) >= 3 else v_arr
        pts_mid = pts_top - 0.5 * float(thickness) * ez[None, :]
        fp_xy = Polygon(pts_mid[:, :2]).convex_hull
        if not domain.intersects(fp_xy):
            continue
        inter = domain.intersection(fp_xy)
        if inter.is_empty or inter.area < 0.015 * max(fp_xy.area, 1e-12):
            continue
        if inter.area >= 0.992 * fp_xy.area:
            bm_copy = bm.copy()
            bm_copy.attributes["clipped"] = False
            bm_copy.attributes["brick_idx"] = len(clipped_bricks)
            clipped_bricks.append(bm_copy)
            continue

        # Flush-clip boundary-straddling brick onto its exact local 3D tangent plane
        geoms = list(inter.geoms) if inter.geom_type == "MultiPolygon" else [inter]
        ex = np.array([1.0, 0.0, 0.0]) - ez[0] * ez
        if np.linalg.norm(ex) < 1e-6:
            ex = np.array([0.0, 1.0, 0.0]) - ez[1] * ez
        ex /= float(np.linalg.norm(ex))
        ey = np.cross(ez, ex)
        ey /= float(np.linalg.norm(ey))

        for g_poly in geoms:
            if g_poly.is_empty or g_poly.area < 0.015 * max(fp_xy.area, 1e-12):
                continue
            xy_c = np.asarray(g_poly.exterior.coords[:-1], dtype=np.float64)
            if abs(ez[2]) >= 0.25:
                z_c = origin[2] - ((xy_c[:, 0] - origin[0]) * ez[0] + (xy_c[:, 1] - origin[1]) * ez[1]) / ez[2]
            else:
                z_c = rbf(xy_c)
            pts3 = np.column_stack([xy_c, z_c])
            rel = pts3 - origin[None, :]
            pts2_local = np.column_stack([rel @ ex, rel @ ey])
            cm_new = _polygon_to_prism_mesh(
                pts2_local,
                origin,
                ex,
                ey,
                ez,
                thickness=thickness,
                attrs={
                    "brick_type": str(bm.attributes.get("brick_type", "A")),
                    "layer": 0,
                    "course_idx": int(bm.attributes.get("course_idx", 0)),
                    "brick_idx": len(clipped_bricks),
                    "clipped": True,
                    "mortar": float(mortar),
                },
            )
            if cm_new is not None:
                clipped_bricks.append(cm_new)
                cut_count += 1

    if count_brick_collisions(clipped_bricks) > 0:
        clipped_bricks = cull_bricks(clipped_bricks, mode="priority", mortar=0.002, same_layer=False).bricks

    return {
        "bricks": clipped_bricks,
        "collisions": count_brick_collisions(clipped_bricks),
        "cut_bricks": cut_count,
        "report": raw_res.report,
    }
