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
# 9 Historical & Contemporary Catalan / Guastavino NURBS Vault Builders
# ============================================================================

def build_barrel_lopez():
    """1. Catalan Segmental Barrel Vault (Lopez Lopez, Roca, Van Mele & Block 2019, Eng. Struct.):
    Span 2.80 m, Rise 0.28 m (1:10), Length 2.00 m, Rasilla 280 x 140 x 14 mm, 2 staggered layers."""
    span, rise, depth = 2.80, 0.28, 2.00
    R = (0.25 * span ** 2 + rise ** 2) / (2.0 * rise)
    theta = float(np.arcsin(0.5 * span / R))
    xc, zc, wc = rational_arc_ctrl_1d(R, theta)
    z_shift = rise - R

    ku = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    Px = np.column_stack([xc, xc])
    Py = np.array([[-0.5 * depth, 0.5 * depth]] * 3, dtype=np.float64)
    Pz = np.column_stack([zc + z_shift, zc + z_shift])
    W = np.column_stack([wc, wc])
    # Flip u/v orientation if needed so normal points UP (+Z): S_u=(+x), S_v=(+y) -> Su x Sv = +Z!
    surf = _mada_cpp.NurbsSurface3DCpp(2, 1, ku, kv, Px, Py, Pz, W)

    outer_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    def src_fn(s, V, UV, F):
        vs = np.linspace(0.0, 1.0, 60)
        p_left = s.eval_points(np.column_stack([np.zeros_like(vs), vs]))
        return solve_boundary_chain_field(V, F, [(p_left, 1.0)], t_coef=3.0)

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, -0.5 * depth],
        [0.0, -1.0, 0.0, -0.5 * depth],
    ])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.014, joint_nom=0.008, bed=0.010,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.025, h_edge_uv=0.018, name="barrel_lopez",
    )
    return _pack_vault_result(
        "01_barrel_lopez",
        "Catalan Segmental Barrel Vault (Lopez Lopez et al. 2019)",
        "Span 2.80 m, rise 0.28 m (1:10), depth 2.00 m | Rasilla 280x140x14 mm (2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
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
    rad2 = np.clip(R ** 2 - X ** 2 - Y ** 2, (R - 1.4 * rise) ** 2, R ** 2)
    Z = np.sqrt(rad2) - (R - rise)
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
    out = _tile_patch_layers(
        surf, outer_uv, [hole_uv], src_fn,
        tile_L=0.305, tile_W=0.152, tile_T=0.020, joint_nom=0.010, bed=0.013,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.036, h_edge_uv=0.024, name="dome_guastavino",
    )
    return _pack_vault_result(
        "02_dome_ochsendorf",
        "Guastavino Spherical Dome with Oculus (Ochsendorf 2010)",
        "Span 5.00 m, rise 1.45 m, oculus 1.00 m | Guastavino 305x152x20 mm (6\"x12\", 2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
    )


def build_sail_vault_iwlab():
    """3. Catenary Sail Vault on 4 Corner Piers (Al Asali / IW Lab 2021 & wood SailVault):
    4.20 x 3.30 m rectangular plan, edge arch rise 0.42 m, crown 0.63 m | Rasilla 280 x 140 x 15 mm, cross-ring L2."""
    Lx, Ly, edge_r, crown_r, a_cat = 4.20, 3.30, 0.42, 0.63, 1.6
    ug = np.linspace(-1.06, 1.06, 41)
    vg = np.linspace(-1.06, 1.06, 41)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    cu = (np.cosh(a_cat) - np.cosh(a_cat * np.clip(U, -1.08, 1.08))) / (np.cosh(a_cat) - 1.0)
    cv = (np.cosh(a_cat) - np.cosh(a_cat * np.clip(Vg, -1.08, 1.08))) / (np.cosh(a_cat) - 1.0)
    Z = edge_r * cu + edge_r * cv + (crown_r - 2.0 * edge_r) * cu * cv
    surf = fit_bicubic_nurbs_3d(ug, vg, 0.5 * Lx * U, 0.5 * Ly * Vg, Z, nu=20, nv=20)

    outer_uv = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])

    def src_fn(s, V, UV, F):
        # Smooth concentric rings from the 4 corner piers into elliptical crown hoops (zero 90 deg diagonal kinks!)
        crown_v = int(np.argmin(V[:, 0] ** 2 + V[:, 1] ** 2))
        d_crown = np.asarray(_mada_cpp.exact_geodesic_distance_gc(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            [crown_v],
        ))
        phi = float(d_crown.max()) - d_crown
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
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.015, joint_nom=0.009, bed=0.012,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.038, h_edge_uv=0.025, name="sail_iwlab",
    )

    # Extruded 2-layer catenary edge-arch lips on all 4 sides (Al Asali / IW Lab 2021 & wood SailVault)
    surfs_all = [surf]
    meshes_all = [out["mesh"]]
    layers_all = [list(out["layers_cpp"][0]), list(out["layers_cpp"][1])]
    lip_w = 0.148
    ku_lip = clamped_uniform_knots(20, 3, -1.0, 1.0)
    kv_lip = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)
    u_lip = np.linspace(-1.0, 1.0, 41)
    c_lip = (np.cosh(a_cat) - np.cosh(a_cat * u_lip)) / (np.cosh(a_cat) - 1.0)
    z_lip = edge_r * c_lip

    for s_name, sx0, sy0, dx, dy, ox, oy, span_s in [
        ("south", 0.0, -0.5 * Ly, 0.5 * Lx, 0.0, 0.0, -1.0, Lx),
        ("north", 0.0,  0.5 * Ly, -0.5 * Lx, 0.0, 0.0,  1.0, Lx),
        ("east",  0.5 * Lx, 0.0, 0.0,  0.5 * Ly, 1.0, 0.0, Ly),
        ("west", -0.5 * Lx, 0.0, 0.0, -0.5 * Ly, -1.0, 0.0, Ly),
    ]:
        # Extrude outward by 2 lip courses (0.31 m), keeping Su x Sv pointing +Z!
        v_lip = np.array([0.008, 0.315])
        U_l, V_l = np.meshgrid(u_lip, v_lip, indexing="ij")
        Xl = sx0 + dx * U_l + ox * V_l
        Yl = sy0 + dy * U_l + oy * V_l
        Zl = np.column_stack([z_lip, z_lip])
        # Check orientation: dX/du x dX/dv = (dx, dy) x (ox, oy) = dx*oy - dy*ox
        if dx * oy - dy * ox < 0:
            Xl = Xl[:, ::-1]; Yl = Yl[:, ::-1]
        lip_surf = fit_bicubic_nurbs_3d(u_lip, np.linspace(0.0, 1.0, 8),
                                        np.repeat(Xl[:, :1], 8, axis=1) + (Xl[:, 1:2] - Xl[:, :1]) * np.linspace(0, 1, 8)[None, :],
                                        np.repeat(Yl[:, :1], 8, axis=1) + (Yl[:, 1:2] - Yl[:, :1]) * np.linspace(0, 1, 8)[None, :],
                                        np.repeat(z_lip[:, None], 8, axis=1), nu=16, nv=6)
        uv_l_dom = [(np.array([[-1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [-1.0, 1.0]]), [])]
        md_l = _mada_cpp.mesh_nurbs_uv_cgal(lip_surf, uv_l_dom[0][0], [], 0.0, 0.08, 0.05)
        surfs_all.append(lip_surf)
        meshes_all.append(md_l)
        pl_lip = np.array([[0.0, 0.0, 1.0, 0.0]])
        for lid in (1, 2):
            h_l = (lid - 0.5) * 0.015 + (lid - 1) * 0.011
            low_l = layers_all[0] if lid == 2 else []
            for row_i, v_pos in enumerate((0.26, 0.74)):
                sp_uv = np.column_stack([np.linspace(-0.98, 0.98, 60), np.full(60, v_pos)])
                ph = 0.140 if ((lid + row_i) % 2 == 1) else 0.0
                cts = _mada_cpp.tile_nurbs_spine_rib_cpp(
                    lip_surf, float(h_l), sp_uv, uv_l_dom, pl_lip,
                    0.280, 0.140, 0.015, 0.007, 0.005, float(ph), 0.0,
                    layers_all[lid - 1], low_l, 0.005, lid, f"lip_{s_name}_L{lid}",
                )
                layers_all[lid - 1].extend(cts)

    return _pack_vault_result(
        "03_sail_vault_iwlab",
        "Catenary Sail Vault with Arch Lips (IW Lab / Al Asali 2021)",
        "Bay 4.20 x 3.30 m + 4 extruded 2-layer arch lips | Rasilla 280x140x15 mm",
        surfs_all, meshes_all, [out["field"]], layers_all,
    )


def build_pendentive_dome():
    """4. Guastavino Pendentive Byzantine Dome on Square Bay (Ochsendorf 2010, St. Paul's Chapel):
    4.20 x 4.20 m square bay carved from R = 3.05 m sphere, 4 corner pendentives + 4 wall arches -> crown 2.28 m."""
    bay = 4.20
    half = 0.5 * bay
    R = 3.05
    z_corner = np.sqrt(R ** 2 - 2.0 * half ** 2)
    ug = np.linspace(-1.05, 1.05, 45)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X = half * U
    Y = half * Vg
    Z = np.sqrt(np.clip(R ** 2 - X ** 2 - Y ** 2, 0.05, R ** 2)) - z_corner
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=22, nv=22)

    outer_uv = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])

    def src_fn(s, V, UV, F):
        # Authentic Guastavino St. Paul's Chapel horizontal circular courses: exact spherical arc-length from pendentives to crown!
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
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.018, joint_nom=0.010, bed=0.013,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.038, h_edge_uv=0.026, name="pendentive_dome",
    )
    return _pack_vault_result(
        "04_pendentive_dome",
        "Guastavino Pendentive Dome on Square Bay (Ochsendorf 2010)",
        "Bay 4.20 x 4.20 m, R = 3.05 m, crown 2.28 m | 280x140x18 mm pendentive-to-hoop courses",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
    )


def build_cross_groin_vault():
    """5. Catalan Cross / Groin Vault (Ochsendorf 2010, Boston Public Library / Oyster Bar & wood CrossVault):
    4.00 x 4.00 m square bay, Rise 1.25 m | 4 intersecting rational NURBS barrel webs mitred cleanly on groin diagonals."""
    span, rise = 4.00, 1.25
    half = 0.5 * span
    R = (0.25 * span ** 2 + rise ** 2) / (2.0 * rise)
    theta = float(np.arcsin(half / R))
    xc, zc, wc = rational_arc_ctrl_1d(R, theta)
    z_shift = rise - R
    ku = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)

    surfs, meshes, fields = [], [], []
    layers_all = [[], []]

    # 4 triangular groin webs (+Y, -Y, +X, -X) rotated by 0, 90, 180, 270 deg
    for rot_k in range(4):
        ang = rot_k * 0.5 * np.pi
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        # Base web (+Y): barrel axis along Y in [0, half], arch profile across X in [-y, +y]
        X0 = np.column_stack([xc, xc])
        Y0 = np.array([[0.0, half]] * 3, dtype=np.float64)
        Px = np.ascontiguousarray(ca * X0 - sa * Y0, dtype=np.float64)
        Py = np.ascontiguousarray(sa * X0 + ca * Y0, dtype=np.float64)
        Pz = np.ascontiguousarray(np.column_stack([zc + z_shift, zc + z_shift]), dtype=np.float64)
        W = np.ascontiguousarray(np.column_stack([wc, wc]), dtype=np.float64)
        surf = _mada_cpp.NurbsSurface3DCpp(2, 1, ku, kv, Px, Py, Pz, W)

        # Exact UV trim of web y >= |x|: x(u) in [-half, +half], y(v) = half * v
        us = np.linspace(0.01, 0.99, 65)
        pts_u = surf.eval_points(np.column_stack([us, np.full_like(us, 0.5)]))
        # Rotate back to local (x_loc, y_loc) to get exact v_min(u) = |x(u)| / half
        x_loc = ca * pts_u[:, 0] + sa * pts_u[:, 1]
        v_diag = np.clip(np.abs(x_loc) / half - 0.015, 0.002, 1.0)
        outer_uv = np.vstack([
            np.column_stack([us, v_diag]),
            np.column_stack([us[::-1], np.ones_like(us)]),
        ])

        # 3D groin mitre planes (inset by half joint 3.5 mm so adjacent webs have >= 7 mm clear groin joint!)
        g_off = 0.0035
        n_g1 = np.array([-ca - sa, -sa + ca, 0.0]) / np.sqrt(2.0)  # local (-x + y)/sqrt(2) >= g_off
        n_g2 = np.array([ca - sa, sa + ca, 0.0]) / np.sqrt(2.0)    # local (+x + y)/sqrt(2) >= g_off
        n_wall = np.array([sa, -ca, 0.0])                           # local y <= half -> -y >= -half
        planes = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [n_g1[0], n_g1[1], 0.0, g_off],
            [n_g2[0], n_g2[1], 0.0, g_off],
            [n_wall[0], n_wall[1], 0.0, -half],
        ])

        def src_fn(s, V, UV, F):
            u_rim = np.linspace(0.02, 0.98, 60)
            p_arch = s.eval_points(np.column_stack([u_rim, np.ones_like(u_rim)]))
            return solve_boundary_chain_field(V, F, [(p_arch, 1.0)])

        res_w = _tile_patch_layers(
            surf, outer_uv, [], src_fn,
            tile_L=0.280, tile_W=0.140, tile_T=0.016, joint_nom=0.007, bed=0.010,
            n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.028, h_edge_uv=0.020,
            prior_layer_obstacles=layers_all, name=f"groin_w{rot_k}",
        )
        surfs.append(surf)
        meshes.append(res_w["mesh"])
        fields.append(res_w["field"])
        for lid in range(2):
            layers_all[lid].extend(res_w["layers_cpp"][lid])

    return _pack_vault_result(
        "05_cross_groin_vault",
        "Catalan Cross / Groin Vault (Ochsendorf 2010 / Oyster Bar)",
        "Bay 4.00 x 4.00 m, rise 1.25 m | 4 NURBS barrel webs mitred at groin diagonals (2 layers)",
        surfs, meshes, fields, layers_all,
    )


def build_cloister_vault():
    """6. Catalan Cloister / Pavilion Vault - Boveda Esquifada (San Nicolas 1639 & wood CloisterVault):
    4.00 x 4.00 m square room, Rise 1.30 m | 4 NURBS arch webs rising level from perimeter walls, hip-mitred."""
    span, rise = 4.00, 1.30
    half = 0.5 * span
    R = (half ** 2 + rise ** 2) / (2.0 * rise)
    # Half-arch from wall y = half (z = 0) to crown y = 0 (z = rise):
    # Use smooth bicubic NURBS web over local x in [-half, half], y_loc in [0, half]
    surfs, meshes, fields = [], [], []
    layers_all = [[], []]

    ug = np.linspace(-1.04, 1.04, 35)
    vg = np.linspace(-0.02, 1.04, 35)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X_loc = half * U
    Y_loc = half * Vg
    Z_loc = np.sqrt(np.clip(R ** 2 - Y_loc ** 2, 0.01, R ** 2)) - (R - rise)

    for rot_k in range(4):
        ang = rot_k * 0.5 * np.pi
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        Xg = ca * X_loc - sa * Y_loc
        Yg = sa * X_loc + ca * Y_loc
        # Ensure Su x Sv points +Z: in local coords S_u = (+x), S_v = (+y), Su x Sv = +Z!
        surf = fit_bicubic_nurbs_3d(ug, vg, Xg, Yg, Z_loc, nu=16, nv=16)

        # Extend outer_uv slightly past the hip diagonal so exact 3D mitre planes (n_g1, n_g2) clip both L1 & L2 flush at 7 mm!
        outer_uv = np.array([[-1.04, 1.02], [0.0, -0.02], [1.04, 1.02]])

        g_off = 0.0035
        n_g1 = np.array([-ca - sa, -sa + ca, 0.0]) / np.sqrt(2.0)
        n_g2 = np.array([ca - sa, sa + ca, 0.0]) / np.sqrt(2.0)
        n_wall = np.array([sa, -ca, 0.0])
        planes = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [n_g1[0], n_g1[1], 0.0, g_off],
            [n_g2[0], n_g2[1], 0.0, g_off],
            [n_wall[0], n_wall[1], 0.0, -half],
        ])

        def src_fn(s, V, UV, F):
            u_wall = np.linspace(-0.98, 0.98, 60)
            p_wall = s.eval_points(np.column_stack([u_wall, np.ones_like(u_wall)]))
            return solve_boundary_chain_field(V, F, [(p_wall, 1.0)])

        res_w = _tile_patch_layers(
            surf, outer_uv, [], src_fn,
            tile_L=0.280, tile_W=0.140, tile_T=0.016, joint_nom=0.007, bed=0.010,
            n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.045, h_edge_uv=0.028,
            prior_layer_obstacles=layers_all, name=f"cloister_w{rot_k}",
        )
        surfs.append(surf)
        meshes.append(res_w["mesh"])
        fields.append(res_w["field"])
        for lid in range(2):
            layers_all[lid].extend(res_w["layers_cpp"][lid])

    return _pack_vault_result(
        "06_cloister_vault",
        "Catalan Cloister / Pavilion Vault (Boveda Esquifada)",
        "Room 4.00 x 4.00 m, rise 1.30 m | 4 NURBS webs rising level from walls, hip-mitred (2 layers)",
        surfs, meshes, fields, layers_all,
    )


def build_gaudi_conoid():
    """7. Gaudi's Undulating Ruled Conoid Catalan Roof (Escoles de la Sagrada Familia, Barcelona, 1909):
    5.60 x 3.40 m bay | Straight transverse rulings through central beam z = 1.05 m between sinusoidal eaves."""
    Lx, Ly = 5.60, 3.40
    ug = np.linspace(-0.04, 1.04, 55)
    vg = np.linspace(-1.04, 1.04, 37)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X = Lx * (U - 0.5)
    Y = 0.5 * Ly * Vg
    # Ruled conoid: z(u, v) linear in v, passing through ridge z = 1.02 at v = 0 and out-of-phase eaves at v = +-1!
    # At v = -1: z = 0.72 + 0.26*sin(2*pi*u); at v = +1: z = 0.72 - 0.26*sin(2*pi*u) -> straight rulings + arch camber!
    # Adding subtle parabolic arch rise across v (0.30*(1 - v^2)) gives the true Sagrada Familia conoid-vault hybrid!
    Z = 0.72 - 0.26 * Vg * np.sin(2.0 * np.pi * U) + 0.30 * (1.0 - Vg ** 2)
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=24, nv=16)

    outer_uv = np.array([[0.0, -1.0], [1.0, -1.0], [1.0, 1.0], [0.0, 1.0]])

    def src_fn(s, V, UV, F):
        us = np.linspace(0.0, 1.0, 80)
        p_s = s.eval_points(np.column_stack([us, -np.ones_like(us)]))
        return solve_boundary_chain_field(V, F, [(p_s, 1.0)], t_coef=3.0)

    planes = np.array([
        [1.0, 0.0, 0.0, -0.5 * Lx],
        [-1.0, 0.0, 0.0, -0.5 * Lx],
        [0.0, 1.0, 0.0, -0.5 * Ly],
        [0.0, -1.0, 0.0, -0.5 * Ly],
    ])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.014, joint_nom=0.007, bed=0.010,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.032, h_edge_uv=0.022, name="gaudi_conoid",
    )
    return _pack_vault_result(
        "07_gaudi_conoid",
        "Gaudi's Undulating Conoid Roof (Sagrada Familia Schools 1909)",
        "Bay 5.60 x 3.40 m, sinusoidal conoid shell | Catalan Rasilla 280x140x14 mm (2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
    )


def build_helicoidal_stair():
    """8. Guastavino / Valencian Helicoidal Vaulted Staircase (Ochsendorf 2010, Union Club Fig. 5.3 & St. John the Divine Fig. 5.6):
    Authentic 270 deg rising helical Catalan tile soffit vault (R_in = 0.85 m, R_out = 2.15 m, H = 2.90 m, 8 cm transverse arch camber)
    with parallel helical courses (constant pitch, zero pinching) in 2 staggered tile layers + 17 radial masonry steps seated atop."""
    R_in, R_out = 0.85, 2.15
    sweep = np.radians(270.0)
    H_rise = 2.90
    camber = 0.08
    # Extend u slightly below 0 and above 1 so bottom (z=0) and top (z=H_rise) floor cuts are crisp and full!
    ug = np.linspace(-0.06, 1.06, 73)   # along 270 deg helical climb
    vg = np.linspace(-0.06, 1.06, 29)   # radial across 1.30 m stair width (v=0 outer drum, v=1 inner eye -> Su x Sv points +Z!)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    ang = sweep * U
    rad = R_out - (R_out - R_in) * Vg
    X = rad * np.cos(ang)
    Y = rad * np.sin(ang)
    Z = H_rise * U + camber * 4.0 * Vg * (1.0 - Vg)
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=34, nv=14)

    outer_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    def src_fn(s, V, UV, F):
        # Intrinsic radial distance from outer wall (v=0) to inner eye (v=1):
        # produces true parallel helical courses (Union Club Fig. 5.3) with constant course width all around the 270 deg spiral!
        phi = (R_out - R_in) * np.asarray(UV[:, 1], dtype=np.float64)
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],          # crisp horizontal floor cut at z >= 0
    ])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.250, tile_W=0.125, tile_T=0.015, joint_nom=0.008, bed=0.012,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.022, h_edge_uv=0.015, name="helicoid_stair",
    )

    # Layer 3: 17 full-wedge radial masonry steps (5 trapezoidal stone/brick tread blocks per step) seated cleanly above Layer 2!
    n_steps = 17
    dz_step = H_rise / n_steps
    d_ang = sweep / n_steps
    tread_T = 0.055
    l2_all = out["layers_cpp"][1]
    step_tiles = []
    vs_chk = np.linspace(0.0, 1.0, 11)
    for k in range(n_steps):
        a0 = k * d_ang + 0.004
        a1 = (k + 1) * d_ang - 0.004
        u1 = (k + 1.0) / n_steps
        # Sample Layer 2 extrados along the higher back edge of step k so tread clears the curved soffit by >= 10 mm
        p_ext = surf.eval_offset_points(np.column_stack([np.full_like(vs_chk, u1), vs_chk]), 0.048)
        z_tread_top = max((k + 1) * dz_step + 0.11, float(p_ext[:, 2].max()) + tread_T + 0.010)
        z_mid = z_tread_top - 0.5 * tread_T

        # Construct flat horizontal planar NURBS wedge covering the full tread [a0, a1] x [R_in, R_out]
        us_k = np.linspace(-0.25, 1.25, 8)
        vs_k = np.linspace(-0.08, 1.08, 10)
        Uk, Vk = np.meshgrid(us_k, vs_k, indexing="ij")
        th_k = a0 + (a1 - a0) * Uk
        rk = R_out - (R_out - R_in) * Vk
        Xk = rk * np.cos(th_k)
        Yk = rk * np.sin(th_k)
        Zk = np.full_like(Xk, z_mid)
        s_step = fit_bicubic_nurbs_3d(us_k, vs_k, Xk, Yk, Zk, nu=6, nv=6)
        dom_k = [(np.array([[-0.20, 0.0], [1.20, 0.0], [1.20, 1.0], [-0.20, 1.0]]), [])]
        n_a0 = np.array([-np.sin(a0), np.cos(a0), 0.0])
        n_a1 = np.array([np.sin(a1), -np.cos(a1), 0.0])
        pl_k = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [n_a0[0], n_a0[1], 0.0, 0.003],
            [n_a1[0], n_a1[1], 0.0, 0.003],
        ])
        # Single radial centerline spine with tile_W = 0.66 m -> pl_k trims every block into a crisp trapezoidal step wedge!
        sp_uv = np.column_stack([np.full(28, 0.5), np.linspace(0.0, 1.0, 28)])
        ph = 0.12 if (k % 2 == 1) else 0.0
        cts_k = _mada_cpp.tile_nurbs_spine_rib_cpp(
            s_step, 0.0, sp_uv, dom_k, pl_k,
            0.250, 0.660, tread_T, 0.008, 0.005, float(ph), 0.0,
            step_tiles, l2_all, 0.006, 3, f"stair_step_{k}",
        )
        step_tiles.extend(cts_k)

    return _pack_vault_result(
        "08_helicoidal_stair",
        "Guastavino Helicoidal Vaulted Staircase (Ochsendorf 2010)",
        "R = 0.85..2.15 m, 270 deg spiral, 2.90 m rise | 2-layer helical tile soffit + 17 radial masonry treads",
        [surf], [out["mesh"]], [out["field"]], [out["layers_cpp"][0], out["layers_cpp"][1], step_tiles],
    )


def build_funicular_pavilion():
    """9. Free-Form 3-Leg Funicular Tile Pavilion with Oculus (Davis/Block 2012 ETH & Lopez Lopez 2013 Brick-topia):
    5.60 x 5.00 m triangular tripod plan, 3 slender floor feet at z = 0, 3 open vaulted arches, crown 2.05 m + oculus."""
    R_foot = 2.95
    foot_angles = np.radians([90.0, 210.0, 330.0])
    feet = np.column_stack([R_foot * np.cos(foot_angles), R_foot * np.sin(foot_angles)])

    ug = np.linspace(-1.05, 1.05, 51)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X = 3.10 * U
    Y = 3.10 * Vg
    R2 = X ** 2 + Y ** 2
    # Funicular 3-fold tripod dome: z = 0 at the 3 feet, high vaulted arches at angles 30, 150, 270 deg!
    theta = np.arctan2(Y, X)
    r_norm = np.sqrt(R2) / R_foot
    Z = 2.05 * (1.0 - 0.68 * (r_norm ** 2) - 0.32 * (r_norm ** 3) * np.cos(3.0 * theta - 0.5 * np.pi))
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=22, nv=22)

    # Scalloped 3-arch plan boundary in UV with narrow 42 cm floor feet extended slightly past z=0 for flat floor cut
    th_b = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    r_plan = R_foot * (0.72 + 0.33 * np.maximum(0.0, np.cos(1.5 * (th_b - 0.5 * np.pi))) ** 1.6)
    outer_uv = np.column_stack([r_plan * np.cos(th_b) / 3.10, r_plan * np.sin(th_b) / 3.10])

    # Circular compression oculus offset slightly for sculptural expressive daylighting (Medellin / Brick-topia style)
    th_h = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)[::-1]
    hole_uv = np.column_stack([(0.15 + 0.44 * np.cos(th_h)) / 3.10, (-0.10 + 0.44 * np.sin(th_h)) / 3.10])

    def src_fn(s, V, UV, F):
        # Mason lays level compression courses climbing synchronously up from each of the 3 floor feet!
        chains = []
        for fa in foot_angles:
            a_loc = np.linspace(fa - 0.11, fa + 0.11, 18)
            rp = R_foot * 0.98
            uv_f = np.column_stack([rp * np.cos(a_loc) / 3.10, rp * np.sin(a_loc) / 3.10])
            chains.append((s.eval_points(uv_f), 1.0))
        return solve_boundary_chain_field(V, F, chains)

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    out = _tile_patch_layers(
        surf, outer_uv, [hole_uv], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.015, joint_nom=0.007, bed=0.012,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.042, h_edge_uv=0.026, name="funicular_tripod",
    )
    return _pack_vault_result(
        "09_funicular_pavilion",
        "Free-Form 3-Leg Funicular Pavilion (Map13 Brick-topia 2013)",
        "Span 5.60 m, crown 2.05 m, 3 floor feet + oculus | Rasilla 280x140x15 mm climbing from feet",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
    )


def build_gothic_ribbed_catalan():
    """10. Gothic Quadripartite Ribbed Catalan Vault (1382 Jofre Chapel Valencia, Ochsendorf 2010 Ch. 1 & wood GothicRibbed):
    4.40 x 4.40 m bay, Rise 1.30 m | Protruding Layer 1 diagonal + perimeter brick ribs + 2-layer Catalan barrel webs."""
    span, rise = 4.40, 1.30
    half = 0.5 * span
    R = (0.25 * span ** 2 + rise ** 2) / (2.0 * rise)
    theta = float(np.arcsin(half / R))
    xc, zc, wc = rational_arc_ctrl_1d(R, theta)
    z_shift = rise - R
    ku = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    kv = np.array([0.0, 0.0, 1.0, 1.0], dtype=np.float64)

    # Smooth global reference canopy for the protruding intrados diagonal groin & arched wall ribs
    # Groin vault height = sqrt(R^2 - min(|X|, |Y|)^2) -> matches both the 2 diagonal groins AND the 4 arched wall ribs!
    ug = np.linspace(-1.04, 1.04, 41)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X_m, Y_m = half * U, half * Vg
    rho = np.minimum(np.abs(X_m), np.abs(Y_m))
    Z_m = np.sqrt(np.clip(R ** 2 - rho ** 2, 0.05, R ** 2)) - (R - rise)
    rib_surf = fit_bicubic_nurbs_3d(ug, ug, X_m, Y_m, Z_m, nu=20, nv=20)

    rib_dom = [(np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]]), [])]
    rib_planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -half], [-1.0, 0.0, 0.0, -half],
        [0.0, 1.0, 0.0, -half], [0.0, -1.0, 0.0, -half],
    ])
    t_s = np.linspace(-0.98, 0.98, 80)
    rib_spines = [
        np.column_stack([t_s, t_s]),                      # diagonal groin rib 1 (through boss)
        np.column_stack([t_s, -t_s]),                     # diagonal groin rib 2
        np.column_stack([t_s, np.full_like(t_s, -0.96)]), # 4 wall arches
        np.column_stack([t_s, np.full_like(t_s,  0.96)]),
        np.column_stack([np.full_like(t_s, -0.96), t_s]),
        np.column_stack([np.full_like(t_s,  0.96), t_s]),
    ]
    ribs_l1 = []
    for r_i, sp in enumerate(rib_spines):
        cts = _mada_cpp.tile_nurbs_spine_rib_cpp(
            rib_surf, -0.018, sp, rib_dom, rib_planes,
            0.140, 0.280, 0.020, 0.007, 0.005, 0.0, 0.0,
            ribs_l1, [], 0.005, 1, f"gothic_rib_{r_i}",
        )
        ribs_l1.extend(cts)

    # 4 Catalan barrel webs seated cleanly above the Gothic ribs (Layer 1 web + Layer 2 extrados web)
    surfs, meshes, fields = [], [], []
    web_l1, web_l2 = list(ribs_l1), []

    for rot_k in range(4):
        ang = rot_k * 0.5 * np.pi
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        X0 = np.column_stack([xc, xc])
        Y0 = np.array([[0.0, half]] * 3, dtype=np.float64)
        Px = np.ascontiguousarray(ca * X0 - sa * Y0, dtype=np.float64)
        Py = np.ascontiguousarray(sa * X0 + ca * Y0, dtype=np.float64)
        Pz = np.ascontiguousarray(np.column_stack([zc + z_shift, zc + z_shift]), dtype=np.float64)
        W = np.ascontiguousarray(np.column_stack([wc, wc]), dtype=np.float64)
        surf = _mada_cpp.NurbsSurface3DCpp(2, 1, ku, kv, Px, Py, Pz, W)

        us = np.linspace(0.01, 0.99, 65)
        pts_u = surf.eval_points(np.column_stack([us, np.full_like(us, 0.5)]))
        x_loc = ca * pts_u[:, 0] + sa * pts_u[:, 1]
        v_diag = np.clip(np.abs(x_loc) / half - 0.015, 0.002, 1.0)
        outer_uv = np.vstack([np.column_stack([us, v_diag]), np.column_stack([us[::-1], np.ones_like(us)])])

        g_off = 0.004
        n_g1 = np.array([-ca - sa, -sa + ca, 0.0]) / np.sqrt(2.0)
        n_g2 = np.array([ca - sa, sa + ca, 0.0]) / np.sqrt(2.0)
        n_wall = np.array([sa, -ca, 0.0])
        planes = np.array([
            [0.0, 0.0, 1.0, 0.0],
            [n_g1[0], n_g1[1], 0.0, g_off],
            [n_g2[0], n_g2[1], 0.0, g_off],
            [n_wall[0], n_wall[1], 0.0, -half],
        ])
        md0 = _mada_cpp.mesh_nurbs_uv_cgal(surf, outer_uv, [], 0.0, 0.028, 0.020)
        V0, UV0, F0 = np.asarray(md0.V), np.asarray(md0.UV), np.asarray(md0.F, dtype=np.int32)
        u_rim = np.linspace(0.02, 0.98, 60)
        field = solve_boundary_chain_field(V0, F0, [(surf.eval_points(np.column_stack([u_rim, np.ones_like(u_rim)])), 1.0)])
        uv_dom = [(outer_uv, [])]

        # Web Layer 1 sits at +0.012 m above reference (clearing intrados ribs at -0.018 m by >= 10 mm!)
        c_w1 = _mada_cpp.tile_nurbs_courses_cpp(
            surf, 0.012, surf.eval_offset_points(UV0, 0.012), UV0, F0, field, uv_dom, planes,
            0.280, 0.140, 0.015, 0.007, 0.005, 0.0, False,
            [t for t in web_l1 if t.group.startswith("gothic_web")], ribs_l1, 0.006, 1, f"gothic_web_w{rot_k}_L1",
        )
        web_l1.extend(c_w1)

        c_w2 = _mada_cpp.tile_nurbs_courses_cpp(
            surf, 0.039, surf.eval_offset_points(UV0, 0.039), UV0, F0, field, uv_dom, planes,
            0.280, 0.140, 0.015, 0.007, 0.005, 0.5, False,
            web_l2, web_l1, 0.006, 2, f"gothic_web_w{rot_k}_L2",
        )
        web_l2.extend(c_w2)
        surfs.append(surf)
        meshes.append(md0)
        fields.append(field)

    return _pack_vault_result(
        "10_gothic_ribbed_catalan",
        "Gothic Ribbed Catalan Vault (1382 Jofre Chapel Valencia)",
        "Bay 4.40 x 4.40 m, rise 1.30 m | Intrados diagonal/wall brick ribs + 2-layer Rasilla webs",
        surfs, meshes, fields, [web_l1, web_l2],
    )


def build_herringbone_dome():
    """11. Guastavino Banded Chevron / Herringbone Dome (Bronx Zoo Elephant House 1908 / Chapel of Our Lady,
    Ochsendorf 2010 pp. 118-119 & Du, Van Mele & Block IASS 2023 Fig. 1):
    Span 4.80 m, Rise 1.38 m, Oculus 1.00 m | 8 meridional rib bands + chevron herringbone gores (L1) + hoop rings (L2)."""
    span, rise, r_oc = 4.80, 1.38, 0.50
    r_max = 0.5 * span
    R = (r_max ** 2 + rise ** 2) / (2.0 * rise)
    ug = np.linspace(-1.05, 1.05, 45)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X, Y = r_max * U, r_max * Vg
    Z = np.sqrt(np.clip(R ** 2 - X ** 2 - Y ** 2, (R - 1.4 * rise) ** 2, R ** 2)) - (R - rise)
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=22, nv=22)

    th = np.linspace(0.0, 2.0 * np.pi, 128, endpoint=False)
    outer_uv = np.column_stack([np.cos(th), np.sin(th)])
    hole_uv = np.column_stack([(r_oc / r_max) * np.cos(th[::-1]), (r_oc / r_max) * np.sin(th[::-1])])
    full_dom = [(outer_uv, [hole_uv])]
    md_full = _mada_cpp.mesh_nurbs_uv_cgal(surf, outer_uv, [hole_uv], 0.0, 0.045, 0.030)

    # Layer 1a: 8 meridional radial brick bands from springing to oculus
    l1_tiles = []
    n_sec = 8
    base_planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    for m in range(n_sec):
        ang = m * (2.0 * np.pi / n_sec)
        rs = np.linspace(r_oc / r_max + 0.02, 0.99, 45)
        sp_uv = np.column_stack([rs * np.cos(ang), rs * np.sin(ang)])
        cts = _mada_cpp.tile_nurbs_spine_rib_cpp(
            surf, 0.008, sp_uv, full_dom, base_planes,
            0.260, 0.130, 0.016, 0.007, 0.005, 0.0, 0.0,
            l1_tiles, [], 0.005, 1, f"meridian_band_{m}",
        )
        l1_tiles.extend(cts)

    # Layer 1b: 8 spherical gores, each split into +-36 deg herringbone chevron half-gores!
    for m in range(n_sec):
        a0 = m * (2.0 * np.pi / n_sec)
        a1 = (m + 1) * (2.0 * np.pi / n_sec)
        amid = 0.5 * (a0 + a1)
        for half_id, (aa, ab, tilt_sgn) in enumerate(((a0 + 0.020, amid - 0.003, 1.0), (amid + 0.003, a1 - 0.020, -1.0))):
            angs = np.linspace(aa, ab, 20)
            r_lo = r_oc / r_max + 0.01
            gore_uv = np.vstack([
                np.column_stack([np.cos(angs), np.sin(angs)]),
                np.column_stack([r_lo * np.cos(angs[::-1]), r_lo * np.sin(angs[::-1])]),
            ])
            md_g = _mada_cpp.mesh_nurbs_uv_cgal(surf, gore_uv, [], 0.008, 0.035, 0.024)
            Vg, UVg, Fg = np.asarray(md_g.V), np.asarray(md_g.UV), np.asarray(md_g.F, dtype=np.int32)
            # Intrinsic chevron scalar field: radial climb + signed azimuthal twist -> +-36 deg herringbone!
            rad_g = np.linalg.norm(Vg[:, :2], axis=1)
            d_az = np.angle(np.exp(1j * (np.arctan2(Vg[:, 1], Vg[:, 0]) - amid)))
            phi_chev = (r_max - rad_g) * 0.82 + tilt_sgn * 0.58 * (rad_g * d_az)
            phi_chev -= phi_chev.min()
            fld_g = _mada_cpp.evaluate_scalar_field_gradients(
                np.ascontiguousarray(Vg, dtype=np.float64),
                np.ascontiguousarray(Fg, dtype=np.int32),
                np.ascontiguousarray(phi_chev, dtype=np.float64),
            )
            # Clean 3D radial mitre planes at sector edges & chevron spine
            n_lo = np.array([-np.sin(aa), np.cos(aa), 0.0])
            n_hi = np.array([np.sin(ab), -np.cos(ab), 0.0])
            g_planes = np.array([
                [0.0, 0.0, 1.0, 0.0],
                [n_lo[0], n_lo[1], 0.0, 0.003],
                [n_hi[0], n_hi[1], 0.0, 0.003],
            ])
            cts_g = _mada_cpp.tile_nurbs_courses_cpp(
                surf, 0.008, Vg, UVg, Fg, fld_g, [(gore_uv, [])], g_planes,
                0.260, 0.130, 0.016, 0.007, 0.005, 0.25 * half_id, False,
                l1_tiles, [], 0.005, 1, f"chevron_gore_{m}_{half_id}",
            )
            l1_tiles.extend(cts_g)

    # Layer 2: Continuous concentric compression rings locking the dome structurally from springing to oculus!
    Vf, UVf, Ff = np.asarray(md_full.V), np.asarray(md_full.UV), np.asarray(md_full.F, dtype=np.int32)
    r_xy_f = np.linalg.norm(Vf[:, :2], axis=1)
    phi_f = R * np.arcsin(np.clip(r_max / R, 0.0, 0.9999)) - R * np.arcsin(np.clip(r_xy_f / R, 0.0, 0.9999))
    fld_f = _mada_cpp.evaluate_scalar_field_gradients(
        np.ascontiguousarray(Vf, dtype=np.float64), np.ascontiguousarray(Ff, dtype=np.int32),
        np.ascontiguousarray(phi_f, dtype=np.float64),
    )
    l2_tiles = _mada_cpp.tile_nurbs_courses_cpp(
        surf, 0.038, surf.eval_offset_points(UVf, 0.038), UVf, Ff, fld_f, full_dom, base_planes,
        0.260, 0.130, 0.016, 0.010, 0.005, 0.5, False,
        [], l1_tiles, 0.0055, 2, "herringbone_dome_hoops_L2",
    )

    return _pack_vault_result(
        "11_herringbone_dome",
        "Guastavino Banded Herringbone Dome (Bronx Zoo / Chapel of Our Lady)",
        "Span 4.80 m, oculus 1.00 m | 8 meridional bands + chevron gores (L1) + compression hoops (L2)",
        [surf], [md_full], [fld_f], [l1_tiles, l2_tiles],
    )


def build_eth_2011_prototype():
    """12. ETH Zurich 2011 Free-Form Funicular Tile Vault Prototype (vimeo.com/60064510; Davis, Rippmann & Block 2012):
    Asymmetric 5.60 x 4.20 x 1.75 m shell with structural fold, narrow point support, and 3 open-edge arches."""
    Lx, Ly = 5.60, 4.20
    ug = np.linspace(-1.05, 1.05, 49)
    vg = np.linspace(-1.05, 1.05, 45)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X = 0.5 * Lx * U
    Y = 0.5 * Ly * Vg

    # Asymmetric 3-support funicular height field + diagonal structural thrust fold (Davis et al. 2012 Fig. 3)
    sup_pts = np.array([[-2.45, -1.70], [-2.20, 1.65], [2.55, -0.15]])
    d_min2 = np.minimum.reduce([(X - sx) ** 2 + (Y - sy) ** 2 for sx, sy in sup_pts])
    fold = 0.22 * np.exp(-((0.55 * X - 0.83 * Y - 0.15) / 0.65) ** 2) * (1.0 - 0.12 * (U ** 2 + Vg ** 2))
    Z = 1.75 * (1.0 - np.exp(-d_min2 / 3.2)) - 0.16 * (U ** 2 + Vg ** 2) + fold
    # Pull the 3 support zones smoothly through z = 0 for crisp floor cuts
    for sx, sy, w_r in [(-2.45, -1.70, 0.85), (-2.20, 1.65, 0.70), (2.55, -0.15, 0.48)]:
        Z -= 0.28 * np.exp(-((X - sx) ** 2 + (Y - sy) ** 2) / (w_r ** 2))
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=22, nv=20)

    # Concave 3-arch scalloped plan outline with wide west footing, NW footing, and slender East point support!
    th = np.linspace(0.0, 2.0 * np.pi, 180, endpoint=False)
    ang_sups = [np.arctan2(-1.70, -2.45), np.arctan2(1.65, -2.20), np.arctan2(-0.15, 2.55)]
    lobe = np.zeros_like(th)
    for a_s, wid in zip(ang_sups, (0.65, 0.55, 0.36)):
        da = np.angle(np.exp(1j * (th - a_s)))
        lobe += np.exp(-0.5 * (da / wid) ** 2)
    r_sc = 0.60 + 0.38 * (lobe / lobe.max())
    outer_uv = np.column_stack([r_sc * np.cos(th), r_sc * np.sin(th)])

    def src_fn(s, V, UV, F):
        # Smooth Signed Heat course field sweeping from the main West/NW abutments across the diagonal thrust fold
        # toward the slender East point support (avoiding C0 Voronoi shocks of exact multi-source MMP geodesics!)
        a_sw = np.linspace(ang_sups[0] - 0.30, ang_sups[0] + 0.30, 32)
        uv_sw = np.column_stack([0.96 * np.interp(a_sw % (2 * np.pi), th, r_sc) * np.cos(a_sw),
                                 0.96 * np.interp(a_sw % (2 * np.pi), th, r_sc) * np.sin(a_sw)])
        return solve_boundary_chain_field(V, F, [(s.eval_points(uv_sw), 1.0)], t_coef=6.0, eikonal_iters=2)

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.016, joint_nom=0.007, bed=0.012,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.042, h_edge_uv=0.026, name="eth_2011",
    )
    return _pack_vault_result(
        "12_eth_2011_prototype",
        "ETH 2011 Free-Form Funicular Prototype (Davis, Rippmann & Block 2012)",
        "5.60 x 4.20 x 1.75 m | Structural thrust fold + East point support + 3 open arches (vimeo/60064510)",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
    )


def build_medellin_wuf7_funnel():
    """13. Medellin WUF7 Thin-Tile Vault with Central Funnel Column (vimeo.com/111505778; Lopez Lopez et al. 2014):
    5.60 x 4.60 m semi-buried green-roof shell | Wide open front arch + smooth central funnel column touching z = 0."""
    Rx, Ry = 2.80, 2.30
    ug = np.linspace(-1.05, 1.05, 51)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X, Y = Rx * U, Ry * Vg
    r_c = np.sqrt((X - 0.15) ** 2 + (Y + 0.10) ** 2)
    # Vault rises to 1.85 m arch ring around a smooth funnel support dipping to z = 0 at (0.15, -0.10),
    # and drops to z = 0 at North/West earth-berm abutments while opening into wide South/East arches!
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
        sup_vs = [int(i) for i in np.where(V[:, 2] < 0.08)[0]]
        phi = np.asarray(_mada_cpp.exact_geodesic_distance_gc(
            np.ascontiguousarray(V, dtype=np.float64), np.ascontiguousarray(F, dtype=np.int32), sup_vs,
        ))
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64), np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    out = _tile_patch_layers(
        surf, outer_uv, [hole_uv], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.018, joint_nom=0.007, bed=0.012,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.042, h_edge_uv=0.026, name="medellin_wuf7",
    )
    return _pack_vault_result(
        "13_medellin_wuf7_funnel",
        "Medellin WUF7 Funnel-Column Catalan Shell (Lopez Lopez et al. 2014)",
        "5.60 x 4.60 m | Open park arches + central compression funnel column at z=0 (vimeo/111505778)",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
    )


def build_dieste_muncunill_shed():
    """14. Muncunill / Dieste Doubly-Curved Catenary-Gaussian Shed Vault (Terrassa 1907 & Lopez Lopez SAHC 2016):
    5.20 x 3.20 m | Catenary arch rising asymmetrically from 0.48 m low springing to 1.48 m clerestory arch."""
    Lx, Ly, a_c = 5.20, 3.20, 1.75
    ug = np.linspace(-1.04, 1.04, 49)
    vg = np.linspace(-0.04, 1.04, 37)
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    X = 0.5 * Lx * U
    Y = Ly * (Vg - 0.5)
    cat_u = (np.cosh(a_c) - np.cosh(a_c * np.clip(U, -1.06, 1.06))) / (np.cosh(a_c) - 1.0)
    # S-curve Gaussian rise modulation from low south arch (0.48 m) to high north clerestory arch (1.48 m)
    s_v = 3.0 * np.clip(Vg, 0.0, 1.0) ** 2 - 2.0 * np.clip(Vg, 0.0, 1.0) ** 3
    Z = (0.48 + 1.00 * s_v) * cat_u
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=22, nv=16)

    outer_uv = np.array([[-1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [-1.0, 1.0]])

    def src_fn(s, V, UV, F):
        vs = np.linspace(0.0, 1.0, 50)
        p_w = s.eval_points(np.column_stack([-np.ones_like(vs), vs]))
        return solve_boundary_chain_field(V, F, [(p_w, 1.0)], t_coef=3.0)

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0, -0.5 * Ly],
        [0.0, -1.0, 0.0, -0.5 * Ly],
    ])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.015, joint_nom=0.007, bed=0.011,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.042, h_edge_uv=0.026, name="dieste_gaussian",
    )
    return _pack_vault_result(
        "14_dieste_muncunill_shed",
        "Muncunill / Dieste Gaussian Catenary Vault (Lopez Lopez SAHC 2016)",
        "Span 5.20 m, depth 3.20 m, rise 0.48->1.48 m clerestory | Rasilla 280x140x15 mm (2 layers)",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
    )


def build_vaulted_floor_lunettes():
    """15. Ultra-Thin Corner-Supported Vaulted Floor with Edge Lunettes (Lopez Lopez, Veenendaal, Akbarzadeh & Block 2014;
    SUDU 2010 & vimeo.com/193874177): 3.80 x 3.80 m square bay, 0.52 m crown rise, 4 stiffening edge lunettes."""
    bay = 3.80
    half = 0.5 * bay
    ug = np.linspace(-1.05, 1.05, 45)
    U, Vg = np.meshgrid(ug, ug, indexing="ij")
    X, Y = half * U, half * Vg
    # Funicular dome on 4 corners (z=0 at (+-1, +-1)) + 4 upward stiffening lunette arches at edge midpoints!
    dome_z = 0.52 * (1.0 - 0.5 * (U ** 2 + Vg ** 2))
    lunette = 0.14 * (
        np.exp(-((U - 1.0) / 0.35) ** 2) * np.maximum(0.0, 1.0 - Vg ** 2) ** 2
        + np.exp(-((U + 1.0) / 0.35) ** 2) * np.maximum(0.0, 1.0 - Vg ** 2) ** 2
        + np.exp(-((Vg - 1.0) / 0.35) ** 2) * np.maximum(0.0, 1.0 - U ** 2) ** 2
        + np.exp(-((Vg + 1.0) / 0.35) ** 2) * np.maximum(0.0, 1.0 - U ** 2) ** 2
    )
    Z = dome_z + lunette
    surf = fit_bicubic_nurbs_3d(ug, ug, X, Y, Z, nu=20, nv=20)

    outer_uv = np.array([[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]])

    def src_fn(s, V, UV, F):
        crown_v = int(np.argmin(V[:, 0] ** 2 + V[:, 1] ** 2))
        d_crown = np.asarray(_mada_cpp.exact_geodesic_distance_gc(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            [crown_v],
        ))
        phi = float(d_crown.max()) - d_crown
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -half], [-1.0, 0.0, 0.0, -half],
        [0.0, 1.0, 0.0, -half], [0.0, -1.0, 0.0, -half],
    ])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.260, tile_W=0.130, tile_T=0.014, joint_nom=0.009, bed=0.011,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.038, h_edge_uv=0.025, name="floor_lunettes",
    )
    return _pack_vault_result(
        "15_vaulted_floor_lunettes",
        "Funicular Vaulted Floor with Edge Lunettes (Lopez Lopez et al. 2014)",
        "Bay 3.80 x 3.80 m, crown 0.52 m + 4 stiffening lunettes | 260x130x14 mm (vimeo/193874177)",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
    )


def _pack_vault_result(key, title, subtitle, surfs, meshes, fields, layers_cpp):
    layers_py = {}
    audit = {}
    for idx, cts in enumerate(layers_cpp):
        lid = idx + 1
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
    inter = _mada_cpp.audit_multi_layers_cpp(layers_cpp)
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
    """Build and 3D-GJK audit all 15 historical and contemporary Catalan/Guastavino NURBS vaults."""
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
    ]
    vaults = []
    for fn in builders:
        v = fn()
        vaults.append(v)
        if log:
            l1 = v["audit"][1]
            l2 = v["audit"][2]
            il = v["audit"]["inter_layer"][0]
            log(
                f"  {v['key']:24s} | L1: {l1['total']:4d} ({l1['whole']:4d} whole, {l1['collisions']} col, min {l1['min_gap_mm']:.1f} mm) "
                f"| L2: {l2['total']:4d} ({l2['whole']:4d} whole, {l2['collisions']} col, min {l2['min_gap_mm']:.1f} mm) "
                f"| bed {il['min_bed_mm']:.1f} mm ({il['collisions']} col)"
            )
    return vaults
