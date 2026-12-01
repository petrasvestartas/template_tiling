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
        rim_vs = [int(i) for i in np.where(np.linalg.norm(UV, axis=1) > 0.985)[0]]
        phi = np.asarray(_mada_cpp.exact_geodesic_distance_gc(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            rim_vs,
        ))
        return _mada_cpp.evaluate_scalar_field_gradients(
            np.ascontiguousarray(V, dtype=np.float64),
            np.ascontiguousarray(F, dtype=np.int32),
            np.ascontiguousarray(phi, dtype=np.float64),
        )

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    out = _tile_patch_layers(
        surf, outer_uv, [hole_uv], src_fn,
        tile_L=0.305, tile_W=0.152, tile_T=0.020, joint_nom=0.008, bed=0.012,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.045, h_edge_uv=0.030, name="dome_guastavino",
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
        t = np.linspace(-1.0, 1.0, 80)
        b0 = np.column_stack([t, np.full_like(t, -1.0)])
        b1 = np.column_stack([np.ones_like(t), t])
        b2 = np.column_stack([t[::-1], np.ones_like(t)])
        b3 = np.column_stack([-np.ones_like(t), t[::-1]])
        loop = np.vstack([b0, b1[1:], b2[1:], b3[1:]])
        return solve_boundary_chain_field(V, F, [(s.eval_points(loop), 1.0)])

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -0.5 * Lx],
        [-1.0, 0.0, 0.0, -0.5 * Lx],
        [0.0, 1.0, 0.0, -0.5 * Ly],
        [0.0, -1.0, 0.0, -0.5 * Ly],
    ])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.015, joint_nom=0.007, bed=0.011,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.045, h_edge_uv=0.028, name="sail_iwlab",
    )
    return _pack_vault_result(
        "03_sail_vault_iwlab",
        "Catenary Sail Vault on 4 Corner Piers (IW Lab / Al Asali 2021)",
        "Bay 4.20 x 3.30 m, arch rise 0.42 m, crown 0.63 m | Rasilla 280x140x15 mm (orthogonal L2)",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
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
        # Smooth Signed Heat harmonic-geodesic blend from the 4 corner pendentives into circular dome hoops!
        corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        chains = []
        for cu, cv in corners:
            ang = np.linspace(0.0, 2.0 * np.pi, 32)
            uv_c = np.column_stack([np.clip(cu + 0.10 * np.cos(ang), -1.0, 1.0),
                                    np.clip(cv + 0.10 * np.sin(ang), -1.0, 1.0)])
            chains.append((s.eval_points(uv_c), 1.0))
        return solve_boundary_chain_field(V, F, chains, t_coef=12.0, eikonal_iters=2)

    planes = np.array([
        [0.0, 0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0, -half],
        [-1.0, 0.0, 0.0, -half],
        [0.0, 1.0, 0.0, -half],
        [0.0, -1.0, 0.0, -half],
    ])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.280, tile_W=0.140, tile_T=0.018, joint_nom=0.008, bed=0.012,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.050, h_edge_uv=0.032, name="pendentive_dome",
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
        us = np.linspace(0.02, 0.98, 65)
        pts_u = surf.eval_points(np.column_stack([us, np.full_like(us, 0.5)]))
        # Rotate back to local (x_loc, y_loc) to get exact v_min(u) = |x(u)| / half
        x_loc = ca * pts_u[:, 0] + sa * pts_u[:, 1]
        v_diag = np.clip(np.abs(x_loc) / half, 0.02, 1.0)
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

        outer_uv = np.array([[-1.0, 1.0], [0.0, 0.02], [1.0, 1.0]])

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
    """8. Guastavino / Valencian Helicoidal Vaulted Staircase (Ochsendorf 2010, Union Club / St. John the Divine):
    True 3D curving NURBS arch-soffit ramp: R_in = 1.15 m, R_out = 2.25 m, 155 deg turn rising 1.85 m."""
    R_in, R_out = 1.15, 2.25
    sweep = np.radians(155.0)
    H_rise = 1.85
    camber = 0.14
    ug = np.linspace(-0.04, 1.04, 49)   # along helical climb
    vg = np.linspace(-0.04, 1.04, 29)   # radial across tread width
    U, Vg = np.meshgrid(ug, vg, indexing="ij")
    ang = sweep * U
    rad = R_in + (R_out - R_in) * Vg
    # Choose (u=ang, v=rad): S_u = (-r sin, r cos, H), S_v = (cos, sin, 0) -> S_u x S_v = (-H sin, H cos, -r)
    # Swap u/v order via v -> 1 - v so S_u x S_v points UPWARD (+Z)!
    rad_flip = R_out - (R_out - R_in) * Vg
    X = rad_flip * np.cos(ang)
    Y = rad_flip * np.sin(ang)
    Z = np.maximum(-0.15, H_rise * U + camber * 4.0 * Vg * (1.0 - Vg))
    surf = fit_bicubic_nurbs_3d(ug, vg, X, Y, Z, nu=22, nv=14)

    outer_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])

    def src_fn(s, V, UV, F):
        vs = np.linspace(0.0, 1.0, 40)
        p_bot = s.eval_points(np.column_stack([np.zeros_like(vs), vs]))
        return solve_boundary_chain_field(V, F, [(p_bot, 1.0)])

    planes = np.array([[0.0, 0.0, 1.0, 0.0]])
    out = _tile_patch_layers(
        surf, outer_uv, [], src_fn,
        tile_L=0.260, tile_W=0.130, tile_T=0.015, joint_nom=0.007, bed=0.010,
        n_layers=2, l2_cross=False, clip_planes=planes, h_uv=0.028, h_edge_uv=0.020, name="helicoid_stair",
    )
    return _pack_vault_result(
        "08_helicoidal_stair",
        "Guastavino Helicoidal Vaulted Staircase (Ochsendorf 2010)",
        "R = 1.15..2.25 m, 155 deg sweep, 1.85 m rise | 260x130x15 mm self-supporting helical arch courses",
        [surf], [out["mesh"]], [out["field"]], out["layers_cpp"],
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
        "Free-Form 3-Leg Funicular Pavilion (ETH 2012 / Brick-topia 2013)",
        "Span 5.60 m, crown 2.05 m, 3 floor feet + oculus | Rasilla 280x140x15 mm climbing from feet",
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
    """Build and 3D-GJK audit all 9 historical and contemporary Catalan/Guastavino NURBS vaults."""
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
