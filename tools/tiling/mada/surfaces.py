"""Smooth principal-curvature shell surface, non-overlapping rib strips, flush infill patches, and trimmed top surface.

Built directly on the TNA thrust network of step 1:
  - One C2-smooth bicubic B-spline height field S(x, y) over the vault plan, fitted to the TNA equilibrium heights
    and support closing lines with thin-plate Hessian fairing and principal-curvature alignment along the main ribs
    (minimising geodesic torsion d^T Hess(S) n so the main ribs follow lines of curvature of S), and run on into the
    floor at the support on the right opening (node 91), so the floor cuts the layers flat there as at the leg feet.
  - Continuous rib strips of exact 3D width RIB_WIDTH (140 mm) on S, mitred at chain bends and trimmed cleanly at
    crossings in rib-hierarchy order so rib strips meet without overlaps or gaps.
  - Sixteen infill patch surfaces between the ribs, lying flush on S (zero vertical lift) and trimmed vertically by
    the exact rib strip edges and original support/plan outlines, sharing bit-identical boundary vertices with the ribs.
  - One smooth top surface at the extrados/top-layer shell offset, trimmed vertically by the original plan outline
    and the two octagonal openings.
"""
import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient

from cpp_ext import _mada_cpp
import develop_geometry as dg

RIB_CHAINS = [
    (0, [1, 4]),
    (0, [7, 12, 20, 23]),
    (0, [27, 30]),
    (0, [34, 40, 44]),
    (0, [45, 41, 37]),
    (0, [33, 25, 21, 19]),
    (0, [17, 9, 0]),
    (1, [5, 11, 18]),
    (1, [2, 10, 16]),
    (1, [26, 29, 36]),
    (1, [32, 38, 43]),
    (2, [3, 6, 8]),
    (2, [13, 14, 15]),
    (2, [22]),
    (2, [35, 28, 24]),
    (2, [31, 39]),
    (2, [42]),
]


class SmoothShell:
    """C++20 bicubic B-spline height field z = S(x, y) (Piegl & Tiller + Eigen SimplicialLDLT) wrapped via nanobind."""

    def __init__(self, cpp_shell):
        self._cpp = cpp_shell
        self.ku = np.asarray(cpp_shell.ku)
        self.kv = np.asarray(cpp_shell.kv)
        self.C = np.asarray(cpp_shell.C)

    def f(self, xy, d=(0, 0)):
        pts = np.ascontiguousarray(np.atleast_2d(xy)[:, :2], dtype=np.float64)
        return np.asarray(self._cpp.f(pts, int(d[0]), int(d[1])))

    def point(self, xy):
        pts = np.ascontiguousarray(np.atleast_2d(xy)[:, :2], dtype=np.float64)
        return np.asarray(self._cpp.point(pts))

    def grad(self, xy):
        pts = np.ascontiguousarray(np.atleast_2d(xy)[:, :2], dtype=np.float64)
        return np.asarray(self._cpp.grad(pts))

    def hess(self, xy):
        return self.f(xy, (2, 0)), self.f(xy, (1, 1)), self.f(xy, (0, 2))

    def normal(self, xy):
        pts = np.ascontiguousarray(np.atleast_2d(xy)[:, :2], dtype=np.float64)
        return np.asarray(self._cpp.normal(pts))

    def lift(self, xy, w):
        w = np.atleast_2d(w)[:, :2]
        return np.column_stack([w, (self.grad(xy) * w).sum(axis=1)])

    def offset_point(self, xy, h):
        pts = np.ascontiguousarray(np.atleast_2d(xy)[:, :2], dtype=np.float64)
        return np.asarray(self._cpp.offset_point(pts, float(h)))

    def offset_normal(self, xy, h):
        pts = np.ascontiguousarray(np.atleast_2d(xy)[:, :2], dtype=np.float64)
        return np.asarray(self._cpp.offset_normal(pts, float(h)))

    def geodesic_torsion(self, xy, d2):
        pts = np.ascontiguousarray(np.atleast_2d(xy)[:, :2], dtype=np.float64)
        dirs = np.ascontiguousarray(np.atleast_2d(d2)[:, :2], dtype=np.float64)
        return np.asarray(self._cpp.geodesic_torsion(pts, dirs))


def fit_shell_surface(D, G, cls, segs, X, Z, h=0.14, w_sup=2e3, w_node=6e2, w_rib=100.0, w_bend=0.015, w_prin=0.01):
    sup_idx = sorted(v for v in cls if cls[v] == "S")
    int_idx = sorted(v for v in cls if cls[v] in "VEF")

    # 1. Derive exact TNA funicular rib arches through every thrust-network node (zero overshoot / zero kinks)
    #    and solve topology-aware thin-plate Hessian fairing strictly on the welded 16-patch vault topology
    lines = dg.rib_lines(segs, cls, X)
    ribs_init = dg.sample_ribs(segs, lines, X, Z)
    # Keep a snapshot of the exact TNA-derived rib arches before fair_surface overwrites ribs_init in place
    rib_arch_pts = np.vstack([r["P"][::3] for r in ribs_init])
    polys = dg.patch_polygons(D, G, cls, X)
    patches_init = {}
    for f, poly in polys.items():
        B3, tags = [], []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            P_seg, tg = dg.boundary_piece(p, q, segs, ribs_init, Z, X)
            B3.append(P_seg[:-1])
            tags += tg[:-1]
        B3 = np.vstack(B3)
        C3, curve_lines = dg.cross_curves(f, G, cls, X, Z)
        V2, T = dg.mesh_patch(B3[:, :2], X[f], C3[:, :2])
        nb_p = len(B3)
        z_p = dg.solve_patch(V2, T, np.arange(nb_p + 1 + len(C3)), np.concatenate([B3[:, 2], [Z[f]], C3[:, 2]]))
        patches_init[f] = dict(V=np.column_stack([V2, z_p]), T=T, nb=nb_p, tags=tags, poly=poly, curves=curve_lines)

    fair = dg.fair_surface(patches_init, ribs_init, cls, X, Z, dg.FAIR_WEIGHT)
    V_fair = fair["V"]

    # Anchor SmoothShellCpp gently along the exact TNA rib arches so S never develops S-bends or arch humps
    rib_fit_xy = np.vstack([V_fair[:, :2], rib_arch_pts[:, :2], rib_arch_pts[:, :2]])
    rib_fit_z = np.concatenate([V_fair[:, 2], rib_arch_pts[:, 2], rib_arch_pts[:, 2]])

    # 2. Only clamp continuous closing lines along the elevated west wall (Z > 0.5 m), NOT non-collinear z=0 foot
    #    triangles (which would otherwise lock both S_x = 0 and S_y = 0 at steep 72 deg floor springings!)
    close_pts, close_z = [], []
    for u, v in D["support_closing_edges"]:
        if Z[u] > 0.5 and Z[v] > 0.5:
            t = np.linspace(0, 1, 9)[1:-1]
            close_pts.append(X[u] + np.outer(t, X[v] - X[u]))
            close_z.append(Z[u] + t * (Z[v] - Z[u]))

    prin_pts, prin_d, prin_n = [], [], []
    rank_of = {k: r for r, ch in RIB_CHAINS for k in ch}
    for k, r in enumerate(ribs_init):
        if rank_of.get(k, 2) <= 1:
            prin_pts.append(r["P"][:, :2])
            prin_d.append(np.tile(r["d"], (len(r["P"]), 1)))
            prin_n.append(np.tile(r["n"], (len(r["P"]), 1)))

    prin_xy = np.ascontiguousarray(np.vstack(prin_pts), dtype=np.float64)
    pd = np.ascontiguousarray(np.vstack(prin_d), dtype=np.float64)
    pn = np.ascontiguousarray(np.vstack(prin_n), dtype=np.float64)

    cpp_shell = _mada_cpp.SmoothShellCpp.fit(
        np.ascontiguousarray(X[sup_idx], dtype=np.float64),
        np.ascontiguousarray(Z[sup_idx], dtype=np.float64),
        np.ascontiguousarray(np.vstack(close_pts), dtype=np.float64),
        np.ascontiguousarray(np.concatenate(close_z), dtype=np.float64),
        np.ascontiguousarray(X[int_idx], dtype=np.float64),
        np.ascontiguousarray(Z[int_idx], dtype=np.float64),
        np.ascontiguousarray(rib_fit_xy, dtype=np.float64),
        np.ascontiguousarray(rib_fit_z, dtype=np.float64),
        prin_xy, pd, pn,
        np.ascontiguousarray(X, dtype=np.float64),
        float(h), float(w_sup), float(w_node), float(w_rib), float(w_bend), float(w_prin),
    )
    S = SmoothShell(cpp_shell)
    sup_err = S.f(X[sup_idx]) - Z[sup_idx]
    int_err = S.f(X[int_idx]) - Z[int_idx]
    fair_err = S.f(V_fair[:, :2]) - V_fair[:, 2]
    tau = np.abs(S.geodesic_torsion(prin_xy, pd))
    stats = dict(
        sup_rms_mm=float(np.sqrt(np.mean(sup_err ** 2)) * 1000.0),
        sup_max_mm=float(np.max(np.abs(sup_err)) * 1000.0),
        node_rms_mm=float(np.sqrt(np.mean(int_err ** 2)) * 1000.0),
        node_max_mm=float(np.max(np.abs(int_err)) * 1000.0),
        fair_rms_mm=float(np.sqrt(np.mean(fair_err ** 2)) * 1000.0),
        torsion_p50=float(np.median(tau)),
        torsion_p90=float(np.percentile(tau, 90)),
    )
    return S, stats


def lower_opening_feet(S, D, X, Z, drop=0.40, radius=0.30, reach=0.15):
    """The shell run on into the floor at a floor support on an opening of the form diagram.

    Node 91, the tip of the right opening, is the one support between arches that all rise from it: the fit rises on
    every side, so the three layers bowl over it and the top one stays 12 cm above the floor, while at the leg feet the
    shell runs on down past the supports and the floor cuts every layer flat. Here the bowl's bottom, the lowest point
    of the fit within `reach` of the support, is lowered `drop` under a smooth bump (1 - r^2/radius^2)^3 set on the
    control points at their Greville abscissae: the floor then cuts all three layers at about 70 degrees, as at the leg
    feet, the opening comes down to the floor, and the TNA nodes around move by about a millimetre.
    """
    on_openings = {int(v) for o in D["openings"] for v in o} & {int(v) for v in D["supports"]}
    feet = [v for v in sorted(on_openings) if Z[v] < 0.02]
    if not feet:
        return S, feet
    gu = (S.ku[1:-3] + S.ku[2:-2] + S.ku[3:-1]) / 3.0
    gv = (S.kv[1:-3] + S.kv[2:-2] + S.kv[3:-1]) / 3.0
    GU, GV = np.meshgrid(gu, gv, indexing="ij")
    step = np.arange(-reach, reach + 1e-9, 0.0025)
    disk = np.array([(a, b) for a in step for b in step if a * a + b * b <= reach * reach])
    C = S.C.copy()
    for v in feet:
        around = X[v, :2] + disk
        bottom = around[int(np.argmin(S.f(around)))]
        r2 = ((GU - bottom[0]) ** 2 + (GV - bottom[1]) ** 2) / radius ** 2
        C -= drop * np.where(r2 < 1.0, (1.0 - r2) ** 3, 0.0)
    return SmoothShell(_mada_cpp.SmoothShellCpp(S.ku, S.kv, np.ascontiguousarray(C))), feet


def _polyline_crossing(P, Q, near):
    inter = LineString(P).intersection(LineString(Q))
    if inter.is_empty:
        return None
    pts = (
        [np.array([inter.x, inter.y])]
        if inter.geom_type == "Point"
        else [np.array([g.x, g.y]) for g in getattr(inter, "geoms", []) if g.geom_type == "Point"]
    )
    if not pts:
        return None
    return min(pts, key=lambda p: np.linalg.norm(p - near))


def _trim_polyline(P, p_start, p_end):
    ls = LineString(P)
    s0 = ls.project(Point(*p_start))
    s1 = ls.project(Point(*p_end))
    if s0 > s1:
        P = P[::-1]
        ls = LineString(P)
        s0 = ls.project(Point(*p_start))
        s1 = ls.project(Point(*p_end))
    coords = np.asarray(ls.coords)
    dists = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(coords, axis=0), axis=1))]
    mid_mask = (dists > s0 + 1e-6) & (dists < s1 - 1e-6)
    return np.vstack([p_start, coords[mid_mask], p_end])


def _canonical_resample_ring(coords, h_edge=0.02):
    """Subdivide snap-rounded ring edges deterministically (canonical endpoint order) so shared edges between
    adjacent polygons produce bit-for-bit identical 2D and 3D vertices with zero boundary T-junctions."""
    pts_raw = np.asarray(coords, float)[:, :2]
    if len(pts_raw) > 1 and np.linalg.norm(pts_raw[0] - pts_raw[-1]) < 1e-9:
        pts_raw = pts_raw[:-1]
    pts = []
    for p in pts_raw:
        if not pts or np.linalg.norm(p - pts[-1]) > 1e-7:
            pts.append(p.copy())
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < 1e-7:
        pts.pop()
    pts = np.array(pts)
    out = []
    n = len(pts)
    for i in range(n):
        p = pts[i]
        q = pts[(i + 1) % n]
        L = float(np.linalg.norm(q - p))
        if L < 1e-8:
            continue
        m = max(1, int(np.ceil(L / h_edge)))
        if m == 1:
            out.append(p)
            continue
        fwd = (p[0] < q[0]) or (p[0] == q[0] and p[1] <= q[1])
        a, b = (p, q) if fwd else (q, p)
        t = np.linspace(0.0, 1.0, m + 1)
        seg = a[None, :] + t[:, None] * (b - a)[None, :]
        if not fwd:
            seg = seg[::-1]
        out.extend(seg[:-1])
    return np.array(out)


def _weld_triangle_mesh(V, F, tol=5e-4):
    """Weld coincident/near-coincident vertices (within tol) and remove degenerate triangles."""
    V = np.asarray(V, dtype=np.float64)
    F = np.asarray(F, dtype=np.int64)
    if len(V) == 0 or len(F) == 0:
        return V, F
    from scipy.spatial import cKDTree
    tree = cKDTree(V)
    pairs = tree.query_pairs(tol)
    if not pairs:
        return V, F
    parent = np.arange(len(V), dtype=np.int64)

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in pairs:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    roots = np.array([find(i) for i in range(len(V))], dtype=np.int64)
    uniq, inv = np.unique(roots, return_inverse=True)
    # Average welded vertex positions for smooth continuity
    V_new = np.zeros((len(uniq), 3), dtype=np.float64)
    counts = np.zeros(len(uniq), dtype=np.int64)
    np.add.at(V_new, inv, V)
    np.add.at(counts, inv, 1)
    V_new /= counts[:, None]

    F_new = inv[F]
    valid = (F_new[:, 0] != F_new[:, 1]) & (F_new[:, 1] != F_new[:, 2]) & (F_new[:, 2] != F_new[:, 0])
    F_new = F_new[valid]
    return V_new, F_new


def mesh_polygon_on_shell(poly, S, offset=0.0, h_mesh=0.03, h_edge=0.02):
    """Triangulate a 2D Shapely Polygon (with optional holes) via C++20 CGAL Constrained Delaunay Triangulation."""
    poly = orient(poly, sign=1.0)
    outer_xy = np.ascontiguousarray(np.asarray(poly.exterior.coords, dtype=np.float64)[:, :2])
    holes_xy = [
        np.ascontiguousarray(np.asarray(r.coords, dtype=np.float64)[:, :2])
        for r in poly.interiors
        if Polygon(r).area > 1e-4
    ]
    md = _mada_cpp.mesh_polygon_cgal(outer_xy, holes_xy, S._cpp, float(offset), float(h_mesh), float(h_edge))
    V_w, F_w = _weld_triangle_mesh(np.asarray(md.V), np.asarray(md.F, dtype=np.int64), tol=5e-4)
    return (
        V_w,
        F_w,
        np.asarray(md.outer_resampled),
        [np.asarray(hr) for hr in md.holes_resampled],
    )


def build_model(D, XY, Z, log=print):
    """Build the complete MADA surface and falsework model M from TNA inputs (D, XY, Z)."""
    G, cls = dg.classify(D, XY)
    segs, X = dg.rib_segments(G, cls, XY)
    S, surf_stats = fit_shell_surface(D, G, cls, segs, X, Z)
    S, feet = lower_opening_feet(S, D, X, Z)
    HALF = 0.5 * dg.RIB_WIDTH

    # 1. Raw rib segments on S (exact 3D width RIB_WIDTH = 140 mm along conjugate principal/tangent direction B)
    ribs = []
    for k, (a, e, b_n) in enumerate(segs):
        A, B_pt = X[a], X[b_n]
        L = float(np.linalg.norm(B_pt - A))
        d = (B_pt - A) / L
        n2 = np.array([-d[1], d[0]])
        ext = 0.55
        ds = 0.015
        u_ext = np.unique(np.r_[np.arange(-ext, L + ext + 1e-9, ds), 0.0, L])
        C_ext = A + np.outer(u_ext, d)
        g = S.grad(C_ext)
        T = np.column_stack([np.tile(d, (len(u_ext), 1)), g @ d])
        T /= np.linalg.norm(T, axis=1, keepdims=True)
        N = S.normal(C_ext)
        B = np.cross(N, T)
        B /= np.linalg.norm(B, axis=1, keepdims=True)
        if (B[:, :2] @ n2).mean() < 0:
            B = -B
        left_ext = C_ext + HALF * B[:, :2]
        right_ext = C_ext - HALF * B[:, :2]
        in_seg = (u_ext >= -1e-9) & (u_ext <= L + 1e-9)
        ui = u_ext[in_seg]
        Ci = C_ext[in_seg]
        Pi = S.point(Ci)
        Bi, Ni, Ti = B[in_seg], N[in_seg], T[in_seg]
        sigma = Bi[:, 2] / np.linalg.norm(Bi[:, :2], axis=1)
        ue = float((X[e] - A) @ d) if e is not None else None
        ribs.append(dict(
            k=k, seg=(a, e, b_n), A=A, B_pt=B_pt, L=L, ue=ue, d=d, n=n2,
            u_ext=u_ext, C_ext=C_ext, left_ext=left_ext, right_ext=right_ext, B_ext=B, N_ext=N, T_ext=T,
            u=ui, P=Pi, t=Ti, b=Bi, N=Ni, sigma=sigma,
            left=S.point(left_ext[in_seg]), right=S.point(right_ext[in_seg]),
            left_in=S.point(left_ext[in_seg]) - dg.C_INTRADOS * Ni,
            right_in=S.point(right_ext[in_seg]) - dg.C_INTRADOS * Ni,
        ))

    patch_polys_idx = dg.patch_polygons(D, G, cls, X)
    center_patches = {f: Polygon(X[[v for v in poly if cls[v] in "VS"]]) for f, poly in patch_polys_idx.items()}
    for r in ribs:
        mid = r["A"] + 0.5 * r["L"] * r["d"]
        r["sides"] = [
            any(P.contains(Point(*(mid + 0.05 * r["n"]))) for P in center_patches.values()),
            any(P.contains(Point(*(mid - 0.05 * r["n"]))) for P in center_patches.values()),
        ]

    # 2. Exact original vault plan outline & opening loops
    def seg_between(u_n, v_n):
        for k, (a, _, b_n) in enumerate(segs):
            if {a, b_n} == {u_n, v_n}:
                return k
        return None

    def build_loop(vs_cycle, is_outer=True):
        pieces = []
        n = len(vs_cycle)
        for i in range(n):
            u_n, v_n = vs_cycle[i], vs_cycle[(i + 1) % n]
            k = seg_between(u_n, v_n)
            if k is not None:
                r = ribs[k]
                fwd = r["seg"][0] == u_n
                if is_outer:
                    curve = r["right_ext"].copy() if fwd else r["left_ext"][::-1].copy()
                else:
                    curve = r["left_ext"].copy() if fwd else r["right_ext"][::-1].copy()
                pieces.append(dict(kind="rib", k=k, u=u_n, v=v_n, curve=curve))
            else:
                pieces.append(dict(kind="support", k=None, u=u_n, v=v_n, pts=[X[u_n], X[v_n]]))
        merged = []
        for pc in pieces:
            if pc["kind"] == "support" and merged and merged[-1]["kind"] == "support":
                dp = merged[-1]["pts"][-1] - merged[-1]["pts"][0]
                dc = pc["pts"][-1] - pc["pts"][0]
                if (dp / np.linalg.norm(dp)) @ (dc / np.linalg.norm(dc)) > 0.95:
                    merged[-1]["pts"].append(pc["pts"][-1])
                    merged[-1]["v"] = pc["v"]
                    continue
            merged.append(pc)
        if len(merged) > 1 and merged[0]["kind"] == "support" and merged[-1]["kind"] == "support":
            dp = merged[-1]["pts"][-1] - merged[-1]["pts"][0]
            dc = merged[0]["pts"][-1] - merged[0]["pts"][0]
            if (dp / np.linalg.norm(dp)) @ (dc / np.linalg.norm(dc)) > 0.95:
                merged[0]["pts"] = merged[-1]["pts"][:-1] + merged[0]["pts"]
                merged[0]["u"] = merged[-1]["u"]
                merged.pop()
        for pc in merged:
            if pc["kind"] == "support":
                p0, p1 = pc["pts"][0], pc["pts"][-1]
                if abs(p0[0] - dg.WALL_X) < 0.01 and abs(p1[0] - dg.WALL_X) < 0.01:
                    p0 = np.array([dg.WALL_X, p0[1]])
                    p1 = np.array([dg.WALL_X, p1[1]])
                d_u = (p1 - p0) / np.linalg.norm(p1 - p0)
                pc["curve"] = np.vstack([p0 - 0.6 * d_u, p0, p1, p1 + 0.6 * d_u])
        m = len(merged)
        corners = [_polyline_crossing(merged[i]["curve"], merged[(i + 1) % m]["curve"], X[merged[i]["v"]]) for i in range(m)]
        pts, kinds, owners = [], [], []
        for i in range(m):
            sc = _trim_polyline(merged[i]["curve"], corners[i - 1], corners[i])
            pts.append(sc[:-1])
            kd = "edge" if merged[i]["kind"] == "rib" else "support"
            kinds.extend([kd] * (len(sc) - 1))
            owners.extend([merged[i]["k"]] * (len(sc) - 1))
        return np.vstack(pts), kinds, owners

    H_graph = G.copy()
    H_graph.add_edges_from(map(tuple, D["support_closing_edges"]))
    faces_all = dg.faces_of(H_graph, X)
    outer_face = min(faces_all, key=lambda f: dg.area(X[f]))
    outer_vs = [v for v in outer_face[::-1] if cls[v] in "VS"]
    outer_loop, outer_kinds, outer_owners = build_loop(outer_vs, is_outer=True)

    opening_loops = []
    for op in D["openings"]:
        op_arr = list(op)
        if dg.area(X[op_arr]) < 0:
            op_arr = op_arr[::-1]
        op_vs = [v for v in op_arr if cls[v] in "VS"]
        opening_loops.append(build_loop(op_vs, is_outer=False))

    GRID = 1e-4
    Omega = shapely.set_precision(Polygon(outer_loop, holes=[op_l[0] for op_l in opening_loops]), GRID)

    # 3. Continuous rib chain polygons (mitred at internal chain bends, hierarchically trimmed with zero overlaps)
    def raw_chain_poly(chain):
        m = len(chain)
        oriented = []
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
            u_e = r["u_ext"]
            keep = (u_e >= -0.30) & (u_e <= r["L"] + 0.30)
            L_ext = r["left_ext"].copy() if fwd else r["right_ext"][::-1].copy()
            R_ext = r["right_ext"].copy() if fwd else r["left_ext"][::-1].copy()
            if not fwd:
                keep = keep[::-1]
            oriented.append(dict(
                k=k, fwd=fwd,
                u_node=(a if fwd else b_n), v_node=(b_n if fwd else a),
                L_c=L_ext[keep], R_c=R_ext[keep],
                mid=Point(*(r["A"] + 0.5 * r["L"] * r["d"])),
            ))
        lcuts = [[o["L_c"][0], o["L_c"][-1]] for o in oriented]
        rcuts = [[o["R_c"][0], o["R_c"][-1]] for o in oriented]
        for idx in range(m - 1):
            nxy = X[oriented[idx]["v_node"]]
            pL = _polyline_crossing(oriented[idx]["L_c"], oriented[idx + 1]["L_c"], nxy)
            pR = _polyline_crossing(oriented[idx]["R_c"], oriented[idx + 1]["R_c"], nxy)
            if pL is not None:
                lcuts[idx][1] = lcuts[idx + 1][0] = pL
            if pR is not None:
                rcuts[idx][1] = rcuts[idx + 1][0] = pR
        polys = []
        for idx, o in enumerate(oriented):
            Lc = _trim_polyline(o["L_c"], lcuts[idx][0], lcuts[idx][1])
            Rc = _trim_polyline(o["R_c"], rcuts[idx][0], rcuts[idx][1])
            polys.append(shapely.set_precision(Polygon(np.vstack([Lc, Rc[::-1]])).buffer(0), GRID))
        return shapely.union_all(polys, grid_size=GRID), [o["mid"] for o in oriented]

    def _only_polys(geom):
        if geom is None or geom.is_empty:
            return Polygon()
        if geom.geom_type == "Polygon":
            return geom
        ps = [g for g in getattr(geom, "geoms", []) if g.geom_type == "Polygon" and g.area > 1e-6]
        return shapely.union_all(ps, grid_size=GRID) if ps else Polygon()

    rib_strips = []
    occupied = Polygon()
    raw_piece_list = []
    for chain_id, (rank, chain) in enumerate(RIB_CHAINS):
        raw_p, mids = raw_chain_poly(chain)
        clipped = _only_polys(shapely.intersection(_only_polys(raw_p), Omega, grid_size=GRID))
        diff = _only_polys(shapely.difference(clipped, occupied, grid_size=GRID))
        geoms = [diff] if diff.geom_type == "Polygon" else list(getattr(diff, "geoms", []))
        valid_geoms = [g for g in geoms if g.area > 1e-4 and any(g.contains(mp) or g.distance(mp) < 0.02 for mp in mids)]
        clean_p = _only_polys(shapely.union_all(valid_geoms, grid_size=GRID))
        occupied = _only_polys(shapely.union_all([occupied, clean_p], grid_size=GRID))
        for piece_idx, g_poly in enumerate(valid_geoms):
            raw_piece_list.append((chain_id, rank, chain, piece_idx, g_poly))

    # 4. Sixteen infill patches between ribs (Omega \ occupied), flush on S (offset = 0.0)
    fills_diff = _only_polys(shapely.difference(Omega, occupied, grid_size=GRID))
    fill_geoms = [fills_diff] if fills_diff.geom_type == "Polygon" else [g for g in fills_diff.geoms if g.area > 1e-3]

    # Mesh rib strips and infill patches on the exact OverlayNG snap-rounded arrangement
    for chain_id, rank, chain, piece_idx, g_poly in raw_piece_list:
        V3, F_tri, out_r, _ = mesh_polygon_on_shell(g_poly, S, offset=0.0, h_mesh=0.025, h_edge=0.02)
        rib_strips.append(dict(
            chain_id=chain_id, rank=rank, chain=chain, piece=piece_idx,
            poly=g_poly, V=V3, T=F_tri, outline=out_r,
        ))

    patches = {}
    for g_poly in fill_geoms:
        best_f = min(
            patch_polys_idx.keys(),
            key=lambda f: g_poly.distance(Point(*X[f])),
        )
        V3, F_tri, out_p, _ = mesh_polygon_on_shell(g_poly, S, offset=0.0, h_mesh=0.03, h_edge=0.02)
        patches[best_f] = dict(
            f=best_f, poly_idx=patch_polys_idx[best_f], poly=g_poly,
            V=V3, T=F_tri, nb=len(out_p), outline=out_p,
        )

    # 5. Top surface over Omega, trimmed vertically by original plan outline and openings
    top_offset = dg.T_FILL + dg.BED + 0.5 * dg.TILE_T
    top_V, top_T, top_outer, top_holes = mesh_polygon_on_shell(Omega, S, offset=top_offset, h_mesh=0.035, h_edge=0.02)
    top_surface = dict(
        poly=Omega, offset=top_offset, V=top_V, T=top_T,
        outer=top_outer, holes=top_holes,
        loops=[(outer_loop, outer_kinds, outer_owners)] + [
            (op_l[0][::-1], op_l[1][::-1], op_l[2][::-1]) for op_l in opening_loops
        ],
    )

    # 6. Falsework stud walls and masonite profiles under the 46 straight-in-plan rib segments
    walls = dg.falsework(D, segs, ribs, cls, X)
    lines = dg.rib_lines(segs, cls, X)

    if log:
        twist = [np.degrees(np.ptp(np.arctan(r["sigma"]))) for r in ribs]
        log(
            f"surface S: node fit rms {surf_stats['node_rms_mm']:.1f} mm (supports {surf_stats['sup_rms_mm']:.1f} mm), "
            f"main-rib torsion p50 {surf_stats['torsion_p50']:.2f} /m, run into the floor at supports {feet}; "
            f"{len(rib_strips)} rib strip pieces (0 overlap), {len(patches)} flush infill patches, "
            f"rib twist median {np.median(twist):.1f} deg, max {np.max(twist):.1f} deg"
        )

    return dict(
        D=D, XY=XY, Z=Z, G=G, cls=cls, segs=segs, X=X, lines=lines,
        S=S, surf_stats=surf_stats, opening_feet=feet, Omega=Omega,
        outer_loop=(outer_loop, outer_kinds, outer_owners),
        opening_loops=opening_loops,
        ribs=ribs, rib_strips=rib_strips, patches=patches,
        top_surface=top_surface, walls=walls,
    )
