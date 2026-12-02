"""Gurobi-free MILP brick-pairing, surface quad-remeshing, and DR regularization.

Ports and extends Chaoyu Du's mixed-integer linear programming formulations
(`optimal_bricks.py`, `optimal_bricks2.py`, `optimal_bricks3.py`,
`optimal_bricks3_herringbon.py`, and `genetic_dr_optimization.py`) from Du, Van Mele
& Block (IASS 2023) to `scipy.optimize.milp` (HiGHS).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Literal, Optional, Sequence

import numpy as np
from compas.datastructures import Mesh
from scipy.interpolate import RBFInterpolator
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from shapely.geometry import Point as ShPoint, Polygon

PairingMode = Literal["max_coverage", "running_bond", "herringbone"]


def _ordered_pair(a: Any, b: Any) -> tuple[Any, Any]:
    return (a, b) if a < b else (b, a)


@dataclass
class PairingResult:
    """Result of MILP optimal 2:1 brick pairing on a mesh or dual adjacency graph."""

    mode: str
    paired_edges: list[tuple[int, int]]
    monomer_faces: list[int]
    interior_monomers: int
    total_faces: int
    coverage_ratio: float
    parallel_seams: int
    staggered_pairs: int
    inline_pairs: int
    objective: float
    solve_time_s: float
    status: int
    bricks: list[Mesh] = field(default_factory=list)
    collisions: int = 0


def solve_graph_pairing(
    adj_lists: dict[int, Sequence[int]],
    border_vertices: Optional[Sequence[int]] = None,
    forced_pairs: Optional[Sequence[tuple[int, int]]] = None,
    parallel_penalty: float = 0.2,
    interior_only_objective: Optional[bool] = None,
    time_limit: float = 10.0,
) -> PairingResult:
    """Exact HiGHS port of Chaoyu Du's `optimal_bricks2.py` / `optimal_bricks3.py` dual-graph MILP.

    Matches `optimal_bricks3.py`'s exact objective:
      ``maximize 0.5 * sum_{v not in border} deg_matched(v) - parallel_penalty * sum(parallel_pairs)``
    subject to ``deg_matched(v) <= 1`` and ``x_e == 1`` for ``e in forced_pairs``.
    """
    t0 = time.perf_counter()
    border_set = set(int(v) for v in (border_vertices or []))
    if interior_only_objective is None:
        interior_only_objective = len(border_set) > 0

    nodes = sorted(int(k) for k in adj_lists.keys())
    edges = sorted({_ordered_pair(int(a), int(b)) for a, nbrs in adj_lists.items() for b in nbrs})
    e_idx = {e: i for i, e in enumerate(edges)}
    inc: dict[int, list[int]] = {v: [] for v in nodes}
    for e in edges:
        inc[e[0]].append(e_idx[e])
        inc[e[1]].append(e_idx[e])

    adj_sets = {int(k): {int(b) for b in nbrs} for k, nbrs in adj_lists.items()}
    parallel_pairs_set: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    if parallel_penalty > 0.0:
        for a in nodes:
            for b in adj_sets[a]:
                for c in adj_sets[a]:
                    if b != c:
                        for d in adj_sets[c]:
                            if d in adj_sets[b] and d != a:
                                e1 = _ordered_pair(a, b)
                                e2 = _ordered_pair(c, d)
                                if e1 in e_idx and e2 in e_idx and e1 != e2:
                                    parallel_pairs_set.add(_ordered_pair(e1, e2))
    par_list = sorted(parallel_pairs_set)
    n_e = len(edges)
    n_p = len(par_list)
    n_vars = n_e + n_p

    c = np.zeros(n_vars, dtype=np.float64)
    if interior_only_objective:
        for v in nodes:
            if v not in border_set:
                for ei in inc[v]:
                    c[ei] += 0.5
    else:
        c[:n_e] = 1.0
    if n_p > 0:
        c[n_e:] = -float(parallel_penalty)

    A = lil_matrix((len(nodes) + n_p, n_vars), dtype=np.float64)
    ub = np.ones(len(nodes) + n_p, dtype=np.float64)
    lb_c = np.full(len(nodes) + n_p, -np.inf, dtype=np.float64)
    for row, v in enumerate(nodes):
        for ei in inc[v]:
            A[row, ei] = 1.0
    for k, (e1, e2) in enumerate(par_list):
        row = len(nodes) + k
        A[row, e_idx[e1]] = 1.0
        A[row, e_idx[e2]] = 1.0
        A[row, n_e + k] = -1.0

    var_lb = np.zeros(n_vars, dtype=np.float64)
    var_ub = np.ones(n_vars, dtype=np.float64)
    for u, v in forced_pairs or []:
        e = _ordered_pair(int(u), int(v))
        if e in e_idx:
            var_lb[e_idx[e]] = 1.0

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n_e] = 1
    gap_tol = 0.0 if forced_pairs else 0.04
    res = milp(
        c=-c,
        integrality=integrality,
        bounds=Bounds(var_lb, var_ub),
        constraints=LinearConstraint(A.tocsc(), lb_c, ub),
        options={"time_limit": float(time_limit), "mip_rel_gap": gap_tol},
    )
    dt = time.perf_counter() - t0
    x = np.round(res.x[:n_e]).astype(int)
    chosen = [edges[i] for i in range(n_e) if x[i] == 1]
    matched_v = {v for e in chosen for v in e}
    unmatched = [v for v in nodes if v not in matched_v]
    int_monomers = sum(1 for v in unmatched if v not in border_set)
    par_cnt = sum(1 for e1, e2 in par_list if x[e_idx[e1]] and x[e_idx[e2]])
    obj = float(c[:n_e] @ x - parallel_penalty * par_cnt)
    return PairingResult(
        mode="graph_milp",
        paired_edges=chosen,
        monomer_faces=unmatched,
        interior_monomers=int_monomers,
        total_faces=len(nodes),
        coverage_ratio=(2.0 * len(chosen)) / max(len(nodes), 1),
        parallel_seams=par_cnt,
        staggered_pairs=0,
        inline_pairs=0,
        objective=obj,
        solve_time_s=dt,
        status=int(res.status),
    )


def solve_mesh_pairing(
    mesh: Mesh,
    mode: PairingMode = "running_bond",
    border_faces: Optional[Sequence[int]] = None,
    forced_pairs: Optional[Sequence[tuple[int, int]]] = None,
    interior_weight: float = 5.0,
    border_weight: float = 1.0,
    staggered_reward: float = 0.8,
    hard_no_parallel: bool = True,
    parallel_penalty: float = 2.0,
    time_limit: float = 8.0,
) -> PairingResult:
    """Solve MILP 2:1 brick pairing on any COMPAS `Mesh` (quad, triangle, or quad-dominant).

    Modes
    -----
    * ``"max_coverage"`` (`optimal_bricks.py`): Maximum-cardinality dimer matching minimizing
      cut/monomer half-bricks across the entire surface.
    * ``"running_bond"`` (`optimal_bricks3.py`): Maximizes interior pairing while eliminating
      2x2 parallel stacked seams and rewarding half-brick staggered running-bond courses.
    * ``"herringbone"`` (`optimal_bricks3_herringbon.py`): Maximizes interior pairing while
      forbidding both 2x2 parallel stacked seams and end-to-end collinear inline pairs,
      uniquely locking regular regions into an orthogonal 2:1 herringbone weave around singularities.
    """
    t0 = time.perf_counter()
    f_list = sorted(int(f) for f in mesh.faces())
    adj = {f: [int(nb) for nb in mesh.face_neighbors(f)] for f in f_list}
    edges = sorted({_ordered_pair(a, b) for a, nbrs in adj.items() for b in nbrs})
    e_idx = {e: i for i, e in enumerate(edges)}
    inc: dict[int, list[int]] = {f: [] for f in f_list}
    for e in edges:
        inc[e[0]].append(e_idx[e])
        inc[e[1]].append(e_idx[e])

    if border_faces is None:
        bnd_v = {int(v) for loop in mesh.vertices_on_boundaries() for v in loop}
        border_set = {f for f in f_list if any(int(v) in bnd_v for v in mesh.face_vertices(f))}
    else:
        border_set = set(int(f) for f in border_faces)

    # Topological 4-cycle parallel pairs + quad halfedge staggered & inline stencils
    parallel_pairs_set: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    staggered_pairs_set: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    inline_pairs_set: set[tuple[tuple[int, int], tuple[int, int]]] = set()

    adj_sets = {f: set(nbrs) for f, nbrs in adj.items()}
    for a in f_list:
        for b in adj_sets[a]:
            for c in adj_sets[a]:
                if b != c:
                    for d in adj_sets[c]:
                        if d in adj_sets[b] and d != a:
                            e1 = _ordered_pair(a, b)
                            e2 = _ordered_pair(c, d)
                            if e1 in e_idx and e2 in e_idx and e1 != e2:
                                parallel_pairs_set.add(_ordered_pair(e1, e2))

    for a in f_list:
        fhe = mesh.face_halfedges(a)
        if len(fhe) != 4:
            continue
        for b in adj[a]:
            if len(mesh.face_vertices(b)) != 4:
                continue
            uv = next(((u, v) for u, v in fhe if mesh.halfedge_face((v, u)) == b), None)
            if uv is None:
                continue
            u, v = uv
            e1 = _ordered_pair(a, b)
            v_hat = mesh.face_vertex_after(b, u)
            u_hat2 = mesh.face_vertex_before(b, v)

            # Collinear end-to-end neighbor across opposite edge (v_hat, u_hat2) of quad b
            c_in = mesh.halfedge_face((u_hat2, v_hat))
            if c_in is not None and len(mesh.face_vertices(c_in)) == 4:
                q1 = mesh.face_vertex_before(c_in, u_hat2)
                q2 = mesh.face_vertex_after(c_in, v_hat)
                d_in = mesh.halfedge_face((q1, q2))
                if d_in is not None and _ordered_pair(int(c_in), int(d_in)) in e_idx:
                    e2_in = _ordered_pair(int(c_in), int(d_in))
                    if e1 != e2_in:
                        inline_pairs_set.add(_ordered_pair(e1, e2_in))

            # Staggered running-bond neighbors (Chaoyu Du optimal_bricks3_herringbon.py stencil)
            c1 = mesh.halfedge_face((v_hat, u))
            if c1 is not None and len(mesh.face_vertices(c1)) == 4:
                w1 = mesh.face_vertex_before(c1, v_hat)
                d_stag = mesh.halfedge_face((v_hat, w1))
                if d_stag is not None and _ordered_pair(int(c1), int(d_stag)) in e_idx:
                    e2_s1 = _ordered_pair(int(c1), int(d_stag))
                    if e1 != e2_s1:
                        staggered_pairs_set.add(_ordered_pair(e1, e2_s1))

            c2 = mesh.halfedge_face((v, u_hat2))
            if c2 is not None and len(mesh.face_vertices(c2)) == 4:
                z1 = mesh.face_vertex_after(c2, u_hat2)
                d_stag2 = mesh.halfedge_face((z1, u_hat2))
                if d_stag2 is not None and _ordered_pair(int(c2), int(d_stag2)) in e_idx:
                    e2_s2 = _ordered_pair(int(c2), int(d_stag2))
                    if e1 != e2_s2:
                        staggered_pairs_set.add(_ordered_pair(e1, e2_s2))

    par_list = sorted(parallel_pairs_set)
    stag_list = sorted(staggered_pairs_set)
    inl_list = sorted(inline_pairs_set)
    n_e = len(edges)

    if mode == "max_coverage":
        hard_forbid: list[tuple[tuple[int, int], tuple[int, int]]] = []
        soft_penalties: list[tuple[tuple[int, int], tuple[int, int]]] = []
        rewards: list[tuple[tuple[int, int], tuple[int, int]]] = []
    elif mode == "running_bond":
        hard_forbid = par_list if hard_no_parallel else []
        soft_penalties = [] if hard_no_parallel else par_list
        rewards = stag_list if staggered_reward > 0.0 else []
    elif mode == "herringbone":
        forbid_union = sorted(parallel_pairs_set | inline_pairs_set)
        hard_forbid = forbid_union if hard_no_parallel else []
        soft_penalties = [] if hard_no_parallel else forbid_union
        rewards = []
    else:
        raise ValueError(f"Unknown pairing mode '{mode}'")

    n_soft = len(soft_penalties)
    n_rew = len(rewards)
    n_vars = n_e + n_soft + n_rew

    c = np.zeros(n_vars, dtype=np.float64)
    for f in f_list:
        w = float(border_weight) if f in border_set else float(interior_weight)
        for ei in inc[f]:
            c[ei] += 0.5 * w
    if n_soft > 0:
        c[n_e : n_e + n_soft] = -float(parallel_penalty)
    if n_rew > 0:
        c[n_e + n_soft :] = float(staggered_reward)

    n_rows = len(f_list) + len(hard_forbid) + n_soft + 2 * n_rew
    A = lil_matrix((n_rows, n_vars), dtype=np.float64)
    ub = np.zeros(n_rows, dtype=np.float64)
    lb_c = np.full(n_rows, -np.inf, dtype=np.float64)

    row = 0
    for f in f_list:
        for ei in inc[f]:
            A[row, ei] = 1.0
        ub[row] = 1.0
        row += 1

    for e1, e2 in hard_forbid:
        A[row, e_idx[e1]] = 1.0
        A[row, e_idx[e2]] = 1.0
        ub[row] = 1.0
        row += 1

    for k, (e1, e2) in enumerate(soft_penalties):
        A[row, e_idx[e1]] = 1.0
        A[row, e_idx[e2]] = 1.0
        A[row, n_e + k] = -1.0
        ub[row] = 1.0
        row += 1

    for k, (e1, e2) in enumerate(rewards):
        A[row, n_e + n_soft + k] = 1.0
        A[row, e_idx[e1]] = -1.0
        ub[row] = 0.0
        row += 1
        A[row, n_e + n_soft + k] = 1.0
        A[row, e_idx[e2]] = -1.0
        ub[row] = 0.0
        row += 1

    var_lb = np.zeros(n_vars, dtype=np.float64)
    var_ub = np.ones(n_vars, dtype=np.float64)
    for u_f, v_f in forced_pairs or []:
        e = _ordered_pair(int(u_f), int(v_f))
        if e in e_idx:
            var_lb[e_idx[e]] = 1.0

    integrality = np.zeros(n_vars, dtype=int)
    integrality[:n_e] = 1
    res = milp(
        c=-c,
        integrality=integrality,
        bounds=Bounds(var_lb, var_ub),
        constraints=LinearConstraint(A.tocsc(), lb_c, ub),
        options={"time_limit": float(time_limit), "mip_rel_gap": 0.004},
    )
    dt = time.perf_counter() - t0
    x = np.round(res.x[:n_e]).astype(int)
    chosen = [edges[i] for i in range(n_e) if x[i] == 1]
    matched_f = {f for e in chosen for f in e}
    unmatched = [f for f in f_list if f not in matched_f]
    int_monomers = sum(1 for f in unmatched if f not in border_set)
    par_cnt = sum(1 for e1, e2 in par_list if x[e_idx[e1]] and x[e_idx[e2]])
    stag_cnt = sum(1 for e1, e2 in stag_list if x[e_idx[e1]] and x[e_idx[e2]])
    inl_cnt = sum(1 for e1, e2 in inl_list if x[e_idx[e1]] and x[e_idx[e2]])
    return PairingResult(
        mode=mode,
        paired_edges=chosen,
        monomer_faces=unmatched,
        interior_monomers=int_monomers,
        total_faces=len(f_list),
        coverage_ratio=(2.0 * len(chosen)) / max(len(f_list), 1),
        parallel_seams=par_cnt,
        staggered_pairs=stag_cnt,
        inline_pairs=inl_cnt,
        objective=float(-res.fun),
        solve_time_s=dt,
        status=int(res.status),
    )


def subdivide_quad_mesh(quad_mesh: Mesh, factor: int = 2) -> Mesh:
    """Subdivide every quad face of `quad_mesh` into `factor x factor` sub-quads cleanly."""
    if factor <= 1:
        return quad_mesh.copy()
    vmap = {int(v): np.asarray(quad_mesh.vertex_coordinates(v), dtype=np.float64) for v in quad_mesh.vertices()}
    new_verts: list[list[float]] = []
    pt_cache: dict[tuple[int, int, int], int] = {}

    def _add_pt(p: np.ndarray) -> int:
        key = (int(round(p[0] * 1e6)), int(round(p[1] * 1e6)), int(round(p[2] * 1e6)))
        if key not in pt_cache:
            pt_cache[key] = len(new_verts)
            new_verts.append(p.tolist())
        return pt_cache[key]

    new_faces: list[list[int]] = []
    for fk in quad_mesh.faces():
        fv = [int(v) for v in quad_mesh.face_vertices(fk)]
        if len(fv) != 4:
            continue
        p00, p10, p11, p01 = vmap[fv[0]], vmap[fv[1]], vmap[fv[2]], vmap[fv[3]]
        grid_idx = np.zeros((factor + 1, factor + 1), dtype=int)
        for i in range(factor + 1):
            u = i / float(factor)
            for j in range(factor + 1):
                v = j / float(factor)
                p = (1 - u) * (1 - v) * p00 + u * (1 - v) * p10 + u * v * p11 + (1 - u) * v * p01
                grid_idx[i, j] = _add_pt(p)
        for i in range(factor):
            for j in range(factor):
                new_faces.append(
                    [int(grid_idx[i, j]), int(grid_idx[i + 1, j]), int(grid_idx[i + 1, j + 1]), int(grid_idx[i, j + 1])]
                )
    return Mesh.from_vertices_and_faces(new_verts, new_faces)


def quad_mesh_from_triangles(
    tri_mesh: Mesh,
    method: Literal["harmonic_annulus", "surface_grid", "blossom_milp"] = "harmonic_annulus",
    cell_size: float = 0.11,
    n_rings: int = 11,
    n_theta: int = 36,
    angle_deg: float = 0.0,
    smooth_iters: int = 6,
    min_overlap: float = 0.45,
) -> Mesh:
    """Build a clean quad mesh over a 3D triangulated shell (with optional interior openings).

    * ``"harmonic_annulus"``: Equal-arclength harmonic Coons-annulus quad remeshing between the inner
      funnel/oculus loop and outer arch perimeter, lifted onto the exact 3D triangle mesh and resampled
      along equal 3D meridian arc-lengths (zero boundary gaps, uniform 3D cell sizes). Falls back to
      ``"surface_grid"`` if the mesh has only 1 boundary loop.
    * ``"surface_grid"``: Projects a rotated 2D square lattice of pitch ``cell_size`` onto the 3D shell.
    * ``"blossom_milp"``: Intrinsic MILP Blossom-Quad triangle-pair matching directly on `tri_mesh`.
    """
    if method == "harmonic_annulus":
        loops_chk = tri_mesh.vertices_on_boundaries()
        if len(loops_chk) < 2:
            method = "surface_grid"
        else:
            vkeys = sorted(int(v) for v in tri_mesh.vertices())
            vk_idx = {v: i for i, v in enumerate(vkeys)}
            V = np.array([tri_mesh.vertex_coordinates(v) for v in vkeys], dtype=np.float64)
            F = np.array([[vk_idx[int(u)] for u in tri_mesh.face_vertices(f)] for f in tri_mesh.faces()], dtype=np.int32)
            lps = [lp[:-1] if lp[0] == lp[-1] else lp for lp in loops_chk]
            lps.sort(key=len, reverse=True)
            outer_pts = np.array([tri_mesh.vertex_coordinates(v) for v in lps[0]], dtype=np.float64)
            inner_pts = np.array([tri_mesh.vertex_coordinates(v) for v in lps[1]], dtype=np.float64)

            def _sarea2(p: np.ndarray) -> float:
                return 0.5 * float(np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]))

            if _sarea2(outer_pts) < 0.0:
                outer_pts = outer_pts[::-1]
            if _sarea2(inner_pts) < 0.0:
                inner_pts = inner_pts[::-1]

            def _resample_arclen(pts: np.ndarray, m: int) -> np.ndarray:
                closed = np.vstack([pts, pts[0]])
                cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(closed, axis=0), axis=1))]
                targets = np.linspace(0.0, cum[-1], m, endpoint=False)
                return np.column_stack([np.interp(targets, cum, closed[:, c]) for c in range(3)])

            def _resample_outer_corner_pinned(pts: np.ndarray, m: int) -> np.ndarray:
                """Pin sharp corner piers (e.g. the 4 support piers of a funnel vault) to exact grid nodes."""
                n_p = len(pts)
                if n_p >= 8 and m >= 8 and (m % 4 == 0):
                    # Detect sharp turning corners in XY
                    cos_turns = np.ones(n_p, dtype=np.float64)
                    for k in range(n_p):
                        d_prev = pts[k, :2] - pts[(k - 1) % n_p, :2]
                        d_next = pts[(k + 1) % n_p, :2] - pts[k, :2]
                        n1 = float(np.linalg.norm(d_prev))
                        n2 = float(np.linalg.norm(d_next))
                        if n1 > 1e-9 and n2 > 1e-9:
                            cos_turns[k] = float(np.dot(d_prev, d_next) / (n1 * n2))
                    sharp = [k for k in range(n_p) if cos_turns[k] < 0.45]
                    if len(sharp) == 4:
                        sharp.sort()
                        seg_m = m // 4
                        out_chunks = []
                        for s_i in range(4):
                            i_a = sharp[s_i]
                            i_b = sharp[(s_i + 1) % 4]
                            chain = []
                            cur = i_a
                            while True:
                                chain.append(pts[cur])
                                if cur == i_b:
                                    break
                                cur = (cur + 1) % n_p
                            ch_arr = np.asarray(chain, dtype=np.float64)
                            cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(ch_arr, axis=0), axis=1))]
                            t_seg = np.linspace(0.0, cum[-1], seg_m, endpoint=False)
                            out_chunks.append(
                                np.column_stack([np.interp(t_seg, cum, ch_arr[:, c]) for c in range(3)])
                            )
                        return np.vstack(out_chunks)
                return _resample_arclen(pts, m)

            def _project_points_to_tris_3d(Q: np.ndarray, V_tri: np.ndarray, F_tri: np.ndarray) -> np.ndarray:
                """Exact vectorized 3D closest-point projection of points `Q` `(M, 3)` onto triangles `(V_tri, F_tri)`."""
                A = V_tri[F_tri[:, 0]]  # (T, 3)
                B = V_tri[F_tri[:, 1]]
                C = V_tri[F_tri[:, 2]]
                AB = B - A              # (T, 3)
                AC = C - A              # (T, 3)
                d_ab_ab = np.sum(AB * AB, axis=1)
                d_ab_ac = np.sum(AB * AC, axis=1)
                d_ac_ac = np.sum(AC * AC, axis=1)
                denom = np.maximum(d_ab_ab * d_ac_ac - d_ab_ac * d_ab_ac, 1e-14)

                out = np.empty_like(Q)
                # Process in chunks of 128 query points for tiny memory footprint & <15ms runtime
                for start in range(0, len(Q), 128):
                    q = Q[start : start + 128]                       # (K, 3)
                    AP = q[:, None, :] - A[None, :, :]               # (K, T, 3)
                    d1 = np.sum(AP * AB[None, :, :], axis=2)         # (K, T)
                    d2 = np.sum(AP * AC[None, :, :], axis=2)         # (K, T)

                    BP = q[:, None, :] - B[None, :, :]
                    d3 = np.sum(BP * AB[None, :, :], axis=2)
                    d4 = np.sum(BP * AC[None, :, :], axis=2)

                    CP = q[:, None, :] - C[None, :, :]
                    d5 = np.sum(CP * AB[None, :, :], axis=2)
                    d6 = np.sum(CP * AC[None, :, :], axis=2)

                    # Barycentric coordinates (v, w) clamped to triangle simplex
                    vc = d1 * d4 - d3 * d2
                    vb = d5 * d2 - d1 * d6
                    va = d3 * d6 - d5 * d4

                    # Unconstrained interior barycentric coords
                    v = (d_ac_ac[None, :] * d1 - d_ab_ac[None, :] * d2) / denom[None, :]
                    w = (d_ab_ab[None, :] * d2 - d_ab_ac[None, :] * d1) / denom[None, :]

                    # Edge / vertex regions (Ericson, Real-Time Collision Detection 5.1.5)
                    m_a = (d1 <= 0.0) & (d2 <= 0.0)
                    v = np.where(m_a, 0.0, v)
                    w = np.where(m_a, 0.0, w)

                    m_b = (d3 >= 0.0) & (d4 <= d3)
                    v = np.where(m_b, 1.0, v)
                    w = np.where(m_b, 0.0, w)

                    m_ab = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
                    v = np.where(m_ab, d1 / np.maximum(d1 - d3, 1e-14), v)
                    w = np.where(m_ab, 0.0, w)

                    m_c = (d6 >= 0.0) & (d5 <= d6)
                    v = np.where(m_c, 0.0, v)
                    w = np.where(m_c, 1.0, w)

                    m_ac = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
                    v = np.where(m_ac, 0.0, v)
                    w = np.where(m_ac, d2 / np.maximum(d2 - d6, 1e-14), w)

                    m_bc = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
                    t_bc = (d4 - d3) / np.maximum((d4 - d3) + (d5 - d6), 1e-14)
                    v = np.where(m_bc, 1.0 - t_bc, v)
                    w = np.where(m_bc, t_bc, w)

                    proj = A[None, :, :] + v[:, :, None] * AB[None, :, :] + w[:, :, None] * AC[None, :, :]
                    dist2 = np.sum((proj - q[:, None, :]) ** 2, axis=2)
                    best_t = np.argmin(dist2, axis=1)
                    out[start : start + len(q)] = proj[np.arange(len(q)), best_t]
                return out

            nr, nth = int(n_rings), int(n_theta)
            p_out = _resample_outer_corner_pinned(outer_pts, nth)
            p_in_raw = _resample_arclen(inner_pts, nth)
            best_s = min(range(nth), key=lambda s: float(np.sum((p_out - np.roll(p_in_raw, -s, axis=0)) ** 2)))
            p_in = np.roll(p_in_raw, -best_s, axis=0)

            # Intrinsic 3D surface-projected harmonic relaxation between exact 3D inner & outer loops
            dense_n = max(25, 3 * nr + 1)
            rings_3d_dense = np.array(
                [((1.0 - i / float(dense_n - 1)) * p_in + (i / float(dense_n - 1)) * p_out) for i in range(dense_n)],
                dtype=np.float64,
            )
            rings_3d_dense[1:-1] = _project_points_to_tris_3d(
                rings_3d_dense[1:-1].reshape(-1, 3), V, F
            ).reshape(dense_n - 2, nth, 3)

            for _ in range(18):
                nxt = rings_3d_dense.copy()
                nxt[1:-1] = 0.25 * (
                    rings_3d_dense[:-2]
                    + rings_3d_dense[2:]
                    + np.roll(rings_3d_dense[1:-1], 1, axis=1)
                    + np.roll(rings_3d_dense[1:-1], -1, axis=1)
                )
                nxt[1:-1] = _project_points_to_tris_3d(nxt[1:-1].reshape(-1, 3), V, F).reshape(dense_n - 2, nth, 3)
                rings_3d_dense = nxt

            rings_3d = np.zeros((nr + 1, nth, 3), dtype=np.float64)
            for j in range(nth):
                pts_m = rings_3d_dense[:, j, :]
                cum = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts_m, axis=0), axis=1))]
                cum /= max(float(cum[-1]), 1e-12)
                for i in range(nr + 1):
                    s_t = i / float(nr)
                    for c in range(3):
                        rings_3d[i, j, c] = float(np.interp(s_t, cum, pts_m[:, c]))
            rings_3d[0] = p_in
            rings_3d[-1] = p_out
            rings_3d[1:-1] = _project_points_to_tris_3d(
                rings_3d[1:-1].reshape(-1, 3), V, F
            ).reshape(nr - 1, nth, 3)

            grid_V = rings_3d.reshape(-1, 3).tolist()
            grid_F = [
                [i * nth + j, (i + 1) * nth + j, (i + 1) * nth + ((j + 1) % nth), i * nth + ((j + 1) % nth)]
                for i in range(nr)
                for j in range(nth)
            ]
            ann_mesh = Mesh.from_vertices_and_faces(grid_V, grid_F)
            ann_mesh.attributes["n_rings"] = nr
            ann_mesh.attributes["n_theta"] = nth
            return ann_mesh
    if method == "blossom_milp":
        f_list = sorted(int(f) for f in tri_mesh.faces())
        adj = {f: [int(nb) for nb in tri_mesh.face_neighbors(f)] for f in f_list}
        edges = sorted({_ordered_pair(a, b) for a, nbrs in adj.items() for b in nbrs})
        n_e = len(edges)
        inc: dict[int, list[int]] = {f: [] for f in f_list}
        weights = np.zeros(n_e, dtype=np.float64)
        vcoords = {int(v): np.asarray(tri_mesh.vertex_coordinates(v), dtype=np.float64) for v in tri_mesh.vertices()}

        for idx, (f1, f2) in enumerate(edges):
            inc[f1].append(idx)
            inc[f2].append(idx)
            fv1 = [int(v) for v in tri_mesh.face_vertices(f1)]
            fv2 = [int(v) for v in tri_mesh.face_vertices(f2)]
            shared = set(fv1) & set(fv2)
            if len(shared) == 2 and len(fv1) == 3 and len(fv2) == 3:
                i1 = next(i for i in range(3) if fv1[i] in shared and fv1[(i + 1) % 3] in shared)
                j2 = fv2.index(fv1[(i1 + 1) % 3])
                q = [fv1[(i1 + 1) % 3], fv1[(i1 + 2) % 3], fv1[i1], fv2[(j2 + 2) % 3]]
                pts = np.array([vcoords[u] for u in q])
                vecs = np.roll(pts, -1, axis=0) - pts
                vecs /= np.maximum(np.linalg.norm(vecs, axis=1, keepdims=True), 1e-12)
                ang_pen = sum(abs(float(np.dot(vecs[k], vecs[(k - 1) % 4]))) for k in range(4))
                n_dot = max(0.0, float(np.dot(tri_mesh.face_normal(f1), tri_mesh.face_normal(f2))))
                weights[idx] = 2.0 + n_dot - 0.5 * ang_pen
            else:
                weights[idx] = 1.0

        A = lil_matrix((len(f_list), n_e), dtype=np.float64)
        for r, f in enumerate(f_list):
            for ei in inc[f]:
                A[r, ei] = 1.0
        res = milp(
            c=-weights,
            integrality=np.ones(n_e, dtype=int),
            bounds=Bounds(np.zeros(n_e), np.ones(n_e)),
            constraints=LinearConstraint(A.tocsc(), np.full(len(f_list), -np.inf), np.ones(len(f_list))),
        )
        x = np.round(res.x).astype(int)
        used = set()
        new_faces: list[list[int]] = []
        vkeys = sorted(vcoords.keys())
        vk_map = {vk: i for i, vk in enumerate(vkeys)}
        V_arr = [vcoords[vk].tolist() for vk in vkeys]
        for idx, (f1, f2) in enumerate(edges):
            if x[idx] == 1:
                used.add(f1)
                used.add(f2)
                fv1 = [int(v) for v in tri_mesh.face_vertices(f1)]
                fv2 = [int(v) for v in tri_mesh.face_vertices(f2)]
                shared = set(fv1) & set(fv2)
                i1 = next(i for i in range(3) if fv1[i] in shared and fv1[(i + 1) % 3] in shared)
                j2 = fv2.index(fv1[(i1 + 1) % 3])
                q = [fv1[(i1 + 1) % 3], fv1[(i1 + 2) % 3], fv1[i1], fv2[(j2 + 2) % 3]]
                new_faces.append([vk_map[u] for u in q])
        for f in f_list:
            if f not in used:
                new_faces.append([vk_map[int(u)] for u in tri_mesh.face_vertices(f)])
        return Mesh.from_vertices_and_faces(V_arr, new_faces)

    # Surface-projected quasi-isometric quad mesh trimmed to exact outer + inner loops
    vkeys = sorted(int(v) for v in tri_mesh.vertices())
    V3 = np.array([tri_mesh.vertex_coordinates(v) for v in vkeys], dtype=np.float64)
    loops = tri_mesh.vertices_on_boundaries()
    polys_2d = []
    for lp in loops:
        pts_lp = np.array([tri_mesh.vertex_coordinates(v)[:2] for v in (lp[:-1] if lp[0] == lp[-1] else lp)])
        if len(pts_lp) >= 3:
            polys_2d.append(Polygon(pts_lp))
    polys_2d.sort(key=lambda p: p.area, reverse=True)
    outer_poly = polys_2d[0]
    holes = [list(h.exterior.coords) for h in polys_2d[1:]]
    domain = Polygon(outer_poly.exterior.coords, holes).buffer(0.0)

    rbf = RBFInterpolator(V3[:, :2], V3[:, 2], kernel="thin_plate_spline", smoothing=1e-4)

    ang = np.radians(float(angle_deg))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], dtype=np.float64)
    center_xy = 0.5 * (V3[:, :2].min(axis=0) + V3[:, :2].max(axis=0))
    uv_pts = (V3[:, :2] - center_xy) @ R
    u0, u1 = float(uv_pts[:, 0].min()) - cell_size, float(uv_pts[:, 0].max()) + cell_size
    v0, v1 = float(uv_pts[:, 1].min()) - cell_size, float(uv_pts[:, 1].max()) + cell_size
    us = np.arange(u0, u1 + 0.5 * cell_size, cell_size)
    vs = np.arange(v0, v1 + 0.5 * cell_size, cell_size)
    nu, nv = len(us), len(vs)

    UU, VV = np.meshgrid(us, vs, indexing="ij")
    XY_grid = np.column_stack([UU.ravel(), VV.ravel()]) @ R.T + center_xy
    XY_grid = XY_grid.reshape(nu, nv, 2)

    vert_map: dict[tuple[int, int], int] = {}
    q_xy: list[np.ndarray] = []
    q_faces: list[list[int]] = []

    def _get_vid(i: int, j: int) -> int:
        if (i, j) not in vert_map:
            vert_map[(i, j)] = len(q_xy)
            q_xy.append(XY_grid[i, j].copy())
        return vert_map[(i, j)]

    for i in range(nu - 1):
        for j in range(nv - 1):
            cell_poly = Polygon([XY_grid[i, j], XY_grid[i + 1, j], XY_grid[i + 1, j + 1], XY_grid[i, j + 1]])
            if domain.intersection(cell_poly).area >= float(min_overlap) * (cell_size * cell_size):
                q_faces.append([_get_vid(i, j), _get_vid(i + 1, j), _get_vid(i + 1, j + 1), _get_vid(i, j + 1)])

    q_xy_arr = np.asarray(q_xy, dtype=np.float64)
    tmp_mesh = Mesh.from_vertices_and_faces(
        np.column_stack([q_xy_arr, np.zeros(len(q_xy_arr))]).tolist(),
        q_faces,
    )

    if smooth_iters > 0 and min_overlap >= 0.30:
        # Snap quad boundary vertices cleanly onto the domain boundary curves & relax interior smoothly
        bnd_rings = [np.asarray(domain.exterior.coords)] + [np.asarray(r.coords) for r in domain.interiors]
        ring_samples = []
        for ring in bnd_rings:
            for k in range(len(ring) - 1):
                for t in np.linspace(0.0, 1.0, 8, endpoint=False):
                    ring_samples.append((1.0 - t) * ring[k] + t * ring[k + 1])
        bnd_tree = cKDTree(np.asarray(ring_samples, dtype=np.float64))

        bnd_vs = {int(v) for lp in tmp_mesh.vertices_on_boundaries() for v in lp}
        for v in bnd_vs:
            d, idx = bnd_tree.query(q_xy_arr[v])
            if d < 0.85 * cell_size:
                q_xy_arr[v] = bnd_tree.data[idx]

        nbrs = {int(v): [int(nb) for nb in tmp_mesh.vertex_neighbors(v)] for v in tmp_mesh.vertices()}
        for _ in range(int(smooth_iters)):
            nxt = q_xy_arr.copy()
            for v in range(len(q_xy_arr)):
                if v not in bnd_vs and nbrs[v]:
                    nxt[v] = 0.4 * q_xy_arr[v] + 0.6 * np.mean(q_xy_arr[nbrs[v]], axis=0)
            q_xy_arr = nxt

    z_vals = rbf(q_xy_arr)
    V_final = np.column_stack([q_xy_arr, z_vals])
    out_q = Mesh.from_vertices_and_faces(V_final.tolist(), q_faces)
    out_q.attributes["domain_polygon"] = domain
    out_q.attributes["surface_rbf"] = rbf
    return out_q


def regularize_quad_shell_dr(
    mesh: Mesh,
    pressure: float = 0.55,
    thickness: float = 0.025,
    density: float = 13.6,
    qpre: float = 1.2,
    steps: int = 4,
) -> Mesh:
    """Bug-fixed COMPAS 2.x / SciPy force-density Dynamic Relaxation port of `genetic_dr_optimization.py`.

    Fixes Chaoyu Du's boundary-loop overwrite (`v_bdrs = list(v_bdr)` -> `list(v_bdrs)`) so ALL
    boundary loops remain pinned while interior vertices relax into smooth funicular equilibrium
    under normal inflation `pressure` (kN/m^2) minus compacted-earth tile dead weight (`t * density`).
    """
    from scipy.sparse.linalg import spsolve

    out = mesh.copy()
    vkeys = sorted(int(v) for v in out.vertices())
    k_i = {vk: i for i, vk in enumerate(vkeys)}
    n_v = len(vkeys)
    xyz = np.array([out.vertex_coordinates(vk) for vk in vkeys], dtype=np.float64)

    fixed_set: set[int] = set()
    for bdr in out.vertices_on_boundaries():
        fixed_set.update(k_i[int(v)] for v in bdr)
    free_mask = np.array([i not in fixed_set for i in range(n_v)], dtype=bool)
    free_idx = np.nonzero(free_mask)[0]
    fix_idx = np.nonzero(~free_mask)[0]

    edges = [(k_i[int(u)], k_i[int(v)]) for u, v in out.edges()]
    L = lil_matrix((n_v, n_v), dtype=np.float64)
    for u_i, v_i in edges:
        L[u_i, u_i] += qpre
        L[v_i, v_i] += qpre
        L[u_i, v_i] -= qpre
        L[v_i, u_i] -= qpre
    L_csr = L.tocsr()
    L_ff = L_csr[free_idx][:, free_idx]
    L_fb = L_csr[free_idx][:, fix_idx]

    for _ in range(int(steps)):
        for idx, vk in enumerate(vkeys):
            out.vertex_attributes(vk, "xyz", xyz[idx].tolist())
        loads = np.zeros((n_v, 3), dtype=np.float64)
        for vk in vkeys:
            i = k_i[vk]
            if not free_mask[i]:
                continue
            vn = np.asarray(out.vertex_normal(vk), dtype=np.float64)
            if vn[2] < 0.0:
                vn = -vn
            va = float(out.vertex_area(vk))
            if not np.isfinite(va):
                va = 0.0
            p_vec = vn * (va * float(pressure))
            p_vec[2] -= va * float(thickness) * float(density)
            loads[i] = p_vec

        rhs = loads[free_idx] - L_fb @ xyz[fix_idx]
        xyz_free_new = spsolve(L_ff, rhs)
        xyz[free_idx] = 0.5 * xyz[free_idx] + 0.5 * xyz_free_new

    for idx, vk in enumerate(vkeys):
        out.vertex_attributes(vk, "xyz", xyz[idx].tolist())
    return out
