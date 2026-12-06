"""Step 11: courses started from one selected edge of the vault, and from several edges at once.

Step 10 starts its courses at the supports and closes them round the crown. Here the courses start from an edge of
the outline instead: an edge is the boundary polyline between two corners, a corner being the end of a support or a
sharp turn of the outline. The vaults, the smooth surface and the voussoirs are those of step 10 (tiling 1); only the
field whose level lines are the courses changes:

1. the outline cut at its corners into edges (CORNER_TURN, measured over CORNER_REACH, pieces shorter than
   MIN_EDGE joined); a vault whose outer boundary is supported all round (drop-downs) has its edges on the opening;
2. the selected edges E and the far edges R (the edges touching none of the selected ones; for an opening, the
   other boundary): phi = dE / (dE + dR), heat-method distances, then diffused DIFFUSION steps with E held at 0 and
   R at 1, so the courses run parallel to E and bend smoothly where the distances to two far edges meet;
   when every edge touches a selected one (both sides of a vault, all its supports) phi = dE alone and the courses
   from the selected edges meet along a ridge;
3. courses every COURSE of mean height, staggered voussoirs LENGTH long, THICK thick (step 10).

ONE_EDGE runs every edge of every vault on its own; SEVERAL_EDGES the combinations that suit each vault: on its
supports or its free edges, or for the creases vault, which stands on points, on two opposite sides or all of them.

    pip install compas compas_viewer scipy potpourri3d shapely matplotlib
    python 11_courses_from_selected_edges.py
"""

import os
import runpy

import numpy as np
import potpourri3d as pp3d
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
step10 = runpy.run_path(os.path.join(HERE, "10_two_tilings_of_rhinovault_vaults.py"), init_globals={"SHOW": False, "VAULTS": {}})
load_thrust, smooth, boundary_loops, sources = step10["load_thrust"], step10["smooth"], step10["boundary_loops"], step10["sources"]
even_levels, course_voussoirs = step10["even_levels"], step10["course_voussoirs"]

THICK, LEVELS, COURSE, LENGTH = step10["THICK"], step10["LEVELS"], step10["COURSE"], step10["LENGTH"]
SMOOTHING = step10["SMOOTHING"]                       # heat-method time step (x mean edge length squared)
CORNER_TURN = 40.0                                    # degrees, plan turn that makes a corner
CORNER_REACH = 0.6                                    # m, the turn is measured this far to both sides
MIN_EDGE = 1.0                                        # m, shorter edges are joined to their neighbours
DIFFUSION = 300                                       # smoothing steps of the field
ASSETS = "https://raw.githubusercontent.com/BlockResearchGroup/compas-RV/main/gitbook/.gitbook/assets/"
VAULTS = {
    "creases": ASSETS + "examples_creases_8.json",
    "drop-downs": ASSETS + "examples_dropdowns_5.json",
    "lips": ASSETS + "examples_lips_7.json",
    "calgary": ASSETS + "rhinovault_session.json",
}
ONE_EDGE = True                                       # every edge on its own
SEVERAL_EDGES = {                                     # edge indices, "supports", "free" or "all"
    "creases": [(2, 5), "all"],
    "drop-downs": ["all"],
    "lips": ["supports", "free"],
    "calgary": ["supports", "free"],
}
SHOW = globals().get("SHOW", True)


# 1. the outline cut at its corners
def corners(V, loop, supported):
    """Indices along the loop where an edge starts: ends of supported runs and sharp plan turns."""
    n = len(loop)
    P = V[loop]
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    on = np.array([v in supported for v in loop])
    found = {i if on[i] else i - 1 for i in range(n) if on[i] != on[i - 1]}
    for i in range(n):
        a = int(np.searchsorted(cum, (cum[i] - CORNER_REACH) % total)) % n
        b = int(np.searchsorted(cum, (cum[i] + CORNER_REACH) % total)) % n
        u, w = P[i, :2] - P[a, :2], P[b, :2] - P[i, :2]
        if not on[i] and abs(np.degrees(np.arctan2(u[0] * w[1] - u[1] * w[0], u @ w))) > CORNER_TURN:
            found.add(i)
    kept = []
    for c in sorted(c % n for c in found):
        if not kept or cum[c] - cum[kept[-1]] >= CORNER_REACH:
            kept.append(c)
    if len(kept) > 1 and total - cum[kept[-1]] + cum[kept[0]] < CORNER_REACH:
        kept.pop()
    return kept


def outline_edges(V, loops, supported):
    """The edges (vertex lists, supported or free) of the outer boundary, or of an opening if the outer boundary has
    no corners; edges shorter than MIN_EDGE are split between their two neighbours."""
    outer = max(loops, key=lambda L: np.ptp(V[L][:, :2], axis=0).prod())
    for loop in [outer] + [L for L in loops if L is not outer]:
        c = corners(V, loop, supported)
        if len(c) < 2:
            continue
        n = len(loop)
        edges = []
        for a, b in zip(c, c[1:] + c[:1]):
            idx = list(range(a, b + 1)) if b > a else list(range(a, n)) + list(range(0, b + 1))
            inner = [loop[i % n] for i in idx[1:-1]] or [loop[idx[0] % n]]
            edges.append(([loop[i % n] for i in idx], np.mean([v in supported for v in inner]) > 0.5))
        length = lambda vs: np.linalg.norm(np.diff(V[vs], axis=0), axis=1).sum()
        short = True
        while short and len(edges) > 2:
            short = False
            for i, (vs, _) in enumerate(edges):
                if length(vs) < MIN_EDGE:
                    m = len(vs) // 2
                    a, b = edges[i - 1], edges[(i + 1) % len(edges)]
                    edges[i - 1] = (a[0] + vs[1:m + 1], a[1])
                    edges[(i + 1) % len(edges)] = (vs[m:-1] + b[0], b[1])
                    edges.pop(i)
                    short = True
                    break
        return edges
    return []


# 2. the field from the selected edges
def edge_field(V, T, loops, edges, selected):
    """phi = 0 on the selected edges, rising to 1 on the far edges (or to the ridge where their courses meet)."""
    n = len(edges)
    E = sorted({v for e in selected for v in edges[e][0]})
    if n <= 2:                                        # an opening's two halves: the far side is the other boundary
        own = {v for vs, _ in edges for v in vs}
        R = [v for L in loops if not own & set(L) for v in L]
    else:
        near = {i for e in selected for i in (e - 1, e, e + 1)}
        R = [v for i, (vs, _) in enumerate(edges) if i % n not in {j % n for j in near} for v in vs]
        if not R and len(selected) == 1:              # a three-sided vault: the corner opposite
            R = [edges[(selected[0] + 1) % n][0][-1]]
    R = sorted(set(R) - set(E))
    solver = pp3d.MeshHeatMethodDistanceSolver(V, T, t_coef=SMOOTHING)
    dE = solver.compute_distance_multisource(E)
    if not R:
        dE = dE - dE[E].min()
        return dE / dE.max()
    dR = solver.compute_distance_multisource(R)
    phi = np.clip(dE / (dE + dR + 1e-12), 0, 1)
    I = sp.csr_matrix((np.ones(T.size), (np.repeat(np.arange(len(T)), 3), T.ravel())), shape=(len(T), len(V)))
    A = (I.T @ I).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    degree = np.asarray(A.sum(1)).ravel()
    fixed = np.zeros(len(V), bool)
    fixed[E] = fixed[R] = True
    phi[E], phi[R] = 0.0, 1.0
    for _ in range(DIFFUSION):
        phi = np.where(fixed, phi, (A @ phi) / np.maximum(degree, 1))
    return phi


def courses_from_edges(V, T, loops, edges, selected, thick=THICK):
    phi = edge_field(V, T, loops, edges, list(selected))
    levels, _ = even_levels(V, T, phi, COURSE)
    return course_voussoirs(V, T, phi, levels, COURSE, LENGTH, thick, [v for L in loops for v in L])


def pick(edges, choice):
    if choice == "all":
        return tuple(range(len(edges)))
    if choice in ("supports", "free"):
        return tuple(i for i, (_, on) in enumerate(edges) if on == (choice == "supports"))
    return tuple(choice)


# 3. every vault: one variant per edge, then the combinations
results = {}
for name, url in VAULTS.items():
    X, faces, supports, _ = load_thrust(url)
    V, Q, _ = smooth(X, faces, LEVELS)
    T = np.array([[f[0], f[i], f[i + 1]] for f in Q for i in range(1, len(f) - 1)])
    loops = boundary_loops(Q)
    edges = outline_edges(V, loops, set(sources(X, supports, V, loops)))
    cases = [(e,) for e in range(len(edges))] if ONE_EDGE else []
    cases += [pick(edges, c) for c in SEVERAL_EDGES.get(name, [])]
    results[name] = V, edges, [(sel, courses_from_edges(V, T, loops, edges, sel)) for sel in cases]
    print(name, f"{len(edges)} edges:", ", ".join(f"{sel} {len(blocks)}" for sel, blocks in results[name][2]))

# viewer: one row per vault, the selected edges in red
if SHOW:
    from compas.colors import Color
    from compas.geometry import Polyline
    from compas.geometry import Translation
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    black, grey, red = Color.black(), Color.grey().lightened(70), Color.from_rgb255(200, 30, 30)
    y = 0.0
    for name, (V, edges, variants) in results.items():
        x = 0.0
        for sel, blocks in variants:
            T = Translation.from_vector([x - V.min(0)[0], y - V.min(0)[1], 0.0])
            group = viewer.scene.add_group(name=f"{name} {sel}")
            for _, mesh, loops in blocks:
                group.add(mesh.transformed(T), facecolor=grey, show_lines=False)
                for L in loops:
                    group.add(Polyline(np.vstack([L, L[:1]]).tolist()).transformed(T), linecolor=black, linewidth=1.0)
            for e in sel:
                group.add(Polyline((V[edges[e][0]] + [0, 0, 0.15]).tolist()).transformed(T), linecolor=red, linewidth=4.0)
            x += np.ptp(V[:, 0]) + 3.0
        y -= np.ptp(V[:, 1]) + 4.0
    viewer.show()
