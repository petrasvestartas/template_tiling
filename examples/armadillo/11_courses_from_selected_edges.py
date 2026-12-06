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
   when every edge touches a selected one (both sides of a vault, all its supports), the selected edges that touch
   each other form groups; for two groups phi = 2 d1 / (d1 + d2), d1 and d2 the distances to the nearer and the
   farther group, so the courses of each run parallel to it and end exactly on the ridge where both are equally far
   (phi = 1); for one group or three and more phi = dE / max dE (the courses meet in ridges); diffused only
   RIDGE_DIFFUSION steps (E held at 0);
3. courses every COURSE of mean height, cut into voussoirs THICK thick (step 10); the head joints of every course
   are placed by dynamic programming along its middle line (2 cm steps): each voussoir between SHORTEST and LONGEST
   times LENGTH long, as close to LENGTH as possible, and every joint as close as possible to half a voussoir away
   from the joints of the course below (a running bond), so no two joints of neighbouring courses line up;
4. straight edges (STRAIGHT): every voussoir redrawn as a polygon through its corners only, its own corners (turns
   of its outline sharper than 30 degrees) and the corners of its neighbours that lie on its sides (T-junctions), so
   neighbours still share every edge; the vault's outline stays as cut. The polygon is triangulated flat between its
   corners and offset by half of THICK to both sides along the surface normal.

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
from compas.datastructures import Mesh
from scipy.spatial import cKDTree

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
RIDGE_DIFFUSION = int(globals().get("RIDGE_DIFFUSION", 40))  # fewer when the courses meet in ridges (keeps the ridges)
SHORTEST, LONGEST = 0.6, 1.4                          # voussoir length range (x LENGTH); 0.35 - 1.4 at the ends of a course
STAGGER = 2.0                                         # weight of the half-bond offset against an even voussoir length
STRAIGHT = True                                       # also the voussoirs with straight edges
ASSETS = "https://raw.githubusercontent.com/BlockResearchGroup/compas-RV/main/gitbook/.gitbook/assets/"
VAULTS = globals().get("VAULTS", {
    "creases": ASSETS + "examples_creases_8.json",
    "drop-downs": ASSETS + "examples_dropdowns_5.json",
    "lips": ASSETS + "examples_lips_7.json",
    "calgary": ASSETS + "rhinovault_session.json",
})
ONE_EDGE = globals().get("ONE_EDGE", True)                                      # every edge on its own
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
    groups = []                                       # selected edges that touch each other act as one
    for e in sorted(selected):
        if groups and (e - groups[-1][-1]) % n == 1:
            groups[-1].append(e)
        else:
            groups.append([e])
    if len(groups) > 1 and (groups[0][0] - groups[-1][-1]) % n == 1:
        groups[0] = groups.pop() + groups[0]
    if R:
        phi = np.clip(dE / (dE + solver.compute_distance_multisource(R) + 1e-12), 0, 1)
    elif len(groups) == 2:                            # two groups: courses meet where both are equally far
        d = np.sort([solver.compute_distance_multisource(sorted({v for e in g for v in edges[e][0]})) for g in groups], axis=0)
        phi = np.clip(2 * d[0] / (d[0] + d[1] + 1e-12), 0, 1)
    else:
        phi = np.clip(dE - dE[E].mean(), 0, None) / np.ptp(dE)
    I = sp.csr_matrix((np.ones(T.size), (np.repeat(np.arange(len(T)), 3), T.ravel())), shape=(len(T), len(V)))
    A = (I.T @ I).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    degree = np.asarray(A.sum(1)).ravel()
    fixed = np.zeros(len(V), bool)
    fixed[E] = True
    fixed[R] = True
    phi[E] = 0.0
    phi[R] = 1.0
    for _ in range(DIFFUSION if R else RIDGE_DIFFUSION):
        phi = np.where(fixed, phi, (A @ phi) / np.maximum(degree, 1))
    return phi / phi.max()


# 3. staggered head joints and straight edges
def staggered_cuts(L, closed, below, W, step=0.02):
    """Head joints along a course of length L (arc lengths): lengths between SHORTEST and LONGEST times W and near W,
    every joint as close to W / 2 from the joints of the course below (arc lengths `below`) as possible."""
    x = np.linspace(0, L, max(2, int(round(L / step))) + 1)
    if len(below):
        d = np.abs(x[:, None] - np.asarray(below)[None])
        if closed:
            d = np.minimum(d, L - d)
        miss = 1.0 - np.minimum(d.min(1), W / 2) / (W / 2)      # 0 at half a voussoir from every joint below, 1 on one
    else:
        miss = np.zeros(len(x))

    def best_path(start, length, open_ends):
        m = int(round(length / step))
        pos = start + np.arange(m + 1) * step
        cost_at = np.interp(np.mod(pos, L) if closed else pos, x, miss)
        best = np.full(m + 1, np.inf)
        prev = np.full(m + 1, -1)
        best[0] = 0.0
        for j in range(1, m + 1):
            for i in range(max(0, j - int(LONGEST * W / step) - 1), j):
                g = (j - i) * step
                lo = 0.35 if open_ends and (i == 0 or j == m) else SHORTEST
                if best[i] == np.inf or not lo * W <= g <= LONGEST * W:
                    continue
                c = best[i] + ((g - W) / W) ** 2 + (0.0 if open_ends and j == m else STAGGER * cost_at[j])
                if c < best[j]:
                    best[j], prev[j] = c, i
        if best[m] == np.inf:
            return None, np.inf
        cuts, j = [], prev[m]
        while j > 0:
            cuts.append(pos[j])
            j = prev[j]
        return sorted(cuts), best[m]

    if not closed:
        cuts, _ = best_path(0.0, L, True)
        n = max(1, int(round(L / W)))
        return cuts if cuts is not None else list(L / n * np.arange(1, n))
    found = (None, np.inf)
    for c in np.argsort(miss)[:12]:                           # a closed course: start at the best placed joints
        cuts, cost = best_path(x[c], L, False)
        if cuts is not None and cost + STAGGER * miss[c] < found[1]:
            found = (sorted([x[c]] + [p % L for p in cuts]), cost + STAGGER * miss[c])
    n = max(3, int(round(L / W)))
    return found[0] if found[0] is not None else list(L / n * np.arange(n))


def piece_outline(polys):
    """Outline (points, normals) of a voussoir's clipped surface triangles."""
    key, X, N, F = {}, [], [], []
    for poly in polys:
        f = []
        for x, _, n in poly:
            k = tuple(np.round(x, 4))
            if k not in key:
                key[k] = len(X)
                X.append(np.asarray(x, float))
                N.append(np.zeros(3))
            N[key[k]] = N[key[k]] + n
            if not f or f[-1] != key[k]:
                f.append(key[k])
        if len(f) > 2 and f[0] == f[-1]:
            f.pop()
        if len(set(f)) >= 3:
            F.append(f)
    X, N = np.array(X), np.array(N)
    N /= np.linalg.norm(N, axis=1)[:, None].clip(1e-12)
    count = {}
    for f in F:
        for i in range(len(f)):
            e = (f[i], f[(i + 1) % len(f)])
            count[e] = count.get(e, 0) + 1
    nxt = {a: b for (a, b) in count if (b, a) not in count}
    loops, seen = [], set()
    for a in nxt:
        if a in seen:
            continue
        loop, v = [], a
        while v not in seen and v in nxt:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        loops.append(loop)
    loop = max(loops, key=len)
    return X[loop], N[loop]


def outline_corners(P, reach=0.04, angle=30.0):
    """Indices of the corners of an outline: turns sharper than angle over reach, the sharpest of any close ones."""
    n = len(P)
    seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    total = cum[-1]
    turn = np.zeros(n)
    for i in range(n):
        a = int(np.searchsorted(cum, (cum[i] - reach) % total, side="right") - 1) % n
        b = int(np.searchsorted(cum, (cum[i] + reach) % total)) % n
        u, w = P[i] - P[a], P[b] - P[i]
        if np.linalg.norm(u) > 1e-9 and np.linalg.norm(w) > 1e-9:
            turn[i] = np.degrees(np.arccos(np.clip(u @ w / np.linalg.norm(u) / np.linalg.norm(w), -1, 1)))
    kept = []
    for i in np.argsort(-turn):
        if turn[i] <= angle:
            break
        if all(min(abs(cum[i] - cum[j]), total - abs(cum[i] - cum[j])) > reach for j in kept):
            kept.append(i)
    return kept


def ear_clip(uv):
    """Triangles (index triples) of a simple polygon given by its 2D points, by ear clipping."""
    idx = list(range(len(uv)))
    area = sum(uv[i, 0] * uv[(i + 1) % len(uv), 1] - uv[(i + 1) % len(uv), 0] * uv[i, 1] for i in idx)
    if area < 0:
        idx = idx[::-1]
    cross = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    tris = []
    while len(idx) > 3:
        n = len(idx)
        ears = []
        for k in range(n):
            i, j, l = idx[k - 1], idx[k], idx[(k + 1) % n]
            c = cross(uv[i], uv[j], uv[l])
            if c <= 1e-12:
                continue
            inside = any(cross(uv[i], uv[j], uv[q]) > 0 and cross(uv[j], uv[l], uv[q]) > 0 and cross(uv[l], uv[i], uv[q]) > 0
                         for q in idx if q not in (i, j, l))
            if not inside:
                ears.append((c, k))
        k = max(ears)[1] if ears else int(np.argmax([cross(uv[idx[k - 1]], uv[idx[k]], uv[idx[(k + 1) % n]]) for k in range(n)]))
        tris.append([idx[k - 1], idx[k], idx[(k + 1) % n]])
        idx.pop(k)
    return tris + [idx]


def straight_voussoirs(pieces, V, boundary, thick=THICK, tol=0.015):
    """The voussoirs with straight edges between their corners (T-junctions included), the outline kept as cut."""
    outlines = [piece_outline(polys) for _, polys in pieces]
    found = np.array([P[i] for P, _ in outlines for i in outline_corners(P)])
    corner, used = [], np.zeros(len(found), bool)
    for i, group in enumerate(cKDTree(found).query_ball_point(found, tol)):
        if not used[i]:
            used[group] = True
            corner.append(found[group].mean(0))
    corner = np.array(corner)
    corners, rim = cKDTree(corner), cKDTree(V[boundary])
    blocks = []
    for label, (P, N) in enumerate(outlines):
        n = len(P)
        seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        on_rim = rim.query(P)[0] < 0.01
        dc, ic = corners.query(P)
        kept = [(cum[i], P[i] if on_rim[i] else corner[ic[i]], N[i]) for i in range(n) if on_rim[i] or dc[i] < tol]
        A, AB = P, np.roll(P, -1, 0) - P
        for r in corners.query_ball_point(P.mean(0), np.linalg.norm(P - P.mean(0), axis=1).max() + tol):
            t = np.clip(((corner[r] - A) * AB).sum(1) / np.maximum((AB ** 2).sum(1), 1e-18), 0, 1)
            d = np.linalg.norm(A + t[:, None] * AB - corner[r], axis=1)
            j = int(np.argmin(d))
            if d[j] < tol:                                     # a neighbour's corner on this side: a T-junction
                kept.append((cum[j] + t[j] * seg[j], corner[r], N[j]))
        Q, M = [], []
        for _, q, normal in sorted(kept, key=lambda k: k[0]):
            if not Q or np.linalg.norm(q - Q[-1]) >= 0.005:
                Q.append(q)
                M.append(normal)
        if len(Q) > 1 and np.linalg.norm(Q[0] - Q[-1]) < 0.005:
            Q.pop()
            M.pop()
        if len(Q) < 3:
            continue
        Q, M = np.array(Q), np.array(M)
        M /= np.linalg.norm(M, axis=1)[:, None]
        middle = Q.mean(0)
        normal = sum(np.cross(Q[i] - middle, Q[(i + 1) % len(Q)] - middle) for i in range(len(Q)))
        normal = normal / np.linalg.norm(normal)                # Newell normal: the plane the outline is seen in
        e1 = np.cross(normal, [0.0, 0.0, 1.0] if abs(normal[2]) < 0.9 else [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        uv = (Q - middle) @ np.array([e1, np.cross(normal, e1)]).T
        tris = [t if np.cross(Q[t[1]] - Q[t[0]], Q[t[2]] - Q[t[0]]) @ normal > 0 else t[::-1] for t in ear_clip(uv)]
        m = len(Q)
        turning = sum(np.cross(Q[i] - middle, Q[(i + 1) % m] - middle) for i in range(m)) @ normal
        order = list(range(m)) if turning > 0 else list(range(m))[::-1]
        top, bottom = Q + M * thick / 2, Q - M * thick / 2
        faces = tris + [[v + m for v in t[::-1]] for t in tris]
        faces += [[order[(i + 1) % m], order[i], order[i] + m, order[(i + 1) % m] + m] for i in range(m)]
        blocks.append((label, Mesh.from_vertices_and_faces(np.vstack([top, bottom]).tolist(), faces), [top]))
    return blocks


def courses_from_edges(V, T, loops, edges, selected, thick=THICK):
    """Staggered voussoirs of the courses from the selected edges, and the same with straight edges (or None)."""
    phi = edge_field(V, T, loops, edges, list(selected))
    levels, _ = even_levels(V, T, phi, COURSE)
    boundary = [v for L in loops for v in L]
    pieces = []
    curved = course_voussoirs(V, T, phi, levels, COURSE, LENGTH, thick, boundary, place=staggered_cuts, collect=pieces)
    return curved, straight_voussoirs(pieces, V, boundary, thick) if STRAIGHT else None


def pick(edges, choice):
    if choice == "all":
        return tuple(range(len(edges)))
    if choice in ("supports", "free"):
        return tuple(i for i, (_, on) in enumerate(edges) if on == (choice == "supports"))
    return tuple(choice)


# 4. every vault: one variant per edge, then the combinations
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
    print(name, f"{len(edges)} edges:", ", ".join(f"{sel} {len(curved)}" for sel, (curved, _) in results[name][2]))

# viewer: one row per vault, the selected edges in red; the straight-edged voussoirs in the row below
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
        for kind in (0, 1) if STRAIGHT else (0,):
            x = 0.0
            for sel, solids in variants:
                T = Translation.from_vector([x - V.min(0)[0], y - V.min(0)[1], 0.0])
                group = viewer.scene.add_group(name=f"{name} {sel} {'straight' if kind else 'curved'}")
                for _, mesh, loops in solids[kind]:
                    group.add(mesh.transformed(T), facecolor=grey, show_lines=False)
                    for L in loops:
                        group.add(Polyline(np.vstack([L, L[:1]]).tolist()).transformed(T), linecolor=black, linewidth=1.0)
                for e in sel:
                    group.add(Polyline((V[edges[e][0]] + [0, 0, 0.15]).tolist()).transformed(T), linecolor=red, linewidth=4.0)
                x += np.ptp(V[:, 0]) + 3.0
            y -= np.ptp(V[:, 1]) + 4.0
    viewer.show()
