"""Step 11: courses started from one selected edge of the vault, and from several edges at once.

Step 10 starts its courses at the supports and closes them round the crown. Here the courses start from an edge of
the outline instead: an edge is the boundary polyline between two corners, a corner being the end of a support or a
sharp turn of the outline. The vaults, the smooth surface and the voussoirs are those of step 10 (tiling 1); only the
field whose level lines are the courses changes:

1. the outline cut at its corners into edges (CORNER_TURN, measured over CORNER_REACH, pieces shorter than
   MIN_EDGE joined); a vault whose outer boundary has no corners (drop-downs) has its edges on the opening, and the
   whole outer boundary as one more, closed edge;
2. the field phi whose level lines are the courses, from the selected edges E: one heat-method distance per edge,
   the edges of a group (edges that share an end) joined by a smooth minimum, so courses round the group's corners
   instead of kinking. One group: phi = its distance, so the courses are offsets of E and keep their height everywhere
   (a share towards the far edges fanned the last courses into the far corners). Two groups: phi = d1 / (d1 + d2), 0 on
   one and 1 on the other, so a whole number of courses blends from one into the other with no thin last strip where
   they meet. Three groups and more: the soft minimum of their distances (SOFT), which rounds the ridges where their
   courses meet. Then one implicit smoothing step of radius SMOOTH_RADIUS with E held, so no level line wiggles. Half
   of an opening on its own spirals round the opening, so a vault with an opening runs it with its outer rim only;
3. courses every COURSE of mean height, cut into voussoirs THICK thick; COURSE and the voussoir length LENGTH are
   SIZE times those of step 10. The head joints of every course are placed by dynamic programming along its middle
   line (2 cm steps): each voussoir between SHORTEST and LONGEST times LENGTH long, as close to LENGTH as possible,
   and every joint as close as possible to half a voussoir away from the joints of the course below (a running bond).
   Where a course line turns a corner (more than COURSE_TURN over COURSE_REACH) one voussoir turns it as an L, its
   joint half a voussoir before or after the corner on the side away from the joints below, so the long and the
   short leg swap from course to course, as bricklayers bond a corner;
4. straight edges (STRAIGHT), the voussoirs redrawn on their junctions: the pieces' outlines become loops of shared
   nodes (a node on the side of a neighbour is a T-junction of it; a loop that touches itself is split); holes the
   cutting leaves at support tips, pieces smaller than SMALL of a voussoir or thinner than THIN, and pieces with fewer
   than four junctions join the neighbour that gives the widest union (never larger than BIGGEST); pieces larger than
   SPLIT are cut in two square to their long axis. Then every vertex of valence 2 goes, so each edge runs straight
   from one junction of three or more voussoirs (or a joint's end on the outline) to the next, unless the joint bends
   by more than BEND_TOL (an L corner stone keeps its bend); the outline keeps only the points a chord would miss by
   more than OUTLINE_TOL. Agents move the junctions (AGENT_STEPS): a T-junction slides only along its straight bed
   line, a Y-junction on a ridge only off a short joint, until no joint is shorter than MIN_JOINT; the courses keep
   their height and their half bond. A move that would fold a block (crossing sides, a needle) is taken back. Each
   loop is triangulated flat and offset by half of THICK to both sides along the surface normal.

5. regularized (the third tiling): before the agents, every block is pulled toward an even shape of one voussoir's
   area (SHAPE_STEPS): a quad toward its best-fit rectangle, any other toward the regular polygon on its best-fit
   circle, all its junctions taken as corners; each vertex goes to the mean of its targets and back onto the surface
   (outline vertices back onto the outline), never further than SHAPE_REACH from where it was cut. The staggered
   courses become even hexagons along the course direction. In both straight tilings no block has fewer than four
   junctions (no triangles) and no block crosses itself.

ONE_EDGE runs every edge of every vault on its own (not on a vault with an opening); SEVERAL_EDGES the combinations
that suit each vault: all its free edges (lips, Calgary), its supports (lips), the opening with the outer rim
(drop-downs, courses from both sides), or for the creases vault, which stands on points, two opposite sides or all.
It takes the functions of step 10 from the same folder; about 9 minutes for all variants.

    pip install compas compas_viewer scipy potpourri3d shapely matplotlib
    python 11_courses_from_selected_edges.py
"""

import os
import runpy

import numpy as np
import potpourri3d as pp3d
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from compas.datastructures import Mesh
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
step10 = runpy.run_path(os.path.join(HERE, "10_two_tilings_of_rhinovault_vaults.py"),
                        init_globals={"SHOW": False, "VAULTS": {}})
load_thrust, smooth, boundary_loops = step10["load_thrust"], step10["smooth"], step10["boundary_loops"]
sources = step10["sources"]
even_levels, course_voussoirs = step10["even_levels"], step10["course_voussoirs"]

SIZE = float(globals().get("SIZE", 1.45))              # blocks this much taller and longer than in step 10
THICK, LEVELS = step10["THICK"], step10["LEVELS"]
COURSE, LENGTH = SIZE * step10["COURSE"], SIZE * step10["LENGTH"]   # m, mean course height, voussoir length
SMOOTHING = step10["SMOOTHING"]                       # heat-method time step (x mean edge length squared)
CORNER_TURN = 40.0                                    # degrees, plan turn that makes a corner
CORNER_REACH = 0.6                                    # m, the turn is measured this far to both sides
MIN_EDGE = 1.0                                        # m, shorter edges are joined to their neighbours
SOFT = float(globals().get("SOFT", 0.3))               # m, rounding of the ridges where three or more groups meet
SMOOTH_RADIUS = float(globals().get("SMOOTH_RADIUS", 0.3))   # m, the field is smoothed over about this distance
SHORTEST, LONGEST = 0.6, 1.4                          # voussoir length (x LENGTH); from 0.35 at a course end
COURSE_TURN = 40.0                                    # degrees, a course turning this much gets an L stone
COURSE_REACH = 0.5                                    # m, the turn is measured this far to both sides
STAGGER = 2.0                                         # weight of the half-bond offset against an even voussoir length
STRAIGHT = globals().get("STRAIGHT", True)            # also the voussoirs redrawn on their junctions, straight edges
MIN_JOINT = 0.15                                      # m, shortest joint between two junctions
SMALL = 0.35                                          # pieces under this share of COURSE x LENGTH join a neighbour
THIN = 0.18                                           # m, so do thinner pieces (area / long-axis length)
SPLIT = 1.6                                           # pieces larger than this share of COURSE x LENGTH are cut in two
BIGGEST = 2.5                                         # no union larger than this share of COURSE x LENGTH
BEND_TOL = 0.08                                       # m, a joint between two junctions keeps a bend deeper than this
OUTLINE_TOL = 0.02                                    # m, outline points a chord misses by less go
SHAPE_STEPS = 60                                      # steps toward even block shapes
SHAPE_REACH = 0.25                                    # m, no vertex moves further from where it was cut
AGENT_STEPS = 60                                      # steps of the junction agents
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
    "calgary": ["free"],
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
    """The edges (vertex lists, supported or free) of the outer boundary, or of an opening plus the whole outer boundary
    as one closed edge if the outer boundary has no corners; edges shorter than MIN_EDGE are split between their two
    neighbours."""
    outer = max(loops, key=lambda L: np.ptp(V[L][:, :2], axis=0).prod())
    ring = []                                                   # an outer boundary without corners: one closed edge
    for loop in [outer] + [L for L in loops if L is not outer]:
        c = corners(V, loop, supported)
        if len(c) < 2:
            if loop is outer:
                ring = [(list(loop) + [loop[0]], np.mean([v in supported for v in loop]) > 0.5)]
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
        return edges + ring
    return ring


# 2. the field from the selected edges
def edge_field(V, T, loops, edges, selected):
    """phi = 0 on the selected edges, rising with the distance from them (or to the ridge where their courses meet):
    courses are offsets of the selected edges, so they keep their height and never run together in a far corner. Two
    groups of edges: phi = d1 / (d1 + d2), 0 on one and 1 on the other, so the courses blend from one into the other."""
    E = sorted({v for e in selected for v in edges[e][0]})
    solver = pp3d.MeshHeatMethodDistanceSolver(V, T, t_coef=SMOOTHING)
    groups = []                                       # selected edges that touch each other act as one
    for e in sorted(selected):
        ends = {edges[e][0][0], edges[e][0][-1]}
        touch = [g for g in groups if any(ends & {edges[f][0][0], edges[f][0][-1]} for f in g)]
        for g in touch:
            groups.remove(g)
        groups.append(sorted([e] + [f for g in touch for f in g]))

    def smin(ds):                                     # smooth minimum: exact farther than SOFT from a tie,
        out = ds[0]                                   # rounded within, from nothing on the edges themselves
        for d in ds[1:]:
            k = np.clip(np.minimum(out, d), 1e-6, SOFT)
            h = np.clip(0.5 + 0.5 * (d - out) / k, 0, 1)
            out = d * (1 - h) + out * h - k * h * (1 - h)
        return out

    one = {e: solver.compute_distance_multisource(list(edges[e][0])) for e in selected}   # one distance per edge
    d = [smin([one[e] for e in g]) for g in groups]   # so the corners between edges are rounded too, not kinked
    target = np.zeros(len(E))
    if len(groups) == 2:                              # two groups: courses blend from one to the other, a whole number
        phi = d[0] / (d[0] + d[1] + 1e-12)            # of them, no thin last strip between
        target = np.isin(E, sorted({v for e in groups[1] for v in edges[e][0]})).astype(float)
    else:                                             # one group, or the smooth minimum of three and more
        phi = np.clip(smin(d), 0, None)
    L = -pp3d.cotan_laplacian(V, T)                   # one implicit (screened) smoothing step
    M = sp.diags(pp3d.vertex_areas(V, T))
    fixed = np.zeros(len(V), bool)
    fixed[E] = True
    phi[E] = target
    free = np.flatnonzero(~fixed)
    K = (M - SMOOTH_RADIUS ** 2 * L).tocsr()
    rhs = M @ phi - K[:, E] @ phi[E]
    phi[free] = spla.spsolve(K[free][:, free].tocsc(), rhs[free])
    return phi / phi.max()


# 3. staggered head joints and straight edges
def course_corners(P, L, closed):
    """Arc lengths where the course line P turns by more than COURSE_TURN over COURSE_REACH to both sides."""
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    s = np.arange(0, L, 0.02)

    def at(t):
        t = np.mod(t, L) if closed else np.clip(t, 0, L)
        return np.stack([np.interp(t, cum, P[:, d]) for d in range(3)], 1)

    u, w = at(s) - at(s - COURSE_REACH), at(s + COURSE_REACH) - at(s)
    ok = (np.linalg.norm(u, axis=1) > 1e-6) & (np.linalg.norm(w, axis=1) > 1e-6)
    if not closed:
        ok &= (s > COURSE_REACH) & (s < L - COURSE_REACH)
    turn = np.zeros(len(s))
    cos = (u[ok] * w[ok]).sum(1) / np.linalg.norm(u[ok], axis=1) / np.linalg.norm(w[ok], axis=1)
    turn[ok] = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    corners = []
    for i in np.argsort(-turn):                              # the sharpest first, one per COURSE_REACH
        if turn[i] < COURSE_TURN:
            break
        d = np.abs(np.array(corners) - s[i])
        if closed:
            d = np.minimum(d, L - d)
        if not corners or d.min() > 2 * COURSE_REACH:
            corners.append(s[i])
    return sorted(corners)


def staggered_cuts(L, closed, below, W, P=None, step=0.02):
    """Head joints along a course of length L (arc lengths): lengths between SHORTEST and LONGEST times W and near W,
    every joint as close to W / 2 from the joints of the course below (arc lengths `below`) as possible; where the
    course line P turns a corner, one voussoir turns it as an L, its joint W / 2 before or after the corner, on the
    side away from the joints below, so the corner stones of successive courses overlap like a bond."""
    x = np.linspace(0, L, max(2, int(round(L / step))) + 1)
    if len(below):
        d = np.abs(x[:, None] - np.asarray(below)[None])
        if closed:
            d = np.minimum(d, L - d)
        miss = 1.0 - np.minimum(d.min(1), W / 2) / (W / 2)      # 0 at half a voussoir from every joint below, 1 on one
    else:
        miss = np.zeros(len(x))

    def best_path(start, length, open_start, open_end):
        m = int(round(length / step))
        pos = start + np.arange(m + 1) * step
        cost_at = np.interp(np.mod(pos, L) if closed else pos, x, miss)
        best = np.full(m + 1, np.inf)
        prev = np.full(m + 1, -1)
        best[0] = 0.0
        for j in range(1, m + 1):
            for i in range(max(0, j - int(LONGEST * W / step) - 1), j):
                g = (j - i) * step
                lo = 0.35 if (open_start and i == 0) or (open_end and j == m) else SHORTEST
                if best[i] == np.inf or not lo * W <= g <= LONGEST * W:
                    continue
                c = best[i] + ((g - W) / W) ** 2 + (0.0 if j == m else STAGGER * cost_at[j])
                if c < best[j]:
                    best[j], prev[j] = c, i
        if best[m] == np.inf:
            return None, np.inf
        cuts, j = [], prev[m]
        while j > 0:
            cuts.append(pos[j])
            j = prev[j]
        return sorted(cuts), best[m]

    def between(a, b, open_start, open_end):                  # joints strictly between two fixed ends
        cuts, _ = best_path(a, b - a, open_start, open_end)
        if cuts is not None:
            return cuts
        n = max(1, int(round((b - a) / W)))
        return list(a + (b - a) / n * np.arange(1, n))

    corners = course_corners(P, L, closed) if P is not None else []
    turned = []                                               # a corner stone: one leg of W / 2 round the corner, the
    for c in corners:                                         # joint on the side the course below leaves free, so the
        a, b = c - W / 2, c + W / 2                           # legs swap from course to course (alternating overlap)
        if not closed and (a < SHORTEST * W or b > L - SHORTEST * W):
            continue
        cost = lambda t: np.interp(np.mod(t, L) if closed else t, x, miss)
        turned.append(a if cost(a) <= cost(b) else b)
    corners = sorted(np.mod(turned, L) if closed else turned)
    if not closed:
        ends = [0.0] + corners + [L]
        cuts = list(corners)
        for k, (a, b) in enumerate(zip(ends, ends[1:])):
            cuts += between(a, b, k == 0, k == len(ends) - 2)
        return sorted(cuts)
    if corners:
        cuts = list(corners)
        for a, b in zip(corners, corners[1:] + [corners[0] + L]):
            cuts += [c % L for c in between(a, b, False, False)]
        return sorted(cuts)
    found = (None, np.inf)
    for c in np.argsort(miss)[:12]:                           # a closed course: start at the best placed joints
        cuts, cost = best_path(x[c], L, False, False)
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
            i, j, h = idx[k - 1], idx[k], idx[(k + 1) % n]
            c = cross(uv[i], uv[j], uv[h])
            if c <= 1e-12:
                continue
            inside = any(cross(uv[i], uv[j], uv[q]) > 0 and cross(uv[j], uv[h], uv[q]) > 0
                         and cross(uv[h], uv[i], uv[q]) > 0 for q in idx if q not in (i, j, h))
            if not inside:
                ears.append((c, k))
        if ears:
            k = max(ears)[1]
        else:
            k = int(np.argmax([cross(uv[idx[k - 1]], uv[idx[k]], uv[idx[(k + 1) % n]]) for k in range(n)]))
        tris.append([idx[k - 1], idx[k], idx[(k + 1) % n]])
        idx.pop(k)
    return tris + [idx]


def merge_faces(A, B):
    """Union of two node loops that share one run of edges (None if they share none or several)."""
    shared = {(B[i], B[(i + 1) % len(B)]) for i in range(len(B))}
    n = len(A)
    on = [i for i in range(n) if (A[(i + 1) % n], A[i]) in shared]
    first = [i for i in on if (i - 1) % n not in on]
    if len(first) != 1:
        return None
    A = A[first[0]:] + A[:first[0]]
    u, w = A[0], A[len(on)]
    j = B.index(u)
    B = B[j:] + B[:j]
    new = A[len(on):] + B[:B.index(w)]
    return new if len(new) >= 3 and len(set(new)) == len(new) else None


def junction_blocks(pieces, V, T, loops, edges, thick=THICK, even=False, tol=0.005):
    """The voussoirs redrawn on their junctions only: every vertex is shared by three or more voussoirs (or is a joint's
    end on the outline, or a corner of the outline), every edge between two of them straight. Agents then slide the
    T-junctions along their straight bed lines until no joint is shorter than MIN_JOINT; flat-triangulated blocks."""
    outlines = [piece_outline(polys)[0] for _, polys in pieces]
    course = [k for k, _ in pieces]
    normal = np.zeros_like(V)                                   # the surface, for projecting moved junctions back
    for j in range(3):
        np.add.at(normal, T[:, j], np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]))
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    surface = cKDTree(V)
    RA = np.array([V[L[i]] for L in loops for i in range(len(L))])
    RB = np.array([V[L[(i + 1) % len(L)]] for L in loops for i in range(len(L))])

    def outline_distance(Q):
        out = np.empty(len(Q))
        for k in range(0, len(Q), 2000):
            q = Q[k:k + 2000, None]
            t = np.clip(((q - RA) * (RB - RA)).sum(-1) / ((RB - RA) ** 2).sum(-1).clip(1e-18), 0, 1)
            out[k:k + 2000] = np.linalg.norm(RA + t[..., None] * (RB - RA) - q, axis=-1).min(1)
        return out

    # 1. the pieces' outlines as loops of shared nodes
    P = np.vstack(outlines)
    node = -np.ones(len(P), int)
    X = []
    for i, group in enumerate(cKDTree(P).query_ball_point(P, tol)):
        if node[i] < 0:
            node[group] = len(X)
            X.append(P[group].mean(0))
    X = np.array(X)
    faces, start = [], 0
    for Q in outlines:
        f = []
        for v in node[start:start + len(Q)]:
            if not f or f[-1] != v:
                f.append(int(v))
        if len(f) > 1 and f[0] == f[-1]:
            f.pop()
        faces.append(f)
        start += len(Q)
    rim = outline_distance(X) < 0.01
    near = cKDTree(X)
    for fi, f in enumerate(faces):                              # T-junctions: a node on a side of a piece joins it
        out = []
        for i in range(len(f)):
            a, b = f[i], f[(i + 1) % len(f)]
            out.append(a)
            L = np.linalg.norm(X[b] - X[a])
            if L < 1e-9:
                continue
            hits = []
            for c in near.query_ball_point((X[a] + X[b]) / 2, L / 2 + tol):
                t = (X[c] - X[a]) @ (X[b] - X[a]) / L ** 2
                if c not in (a, b) and 0 < t < 1 and np.linalg.norm(X[a] + t * (X[b] - X[a]) - X[c]) < tol:
                    hits.append((t, c))
            out += [c for _, c in sorted(hits)]
        faces[fi] = out

    def simple(f):                                              # a loop through one node twice: two loops
        for i, v in enumerate(f):
            if v in f[i + 1:]:
                j = f.index(v, i + 1)
                return simple(f[i:j]) + simple(f[:i] + f[j:])
        return [f] if len(f) >= 3 else []
    loops2, course2 = [], []
    for f, k in zip(faces, course):
        for g in simple(f):
            loops2.append(g)
            course2.append(k)
    faces, course = loops2, course2

    def owners(faces):
        own = {}
        for fi, f in enumerate(faces):
            for v in f:
                own.setdefault(v, set()).add(fi)
        return own

    def area(f):
        m = X[f].mean(0)
        return 0.5 * np.linalg.norm(sum(np.cross(X[f[i]] - m, X[f[(i + 1) % len(f)]] - m) for i in range(len(f))))

    def axis(f):
        Q = X[f] - X[f].mean(0)
        return np.linalg.svd(Q, full_matrices=False)[2][0]

    def width(f):                                               # mean height across the long axis
        s = (X[f] - X[f].mean(0)) @ axis(f)
        return area(f) / max(np.ptp(s), 1e-9)

    count = {}                                                  # holes left by the cutting (tips at supports)
    for f in faces:
        for i in range(len(f)):
            count[(f[i], f[(i + 1) % len(f)])] = 1
    back = {b: a for (a, b) in count if (b, a) not in count and not (rim[a] and rim[b])}
    seen, into = set(), set(back.values())
    for v0 in [v for v in back if v not in into] + list(back):
        hole, v = [], v0
        while v not in seen:
            seen.add(v)
            hole.append(v)
            if v not in back:
                break
            v = back[v]
        if len(hole) >= 3 and area(hole) < 2 * COURSE * LENGTH:
            faces.append(hole)
            course.append(-1)
    ends = [end for vs, _ in edges if vs[0] != vs[-1] for end in (vs[0], vs[-1])]
    corners = {int(np.argmin(np.linalg.norm(X - V[end], axis=1))) for end in ends}

    # 2. holes, small and thin pieces join the neighbour that gives the widest union (same course first)
    stuck = set()
    while True:
        bad = [i for i, f in enumerate(faces) if f and i not in stuck
               and (course[i] == -1 or area(f) < SMALL * COURSE * LENGTH or width(f) < THIN)]
        if not bad:
            break
        i = min(bad, key=lambda i: area(faces[i]))
        own = owners(faces)
        best = None
        for j in {j for v in faces[i] for j in own[v]} - {i}:
            union = merge_faces(faces[j], faces[i])
            if union is not None and area(union) < BIGGEST * COURSE * LENGTH:
                score = width(union) + (0.1 if course[j] == course[i] else 0.0)
                if best is None or score > best[0]:
                    best = (score, j, union)
        if best is None:
            stuck.add(i)
            continue
        faces[best[1]], faces[i] = best[2], []
        if area(best[2]) >= SMALL * COURSE * LENGTH:            # a union is never merged again
            stuck.add(best[1])
    faces = [f for f in faces if f]

    # big pieces (ridge turns, merged pairs) are cut in two square to their long axis, between two of their nodes
    for _ in range(4):
        cut = False
        for fi in range(len(faces)):
            f = faces[fi]
            if area(f) < SPLIT * COURSE * LENGTH:
                continue
            e = axis(f)
            s = (X[f] - X[f].mean(0)) @ e
            n = len(f)
            change = [i for i in range(n) if (s[i] < 0) != (s[(i + 1) % n] < 0)]
            if len(change) != 2:
                continue
            i, j = [k if abs(s[k]) < abs(s[(k + 1) % n]) else (k + 1) % n for k in change]
            one = [f[(i + m) % n] for m in range((j - i) % n + 1)]
            two = [f[(j + m) % n] for m in range((i - j) % n + 1)]
            if min(area(one), area(two)) < SMALL * COURSE * LENGTH:
                continue
            faces[fi] = one
            faces.append(two)
            course.append(course[fi])
            cut = True
        if not cut:
            break

    # no triangles: a piece with fewer than four junctions joins the neighbour that gives the widest union
    def no_triangles(faces):
        stuck = set()
        for _ in range(len(faces)):
            own = owners(faces)
            junction = lambda v: len(own[v]) >= 3 or (rim[v] and len(own[v]) >= 2) or v in corners
            few = [i for i, f in enumerate(faces) if f and i not in stuck and sum(junction(v) for v in f) < 4]
            if not few:
                break
            i = min(few, key=lambda i: area(faces[i]))
            best = None
            for j in {j for v in faces[i] for j in own[v]} - {i}:
                union = merge_faces(faces[j], faces[i])
                if union is not None and (best is None or width(union) > best[0]):
                    best = (width(union), j, union)
            if best is None:
                stuck.add(i)
                continue
            faces[best[1]], faces[i] = best[2], []
        return [f for f in faces if f]
    faces = no_triangles(faces)

    # 3. only junctions stay: no vertex of valence 2, inside or on the outline (corners of the outline excepted)
    own = owners(faces)
    keep = {v for v, fs in own.items() if len(fs) >= 3 or (rim[v] and len(fs) >= 2) or v in corners}
    def douglas_peucker(run, tol=OUTLINE_TOL):
        a, b = X[run[0]], X[run[-1]]
        if len(run) < 3:
            return []
        ab = b - a
        t = np.clip((X[run[1:-1]] - a) @ ab / max(ab @ ab, 1e-18), 0, 1)
        d = np.linalg.norm(a + t[:, None] * ab - X[run[1:-1]], axis=1)
        i = int(np.argmax(d)) + 1
        return douglas_peucker(run[:i + 1], tol) + [run[i]] + douglas_peucker(run[i:], tol) if d[i - 1] > tol else []

    bends = set()
    for f in faces:                                             # the outline between them: as few points as follow it
        n = len(f)
        starts = [i for i, v in enumerate(f) if v in keep]
        for k, i in enumerate(starts):
            j = starts[(k + 1) % len(starts)]
            run = [f[(i + m) % n] for m in range(((j - i) % n or n) + 1)]
            if all(rim[v] for v in run):
                keep.update(douglas_peucker(run))
            elif not even:                                      # a joint keeps its bend (an L-shaped corner stone)
                bends.update(douglas_peucker(run if run[0] < run[-1] else run[::-1], BEND_TOL))
    keep |= bends
    faces = [g for g in ([v for v in f if v in keep] for f in faces) if len(g) >= 3]

    # a junction closer than MIN_JOINT / 2 to a joint's end on the outline is that end (one vertex on the outline)
    for _ in range(3):
        swap, sides = {}, {}
        for f in faces:
            for i in range(len(f)):
                sides[frozenset((f[i], f[(i + 1) % len(f)]))] = sides.get(frozenset((f[i], f[(i + 1) % len(f)])), 0) + 1
        for f in faces:
            for i in range(len(f)):
                a, b = f[i], f[(i + 1) % len(f)]
                joint = sides[frozenset((a, b))] > 1
                if (rim[a] or rim[b]) and (rim[a] != rim[b] or joint) and np.linalg.norm(X[a] - X[b]) < MIN_JOINT / 2:
                    inner, outer = (b, a) if outline_distance(X[[a]])[0] < outline_distance(X[[b]])[0] else (a, b)
                    if inner not in swap and outer not in swap:
                        swap[inner] = outer
        if not swap:
            break
        faces = [[swap.get(v, v) for v in f] for f in faces]
        faces = [[v for i, v in enumerate(f) if v != f[i - 1]] for f in faces]
        faces = [f for f in faces if len(f) >= 3]
    faces = no_triangles(faces)                                 # a collapse can leave a triangle: merge it as well
    own = owners(faces)
    faces = [[v for v in f if len(own[v]) != 2 or rim[v] or v in corners or v in bends] for f in faces]

    # 4. shapes: every block pulled toward an even shape of one voussoir's area, a quad toward its best-fit rectangle,
    # any other toward the regular polygon on its best-fit circle (its corners only: a vertex on a straight side stays
    # on it); every vertex goes to the mean of its targets and back onto the surface (on the outline: onto the outline)
    def outline_point(x):
        t = np.clip(((x - RA) * (RB - RA)).sum(1) / ((RB - RA) ** 2).sum(1).clip(1e-18), 0, 1)
        Q = RA + t[:, None] * (RB - RA)
        return Q[np.argmin(np.linalg.norm(Q - x, axis=1))]

    def even_shape(Q, grow):
        m = Q.mean(0)
        z = sum(np.cross(Q[i] - m, Q[(i + 1) % len(Q)] - m) for i in range(len(Q)))
        z /= max(np.linalg.norm(z), 1e-12)
        e1 = Q[0] - m - ((Q[0] - m) @ z) * z
        e1 /= max(np.linalg.norm(e1), 1e-12)
        E = np.array([e1, np.cross(z, e1)])
        p = (Q - m) @ E.T
        if len(p) == 4:
            d = np.roll(p, -1, 0) - p
            theta = np.angle((np.hypot(*d.T) * np.exp(4j * np.arctan2(d[:, 1], d[:, 0]))).sum()) / 4
            u, w = np.array([np.cos(theta), np.sin(theta)]), np.array([-np.sin(theta), np.cos(theta)])
            a, b = p @ u, p @ w
            if len({(np.sign(x), np.sign(y)) for x, y in zip(a, b)}) == 4:
                rect = np.sign(a)[:, None] * np.abs(a).mean() * u + np.sign(b)[:, None] * np.abs(b).mean() * w
                return m + grow * rect @ E
        step = 2 * np.pi * np.arange(len(p)) / len(p)
        phase = np.angle(np.exp(1j * (np.arctan2(p[:, 1], p[:, 0]) - step)).sum())
        r = grow * np.linalg.norm(p, axis=1).mean()
        return m + r * np.stack([np.cos(phase + step), np.sin(phase + step)], 1) @ E

    own = owners(faces)
    cut_at = {v: X[v].copy() for f in faces for v in f}
    def untangled(f, Q=None):                                   # no two sides of the block cross (in its own plane)
        Q = X[f] if Q is None else Q
        Q = Q - Q.mean(0)
        n = len(f)
        z = sum(np.cross(Q[i], Q[(i + 1) % n]) for i in range(n))
        e1 = np.cross(z, [0.0, 0.0, 1.0] if abs(z[2]) < 0.9 * np.linalg.norm(z) else [1.0, 0.0, 0.0])
        P = Q @ np.array([e1 / np.linalg.norm(e1), np.cross(z, e1) / np.linalg.norm(np.cross(z, e1))]).T
        u, w = np.roll(P, 1, 0) - P, np.roll(P, -1, 0) - P
        needle = (u * w).sum(1) > np.cos(np.radians(12)) * np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1)
        if needle.any():
            return False                                        # a side folded back onto the next one
        side = lambda a, b, c: np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        for i in range(n):
            for j in range(i + 2, n - (i == 0)):
                a, b, c, d = P[i], P[(i + 1) % n], P[j], P[(j + 1) % n]
                if side(a, b, c) * side(a, b, d) < 0 and side(c, d, a) * side(c, d, b) < 0:
                    return False
        return True

    for _ in range(SHAPE_STEPS if even else 0):
        pull = {}
        for f in faces:
            n = len(f)
            Q = X[f]
            corner = np.array([len(own[v]) > 1 for v in f])    # every junction is a corner of the even shape
            if corner.sum() >= 3:
                grow = np.clip(np.sqrt(COURSE * LENGTH / max(area(f), 1e-9)), 0.85, 1.15)
                for v, t in zip(np.array(f)[corner], even_shape(Q[corner], grow)):
                    pull.setdefault(v, []).append(t)
            for i in np.flatnonzero(~corner):
                A, B = Q[i - 1], Q[(i + 1) % n]
                t = np.clip((Q[i] - A) @ (B - A) / max((B - A) @ (B - A), 1e-12), 0, 1)
                pull.setdefault(f[i], []).append(A + t * (B - A))
        moved = {}
        for v, targets in pull.items():
            if rim[v] and len(own[v]) == 1:
                continue                                        # the outline's own corners stay
            x = X[v] + 0.5 * (np.mean(targets, axis=0) - X[v])
            if rim[v]:
                x = outline_point(x)
            else:
                _, i = surface.query(x)
                x = x - ((x - V[i]) @ normal[i]) * normal[i]
                if outline_distance(x[None])[0] < MIN_JOINT / 3:
                    continue
            if np.linalg.norm(x - cut_at[v]) < SHAPE_REACH:
                moved[v] = x
        old = {v: X[v].copy() for v in moved}
        for v, x in moved.items():
            X[v] = x
        for _ in range(5):                                      # a move that folds a block is taken back
            folded = [f for f in {i for v in moved for i in own[v]} if not untangled(faces[f])]
            back = {v for i in folded for v in faces[i] if v in moved}
            if not back:
                break
            for v in back:
                X[v] = old[v]

    # 4. agents: every T-junction slides along its straight bed line, apart from any joint shorter than MIN_JOINT
    own = owners(faces)
    links = {}
    for f in faces:
        for i, v in enumerate(f):
            links.setdefault(v, set()).update({f[i - 1], f[(i + 1) % len(f)]})
    agents = [v for v in links if not rim[v]]
    start = {v: X[v].copy() for v in agents}
    for _ in range(AGENT_STEPS):
        moves = {}
        for v in agents:
            N = list(links[v])
            d = X[N] - X[v]
            L = np.linalg.norm(d, axis=1)
            u = d / L[:, None].clip(1e-9)
            pairs = [(u[a] @ u[b], a, b) for a in range(len(N)) for b in range(a + 1, len(N))
                     if L[a] > 0.03 and L[b] > 0.03]
            c, a, b = min(pairs) if pairs else (1.0, 0, 0)
            if c < -0.75:                                       # T-junction: the bed line runs straight through
                t = (X[N[b]] - X[N[a]]) / np.linalg.norm(X[N[b]] - X[N[a]])
                ahead = [(X[v] - X[q]) @ t > 1e-3 or ((X[v] - X[q]) @ t > -1e-3 and v < q) for q in N]
                push = [(1.0 if up else -1.0) * (MIN_JOINT - length) * t
                        for up, length in zip(ahead, L) if length < MIN_JOINT]
            else:                                               # Y-junction on a ridge: away from the short joint
                away = X[v] - X[N].mean(0)
                away = away / max(np.linalg.norm(away), 1e-9)       # for a joint of zero length
                push = [(MIN_JOINT - length) / 2 * ((X[v] - X[q]) / length if length > 1e-3 else away)
                        for q, length in zip(N, L) if length < MIN_JOINT]
            if push:
                moves[v] = np.mean(push, axis=0)
        if not moves:
            break
        for v, m in moves.items():
            x = X[v] + 0.5 * m
            _, i = surface.query(x)
            x = x - ((x - V[i]) @ normal[i]) * normal[i]
            if np.linalg.norm(x - start[v]) < MIN_JOINT and outline_distance(x[None])[0] > MIN_JOINT / 3:
                X[v] = x                                        # never far from where it was cut, never off the vault

    # 5. blocks: each loop triangulated flat between its straight edges, offset to both sides along the surface normal
    blocks = []
    for label, f in enumerate(faces):
        Q = X[f]
        M = normal[surface.query(Q)[1]]
        middle = Q.mean(0)
        n = len(Q)
        z = sum(np.cross(Q[i] - middle, Q[(i + 1) % n] - middle) for i in range(n))
        z /= np.linalg.norm(z)
        e1 = np.cross(z, [0.0, 0.0, 1.0] if abs(z[2]) < 0.9 else [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        uv = (Q - middle) @ np.array([e1, np.cross(z, e1)]).T
        tris = [t if np.cross(Q[t[1]] - Q[t[0]], Q[t[2]] - Q[t[0]]) @ z > 0 else t[::-1] for t in ear_clip(uv)]
        if not untangled(f, Q + M * thick / 2) or not untangled(f, Q - M * thick / 2):
            M = np.tile(z, (n, 1))                              # steep support tip: one normal, else the faces cross
        top, bottom = Q + M * thick / 2, Q - M * thick / 2
        sides = [[(i + 1) % n, i, i + n, (i + 1) % n + n] for i in range(n)]
        faces3 = tris + [[v + n for v in t[::-1]] for t in tris] + sides
        blocks.append((label, Mesh.from_vertices_and_faces(np.vstack([top, bottom]).tolist(), faces3), [top]))
    return blocks


def courses_from_edges(V, T, loops, edges, selected, thick=THICK):
    """Staggered voussoirs of the courses from the selected edges, the same with straight edges between junctions, and
    those relaxed toward regular polygons of one size (or None, None)."""
    phi = edge_field(V, T, loops, edges, list(selected))
    levels, _ = even_levels(V, T, phi, COURSE)
    boundary = [v for L in loops for v in L]
    pieces = []
    curved = course_voussoirs(V, T, phi, levels, COURSE, LENGTH, thick, boundary, place=staggered_cuts, collect=pieces)
    if not STRAIGHT:
        return curved, None, None
    straight = junction_blocks(pieces, V, T, loops, edges, thick)
    return curved, straight, junction_blocks(pieces, V, T, loops, edges, thick, even=True)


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
    closed = any(vs[0] == vs[-1] for vs, _ in edges)            # a vault with an opening: half an opening spirals
    cases = [(e,) for e in range(len(edges))] if ONE_EDGE and len(edges) > 2 and not closed else []
    cases += [pick(edges, c) for c in SEVERAL_EDGES.get(name, [])]
    results[name] = V, edges, [(sel, courses_from_edges(V, T, loops, edges, sel)) for sel in cases]
    print(name, f"{len(edges)} edges:", ", ".join(f"{sel} {len(tilings[0])}" for sel, tilings in results[name][2]))

# viewer: per vault a row of curved voussoirs, the selected edges in red, below it the straight-edged ones, then the
# regularized ones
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
        for kind in (0, 1, 2) if STRAIGHT else (0,):
            x = 0.0
            for sel, solids in variants:
                T = Translation.from_vector([x - V.min(0)[0], y - V.min(0)[1], 0.0])
                group = viewer.scene.add_group(name=f"{name} {sel} {('curved', 'straight', 'regular')[kind]}")
                for _, mesh, loops in solids[kind]:
                    group.add(mesh.transformed(T), facecolor=grey, show_lines=False)
                    for L in loops:
                        outline = Polyline(np.vstack([L, L[:1]]).tolist()).transformed(T)
                        group.add(outline, linecolor=black, linewidth=1.0)
                for e in sel:
                    edge = Polyline((V[edges[e][0]] + [0, 0, 0.15]).tolist()).transformed(T)
                    group.add(edge, linecolor=red, linewidth=4.0)
                x += np.ptp(V[:, 0]) + 3.0
            y -= np.ptp(V[:, 1]) + 4.0
    viewer.show()
