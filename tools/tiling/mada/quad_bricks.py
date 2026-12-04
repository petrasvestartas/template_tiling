"""Bricks matched on a quad mesh: a layer surface remeshed at half a brick cell, neighbouring quads paired into bricks
by an integer program, the cells relaxed toward their templates on the surface, and one tile laid on every cell.

The pipeline follows a colleague's Grasshopper definition (QuadriFlow remesh of a mesh grown past its border,
adjacency list, `optimal_bricks` edge matching with a stacking penalty, trim), automated end to end. The remesher is
Instant Meshes (Jakob et al. 2015, `pip install pynanoinstantmeshes`): it keeps the quad size within about 1 % and
leaves a few triangles and pentagons where it has to, which become closers. QuadriFlow (Huang et al. 2018,
`pip install pyQuadriFlow`, no macOS wheel) gives pure quads by letting their size drift by about 6 %, more than
fixed-size tiles with 6 mm joints can follow.

The tile is the MADA ribs' 140 x 65 x 20 mm. The prototype's top layer is laid in tiles of about 24 x 12 cm
(FABRICATE 2014 Fig. 6), but a flat tile that size leaves the surface of the small right shell by more than 10 mm at
42 % of its places (140 x 65: 3 %); set TILE_L, TILE_W, HALF_L and CELL together to lay another tile.
"""
import time
from types import SimpleNamespace

import numpy as np
import shapely
from scipy.cluster.vq import kmeans2
from scipy.optimize import Bounds
from scipy.optimize import LinearConstraint
from scipy.optimize import linprog
from scipy.optimize import milp
from scipy.sparse import coo_matrix
from scipy.sparse import identity
from scipy.sparse.linalg import factorized
from scipy.spatial import ConvexHull
from scipy.spatial import Delaunay
from scipy.spatial import cKDTree
from shapely import contains_xy
from shapely import make_valid
from shapely.geometry import Polygon

from cpp_ext import _mada_cpp
from masonry_tiling import shapely_to_cpp_polys

TILE_L, TILE_W, TILE_T = 0.140, 0.065, 0.020    # the tile
HALF_L = 0.5 * (TILE_L - 0.006)                 # a half bat: half a tile less half a 6 mm head joint
CELL = 0.5 * (TILE_L + 0.006)                   # half a brick cell: (140 + 6) / 2 along the course, 65 + 8 across
RANK = {"closer": 0, "half": 1, "brick": 2}     # which tile gives way when two are too close
ROCK = 0.012                                    # a brick whose flat tile leaves the surface by more is laid as two halves
LIE_TILT, LIE_LIFT = 10.0, 0.012                # a tile turned more (degrees) or lifted more (m) to rest is left out
CLOSER_WIDTH = 0.030                            # the narrowest closer cut; it is also at least a ninth of a tile
EDGE_WIDTH = 0.015                              # at the outline, where small pieces are kept: half that, a thirtieth


# ----------------------------------------------------------------------------------------------------------------------
# surface
# ----------------------------------------------------------------------------------------------------------------------

def lift(surf, P):
    """Points straight above or below P on the layer surface."""
    return np.asarray(surf.offset_point(np.ascontiguousarray(P[:, :2], dtype=np.float64)))


def normal(surf, P):
    return np.asarray(surf.offset_normal(np.ascontiguousarray(P[:, :2], dtype=np.float64)))


def project(surf, X):
    """Closest points on the layer surface: two steps along the normal, then onto it."""
    for _ in range(2):
        Q, N = lift(surf, X), normal(surf, X)
        X = X - ((X - Q) * N).sum(1)[:, None] * N
    return lift(surf, X)


def grown_mesh(region, surf, distance=0.25, spacing=0.035):
    """Triangle mesh of the region grown by `distance` in plan and lifted onto the layer surface, so the remesher makes
    whole cells across the border (they are trimmed when the tiles are cut at the outline)."""
    grown = region.buffer(distance, join_style="mitre", mitre_limit=3.0)
    x0, y0, x1, y1 = grown.bounds
    gx, gy = np.meshgrid(np.arange(x0, x1, spacing), np.arange(y0, y1, spacing * np.sqrt(3) / 2))
    gx[1::2] += 0.5 * spacing
    P = np.column_stack([gx.ravel(), gy.ravel()])
    P = P[contains_xy(grown.buffer(-0.4 * spacing), P[:, 0], P[:, 1])]
    rings = []
    for ring in [grown.exterior] + list(grown.interiors):
        n = max(int(ring.length / spacing), 8)
        rings.append(np.array([ring.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n, endpoint=False)]))
    P = np.vstack([P] + rings)
    T = Delaunay(P).simplices
    c = P[T].mean(1)
    T = T[contains_xy(grown, c[:, 0], c[:, 1])]
    V = lift(surf, P)
    n = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    T[n[:, 2] < 0] = T[n[:, 2] < 0][:, ::-1]
    return V, T


def face_count(V, T, edge):
    return int(round(0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1).sum() / edge ** 2))


def rocking(surf, c, ex, ez, length=TILE_L):
    """How far flat tiles `length` long on the frames (c, ex, ez) would rock on the layer surface: the range of the
    surface over each tile less its best plane."""
    U, V = [a.ravel() for a in np.meshgrid(np.linspace(-0.5, 0.5, 7) * length, np.linspace(-0.5, 0.5, 3) * TILE_W)]
    A = np.column_stack([np.ones(len(U)), U, V])
    residual = np.eye(len(U)) - A @ np.linalg.pinv(A)
    ey = np.cross(ez, ex)
    P = c[:, None] + U[None, :, None] * ex[:, None] + V[None, :, None] * ey[:, None]
    h = ((lift(surf, P.reshape(-1, 3)).reshape(P.shape) - P) * ez[:, None]).sum(2)
    return np.ptp(h @ residual.T, axis=1)


# ----------------------------------------------------------------------------------------------------------------------
# remeshing
# ----------------------------------------------------------------------------------------------------------------------

def instant_meshes(V, T, edge=CELL, **options):
    """Instant Meshes at `edge`: quads, and a few triangles and pentagons where the size has to stay even (`options`
    go to the remesher: `deterministic`, `smooth_iter`, `align_to_boundaries`, `extrinsic`). The pip wrapper always
    subdivides its result into pure quads; that is undone here, every face being the ring of small quads around one
    face-centre vertex."""
    import pynanoinstantmeshes

    options = {"scale": -1.0, "deterministic": True, **options}
    SV, SF = pynanoinstantmeshes.remesh(V.astype(np.float32), T.astype(np.uint32), face_count(V, T, edge), **options)
    SV, SF = np.asarray(SV, dtype=float), np.asarray(SF, dtype=int)
    n = len(SV)
    he = halfedges(SF)
    boundary = np.zeros(n, bool)
    for a, b in he:
        if (b, a) not in he:
            boundary[a] = boundary[b] = True

    # the subdivided mesh is bipartite: edge midpoints on one side, old vertices and face centres on the other
    adjacency = [[] for _ in range(n)]
    for a, b in he:
        adjacency[a].append(b)
    colour = two_colour(adjacency, range(n))
    valence = np.bincount(SF.ravel(), minlength=n)
    mid = int(np.argmin([((colour == k) & ~boundary & (valence != 4)).sum() for k in (0, 1)]))

    # old vertices and face centres are the two ends of every small quad's other diagonal
    diagonal = [[] for _ in range(n)]
    for q in SF:
        s = 0 if colour[q[0]] != mid else 1
        diagonal[q[s]].append(q[s + 2])
        diagonal[q[s + 2]].append(q[s])
    side = two_colour(diagonal, np.flatnonzero(colour != mid))
    first = {}
    for f, q in enumerate(SF):
        for v in q:
            first.setdefault(v, f)
    options = []
    for centre in (0, 1):
        polygons = []
        for c in np.flatnonzero((colour != mid) & (side == centre) & ~boundary):
            ring, f = [], first[c]
            for _ in range(12):
                q = list(SF[f])
                j = q.index(c)
                ring.append(q[(j + 2) % 4])
                f = he.get((q[(j + 1) % 4], c))
                if f is None or f == first[c]:
                    break
            if f == first[c]:
                polygons.append(ring)
        options.append(polygons)
    polygons = max(options, key=lambda p: sum(len(r) == 4 for r in p))
    used = np.unique(np.concatenate(polygons))
    remap = -np.ones(n, int)
    remap[used] = np.arange(len(used))
    QV = SV[used]
    QP = []
    for r in polygons:
        r = list(remap[r])
        P = QV[r]
        QP.append(r if np.cross(P[1] - P[0], P[-1] - P[0])[2] > 0 else r[::-1])
    return QV, QP


def quadriflow(V, T, edge=CELL, seed=0, sharp=False):
    """QuadriFlow at `edge`: pure quads, coincident vertices welded and degenerate quads dropped. `sharp` aligns the
    quads to the sharp creases; without it the quad mesh can stop short of the edge at a steep foot or a sharp valley."""
    from pyQuadriFlow.pyQuadriFlow import pyquadriflow

    result = pyquadriflow(face_count(V, T, edge), seed, V.tolist(), T.tolist(), sharp, False, False, False, False)
    QV, QF = np.array(result["vertices"], dtype=float), np.array(result["faces"], dtype=int)
    first = np.array([min(g) for g in cKDTree(QV).query_ball_point(QV, 1e-6)])
    QF = first[QF]
    QF = QF[np.array([len(set(q)) == 4 for q in QF])]
    used = np.unique(QF)
    remap = -np.ones(len(QV), int)
    remap[used] = np.arange(len(used))
    QF, QV = remap[QF], QV[used]
    if np.median(np.cross(QV[QF[:, 1]] - QV[QF[:, 0]], QV[QF[:, 3]] - QV[QF[:, 0]])[:, 2]) < 0:
        QF = QF[:, ::-1]
    return QV, [list(q) for q in QF]


def two_colour(adjacency, vertices):
    colour = -np.ones(len(adjacency), int)
    for s in vertices:
        if colour[s] >= 0:
            continue
        colour[s] = 0
        stack = [s]
        while stack:
            v = stack.pop()
            for u in adjacency[v]:
                if colour[u] < 0:
                    colour[u] = 1 - colour[v]
                    stack.append(u)
    return colour


def halfedges(QP):
    he = {}
    for f, q in enumerate(QP):
        for i in range(len(q)):
            he[(q[i], q[(i + 1) % len(q)])] = f
    return he


# ----------------------------------------------------------------------------------------------------------------------
# brick matching
# ----------------------------------------------------------------------------------------------------------------------

def brick_matching(QV, QP, weight, course=None, align=0.5, stack=1.0, window=300, passes=2, time_limit=20.0):
    """Quads paired into bricks, the colleague's `optimal_bricks` on the whole layer: maximise sum w_e x_e minus
    `stack` times the regular vertices where the bricks on either side have their head joints in line, every quad in
    at most one brick. w_e is the mean weight of the two quads, raised by `align` where the brick runs along `course`.
    One integer program (HiGHS) per window of about `window` quads, everything outside held, windows redrawn every
    pass. Returns the paired quads and the number of stacked vertices."""
    t0 = time.time()
    he = halfedges(QP)
    quad = np.array([len(q) == 4 for q in QP]) & (weight > 0)
    keys = sorted({(min(f, g), max(f, g)) for (a, b), f in he.items() for g in [he.get((b, a))]
                   if g is not None and quad[f] and quad[g]})
    index = {e: k for k, e in enumerate(keys)}
    E = np.array(keys)
    C = np.array([QV[q].mean(0) for q in QP])
    w = 0.5 * (weight[E[:, 0]] + weight[E[:, 1]])
    if course is not None:
        d = C[E[:, 1]] - C[E[:, 0]]
        d /= np.linalg.norm(d, axis=1, keepdims=True)
        a = 0.5 * (np.abs((d * course[E[:, 0]]).sum(1)) + np.abs((d * course[E[:, 1]]).sum(1)))
        w = w * (1.0 + align * (2.0 * a - 1.0))
    face_edges = [[] for _ in range(len(QP))]
    for k, (f, g) in enumerate(keys):
        face_edges[f].append(k)
        face_edges[g].append(k)

    # stacked pairs: the two bricks across a vertex where four quads meet, both lying the same way
    first = {}
    for f, q in enumerate(QP):
        for v in q:
            first.setdefault(v, f)
    stacked_pairs = []
    for v, f0 in first.items():
        ring, f = [f0], f0
        while len(QP[f]) == 4 and len(ring) <= 4:
            q = QP[f]
            f = he.get((q[(q.index(v) + 1) % 4], v))
            if f is None or f == f0:
                break
            ring.append(f)
        if f != f0 or len(ring) != 4 or any(len(QP[g]) != 4 for g in ring):
            continue
        a_, b_, c_, d_ = ring
        for p, q in (((a_, b_), (c_, d_)), ((b_, c_), (d_, a_))):
            p, q = (min(p), max(p)), (min(q), max(q))
            if p in index and q in index:
                stacked_pairs.append((index[p], index[q]))
    SP = np.array(stacked_pairs, dtype=int).reshape(-1, 2)
    stacks_of = [[] for _ in range(len(keys))]
    for s, (p, q) in enumerate(SP):
        stacks_of[p].append(s)
        stacks_of[q].append(s)

    x = np.zeros(len(keys), bool)
    active = np.flatnonzero(quad)
    n_windows = max(1, int(round(len(active) / window)))
    for it in range(passes):
        _, label = kmeans2(C[active, :2], n_windows, seed=it + 1, minit="++")
        for lab in range(n_windows):
            inside = np.zeros(len(QP), bool)
            inside[active[label == lab]] = True
            free = np.flatnonzero(inside[E[:, 0]] & inside[E[:, 1]])
            held = x.copy()
            held[free] = False
            taken = np.zeros(len(QP), bool)
            taken[E[held].ravel()] = True
            free = free[~taken[E[free, 0]] & ~taken[E[free, 1]]]
            if len(free) == 0:
                continue
            column = -np.ones(len(keys), int)
            column[free] = np.arange(len(free))
            cost = -w[free].copy()
            rows, cols, vals, r = [], [], [], 0
            for f in np.flatnonzero(inside & ~taken):
                ks = [column[k] for k in face_edges[f] if column[k] >= 0]
                if len(ks) > 1:
                    rows += [r] * len(ks)
                    cols += ks
                    vals += [1.0] * len(ks)
                    r += 1
            n_stack = 0
            for k in free:
                for s in stacks_of[k]:
                    other = SP[s, 1] if SP[s, 0] == k else SP[s, 0]
                    if column[other] < 0 and held[other]:
                        cost[column[k]] += stack
                    elif column[other] >= 0 and k < other:
                        rows += [r, r, r]
                        cols += [column[k], column[other], len(free) + n_stack]
                        vals += [1.0, 1.0, -1.0]
                        r += 1
                        n_stack += 1
            if r == 0:
                continue
            A = coo_matrix((vals, (rows, cols)), shape=(r, len(free) + n_stack)).tocsr()
            result = milp(np.concatenate([cost, np.full(n_stack, stack)]),
                          integrality=np.concatenate([np.ones(len(free)), np.zeros(n_stack)]),
                          bounds=Bounds(0, 1), constraints=LinearConstraint(A, -np.inf, np.ones(r)),
                          options=dict(time_limit=time_limit, disp=False, mip_rel_gap=1e-4))
            if result.x is None:
                continue
            trial = held.copy()
            trial[free] = np.round(result.x[:len(free)]).astype(bool)
            score_trial = w[trial].sum() - stack * (trial[SP[:, 0]] & trial[SP[:, 1]]).sum()
            score_x = w[x].sum() - stack * (x[SP[:, 0]] & x[SP[:, 1]]).sum()
            if score_trial >= score_x - 1e-9:
                x = trial
    stacked = int((x[SP[:, 0]] & x[SP[:, 1]]).sum())
    print("   brick matching: %d windows x %d passes, %.0f s" % (n_windows, passes, time.time() - t0))
    return E[x], stacked


def cells(QV, QP, pairs, weight, course):
    """Every cell with its template, sizes including the joints: bricks (two quads, 6 vertices, the shared edge
    first), halves (an unpaired quad, edge 0-1 along the course) and closers (a triangle or pentagon)."""
    he = halfedges(QP)
    bricks = []
    for f, g in pairs:
        q = QP[f]
        for i in range(4):
            u, v = q[i], q[(i + 1) % 4]
            if he.get((v, u)) == g:
                break
        p = QP[g]
        j = p.index(v)
        bricks.append([u, v, q[(i + 2) % 4], q[(i + 3) % 4], p[(j + 2) % 4], p[(j + 3) % 4]])
    paired = np.zeros(len(QP), bool)
    paired[np.asarray(pairs, dtype=int).ravel()] = True
    groups = [("brick", np.array(bricks, dtype=int).reshape(-1, 6),
               CELL * np.array([[0, -0.5], [0, 0.5], [-1, 0.5], [-1, -0.5], [1, -0.5], [1, 0.5]]))]
    halves = []
    for f in np.flatnonzero((weight > 0) & ~paired):
        q = QP[f]
        if len(q) != 4:
            continue
        P = QV[q]
        e0, e1 = P[1] - P[0] + P[2] - P[3], P[2] - P[1] + P[3] - P[0]
        if course is not None and abs(e1 @ course[f]) / np.linalg.norm(e1) > abs(e0 @ course[f]) / np.linalg.norm(e0):
            q = q[1:] + q[:1]
        halves.append(q)
    groups.append(("half", np.array(halves, dtype=int).reshape(-1, 4), 0.5 * CELL * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])))
    for k in sorted({len(q) for q in QP} - {4}):
        polygons = [q for f, q in enumerate(QP) if len(q) == k and weight[f] > 0]
        a = 2 * np.pi * np.arange(k) / k
        groups.append(("closer", np.array(polygons, dtype=int).reshape(-1, k),
                       CELL / (2 * np.sin(np.pi / k)) * np.column_stack([np.cos(a), np.sin(a)])))
    return [g for g in groups if len(g[1])]


# ----------------------------------------------------------------------------------------------------------------------
# relaxation
# ----------------------------------------------------------------------------------------------------------------------

def best_frames(X, template):
    """Best-fit 3 x 2 orthonormal frame of every cell (rows of X) onto its centred template."""
    Xc = X - X.mean(1, keepdims=True)
    U, _, Vt = np.linalg.svd(np.einsum("nki,kj->nij", Xc, template - template.mean(0)), full_matrices=False)
    return U @ Vt


def relax(QV, groups, surf, iters=300, anchor=0.005):
    """Projective-dynamics shape matching of every cell to its template, the vertices held on the surface and weakly
    where the remesher put them, so the mesh does not drift."""
    n = len(QV)
    rows, cols, vals = [], [], []
    for _, cl, _ in groups:
        k = cl.shape[1]
        for a in range(k):
            for b in range(k):
                rows.append(cl[:, a])
                cols.append(cl[:, b])
                vals.append(np.full(len(cl), (1.0 if a == b else 0.0) - 1.0 / k))
    K = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsc()
    solve = factorized((K + anchor * identity(n)).tocsc())
    X0 = project(surf, QV.copy())
    X = X0.copy()
    for _ in range(iters):
        rhs = anchor * X0
        for _, cl, template in groups:
            R = best_frames(X[cl], template)
            np.add.at(rhs, cl.ravel(), np.einsum("nij,kj->nki", R, template - template.mean(0)).reshape(-1, 3))
        X = project(surf, np.column_stack([solve(rhs[:, i]) for i in range(3)]))
    return X


def settle(c, ex, ez, shapes, surf, hold, fixed=None, gap=0.005, reach=0.025, iters=600, anchor=0.01):
    """Rigid tiles settled on the surface into even joints, as a mason closes them up: of two tiles side by side (their
    sides facing over more than 20 mm) a joint wider than `gap` + 1 mm closes to `gap` + 0.5 mm if it is under `reach`,
    and their sides turn parallel (modulo a right angle, when less than 12 degrees apart); a joint narrower than `gap`
    plus what the tilt between the two takes at their faces opens (a separating-axis test on every neighbouring pair in
    the plane between the two). Moves and turns are averaged per tile, every tile is held weakly at its cell, the tiles
    in `hold` (cut at the outline) are only pushed, those in `fixed` (laid by hand, as the rings of a foot) not even
    that: their neighbours give way. The last quarter of the iterations only push."""
    n = len(c)
    fixed = np.zeros(n, bool) if fixed is None else np.asarray(fixed, bool)
    hold = np.asarray(hold, bool) | fixed
    k = max(len(s) for s in shapes)
    S = np.array([np.vstack([s, np.repeat(s[-1:], k - len(s), 0)]) for s in shapes])
    valid = np.array([[i < len(s) for i in range(k)] for s in shapes])
    radius = np.linalg.norm(S, axis=2).max(1)
    c0 = c.copy()
    pull_until = int(0.75 * iters)

    def neighbours(c):
        P = cKDTree(c).query_pairs(2 * radius.max() + reach, output_type="ndarray")
        return P[np.linalg.norm(c[P[:, 0]] - c[P[:, 1]], axis=1) < radius[P[:, 0]] + radius[P[:, 1]] + reach]

    for it in range(iters):
        if it % 25 == 0:
            pairs = neighbours(c)
        I, J = pairs[:, 0], pairs[:, 1]
        rng = np.arange(len(I))
        ey = np.cross(ez, ex)
        nrm = ez[I] + ez[J]
        nrm /= np.linalg.norm(nrm, axis=1, keepdims=True)
        e1 = ex[I] - (ex[I] * nrm).sum(1)[:, None] * nrm
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(nrm, e1)
        o = 0.5 * (c[I] + c[J])
        outlines, axes = [], []
        for t in (I, J):
            P = c[t][:, None] + S[t][:, :, :1] * ex[t][:, None] + S[t][:, :, 1:] * ey[t][:, None] - o[:, None]
            P = np.stack([(P * e1[:, None]).sum(2), (P * e2[:, None]).sum(2)], 2)
            d = np.roll(P, -1, 1) - P
            ax = np.stack([d[:, :, 1], -d[:, :, 0]], 2)
            length = np.linalg.norm(ax, axis=2, keepdims=True)
            outlines.append(P)
            axes.append(np.where(length > 1e-9, ax / np.maximum(length, 1e-12), 0.0))
        A, B = outlines
        AX = np.concatenate(axes, 1)
        pa = np.einsum("pkd,pad->pak", A, AX)
        pb = np.einsum("pkd,pad->pak", B, AX)
        va, vb = valid[I][:, None, :], valid[J][:, None, :]
        sep_ab = np.where(vb, pb, 1e3).min(2) - np.where(va, pa, -1e3).max(2)
        sep_ba = np.where(va, pa, 1e3).min(2) - np.where(vb, pb, -1e3).max(2)
        sep = np.where(np.linalg.norm(AX, axis=2) > 0, np.maximum(sep_ab, sep_ba), -1e3)
        best = sep.argmax(1)
        s = sep[rng, best]
        axis = AX[rng, best]
        direction = axis * np.where(sep_ab[rng, best] >= sep_ba[rng, best], 1.0, -1.0)[:, None]

        # side by side: the two outlines overlap along the side the joint runs on
        side = np.stack([-axis[:, 1], axis[:, 0]], 1)
        ta, tb = (A * side[:, None]).sum(2), (B * side[:, None]).sum(2)
        overlap = np.minimum(np.where(valid[I], ta, -1e3).max(1), np.where(valid[J], tb, -1e3).max(1)) \
            - np.maximum(np.where(valid[I], ta, 1e3).min(1), np.where(valid[J], tb, 1e3).min(1))
        facing = overlap > 0.020

        tilt = np.sqrt(np.clip(0.5 * (1.0 - (ez[I] * ez[J]).sum(1)), 0.0, 1.0))
        need = gap + TILE_T * tilt
        push = np.maximum(need - s, 0.0)
        pull = np.where(facing & (s > need + 0.001) & (s < reach) & (it < pull_until), s - need - 0.0005, 0.0)
        if push.max() < 1e-5 and (it >= pull_until or pull.max() < 1e-4):
            break

        # the move of each side: a push shared (taken by the other side against a fixed tile), a pull taken by the
        # side that is not held
        push_i = np.where(fixed[I] & ~fixed[J], 0.0, np.where(fixed[J] & ~fixed[I], 1.0, 0.5))
        push_j = np.where(fixed[J] & ~fixed[I], 0.0, np.where(fixed[I] & ~fixed[J], 1.0, 0.5))
        share_i = np.where(hold[I], 0.0, np.where(hold[J], 1.0, 0.5))
        share_j = np.where(hold[J], 0.0, np.where(hold[I], 1.0, 0.5))
        d3 = direction[:, :1] * e1 + direction[:, 1:] * e2
        move = np.zeros_like(c)
        np.add.at(move, J, d3 * (push_j * push - share_j * pull)[:, None])
        np.add.at(move, I, -d3 * (push_i * push - share_i * pull)[:, None])
        acting = (push > 0) | (pull > 0)
        count = np.bincount(np.concatenate([I[acting], J[acting]]), minlength=n)

        # the turn of each side: half the angle between the two, modulo a right angle, toward the other
        theta = np.arctan2((ex[J] * e2).sum(1), (ex[J] * e1).sum(1))
        delta = np.mod(theta + 0.25 * np.pi, 0.5 * np.pi) - 0.25 * np.pi
        aligning = facing & (np.abs(delta) < np.radians(12.0)) & (s < reach) & (it < pull_until)
        turn = np.zeros(n)
        np.add.at(turn, I, np.where(aligning & ~hold[I], 0.5 * delta, 0.0))
        np.add.at(turn, J, np.where(aligning & ~hold[J], -0.5 * delta, 0.0))
        turns = np.bincount(np.concatenate([I[aligning], J[aligning]]), minlength=n)

        c = project(surf, c + move / np.maximum(count, 1)[:, None] - anchor * (c - c0))
        ez = normal(surf, c)
        a = 0.5 * turn / np.maximum(turns, 1)
        ey = np.cross(ez, ex)
        ex = np.cos(a)[:, None] * ex + np.sin(a)[:, None] * ey
        ex = ex - (ex * ez).sum(1)[:, None] * ez
        ex /= np.linalg.norm(ex, axis=1, keepdims=True)
    return c, ex, ez


# ----------------------------------------------------------------------------------------------------------------------
# feet
# ----------------------------------------------------------------------------------------------------------------------

def foot_rings(X, groups, surf, region, foot, rings=9, seams=None, gap=0.005, sink=0.012, stagger=0.035, drop=0.5):
    """The cells round a foot standing in an opening, where the layer surface runs down into the floor as a cone too
    tight for the quad mesh, replaced by `rings` courses laid level round it, as a mason lays the foot of a column.
    Each ring runs a whole number of cells up the cone from the floor (measured on rays from the foot in plan), the
    first sunk `sink` into the floor, which cuts it flat. A ring is split where it leaves the region (the outline, a
    slit) and laid from the end at the `seams` (plan geometry, such as the slits) in whole tiles, each the chord of the
    ring, with a half where a whole one would rock (ROCK) or bring its head joint within `stagger` (or a third of the
    piece below) of one in the ring below; the last runs past the outline, where the tile is cut. The next ring stands
    as far up as the ends of the chords rise. The cells of the mesh with more than `drop` of their area in the ring
    zone are dropped. Returns the points and groups with the rings' cells, and the ring zone (for lay_tiles' `held`)."""
    # the foot on the floor: the middle of the layer surface under the floor round `foot`
    g = np.arange(-0.25, 0.25, 0.004)
    gx, gy = np.meshgrid(foot[0] + g, foot[1] + g)
    P = np.column_stack([gx.ravel(), gy.ravel()])
    centre = P[lift(surf, P)[:, 2] < 0.0].mean(0)

    # rays in plan from the foot every quarter degree, lifted onto the surface and measured in 3D from the floor up
    n = 1440
    phi = 2.0 * np.pi * np.arange(n) / n
    s = np.arange(0.0, 0.9, 0.002)
    D = np.column_stack([np.cos(phi), np.sin(phi)])
    rays = lift(surf, (centre + s[None, :, None] * D[:, None, :]).reshape(-1, 2)).reshape(n, len(s), 3)
    step = np.linalg.norm(np.diff(rays, axis=1), axis=2)
    arc = np.concatenate([np.zeros((n, 1)), np.cumsum(step, 1)], 1)
    rows = np.arange(n)
    k = np.argmax(rays[:, :, 2] >= 0.0, axis=1)
    z0, z1 = rays[rows, k - 1, 2], rays[rows, k, 2]
    arc -= (arc[rows, k - 1] + z0 / (z0 - z1) * step[rows, k - 1])[:, None]

    def ring_at(a):
        """The level ring `a` up the cone from the floor, a point on every ray."""
        j = np.clip(np.argmax(arc >= a, axis=1), 1, len(s) - 1)
        w = ((a - arc[rows, j - 1]) / (arc[rows, j] - arc[rows, j - 1]))[:, None]
        return lift(surf, (1.0 - w) * rays[rows, j - 1, :2] + w * rays[rows, j, :2])

    # the rings: every arc of a ring inside the region laid piece by piece from its start, each piece the chord of the
    # ring, head joints a joint plus what the turn between two pieces takes at their faces, kept off those below
    brick = CELL * np.array([[0, -0.5], [0, 0.5], [-1, 0.5], [-1, -0.5], [1, -0.5], [1, 0.5]])
    half = 0.5 * CELL * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    points, ring_cells = [], {"brick": [], "half": []}
    below = np.zeros(0)
    a = 0.5 * CELL - sink
    for _ in range(rings):
        R = ring_at(a)
        inside = contains_xy(region, R[:, 0], R[:, 1])
        if inside.all():
            arcs = [(0, n)]
        else:
            first = np.flatnonzero(inside & ~np.roll(inside, 1))
            last = np.sort(np.flatnonzero(inside & ~np.roll(inside, -1)))
            arcs = []
            for b in first:
                e = last[np.searchsorted(last, b) % len(last)]
                arcs.append((b, (e - b) % n + 1))
        joints, rise = [], 0.0
        for b, count in arcs:
            if count < 4:
                continue
            spacing = np.linalg.norm(np.diff(R, axis=0), axis=1).mean()
            ext = int(np.ceil(0.16 / spacing))
            u = np.arange(b - ext, b + count + ext)
            Q = R[u % n]
            t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
            ends = (t[ext], t[ext + count - 1])

            def at(p):
                return np.array([np.interp(p, t, Q[:, i]) for i in range(3)])

            forward = seams is None or seams.distance(shapely.Point(Q[ext, :2])) <= \
                seams.distance(shapely.Point(Q[ext + count - 1, :2]))
            sign = 1.0 if forward else -1.0
            pos = (ends[0] if forward else ends[1]) + 0.001 * sign
            stop = ends[1] if forward else ends[0]
            low = below + n * np.round((0.5 * (u[0] + u[-1]) - below) / n)
            t_low = np.interp(low, u, t, left=np.nan, right=np.nan)
            t_low = t_low[np.isfinite(t_low)]
            req = min(stagger, 0.35 * float(np.median(np.diff(np.sort(t_low))))) if len(t_low) > 2 else stagger
            last_n = None
            while sign * (stop - pos) > 0.020:
                options = []
                for kind, length in (("brick", TILE_L), ("half", HALF_L)):
                    end = pos + sign * length
                    for _ in range(4):
                        end += sign * (length - np.linalg.norm(at(end) - at(pos)))
                    c = lift(surf, at(0.5 * (pos + end))[None])[0]
                    ez = normal(surf, c[None])[0]
                    ex = sign * (at(end) - at(pos))
                    ex -= (ex @ ez) * ez
                    ex /= np.linalg.norm(ex)
                    if kind == "brick" and rocking(surf, c[None], ex[None], ez[None])[0] > ROCK:
                        continue
                    off = np.abs(t_low - (end + 0.5 * sign * gap)).min() if len(t_low) else 1.0
                    options.append((kind, end, c, ex, ez, off))
                choice = options[0]
                if choice[0] == "brick" and choice[5] < req and options[1][5] > choice[5]:
                    choice = options[1]
                kind, end, c, ex, ez, off = choice
                ey = np.cross(ez, ex)
                template = brick if kind == "brick" else half
                ring_cells[kind].append(np.arange(len(template)) + len(X) + sum(len(p) for p in points))
                points.append(project(surf, c + template[:, :1] * ex + template[:, 1:] * ey))
                rise = max(rise, abs((at(pos) - c) @ ey), abs((at(end) - c) @ ey))
                tilt = 0.0 if last_n is None else np.sqrt(max(0.0, 0.5 * (1.0 - last_n @ ez)))
                joint = gap + 0.0005 + TILE_T * tilt
                joints.append(np.interp(end + 0.5 * sign * joint, t, u) % n)
                pos = end + sign * joint
                last_n = ez
        below = np.array(joints)
        a += CELL + rise

    # the ring zone, up to a joint past the last ring, and the cells of the mesh more than half in it dropped
    zone = Polygon(ring_at(a - CELL + 0.5 * TILE_W + gap)[:, :2]).buffer(0)
    kept = []
    for kind, cl, template in groups:
        outlines = make_valid([Polygon(X[c][[3, 0, 4, 5, 1, 2]][:, :2] if kind == "brick" else X[c][:, :2])
                               for c in cl])
        inside = shapely.area(shapely.intersection(outlines, zone)) / np.maximum(shapely.area(outlines), 1e-12)
        kept.append((kind, cl[inside <= drop], template))
    for kind, template in (("brick", brick), ("half", half)):
        kept.append((kind, np.array(ring_cells[kind], dtype=int).reshape(-1, len(template)), template))
    return np.vstack([X] + points), [g for g in kept if len(g[1])], zone


# ----------------------------------------------------------------------------------------------------------------------
# tiles
# ----------------------------------------------------------------------------------------------------------------------

def tile_from_parts(tile, parts):
    """A tile rebuilt from convex parts (after a fit cut), with its frame and flags."""
    made = _mada_cpp.TileCpp()
    V, faces, offset = np.vstack(parts), [], 0
    for p in parts:
        m = p.mean(0)
        for f in ConvexHull(p).simplices:
            nf = np.cross(p[f[1]] - p[f[0]], p[f[2]] - p[f[0]])
            faces.append([int(v + offset) for v in (f if nf @ (p[f[0]] - m) > 0 else f[::-1])])
        offset += len(p)
    made.verts, made.faces, made.parts = V, faces, [np.asarray(p) for p in parts]
    made.center = V.mean(0)
    made.radius = float(np.linalg.norm(V - V.mean(0), axis=1).max())
    made.c, made.ex, made.ey, made.ez = np.asarray(tile.c), np.asarray(tile.ex), np.asarray(tile.ey), np.asarray(tile.ez)
    made.is_cut, made.outline_cut, made.floor_cut = True, bool(tile.outline_cut), bool(tile.floor_cut)
    made.layer, made.group = int(tile.layer), str(tile.group)
    return made


def fit_cut(tile, obstacle, gap, bevel=False):
    """The tile cut by the plane that keeps it `gap` off the obstacle and removes the least: the obstacle's and the
    tile's own side directions in the tile's plane and the line between their centres, and with `bevel` (an obstacle
    in the layer below) the obstacle's normal and that line in 3D. None if nothing keeps a quarter of it."""
    ez = np.asarray(tile.ez)
    O = np.asarray(obstacle.verts)
    away = np.asarray(tile.center) - np.asarray(obstacle.center)
    parts = [np.asarray(p) for p in tile.parts]
    full = sum(ConvexHull(p).volume for p in parts)
    best, best_volume = None, 0.25 * full
    candidates = [np.asarray(a) - (np.asarray(a) @ ez) * ez for a in (obstacle.ex, obstacle.ey, tile.ex, tile.ey, away)]
    if bevel:
        candidates += [np.asarray(obstacle.ez), away]
    for a in candidates:
        if np.linalg.norm(a) < 1e-9:
            continue
        n = a / np.linalg.norm(a)
        n = n if n @ away > 0 else -n
        h = (O @ n).max() + gap
        kept, volume = [], 0.0
        for P in parts:
            s = P @ n - h
            if (s <= 1e-9).all():
                continue
            if (s < 0).any():
                edges = {tuple(sorted(e)) for f in ConvexHull(P).simplices for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}
                cross = [P[i] + s[i] / (s[i] - s[j]) * (P[j] - P[i]) for i, j in edges if s[i] * s[j] < 0]
                P = np.vstack([P[s >= 0]] + cross)
            try:
                hull = ConvexHull(P)
            except Exception:
                continue
            kept.append(P[hull.vertices])
            volume += hull.volume
        if kept and volume > best_volume:
            best, best_volume = kept, volume
    return None if best is None else tile_from_parts(tile, best)


def lay_tiles(X, groups, region, surf, lower, gap=0.005, iters=400, held=None):
    """One tile per cell touching the region: a brick that would rock on its bed laid as two halves; bricks and halves
    on their cell's best-fit frame, settled into even joints of `gap` with the tiles beside them turned parallel (those
    whose middle is in `held`, a plan region such as foot_rings' zone, kept where they are); closers cut to their cell
    less every neighbour and a joint; the pieces of a tile cut in two by a slit in the region (a valley crease) each
    laid on its own side; every tile turned onto the plane that rests on its bed, seated 5.5 mm above the layer below
    and cut exactly at the outline and the floor where it ends up; a tile that cannot lie left out; cut back in 3D where
    still tighter than step 4 accepts (1.4 mm whole, 3.4 mm cut), any clash left (under 1 mm) cut back or dropped, the
    pockets left closed by closers cut square to their face where a piece worth cutting fits (at the outline down to a
    thirtieth of a tile, EDGE_WIDTH wide) and left to the mortar where none does, and closers that cannot lie in their
    pocket left out. Sizes follow CELL, TILE_L, TILE_W, HALF_L. Returns the tiles and their kinds."""
    # rocking bricks: a brick whose flat tile would leave the layer surface by more than ROCK (the range of the surface
    # over the tile less its best plane) is laid as two half bats on its own two quads, as a mason cuts a tile in two
    # where it rocks on its bed
    split, laid = [], []
    for kind, cl, template in groups:
        if kind == "brick":
            R = best_frames(X[cl], template)
            c = lift(surf, X[cl].mean(1))
            ez = normal(surf, c)
            ex = R[:, :, 0] - (R[:, :, 0] * ez).sum(1)[:, None] * ez
            ex /= np.linalg.norm(ex, axis=1)[:, None]
            rocks = rocking(surf, c, ex, ez) > ROCK
            split += [q for u, v, a, b, c_, d in cl[rocks] for q in ([b, u, v, a], [u, c_, d, v])]
            cl = cl[~rocks]
        laid.append((kind, cl, template))
    if split:
        half = 0.5 * CELL * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        halves = [k for k, g in enumerate(laid) if g[0] == "half"]
        if halves:
            kind, cl, template = laid[halves[0]]
            laid[halves[0]] = (kind, np.vstack([cl, np.array(split, dtype=int)]), template)
        else:
            laid.append(("half", np.array(split, dtype=int), half))
    groups = [g for g in laid if len(g[1])]

    kinds, cs, exs, ezs, shapes, edge, fixed = [], [], [], [], [], [], []
    for kind, cl, template in groups:
        R = best_frames(X[cl], template)
        centres = lift(surf, X[cl].mean(1))
        normals = normal(surf, centres)
        outline = [Polygon(X[c][[3, 0, 4, 5, 1, 2]][:, :2] if kind == "brick" else X[c][:, :2]) for c in cl]
        keep = shapely.intersects(outline, region)
        inside = shapely.within(outline, region)
        for i in np.flatnonzero(keep):
            c, ez = centres[i], normals[i]
            ex = R[i][:, 0] - (R[i][:, 0] @ ez) * ez
            ex /= np.linalg.norm(ex)
            ey = np.cross(ez, ex)
            if kind == "closer":
                shape = np.column_stack([(X[cl[i]] - c) @ ex, (X[cl[i]] - c) @ ey])
            else:
                L = TILE_L if kind == "brick" else HALF_L
                shape = 0.5 * np.array([[-L, -TILE_W], [L, -TILE_W], [L, TILE_W], [-L, TILE_W]])
            kinds.append(kind)
            cs.append(c)
            exs.append(ex)
            ezs.append(ez)
            shapes.append(shape)
            edge.append(not inside[i])
            fixed.append(held is not None and bool(contains_xy(held, c[0], c[1])))
    cs, exs, ezs, kinds = np.array(cs), np.array(exs), np.array(ezs), np.array(kinds)
    edge, fixed = np.array(edge), np.array(fixed)

    # bricks and halves settled into even joints, side by side ones turned parallel; those cut at the outline only pushed
    m = np.flatnonzero(kinds != "closer")
    cs[m], exs[m], ezs[m] = settle(cs[m], exs[m], ezs[m], [shapes[i] for i in m], surf, edge[m], fixed[m], gap=gap,
                                   iters=iters)

    # closers: their cell less every neighbouring tile grown by a joint, in the closer's own plane
    tree = cKDTree(cs)
    for i in np.flatnonzero(kinds == "closer"):
        c, ex, ez = cs[i], exs[i], ezs[i]
        ey = np.cross(ez, ex)
        piece = make_valid(Polygon(shapes[i]))
        for j in tree.query_ball_point(c, TILE_L + 1.5 * CELL):
            if kinds[j] == "closer":
                continue
            P = cs[j] + shapes[j][:, :1] * exs[j] + shapes[j][:, 1:] * np.cross(ezs[j], exs[j])
            tilt = np.sqrt(max(0.0, 0.5 * (1.0 - float(ez @ ezs[j]))))
            neighbour = make_valid(Polygon(np.column_stack([(P - c) @ ex, (P - c) @ ey])))
            piece = piece.difference(neighbour.buffer(gap + TILE_T * tilt + 0.0005, join_style="mitre"))
        if piece.geom_type != "Polygon":
            polygons = [g for g in shapely.get_parts(shapely.get_parts(piece)) if g.geom_type == "Polygon"]
            piece = max(polygons, key=lambda g: g.area, default=Polygon())
        shapes[i] = np.array(piece.exterior.coords)[:-1] if piece.area > 5e-4 else None

    # tiles cut exactly at the outline: bricks and halves by the tiling domain, closers by their own piece in plan;
    # each keeps its blank (cut polygons, length, width, smallest piece kept) to be cut again when it is seated
    domain = shapely_to_cpp_polys(region)

    def plan_blank(plan, xy):
        """A blank cut to a plan polygon, a square around the plan point xy that covers it."""
        size = 2.0 * np.linalg.norm(np.array(plan.convex_hull.exterior.coords) - xy, axis=1).max() + 0.05
        return shapely_to_cpp_polys(plan), size, size, 0.0

    tiles, tile_kinds, blanks = [], [], []
    for kind, c, ex, ez, shape in zip(kinds, cs, exs, ezs, shapes):
        if shape is None:
            continue
        ey = np.cross(ez, ex)
        if kind == "closer":
            plan = make_valid(Polygon((c + shape[:, :1] * ex + shape[:, 1:] * ey)[:, :2])).intersection(region)
            if plan.area < 5e-5:
                continue
            blank = plan_blank(plan, c[:2])
        else:
            blank = (domain, TILE_L if kind == "brick" else HALF_L, TILE_W, 0.0018)
        made = _mada_cpp.make_tile_cpp(c, ex, ey, ez, blank[0], blank[1], blank[2], TILE_T, blank[3], True)
        for tile in made:
            tile_blank = blank
            if len(made) > 1:
                # a tile cut in two by a crease slit: each piece laid on the tangent plane of its own side, cut to
                # its own plan
                plan = shapely.union_all([Polygon(np.asarray(p)[:, :2]).convex_hull for p in tile.parts])
                xy = np.array(plan.centroid.coords[0] if plan.contains(plan.centroid) else plan.representative_point().coords[0])
                pc, pz = lift(surf, xy[None])[0], normal(surf, xy[None])[0]
                px = ex - (ex @ pz) * pz
                px /= np.linalg.norm(px)
                tile_blank = plan_blank(plan, xy)
                pieces = _mada_cpp.make_tile_cpp(pc, px, np.cross(pz, px), pz, tile_blank[0], tile_blank[1], tile_blank[2],
                                                 TILE_T, tile_blank[3], True)
                if not pieces:
                    continue
                tile = max(pieces, key=lambda p: len(p.verts))
            tile.layer, tile.group = 3, kind
            tiles.append(tile)
            tile_kinds.append(kind)
            blanks.append(tile_blank)

    # rest: every tile turned and moved along its normal onto the plane that rests on the layer surface over its
    # footprint with the least lift at its middle (a linear program in the lift and two tilts of at most 17 degrees),
    # so a tile in a valley lies on its own side instead of bridging it on the tangent plane at its centre
    def rest_on_bed(tile, blank):
        c, ex, ey, ez = (np.asarray(a) for a in (tile.c, tile.ex, tile.ey, tile.ez))
        foot = shapely.union_all([Polygon(np.column_stack([(np.asarray(p) - c) @ ex, (np.asarray(p) - c) @ ey])).convex_hull
                                  for p in tile.parts])
        u0, v0, u1, v1 = foot.bounds
        gu, gv = np.meshgrid(np.arange(u0 + 0.008, u1, 0.02), np.arange(v0 + 0.008, v1, 0.02))
        uv = np.column_stack([gu.ravel(), gv.ravel()])
        corners = np.array(foot.exterior.coords)[:-1] if foot.geom_type == "Polygon" else np.zeros((0, 2))
        uv = np.vstack([uv[contains_xy(foot, uv[:, 0], uv[:, 1])], corners])
        if len(uv) < 4:
            return tile
        o = uv.mean(0)
        P = c + uv[:, :1] * ex + uv[:, 1:] * ey
        h = (lift(surf, P) - P) @ ez
        uv = uv - o
        plane = linprog([1.0, 0.0, 0.0], A_ub=-np.column_stack([np.ones(len(uv)), uv]), b_ub=-h,
                        bounds=[(None, None), (-0.3, 0.3), (-0.3, 0.3)], method="highs")
        if not plane.success:
            return tile
        t, a, b = plane.x
        if abs(t - a * o[0] - b * o[1]) < 2e-4 and abs(a) < 2e-3 and abs(b) < 2e-3:
            return tile
        n = ez - a * ex - b * ey
        n /= np.linalg.norm(n)
        nx = ex - (ex @ n) * n
        nx /= np.linalg.norm(nx)
        target = c + (t - a * o[0] - b * o[1]) * ez
        pieces = _mada_cpp.make_tile_cpp(target, nx, np.cross(n, nx), n, blank[0], blank[1], blank[2], TILE_T, blank[3], True)
        if not pieces:
            return tile
        rested = min(pieces, key=lambda p: np.linalg.norm(np.asarray(p.center) - np.asarray(tile.center)))
        rested.layer, rested.group = tile.layer, tile.group
        return rested

    laid_ez = [np.asarray(t.ez) for t in tiles]
    tiles = [rest_on_bed(tile, blank) for tile, blank in zip(tiles, blanks)]

    # bed: a tile closer than 5.5 mm to the layer below is lifted along its normal and cut again from its blank at the
    # new place, so a tile lifted on a steep wall stays exactly inside the outline and its foot stays on the floor
    lower_tree = cKDTree(np.array([t.center for t in lower]))

    def seat(tile, blank):
        for _ in range(8):
            near = lower_tree.query_ball_point(tile.center, tile.radius + 0.12)
            d = min([_mada_cpp.tile_distance_3d(tile, lower[j]) for j in near] or [1.0])
            if d >= 0.0055:
                break
            dz = np.asarray(tile.ez) * (0.006 - d)
            pieces = _mada_cpp.make_tile_cpp(np.asarray(tile.c) + dz, np.asarray(tile.ex), np.asarray(tile.ey),
                                             np.asarray(tile.ez), blank[0], blank[1], blank[2], TILE_T, blank[3], True)
            if not pieces:
                return None
            target = np.asarray(tile.center) + dz
            lifted = min(pieces, key=lambda p: np.linalg.norm(np.asarray(p.center) - target))
            lifted.layer, lifted.group = tile.layer, tile.group
            tile = lifted
        return tile

    seated = [seat(tile, blank) for tile, blank in zip(tiles, blanks)]

    # tiles that cannot lie: a tile turned more than LIE_TILT to rest on its bed, or whose middle ends up more than
    # LIE_LIFT off the layer surface once rested and seated, is left out; its place goes to a closer or to the mortar
    C = np.array([np.asarray(t.c) for t in tiles])
    rest_lift = ((C - lift(surf, C)) * normal(surf, C)).sum(1)
    keep = []
    for k, (rested, tile) in enumerate(zip(tiles, seated)):
        if tile is None:
            continue
        tilt = np.degrees(np.arccos(np.clip(np.asarray(rested.ez) @ laid_ez[k], -1.0, 1.0)))
        if tilt <= LIE_TILT and rest_lift[k] + np.linalg.norm(np.asarray(tile.c) - C[k]) <= LIE_LIFT:
            keep.append(k)
    tile_kinds = [tile_kinds[k] for k in keep]
    tiles = [seated[k] for k in keep]

    # bed bevels: a tile still closer than 5.2 mm to the layer below is cut to 5.5 mm off it
    for k, tile in enumerate(tiles):
        for j in lower_tree.query_ball_point(tile.center, tile.radius + 0.12):
            if _mada_cpp.tile_distance_3d(tiles[k], lower[j]) < 0.0052:
                made = fit_cut(tiles[k], lower[j], 0.0055, bevel=True)
                if made is not None:
                    tiles[k] = made

    # fit cuts: closers and halves give way first, then the shorter tile
    def need(i, j):
        return 0.0034 if (tiles[i].is_cut or tiles[j].is_cut) else 0.0014

    for _ in range(4):
        C = np.array([t.center for t in tiles])
        R = np.array([t.radius for t in tiles])
        P = cKDTree(C).query_pairs(2 * R.max() + 0.004, output_type="ndarray")
        P = P[np.linalg.norm(C[P[:, 0]] - C[P[:, 1]], axis=1) < R[P[:, 0]] + R[P[:, 1]] + 0.004]
        tight = [(i, j) for i, j in P if _mada_cpp.tile_distance_3d(tiles[i], tiles[j]) < need(i, j)]
        if not tight:
            break
        for i, j in tight:
            if _mada_cpp.tile_distance_3d(tiles[i], tiles[j]) >= need(i, j):
                continue
            size = [(RANK[tile_kinds[t]], ConvexHull(np.asarray(tiles[t].verts)).volume) for t in (i, j)]
            k, o = (i, j) if size[0] <= size[1] else (j, i)
            made = fit_cut(tiles[k], tiles[o], 0.0038)
            if made is None:
                k, o = o, k
                made = fit_cut(tiles[k], tiles[o], 0.0038)
            if made is not None:
                tiles[k] = made

    # clashes left: of two pieces closer than 1 mm the smaller is cut back to a joint, or dropped if little would stay
    for _ in range(3):
        C = np.array([t.center for t in tiles])
        R = np.array([t.radius for t in tiles])
        P = cKDTree(C).query_pairs(2 * R.max() + 0.002, output_type="ndarray")
        P = P[np.linalg.norm(C[P[:, 0]] - C[P[:, 1]], axis=1) < R[P[:, 0]] + R[P[:, 1]] + 0.002]
        clashes = [(i, j) for i, j in P if _mada_cpp.tile_distance_3d(tiles[i], tiles[j]) < 0.001]
        if not clashes:
            break
        dropped = set()
        for i, j in clashes:
            if i in dropped or j in dropped or _mada_cpp.tile_distance_3d(tiles[i], tiles[j]) >= 0.001:
                continue
            size = [(RANK[tile_kinds[t]], ConvexHull(np.asarray(tiles[t].verts)).volume) for t in (i, j)]
            k, o = (i, j) if size[0] <= size[1] else (j, i)
            made = fit_cut(tiles[k], tiles[o], 0.0038)
            if made is None:
                dropped.add(k)
            else:
                tiles[k] = made
        tile_kinds = [k for i, k in enumerate(tile_kinds) if i not in dropped]
        tiles = [t for i, t in enumerate(tiles) if i not in dropped]

    # pockets: every pocket left between the tiles is measured in its own tangent plane against the neighbours seen
    # along its normal and a joint; a closer is cut only where a piece of at least a ninth of a tile and nowhere
    # narrower than CLOSER_WIDTH fits, square to its face (at the outline cut vertically, as every tile there), on its
    # bed and 3 mm clear of every tile; a smaller pocket is left to the mortar, as a mason leaves it
    closer_area = TILE_L * TILE_W / 9.0
    footprints = [Polygon(np.asarray(t.verts)[:, :2]).convex_hull.buffer(0.004, join_style="mitre") for t in tiles]
    n_laid = len(tiles)
    centres = np.array([t.center for t in tiles])
    tree = cKDTree(centres)
    for hole in shapely.get_parts(region.difference(shapely.union_all(footprints))):
        if hole.geom_type != "Polygon" or hole.area < 2e-4 or hole.buffer(-0.004).is_empty:
            continue
        core = max(shapely.get_parts(hole.buffer(-0.004)), key=lambda g: g.area)
        xy = np.array([core.representative_point().coords[0]])
        c, ez = lift(surf, xy)[0], normal(surf, xy)[0]
        if c[2] < 0.002:
            continue
        ex = np.asarray(tiles[tree.query(c)[1]].ex)
        ex = ex - (ex @ ez) * ez
        ex /= np.linalg.norm(ex)
        ey = np.cross(ez, ex)
        made = []
        if hole.distance(region.boundary) < 0.02:
            piece = hole.buffer(-0.0025, join_style="mitre")
            piece = max(shapely.get_parts(piece), key=lambda g: g.area, default=Polygon())
            slope = max(ez[2], 0.2)
            if piece.geom_type == "Polygon" and piece.area / slope >= TILE_L * TILE_W / 30.0 \
                    and not piece.buffer(-0.5 * EDGE_WIDTH * slope).is_empty:
                blank = plan_blank(piece, np.array(piece.representative_point().coords[0]))
                for tile in _mada_cpp.make_tile_cpp(c, ex, ey, ez, *blank[:3], TILE_T, blank[3], True):
                    tile.layer, tile.group = 3, "closer"
                    made.append(seat(rest_on_bed(tile, blank), blank))
        else:
            near = [j for j in tree.query_ball_point(c, 0.45) if j < n_laid]
            ring = np.array(shapely.segmentize(hole.exterior, 0.01).coords)[:, :2]
            Q = lift(surf, ring)
            pocket = make_valid(Polygon(np.column_stack([(Q - c) @ ex, (Q - c) @ ey]))).buffer(0.025)
            flat = np.column_stack([ex, ey])
            neighbours = shapely.union_all([shapely.MultiPoint((np.asarray(p) - c) @ flat).convex_hull
                                            for j in near for p in tiles[j].parts])
            piece = pocket.difference(neighbours.buffer(0.006, join_style="mitre"))
            for _ in range(3):
                opened = piece.buffer(-0.5 * CLOSER_WIDTH, join_style="mitre")
                opened = opened.buffer(0.5 * CLOSER_WIDTH - 0.0005, join_style="mitre").intersection(piece)
                opened = max([g for g in shapely.get_parts(opened) if g.geom_type == "Polygon"], key=lambda g: g.area,
                             default=Polygon())
                outline = Polygon(opened.exterior).simplify(0.001) if opened.area >= closer_area else Polygon()
                if not outline.is_valid or outline.area < closer_area:
                    break
                uv = np.array(outline.exterior.coords)[:-1]
                P = c + uv[:, :1] * ex + uv[:, 1:] * ey
                rise = max(float(((lift(surf, P) - P) @ ez).max()), 0.0)
                if rise > LIE_LIFT:
                    break
                hull = outline.convex_hull
                if hull.area - outline.area < 1e-5:
                    flats = [hull]
                else:
                    flats = shapely.get_parts(shapely.constrained_delaunay_triangles(outline))
                parts = []
                for g in flats:
                    q = np.array(g.exterior.coords)[:-1]
                    if len(q) >= 3 and g.area > 1e-7:
                        F = c + q[:, :1] * ex + q[:, 1:] * ey + rise * ez
                        parts.append(np.vstack([F - 0.5 * TILE_T * ez, F + 0.5 * TILE_T * ez]))
                if not parts:
                    break
                frame = SimpleNamespace(c=c + rise * ez, ex=ex, ey=ey, ez=ez, outline_cut=False, floor_cut=False,
                                        layer=3, group="closer")
                tile = tile_from_parts(frame, parts)
                below = lower_tree.query_ball_point(tile.center, tile.radius + 0.12)
                low = min([_mada_cpp.tile_distance_3d(tile, lower[j]) for j in below] or [1.0])
                if low < 0.0055:
                    frame.c = frame.c + (0.006 - low) * ez
                    tile = tile_from_parts(frame, [p + (0.006 - low) * ez for p in parts])
                around = tree.query_ball_point(c, 0.45)
                clear = min([_mada_cpp.tile_distance_3d(tile, tiles[j]) for j in around] or [1.0])
                if clear >= 0.003:
                    made.append(tile)
                    break
                piece = opened.buffer(-(0.0045 - clear), join_style="mitre")
        for tile in made:
            if tile is None:
                continue
            around = tree.query_ball_point(tile.center, 0.45)
            if min([_mada_cpp.tile_distance_3d(tile, tiles[j]) for j in around] or [1.0]) >= 0.003:
                tiles.append(tile)
                tile_kinds.append("closer")
                centres = np.vstack([centres, np.asarray(tile.center)])
                tree = cKDTree(centres)

    # loose closers: a closer wedged in a valley it cannot lie in, a corner more than 30 mm off the layer surface, is
    # left out and its pocket left to the mortar
    V = [np.asarray(t.verts) for t in tiles]
    off = [np.abs(((v - lift(surf, v)) * normal(surf, v)).sum(1)).max() if k == "closer" else 0.0
           for v, k in zip(V, tile_kinds)]
    keep = [k for k in range(len(tiles)) if off[k] <= 0.030]
    return [tiles[k] for k in keep], [tile_kinds[k] for k in keep]


# ----------------------------------------------------------------------------------------------------------------------
# measures
# ----------------------------------------------------------------------------------------------------------------------

def stacked_joints(tiles, length=TILE_L, width=TILE_W, tol=0.015):
    """Head joints running on across a bed joint, among whole tiles `length` long and `width` wide: two near-parallel
    tiles in neighbouring courses (centres 25 mm less to 45 mm more than a width apart across the course, overlapping
    along it) with a head end of one within `tol` of a head end of the other. Returns (stacked, neighbouring pairs)."""
    whole = [t for t in tiles if not t.is_cut and np.ptp(np.asarray(t.verts) @ np.asarray(t.ex)) > length - 0.010]
    C = np.array([t.c for t in whole])
    stacked = checked = 0
    for i, j in cKDTree(C).query_pairs(length + 0.060):
        a, b = whole[i], whole[j]
        ex, ey = np.asarray(a.ex), np.asarray(a.ey)
        if abs(ex @ np.asarray(b.ex)) < 0.866 or not width - 0.025 < abs((C[j] - C[i]) @ ey) < width + 0.045:
            continue
        u = (np.asarray(a.verts) - C[i]) @ ex
        v = (np.asarray(b.verts) - C[i]) @ ex
        if min(u.max(), v.max()) - max(u.min(), v.min()) < -0.005:
            continue
        checked += 1
        stacked += min(abs(p - q) for p in (u.min(), u.max()) for q in (v.min(), v.max())) < tol
    return stacked, checked


def lying_over(tiles, min_area=5e-4, fold=30.0):
    """Pairs of tiles lying over each other: two tiles less than `fold` degrees apart (not the two sides of a valley)
    whose top faces, seen along the mean of their two normals, overlap by more than `min_area` (m2), so one shows an
    edge above the other even where the two do not touch, which a clash test does not see. Returns the pairs (i, j)."""
    C = np.array([t.center for t in tiles])
    R = np.array([t.radius for t in tiles])
    N = np.array([np.asarray(t.ez) for t in tiles])
    P = cKDTree(C).query_pairs(2 * R.max(), output_type="ndarray")
    P = P[np.linalg.norm(C[P[:, 0]] - C[P[:, 1]], axis=1) < R[P[:, 0]] + R[P[:, 1]]]
    P = P[np.abs((N[P[:, 0]] * N[P[:, 1]]).sum(1)) > np.cos(np.radians(fold))]
    pairs = []
    for i, j in P:
        n = N[i] + np.sign(N[i] @ N[j]) * N[j]
        n /= np.linalg.norm(n)
        e1 = np.cross(n, [0.3, 0.5, 0.8])
        e1 /= np.linalg.norm(e1)
        flat = np.column_stack([e1, np.cross(n, e1)])
        tops = []
        for k in (i, j):
            c, ez = np.asarray(tiles[k].c), N[k]
            parts = [np.asarray(p) for p in tiles[k].parts]
            tops.append(shapely.union_all([shapely.MultiPoint(p[(p - c) @ ez > 0.0] @ flat).convex_hull for p in parts
                                           if ((p - c) @ ez > 0.0).sum() >= 3]))
        if tops[0].intersection(tops[1]).area > min_area:
            pairs.append((int(i), int(j)))
    return pairs
