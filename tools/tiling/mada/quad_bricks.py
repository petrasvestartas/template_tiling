"""Bricks matched on a quad mesh: a layer surface remeshed at half a brick cell, neighbouring quads paired into bricks
by an integer program, the cells relaxed toward their templates on the surface, and one tile laid on every cell.

The pipeline follows a colleague's Grasshopper definition (QuadriFlow remesh of a mesh grown past its border,
adjacency list, `optimal_bricks` edge matching with a stacking penalty, trim), automated end to end. The remesher is
Instant Meshes (Jakob et al. 2015, `pip install pynanoinstantmeshes`), its field smoothed on the surface and kept as
pure quads, a singular point a vertex where three or five quads meet; or QuadriFlow (Huang et al. 2018,
`pip install pyQuadriFlow`, no macOS wheel), pure quads with fewer singular points, its face count fitted until the
quads come out a cell long. The tiles are laid in C++ (`lay_tiles`, one call into the extension).

The tile is the MADA ribs' 140 x 65 x 20 mm. The prototype's top layer is laid in tiles of about 24 x 12 cm
(FABRICATE 2014 Fig. 6), but a flat tile that size leaves the surface of the small right shell by more than 10 mm at
42 % of its places (140 x 65: 3 %); set TILE_L, TILE_W, HALF_L and CELL together to lay another tile.
"""
import time

import numpy as np
import shapely
from scipy.cluster.vq import kmeans2
from scipy.optimize import Bounds
from scipy.optimize import LinearConstraint
from scipy.optimize import milp
from scipy.sparse import coo_matrix
from scipy.sparse import identity
from scipy.sparse.linalg import factorized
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
ROCK = 0.012                                    # a brick whose flat tile leaves the surface by more is laid as two halves
FIT_CUT = 0.04                                  # a tile at a singular point standing out of its cell by more is cut to it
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

def instant_meshes(V, T, edge=CELL, pure=True, **options):
    """Instant Meshes at `edge` (`options` go to the remesher: `deterministic`, `smooth_iter`, `align_to_boundaries`,
    `extrinsic`). Its orientation field is smoothed intrinsically by default, on the surface rather than in space: on
    the MADA layer that leaves a quarter fewer singular points (93 against 126 on average over four starts), the quads
    nearly as even (edge lengths spread 5.2 % against 4.5 %, corners 2.8 against 2.0 degrees off square). `pure` (the
    default): pure quads, the remesher run at twice the edge and every face split into quads round its centre (the pip
    wrapper's subdivision), so a singular point is a vertex where three or five quads meet and no triangle or pentagon
    is left to fill with a cut tile. Otherwise that subdivision undone, every face being the ring of small quads round
    one face-centre vertex: quads, and a few triangles and pentagons where the size has to stay even."""
    import pynanoinstantmeshes

    options = {"scale": -1.0, "deterministic": True, "extrinsic": False, **options}
    SV, SF = pynanoinstantmeshes.remesh(V.astype(np.float32), T.astype(np.uint32),
                                        face_count(V, T, 2.0 * edge if pure else edge), **options)
    SV, SF = np.asarray(SV, dtype=float), np.asarray(SF, dtype=int)
    if pure:
        P = SV[SF]
        flip = np.cross(P[:, 1] - P[:, 0], P[:, 3] - P[:, 0])[:, 2] < 0
        SF[flip] = SF[flip, ::-1]
        return SV, [list(q) for q in SF]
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
    """QuadriFlow at `edge`: pure quads, coincident vertices welded and degenerate quads dropped. Its quads do not
    come out at the size asked for, and not smoothly with the face count either: on the MADA layer the count for 73 mm
    gives 75 to 78 mm, and counts a few percent apart differ by up to 10 % in size. So it starts at a tenth more faces
    and runs again, up to four times, with the count scaled by the square of how far the nearest run so far is off,
    until the median edge is within 2 % of `edge`; the run nearest it is kept, and a run the solver gives up on is tried
    again with a percent more faces. `sharp` aligns the quads to the sharp creases; without it the quad mesh can stop
    short of the edge at a steep foot or a sharp valley."""
    from pyQuadriFlow.pyQuadriFlow import pyquadriflow

    count, runs = int(round(1.10 * face_count(V, T, edge))), []
    for _ in range(4):
        try:
            result = pyquadriflow(count, seed, V.tolist(), T.tolist(), sharp, False, False, False, False)
        except Exception:       # "Equation has nan!" and the like
            result = None
        if result is not None:
            QV, QF = np.array(result["vertices"], dtype=float), np.array(result["faces"], dtype=int)
        if result is None or not np.isfinite(QV).all():
            count = int(round(1.01 * count)) + 1    # the solver gives up at some counts; a percent more usually works
            continue
        first = np.array([min(g) for g in cKDTree(QV).query_ball_point(QV, 1e-6)])
        QF = first[QF]
        QF = QF[np.array([len(set(q)) == 4 for q in QF])]
        used = np.unique(QF)
        remap = -np.ones(len(QV), int)
        remap[used] = np.arange(len(used))
        QF, QV = remap[QF], QV[used]
        median = float(np.median(np.linalg.norm(QV[np.roll(QF, -1, axis=1)] - QV[QF], axis=2)))
        runs.append((abs(median / edge - 1.0), count, median, QV, QF))
        if runs[-1][0] < 0.02:
            break
        _, nearest, size, _, _ = min(runs, key=lambda run: run[0])
        count = int(round(nearest * (size / edge) ** 2))
    if not runs:
        raise RuntimeError(f"QuadriFlow found no quad mesh for seed {seed} at any face count tried")
    _, _, _, QV, QF = min(runs, key=lambda run: run[0])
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


def singular_vertices(faces, n):
    """The singular vertices of a polygon mesh of n vertices: interior ones (every edge round them shared by two
    faces) where other than four faces meet, the points the remesher's field turns round."""
    he = halfedges(faces)
    boundary = np.zeros(n, bool)
    for a, b in he:
        if (b, a) not in he:
            boundary[a] = boundary[b] = True
    valence = np.bincount(np.concatenate([np.asarray(f, dtype=int) for f in faces]), minlength=n)
    return ~boundary & (valence > 0) & (valence != 4)


# ----------------------------------------------------------------------------------------------------------------------
# brick matching
# ----------------------------------------------------------------------------------------------------------------------

def brick_matching(QV, QP, weight, course=None, align=0.5, stack=1.0, window=300, passes=2, time_limit=20.0):
    """Quads paired into bricks, the colleague's `optimal_bricks` on the whole layer: maximise sum w_e x_e minus
    `stack` times the regular vertices where the bricks on either side have their head joints in line, every quad in
    at most one brick. w_e is the mean weight of the two quads, raised by `align` where the brick runs along `course`.
    Two quads sharing an edge from a singular vertex are never paired: a brick there would bend round the point, which
    a flat tile cannot follow, so every brick has a singular vertex at most at a corner. One integer program (HiGHS)
    per window of about `window` quads, everything outside held, windows redrawn every pass. Returns the paired quads
    and the number of stacked vertices."""
    t0 = time.time()
    he = halfedges(QP)
    quad = np.array([len(q) == 4 for q in QP]) & (weight > 0)
    singular = singular_vertices(QP, len(QV))
    keys = sorted({(min(f, g), max(f, g)) for (a, b), f in he.items() for g in [he.get((b, a))]
                   if g is not None and quad[f] and quad[g] and not (singular[a] or singular[b])})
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

def lay_tiles(X, groups, region, surf, lower, gap=0.005, iters=400, held=None):
    """One tile per cell touching the region: a brick that would rock on its bed, or that bends round a singular
    vertex, laid as two halves; the cells at a singular point (a corner on a singular vertex, a side on a closer)
    fitted: each tile cut square to its face to its cell less half a joint, from the whole tile that covers the most
    of it, so the tiles round the point meet in even joints, and held there; the other bricks and halves on their
    cell's best-fit frame, settled into even joints of `gap` with the tiles beside them turned parallel (those whose
    middle is in `held`, a plan region such as foot_rings' zone, kept where they are); closers cut to their cell less
    every neighbour and a joint; the pieces of a tile cut in two by a slit in the region (a valley crease) each laid
    on its own side; every tile turned onto the plane that rests on its bed, seated 5.5 mm above the layer below and
    cut exactly at the outline and the floor where it ends up; a tile that cannot lie left out; cut back in 3D where
    still tighter than step 4 accepts (1.4 mm whole, 3.4 mm cut), any clash left (under 1 mm) cut back or dropped, the
    pockets left closed piece by piece, pass after pass, by pieces cut square to their face from a tile on the pocket's
    middle turned the way that covers more of it (a half where a whole tile's piece would not lie flat), down to a 2 cm
    slip and a thirtieth of a tile (at the outline EDGE_WIDTH wide), none lying over a tile, the rest left to the
    mortar, and closers that cannot lie in their pocket left out. Laid in C++ (QuadBrickLayer in cpp/quad_brick_layer.cpp) on the C++ layer surface `surf`;
    sizes and limits follow the module's constants (CELL, TILE_L, TILE_W, HALF_L, ROCK, FIT_CUT, CLOSER_WIDTH,
    EDGE_WIDTH, LIE_TILT, LIE_LIFT). Returns the tiles and their kinds."""
    sizes = _mada_cpp.QuadBrickSizes()
    sizes.tile_l, sizes.tile_w, sizes.tile_t, sizes.half_l, sizes.cell = TILE_L, TILE_W, TILE_T, HALF_L, CELL
    sizes.rock, sizes.fit_cut, sizes.closer_width, sizes.edge_width = ROCK, FIT_CUT, CLOSER_WIDTH, EDGE_WIDTH
    sizes.lie_tilt, sizes.lie_lift = LIE_TILT, LIE_LIFT
    cells = [_mada_cpp.QuadBrickCells(kind, np.asarray(cl, dtype=np.int32).reshape(len(cl), -1),
                                      np.asarray(template, dtype=float)) for kind, cl, template in groups]
    tiles, kinds = _mada_cpp.lay_quad_bricks_cpp(np.asarray(X, dtype=float), cells, shapely_to_cpp_polys(region), surf,
                                                 lower, gap, iters, shapely_to_cpp_polys(held), sizes)
    return list(tiles), list(kinds)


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
