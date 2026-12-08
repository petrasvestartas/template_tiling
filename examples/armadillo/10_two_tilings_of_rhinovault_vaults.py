"""Step 10: two tilings of RhinoVAULT vaults, staggered courses and uniform planar blocks.

The vaults are BRG's own RhinoVAULT example sessions (creases, drop-downs, lips; RhinoVAULT manual, examples) and the
Calgary 2025 workshop vault (RhinoVAULT manual, Materialization), read from their session files: the thrust diagram
and its supports.

Tiling 1, smooth courses and staggered voussoirs (the Armadillo logic):

1. the thrust surface made smooth (Catmull-Clark, LEVELS levels, boundaries interpolated);
2. one smooth field from the supports to the crown: phi = dS / (dS + dC), dS and dC heat-method distances (large
   time step, SMOOTHING, so the field has no kinks where the distances of two supports meet) to the supports (with
   the boundary between neighbouring supports) and to the crown (a small disk round every summit; for a vault with
   an opening: the opening's rim, and the outer supports only);
3. course lines: level lines of phi, the levels chosen so every course is COURSE high on average;
4. voussoirs: in every course its middle line, arc length along it (closest point), head joints every LENGTH,
   square to the course, each course shifted so its joints sit as far as possible from those of the course below
   (a staggered bond), each joint a straight cut; a middle line that nearly closes round a summit and ends twice on
   a free edge is closed over the gap (else the course crowds into thin strips there); pieces smaller than a third of
   a voussoir at a free edge, and parts cut off from a voussoir, join their neighbour; the course at
   a summit is one keystone; every voussoir is cut from the surface and offset by half of THICK to both sides.

Tiling 2, uniform planar blocks (the dual cells of RhinoVAULT's Materialization chapter, made uniform):

1. the smooth thrust surface (LEVELS) mapped flat by a least squares conformal map, which keeps the 3D area per map
   area (the drop-downs vault folds over itself in plan, so the plan cannot be used);
2. agents: one row along every boundary piece, every CELL along it, half of EDGE_DEPTH inside (half of SUPPORT on a
   support), sliding along their row only; a tip sharper than TIP is cut off first by one straight joint as a single
   block of one hexagon area, and the rest is laid out on what is left; one fixed agent in every other corner sharper
   than CORNER or (round an opening) wider than REFLEX, corners stay sharp, one vertex; inside, as many agents as hexagons of width CELL fit, placed at random
   and relaxed to the centroids of their Voronoi cells (centroids weighted so the cells come out of equal 3D area);
3. AGENT_STEPS steps in which every agent goes to the weighted average of its behaviours' moves: to its cell's
   centroid, away from neighbours closer than CELL, toward the neighbour across a joint shorter than SHORT, every
   joint toward the hexagon edge CELL / sqrt(3), a small cell toward a bigger neighbour, and an edge agent midway
   between its two nearest inner agents (STAGGER: edge blocks become pentagons, not rectangles); SEEDS picks, per vault,
   the random start with the fewest pentagons and heptagons;
4. the cells clipped to the outline; a cell bigger than SPLIT hexagons is cut in two across its long axis; a block smaller than MERGE of a hexagon, thinner than THIN, stretched more
   than STRETCH or with a joint on the outline shorter than COLLAPSE joins the neighbour that gives the most compact
   block; lifted onto the surface; joints still shorter than COLLAPSE are pushed apart to COLLAPSE (three blocks
   meet at every inner vertex);
5. planar blocks: top and bottom = the cell's average plane offset by half of THICK; every joint one plane through
   the joint edge containing the mean of the two cells' normals (shared by both blocks); along the outline one
   plane per run; corners where the side planes meet the top and the bottom plane.

Your own vault: both tilings need only the thrust surface as a polygon mesh in metres and its supports:

    X, faces, supports, _ = load_thrust("my_session.json")   # a RhinoVAULT session file (path or URL), or
    X, faces, supports = from_mesh(mesh)                     # a compas Mesh, supports = vertices with is_support
    V, voussoirs, courses = staggered_voussoirs(X, faces, supports)
    blocks = uniform_planar_blocks(X, faces, supports, cell=0.62, seed=0)

Every block is (label, compas Mesh of the closed solid, list of its edge polylines). The constants below are the
defaults; for a new vault add it to VAULTS, and if a few blocks come out irregular try another seed (SEEDS).

    pip install compas compas_viewer scipy potpourri3d shapely matplotlib
    python 10_two_tilings_of_rhinovault_vaults.py
"""

import json
from urllib.request import urlopen

import numpy as np
import potpourri3d as pp3d
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from compas.datastructures import Mesh
from matplotlib.tri import Triangulation
from scipy.spatial import Voronoi
from scipy.spatial import cKDTree
from shapely import constrained_delaunay_triangles
from shapely.geometry import MultiPoint
from shapely.geometry import Point
from shapely.geometry import Polygon
from shapely.ops import unary_union

THICK = 0.14                                          # m, block thickness
LEVELS = 4                                            # Catmull-Clark levels of the surface the courses are cut on
SMOOTHING = 30.0                                      # heat-method time step (x mean edge length squared)
CROWN = 0.25                                          # m, radius of the crown disk round every summit
COURSE = 0.45                                         # m, mean course height
LENGTH = 0.7                                          # m, voussoir length along the course
CELL = 0.62                                           # m, width of the hexagonal blocks (and edge block length)
EDGE_DEPTH = 0.53                                     # m, depth of the blocks along a free edge (= hexagon area)
SUPPORT = 0.5                                         # m, depth of the blocks on a support
LLOYD = 150                                           # relaxation steps of the inner cells
AGENT_STEPS = 40                                      # agent steps
SHORT = 0.30                                          # m, joints shorter than this are pulled longer
COLLAPSE = 0.12                                       # m, shortest joint (shorter ones are pushed apart)
TURN = 25.0                                           # degrees, outline turn that starts a new block side
CORNER = 110.0                                        # degrees, interior angle below which the outline has a corner
TIP = 60.0                                            # degrees, corners sharper than this are one block (a tip)
REFLEX = 230.0                                        # degrees, inner corners (of an opening) above this get an agent
STRETCH = 1.8                                         # blocks longer than this times their width join a neighbour
THIN = 0.5                                            # blocks less compact than this join a neighbour
SPLIT = 1.7                                           # hexagon areas, a bigger cell is cut in two
MERGE = 0.55                                          # blocks smaller than this share of a hexagon join a neighbour
STAGGER = 8.0                                         # weight of the stagger behaviour of the edge agents
SEEDS = {"creases": 0, "drop-downs": 0, "lips": 0, "calgary": 1}  # random start per vault
ASSETS = "https://raw.githubusercontent.com/BlockResearchGroup/compas-RV/main/gitbook/.gitbook/assets/"
VAULTS = globals().get("VAULTS", {                    # a later step passes {} to use the functions alone
    "creases": ASSETS + "examples_creases_8.json",
    "drop-downs": ASSETS + "examples_dropdowns_5.json",
    "lips": ASSETS + "examples_lips_7.json",
    "calgary": ASSETS + "rhinovault_session.json",
})
SHOW = globals().get("SHOW", True)


# 1. a RhinoVAULT session: the thrust diagram, its loaded faces, supports and |force| per edge (cm turned into m)
def load_thrust(source):
    """Vertices X (n x 3, m), faces (vertex index lists), supports (vertex indices) and |force| per edge of the
    thrust diagram in a RhinoVAULT session file (local path or URL)."""
    if source.startswith(("http://", "https://")):
        items = json.load(urlopen(source))["scene"]["data"]["items"]
    else:
        with open(source) as f:
            items = json.load(f)["scene"]["data"]["items"]
    T = next(i["data"] for i in items if i.get("dtype", "").endswith("ThrustDiagram"))
    keys = list(T["vertex"].keys())
    idx = {int(k): i for i, k in enumerate(keys)}
    X = np.array([[T["vertex"][k].get(a, 0.0) for a in "xyz"] for k in keys], float)
    faces = [[idx[v] for v in vs] for f, vs in T["face"].items() if T["facedata"].get(f, {}).get("_is_loaded", True)]
    supports = [idx[int(k)] for k in keys if T["vertex"][k].get("is_support")]
    force = {}
    for key, d in T["edgedata"].items():
        u, v = (int(x) for x in key.strip("()").split(","))
        if u in idx and v in idx:
            force[(idx[u], idx[v])] = force[(idx[v], idx[u])] = abs(d.get("_f", 0.0))
    used = sorted({v for f in faces for v in f})
    remap = {v: i for i, v in enumerate(used)}
    X = X[used]
    faces = [[remap[v] for v in f] for f in faces]
    supports = [remap[v] for v in supports if v in remap]
    force = {(remap[a], remap[b]): f for (a, b), f in force.items() if a in remap and b in remap}
    scale = 0.01 if np.ptp(X[:, :2], axis=0).max() > 100 else 1.0
    return X * scale, faces, supports, force


def from_mesh(mesh):
    """Vertices X, faces and supports (vertices with the attribute is_support) of a compas Mesh in metres."""
    keys = list(mesh.vertices())
    idx = {k: i for i, k in enumerate(keys)}
    X = np.array([mesh.vertex_coordinates(k) for k in keys], float)
    faces = [[idx[v] for v in mesh.face_vertices(f)] for f in mesh.faces()]
    supports = [idx[k] for k in keys if mesh.vertex_attribute(k, "is_support")]
    return X, faces, supports


# 2. smooth surface (as in step 9)
def catmull_clark_step(V, faces, corner_angle):
    nv = len(V)
    edge_faces = {}
    for fi, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
    fp = np.array([V[f].mean(0) for f in faces])
    boundary = {e for e, fs in edge_faces.items() if len(fs) == 1}
    # boundary chains, oriented
    bnext = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            if (min(a, b), max(a, b)) in boundary:
                bnext[a] = b
    bprev = {b: a for a, b in bnext.items()}
    corner = set()
    for v, b in bnext.items():
        a = bprev[v]
        d1, d2 = V[v] - V[a], V[b] - V[v]
        c = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2))
        if np.degrees(np.arccos(np.clip(c, -1, 1))) > corner_angle:
            corner.add(v)
    eindex, new = {}, list(V) + list(fp)
    base_f = nv
    for e, fs in edge_faces.items():
        a, b = e
        if e in boundary:
            if a in bprev and bprev.get(b) == a:
                p1, p2 = a, b
            else:
                p1, p2 = b, a
            p0 = bprev[p1] if p1 not in corner else None
            p3 = bnext[p2] if p2 not in corner else None
            P1, P2 = V[p1], V[p2]
            P0 = V[p0] if p0 is not None else 2 * P1 - P2
            P3 = V[p3] if p3 is not None else 2 * P2 - P1
            pt = 9 / 16 * (P1 + P2) - 1 / 16 * (P0 + P3)
        else:
            pt = (V[a] + V[b] + fp[fs[0]] + fp[fs[1]]) / 4
        eindex[e] = len(new)
        new.append(pt)
    new = np.array(new)
    # interior vertices
    vf, ve = {}, {}
    for fi, f in enumerate(faces):
        for v in f:
            vf.setdefault(v, []).append(fi)
    for a, b in edge_faces:
        ve.setdefault(a, []).append(b)
        ve.setdefault(b, []).append(a)
    for v in range(nv):
        if v in bnext or v not in vf:
            continue
        n = len(ve[v])
        Q = fp[vf[v]].mean(0)
        R = np.mean([(V[v] + V[w]) / 2 for w in ve[v]], axis=0)
        new[v] = (Q + 2 * R + (n - 3) * V[v]) / n
    out = []
    for fi, f in enumerate(faces):
        k = len(f)
        for i in range(k):
            a, b, p = f[i], f[(i + 1) % k], f[i - 1]
            out.append([a, eindex[(min(a, b), max(a, b))], base_f + fi, eindex[(min(p, a), max(p, a))]])
    return new, out


def smooth(X, faces, levels=2):
    """Catmull-Clark (interpolating boundary) of the network, with the parent face of every child face."""
    V, F = X, [list(f) for f in faces]
    parent = list(range(len(F)))
    for _ in range(levels):
        newp = []
        for fi, f in enumerate(F):
            newp += [parent[fi]] * len(f)
        V, F = catmull_clark_step(np.asarray(V, float), F, 35.0)
        parent = newp
    return np.asarray(V), F, parent


# 3. tiling 1: smooth courses and staggered voussoirs
def boundary_loops(F):
    nxt = {}
    for f in F:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            nxt[(a, b)] = 1
    succ = {a: b for (a, b) in nxt if (b, a) not in nxt}
    loops, seen = [], set()
    for a in succ:
        if a in seen:
            continue
        loop, v = [], a
        while v not in seen:
            seen.add(v)
            loop.append(v)
            v = succ[v]
        loops.append(loop)
    return loops


def sources(X, supports, V, loops, gap=2.0):
    """Support set on the smooth mesh: the support vertices and the boundary between supports of one group."""
    bnd = np.array([v for L in loops for v in L])
    S = set()
    for s in supports:
        S.add(int(bnd[np.argmin(np.linalg.norm(V[bnd] - X[s], axis=1))]))
    for L in loops:
        idx = [i for i, v in enumerate(L) if v in S]
        if len(idx) < 2:
            continue
        P = V[L]
        seg = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
        for a, b in zip(idx, idx[1:] + idx[:1]):
            path = []
            i = a
            length = 0.0
            while i != b:
                length += seg[i]
                i = (i + 1) % len(L)
                path.append(L[i])
            if length < gap:
                S.update(path)
    return sorted(S)


def grad_norm(V, T, phi):
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(b - a, c - a)
    A2 = np.linalg.norm(n, axis=1)
    n /= A2[:, None]
    g = (np.cross(n, c - b) * phi[T[:, 0], None] + np.cross(n, a - c) * phi[T[:, 1], None] + np.cross(n, b - a) * phi[T[:, 2], None]) / A2[:, None]
    return np.linalg.norm(g, axis=1), A2 / 2, g


def even_levels(V, T, phi, h):
    gn, A, _ = grad_norm(V, T, phi)
    pc = phi[T].mean(1)
    bins = np.linspace(0, 1, 401)
    idx = np.clip(np.digitize(pc, bins) - 1, 0, 399)
    inv = np.zeros(400)
    for i in range(400):
        m = idx == i
        inv[i] = np.sum(A[m] / gn[m].clip(1e-9)) / max(np.sum(A[m]), 1e-12) if m.any() else np.nan
    inv = np.where(np.isnan(inv), np.nanmean(inv), inv)
    s = np.concatenate([[0], np.cumsum(inv * np.diff(bins))])  # mean geodesic height from phi = 0
    n = max(1, int(round(s[-1] / h)))
    return np.interp(np.linspace(0, s[-1], n + 1), s, bins), s[-1]


def isolines(V, T, phi, level):
    """Polylines of phi = level (marching triangles), chained over shared edges."""
    seg = {}
    pts = {}
    for t in T:
        cross = []
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            fa, fb = phi[a] - level, phi[b] - level
            if (fa < 0) != (fb < 0):
                e = (min(a, b), max(a, b))
                if e not in pts:
                    u = fa / (fa - fb)
                    pts[e] = V[a] + u * (V[b] - V[a])
                cross.append(e)
        if len(cross) == 2:
            seg.setdefault(cross[0], []).append(cross[1])
            seg.setdefault(cross[1], []).append(cross[0])
    lines, seen = [], set()
    ends = [e for e, nb in seg.items() if len(nb) == 1]
    for start in ends + list(seg):
        if start in seen:
            continue
        chain, prev, cur = [start], None, start
        seen.add(start)
        while True:
            nb = [e for e in seg[cur] if e != prev and e not in seen]
            if not nb:
                closed = len(chain) > 2 and start in seg[cur] and prev is not None
                break
            prev, cur = cur, nb[0]
            seen.add(cur)
            chain.append(cur)
        P = np.array([pts[e] for e in chain])
        if closed:
            P = np.vstack([P, P[:1]])
        lines.append((P, closed))
    return lines


def project(Q, P):
    """Closest point parameters of points Q on polyline P: (arc length s, distance)."""
    A, B = P[:-1], P[1:]
    AB = B - A
    L = np.linalg.norm(AB, axis=1)
    cum = np.concatenate([[0], np.cumsum(L)])
    s_out = np.empty(len(Q))
    d_out = np.empty(len(Q))
    for i0 in range(0, len(Q), 400):
        q = Q[i0:i0 + 400]
        AQ = q[:, None, :] - A[None]
        t = np.clip((AQ * AB[None]).sum(2) / np.maximum(L ** 2, 1e-18)[None], 0, 1)
        C = A[None] + t[..., None] * AB[None]
        d = np.linalg.norm(q[:, None, :] - C, axis=2)
        j = np.argmin(d, axis=1)
        r = np.arange(len(q))
        s_out[i0:i0 + 400] = cum[j] + t[r, j] * L[j]
        d_out[i0:i0 + 400] = d[r, j]
    return s_out, d_out, cum[-1]


def clip_half(poly, idx, c, keep_ge):
    out = []
    n = len(poly)
    for i in range(n):
        p, q = poly[i], poly[(i + 1) % n]
        fp = (p[1][idx] - c) if keep_ge else (c - p[1][idx])
        fq = (q[1][idx] - c) if keep_ge else (c - q[1][idx])
        if fp >= 0:
            out.append(p)
        if (fp >= 0) != (fq >= 0):
            u = fp / (fp - fq)
            out.append((p[0] + u * (q[0] - p[0]), p[1] + u * (q[1] - p[1]), p[2] + u * (q[2] - p[2])))
    return out


def solid(polys, thick):
    """Weld clipped polygons (xyz, uv, normal) into a piece and offset it to both sides."""
    key, V, N, F = {}, [], [], []
    for poly in polys:
        f = []
        for x, _, n in poly:
            k = tuple(np.round(x, 4))
            if k not in key:
                key[k] = len(V)
                V.append(x)
                N.append(np.zeros(3))
            N[key[k]] = N[key[k]] + n
            if not f or f[-1] != key[k]:
                f.append(key[k])
        if len(f) > 2 and f[0] == f[-1]:
            f.pop()
        if len(set(f)) >= 3:
            F.append(f)
    V = np.array(V)
    N = np.array(N)
    N /= np.linalg.norm(N, axis=1)[:, None].clip(1e-12)
    count = {}
    for f in F:
        for i in range(len(f)):
            e = (f[i], f[(i + 1) % len(f)])
            count[e] = count.get(e, 0) + 1
    bnd = [e for e in count if (e[1], e[0]) not in count]
    nxt = {}
    for a, b in bnd:
        nxt[a] = b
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
    n = len(V)
    top, bot = V + N * thick / 2, V - N * thick / 2
    faces = [list(f) for f in F] + [[v + n for v in f[::-1]] for f in F] + [[b, a, a + n, b + n] for a, b in bnd]
    # outline: keep corners (drop points on straight runs)
    outl = [top[max(loops, key=len)]] if loops else []
    return Mesh.from_vertices_and_faces(np.vstack([top, bot]).tolist(), faces), outl


def smooth_vertex(f, tris, iters):
    n = len(f)
    incidence = sp.csr_matrix((np.ones(tris.size), (np.repeat(np.arange(len(tris)), 3), tris.ravel())), shape=(len(tris), n))
    A = (incidence.T @ incidence).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    used = deg > 0
    g = f.copy()
    for _ in range(iters):
        g2 = np.where(used, (A @ g) / np.maximum(deg, 1), g)
        g = g2
    return g


def poly_area(poly):
    P = np.array([p[0] for p in poly])
    return 0.5 * np.linalg.norm(sum(np.cross(P[i] - P[0], P[i + 1] - P[0]) for i in range(1, len(P) - 1))) if len(P) > 2 else 0.0


def smooth_s(vs, s, d, tris, L, jump=2.5):
    """Arc length on the band: the closest-point projection onto the midline, except where it jumps (the midline
    bends tighter than the band is wide); there the values are filled in harmonically from the reliable ones."""
    loc = {v: i for i, v in enumerate(vs.tolist())}
    E = set()
    for t in tris:
        for k in range(3):
            a, b = loc[t[k]], loc[t[(k + 1) % 3]]
            E.add((min(a, b), max(a, b)))
    E = np.array(sorted(E))
    diff = s[E[:, 0]] - s[E[:, 1]]
    off = L * np.round(diff / L) if L else np.zeros(len(E))
    bad = np.zeros(len(vs), bool)
    elen = np.median(np.abs(diff - off)) + 1e-9
    j = np.abs(diff - off) > jump * max(elen, 0.02) * 3
    bad[E[j, 0]] = True
    bad[E[j, 1]] = True
    for _ in range(2):                                   # grow the unreliable zone by two rings
        g = bad[E[:, 0]] | bad[E[:, 1]]
        bad[E[g, 0]] = True
        bad[E[g, 1]] = True
    if not bad.any() or bad.all():
        return s
    n = len(vs)
    A = sp.csr_matrix((np.r_[np.ones(len(E)), -np.ones(len(E))], (np.r_[np.arange(len(E)), np.arange(len(E))], np.r_[E[:, 0], E[:, 1]])), shape=(len(E), n))
    Lp = (A.T @ A).tocsr()
    rhs = A.T @ off
    fixed = ~bad
    out = s.copy()
    Lbb = Lp[bad][:, bad]
    r = rhs[bad] - Lp[bad][:, fixed] @ s[fixed]
    try:
        out[bad] = sla.spsolve(Lbb.tocsc(), r)
    except Exception:
        pass
    return out


def pts_at(P, js):
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.concatenate([[0], np.cumsum(seg)])
    js = np.mod(js, cum[-1]) if np.allclose(P[0], P[-1]) else np.clip(js, 0, cum[-1])
    return np.stack([np.interp(js, cum, P[:, d]) for d in range(3)], 1)


def mindist(pts, prev):
    if len(prev) == 0:
        return 0.0
    d = np.linalg.norm(pts[:, None] - prev[None], axis=2).min(1)
    return d.min()


def course_voussoirs(V, T, phi, levels, H, W, thick, boundary, place=None, collect=None):
    """Voussoirs of the courses between the levels of phi. place(L, closed, below, W, P) may give the head joints of a
    course (arc lengths along its middle line P, below = those of the course below on it); collect, a list, gathers
    every voussoir's clipped surface triangles (course, polygons)."""
    bset = np.zeros(len(V), bool)
    bset[list(boundary)] = True
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    nt = np.cross(b - a, c - a)
    nt /= np.linalg.norm(nt, axis=1)[:, None]
    nt[nt[:, 2] < 0] *= -1
    pmin, pmax = phi[T].min(1), phi[T].max(1)
    blocks, found, prev_joints = [], [], np.zeros((0, 3))
    nb = len(levels) - 1
    for k in range(nb):
        lo, hi = levels[k], levels[k + 1]
        if k == nb - 1:
            hi = phi.max() + 1
        tri = np.where((pmax >= lo) & (pmin <= hi))[0]
        mid = isolines(V, T, phi, (levels[k] + levels[k + 1]) / 2)
        mid = [(P, closed) for P, closed in mid if len(P) > 2]
        # a middle line that runs almost all the way round and ends twice on the same free edge is closed over the
        # gap: else the arc length of the band between its two ends jumps from 0 to the full length there, and the
        # head joints of the whole course crowd into thin strips at that edge
        for i, (P, closed) in enumerate(mid):
            if not closed and np.linalg.norm(P[0] - P[-1]) < 0.15 * np.linalg.norm(np.diff(P, axis=0), axis=1).sum():
                mid[i] = (np.vstack([P, P[:1]]), True)
        if not mid:
            continue
        bv = np.unique(T[tri])
        Dv = np.full((len(V), len(mid)), 1e6)
        for ci, (P, _) in enumerate(mid):
            Dv[bv, ci] = project(V[bv], P)[1]
        new_joints = []
        for ci, (P, closed) in enumerate(mid):
            other = np.delete(Dv, ci, axis=1).min(1) if len(mid) > 1 else np.full(len(V), 1e6)
            gap = Dv[:, ci] - other            # <= 0 where this midline is the nearest
            if len(mid) > 1:
                gap = smooth_vertex(gap, T[tri], 30)
            tt = tri[(gap[T[tri]] <= 0).any(1)]
            if len(tt) == 0:
                continue
            vs = np.unique(T[tt])
            s, dd, L = project(V[vs], P)
            s = smooth_s(vs, s, dd, T[tt], L if closed else None)
            sv = dict(zip(vs.tolist(), s))
            # joints along the midline
            keystone = k == nb - 1 and closed and not bset[np.unique(T[tt])].any()
            if L < 1.3 * W or keystone:
                cuts = []
            elif place is not None:
                s_below, d_below, _ = project(prev_joints, P) if len(prev_joints) else (np.zeros(0), np.zeros(0), L)
                cuts = list(place(L, closed, s_below[d_below < 2.0 * H], W, P))
            elif closed:
                n = max(3, int(round(L / W)))
                step = L / n
                best = None
                for o in np.linspace(0, step, 24, endpoint=False):
                    js = o + step * np.arange(n)
                    pts = pts_at(P, js)
                    sc = mindist(pts, prev_joints)
                    if best is None or sc > best[0]:
                        best = (sc, js)
                cuts = list(best[1])
            else:
                n = max(1, int(round(L / W)))
                step = L / n
                best = None
                for o in np.linspace(0, step, 24, endpoint=False):
                    js = o + step * np.arange(n + 1)
                    js = js[(js > 0.45 * step) & (js < L - 0.45 * step)]
                    if len(js) == 0:
                        continue
                    sc = mindist(pts_at(P, js), prev_joints)
                    if best is None or sc > best[0]:
                        best = (sc, js)
                cuts = list(best[1]) if best else []
            if cuts:
                new_joints.append(pts_at(P, np.array(cuts)))
                # head joints straight: near every cut, arc length is replaced by the distance to the plane through
                # the cut point square to the course (containing the surface normal), so the joint is one clean cut
                xs = V[vs]
                for c in cuts:
                    pc = pts_at(P, np.array([c]))[0]
                    tan = pts_at(P, np.array([c + 0.05]))[0] - pts_at(P, np.array([c - 0.05]))[0]
                    near = np.linalg.norm(xs - pc, axis=1) < 0.3
                    close = [t for t in tt if near[np.searchsorted(vs, T[t][0])]]
                    nrm = nt[close].mean(0) if close else nt[tt].mean(0)
                    nrm /= np.linalg.norm(nrm)
                    tan -= (tan @ nrm) * nrm
                    tan /= np.linalg.norm(tan) + 1e-12
                    ds = s - c
                    if closed:
                        ds = (ds + L / 2) % L - L / 2
                    m = np.abs(ds) < W / 3
                    s[m] = c + (xs[m] - pc) @ tan
                    if closed:
                        s[m] %= L
                sv = dict(zip(vs.tolist(), s))
            # intervals
            if closed and cuts:
                iv = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)] + [(cuts[-1], cuts[0] + L)]
            elif cuts:
                e = [-1e9] + cuts + [1e9]
                iv = [(e[i], e[i + 1]) for i in range(len(e) - 1)]
            else:
                iv = [(-1e9, 1e9)]
            pieces = []
            for (s0, s1) in iv:
                polys = []
                for t in tt:
                    tv = T[t]
                    sval = np.array([sv[v] for v in tv])
                    shifts = [0.0]
                    if closed:
                        if np.ptp(sval) > L / 2:
                            sval = np.where(sval < L / 2, sval + L, sval)
                        shifts = [-L, 0.0, L]
                    for sh in shifts:
                        ss = sval + sh
                        if ss.max() < s0 or ss.min() > s1:
                            continue
                        poly = [(V[v], np.array([ss[i], phi[v], float(np.clip(gap[v], -1e3, 1e3))]), nt[t]) for i, v in enumerate(tv)]
                        poly = clip_half(poly, 2, 0.0, False)
                        poly = clip_half(poly, 1, lo, True) if poly else poly
                        if poly and k < nb - 1:
                            poly = clip_half(poly, 1, levels[k + 1], False)
                        if poly and s0 > -1e8:
                            poly = clip_half(poly, 0, s0, True)
                        if poly and s1 < 1e8:
                            poly = clip_half(poly, 0, s1, False)
                        if len(poly) >= 3:
                            polys.append(poly)
                pieces.append(polys)
            area = [sum(poly_area(p) for p in ps) for ps in pieces]
            for i in np.argsort(area):
                if 0 < area[i] < 0.3 * H * W and len(pieces) > 1:
                    nbs = [j for j in ((i - 1) % len(pieces), (i + 1) % len(pieces)) if j != i and (closed or abs(j - i) == 1)]
                    nbs = [j for j in nbs if area[j] > 0]
                    if nbs:
                        j = min(nbs, key=lambda j: area[j])
                        pieces[j] = pieces[j] + pieces[i]
                        area[j] += area[i]
                        pieces[i] = []
                        area[i] = 0
            for polys in pieces:
                if polys:
                    found.append((k, polys))
        prev_joints = np.vstack(new_joints) if new_joints else np.zeros((0, 3))
    for k, polys in attach_fragments(found, 0.3 * H * W):
        mesh, loops = solid(polys, thick)
        if collect is not None:
            collect.append((k, polys))
        blocks.append((len(blocks), mesh, loops))
    return blocks


def attach_fragments(found, small):
    """A voussoir whose surface piece falls apart keeps its largest part; every other part (a thin strip where a
    course runs out along a free edge, claimed by a far part of its course), and every voussoir smaller than small (the
    thin tips of courses that run out next to the end of a support), joins the voussoir it shares the longest border
    with, so no stack of thin strips is left."""
    def key(p):
        return tuple(np.round(p, 6))

    parts = []                                           # (course, polys, area, main)
    for k, polys in found:
        n = len(polys)
        parent = list(range(n))

        def root(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        owner = {}
        for i, poly in enumerate(polys):
            for q in poly:
                j = owner.setdefault(key(q[0]), i)
                parent[root(i)] = root(j)
        groups = {}
        for i in range(n):
            groups.setdefault(root(i), []).append(polys[i])
        groups = sorted(groups.values(), key=lambda g: -sum(poly_area(p) for p in g))
        for gi, g in enumerate(groups):
            a = sum(poly_area(p) for p in g)
            parts.append([k, g, a, gi == 0 and a >= small])
    keys = [{key(q[0]) for p in g for q in p} for _, g, _, _ in parts]
    owner = {}
    for i, ks in enumerate(keys):
        for x in ks:
            owner.setdefault(x, []).append(i)
    target = list(range(len(parts)))
    for i in sorted((i for i in range(len(parts)) if not parts[i][3]), key=lambda i: parts[i][2]):
        shared = {}
        for x in keys[i]:
            for j in owner[x]:
                if j != i:
                    shared[j] = shared.get(j, 0) + 1
        if shared:
            target[i] = max(shared, key=lambda j: (parts[j][3], shared[j]))
    def final(i):
        seen = set()
        while target[i] != i and i not in seen:
            seen.add(i)
            i = target[i]
        return i
    out = {}
    for i, (k, g, _, _) in enumerate(parts):
        f = final(i)
        out.setdefault(f, [parts[f][0], []])[1].extend(g)
    return [tuple(v) for v in out.values()]


def staggered_voussoirs(X, faces, supports, thick=THICK):
    """Tiling 1: smooth course lines from the supports to the crown, staggered voussoirs.
    Returns the smooth surface's vertices, the voussoirs (label, Mesh, edge polylines) and the number of courses."""
    V, Q, _ = smooth(X, faces, LEVELS)
    T = np.array([[f[0], f[i], f[i + 1]] for f in Q for i in range(1, len(f) - 1)])
    loops = boundary_loops(Q)
    outer = max(loops, key=lambda L: np.ptp(V[L][:, :2], axis=0).prod())
    holes = [L for L in loops if L is not outer]
    if holes:
        S = sources(X, supports, V, [outer])
        C = [v for L in holes for v in L]
    else:
        S = sources(X, supports, V, loops)
        z = V[:, 2]
        top = np.full(len(V), -np.inf)
        for a, b in ((0, 1), (1, 2), (2, 0), (1, 0), (2, 1), (0, 2)):
            np.maximum.at(top, T[:, a], z[T[:, b]])
        rim = np.zeros(len(V), bool)
        rim[[v for L in loops for v in L]] = True
        peaks = np.where(~rim & (z >= top) & (z >= z.min() + 0.8 * np.ptp(z)))[0]
        if len(peaks) == 0:
            peaks = [int(np.argmin(np.linalg.norm(V[:, :2] - V[:, :2].mean(0), axis=1)))]
        C = list(np.where(np.linalg.norm(V[:, None, :2] - V[peaks][None, :, :2], axis=2).min(1) < CROWN)[0])
    solver = pp3d.MeshHeatMethodDistanceSolver(V, T, t_coef=SMOOTHING)
    dS = solver.compute_distance_multisource(S)
    dC = solver.compute_distance_multisource(C)
    phi = dS / (dS + dC + 1e-12)
    levels, _ = even_levels(V, T, phi, COURSE)
    blocks = course_voussoirs(V, T, phi, levels, COURSE, LENGTH, thick, [v for L in loops for v in L])
    return V, blocks, len(levels) - 1


# tiling 2: uniform planar blocks (dual cells relaxed by agents)
def boundary_pieces(loops, S):
    """Boundary pieces: (vertex list, closed, free), split where free and supported boundary meet."""
    S = set(S)
    out = []
    for L in loops:
        flags = [v in S for v in L]
        if all(f == flags[0] for f in flags):
            out.append((L + L[:1], True, not flags[0]))
            continue
        k = next(i for i in range(len(L)) if flags[i] != flags[i - 1])
        L2, F2 = L[k:] + L[:k], flags[k:] + flags[:k]
        cur = [L2[0]]
        for v, f, fp in zip(L2[1:], F2[1:], F2[:-1]):
            if f != fp:
                out.append((cur + [v], False, not fp))
                cur = [v]
            else:
                cur.append(v)
        out.append((cur + [L2[0]], False, not F2[-1]))
    return out


def lscm(V, T, pin):
    """Least squares conformal map (Levy et al. 2002); pin = two vertex indices -> (0, 0) and (d, 0)."""
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    e1 = b - a
    L1 = np.linalg.norm(e1, axis=1)
    x = e1 / L1[:, None]
    n = np.cross(e1, c - a)
    A2 = np.linalg.norm(n, axis=1)
    n /= A2[:, None]
    y = np.cross(n, x)
    P = np.stack([np.zeros((len(T), 2)), np.c_[L1, np.zeros(len(T))], np.c_[((c - a) * x).sum(1), ((c - a) * y).sum(1)]], 1)
    rows, cols, wr, wi = [], [], [], []
    s = 1 / np.sqrt(A2)
    for j in range(3):
        k, q = (j + 1) % 3, (j + 2) % 3
        rows.append(np.arange(len(T)))
        cols.append(T[:, j])
        wr.append((P[:, q, 0] - P[:, k, 0]) * s)
        wi.append((P[:, q, 1] - P[:, k, 1]) * s)
    rows, cols, wr, wi = map(np.concatenate, (rows, cols, wr, wi))
    m, nv = len(T), len(V)
    Mr = sp.csr_matrix((wr, (rows, cols)), shape=(m, nv))
    Mi = sp.csr_matrix((wi, (rows, cols)), shape=(m, nv))
    A = sp.bmat([[Mr, -Mi], [Mi, Mr]]).tocsc()
    d = np.linalg.norm(V[pin[0]] - V[pin[1]])
    fixed_idx = np.array([pin[0], pin[1], nv + pin[0], nv + pin[1]])
    fixed_val = np.array([0.0, d, 0.0, 0.0])
    free = np.setdiff1d(np.arange(2 * nv), fixed_idx)
    rhs = -A[:, fixed_idx] @ fixed_val
    Af = A[:, free]
    sol = sla.spsolve((Af.T @ Af).tocsc(), Af.T @ rhs)
    U = np.zeros(2 * nv)
    U[free] = sol
    U[fixed_idx] = fixed_val
    return np.c_[U[:nv], U[nv:]]


def planar_blocks(cells, lift, thick):
    """Blocks with planar faces from the cells (polygons in the conformal map): top and bottom = the cell's average
    plane offset by half of thick; every joint = one plane through the joint edge containing the mean of the two
    cells' normals, shared by both blocks; along the outline one plane per run through its chord containing the
    cell normal; block corners = where consecutive side planes meet the top and the bottom plane."""
    # shared vertices
    pts, polys = [], []
    for c in cells:
        xy = np.array(c.exterior.coords)[:-1]
        if not Polygon(xy).exterior.is_ccw:
            xy = xy[::-1]
        polys.append(list(range(len(pts), len(pts) + len(xy))))
        pts += list(xy)
    pts = np.array(pts)
    parent = list(range(len(pts)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in cKDTree(pts).query_pairs(1e-6):
        parent[find(i)] = find(j)
    ids, F = {}, []
    for f in polys:
        g = []
        for v in f:
            r = ids.setdefault(find(v), len(ids))
            if not g or g[-1] != r:
                g.append(r)
        if g[0] == g[-1]:
            g.pop()
        F.append(g)
    UV = np.zeros((len(ids), 2))
    for k, r in ids.items():
        UV[r] = pts[k]
    P, Nv = lift(UV)

    def edge_cells(F):
        E = {}
        for ci, f in enumerate(F):
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                E.setdefault((min(a, b), max(a, b)), []).append(ci)
        return E

    # joints still shorter than COLLAPSE are pushed apart to COLLAPSE (never closed, so every inner vertex stays
    # where exactly three blocks meet); an end on the outline stays there, the other end moves
    E = edge_cells(F)
    outer = {v for e, cs in E.items() if len(cs) == 1 for v in e}
    for (a, b), cs in E.items():
        d = P[b] - P[a]
        L = np.linalg.norm(d)
        if len(cs) != 2 or L >= COLLAPSE or L == 0 or (a in outer and b in outer):
            continue
        u = d / L
        if a in outer:
            P[b] = P[a] + COLLAPSE * u
        elif b in outer:
            P[a] = P[b] - COLLAPSE * u
        else:
            m = (P[a] + P[b]) / 2
            P[a], P[b] = m - COLLAPSE / 2 * u, m + COLLAPSE / 2 * u
    # cell normals (Newell)
    nc = []
    for f in F:
        Q, n = P[f], np.zeros(3)
        for k in range(len(Q)):
            n += np.cross(Q[k], Q[(k + 1) % len(Q)])
        n /= np.linalg.norm(n)
        nc.append(-n if n @ Nv[f].sum(0) < 0 else n)
    blocks = []
    for ci, f in enumerate(F):
        n = len(f)
        nb = []
        for k in range(n):
            cs = E[(min(f[k], f[(k + 1) % n]), max(f[k], f[(k + 1) % n]))]
            nb.append([c for c in cs if c != ci][0] if len(cs) == 2 else -1)
        # corners: where the neighbour changes, or where the outline turns more than TURN degrees
        K = []
        for k in range(n):
            if nb[k - 1] != nb[k]:
                K.append(k)
            elif nb[k] < 0:
                d0, d1 = P[f[k]] - P[f[k - 1]], P[f[(k + 1) % n]] - P[f[k]]
                if np.degrees(np.arccos(np.clip(d0 @ d1 / np.linalg.norm(d0) / np.linalg.norm(d1), -1, 1))) > TURN:
                    K.append(k)
        # an outline turn closer than COLLAPSE to the next corner is dropped (no tiny side along the edge)
        def turn(k):
            d0, d1 = P[f[k]] - P[f[k - 1]], P[f[(k + 1) % n]] - P[f[k]]
            return np.degrees(np.arccos(np.clip(d0 @ d1 / np.linalg.norm(d0) / np.linalg.norm(d1), -1, 1)))

        K = [k for j, k in enumerate(K) if not (nb[k - 1] < 0 and nb[k] < 0 and len(K) > 3 and turn(k) < 60 and min(
            np.linalg.norm(P[f[k]] - P[f[K[j - 1]]]), np.linalg.norm(P[f[k]] - P[f[K[(j + 1) % len(K)]]])) < COLLAPSE)]
        if len(K) < 3:
            K = sorted(set(K) | set(np.linspace(0, n, 4, endpoint=False).astype(int)))
        sides = []
        for a, b in zip(K, K[1:] + K[:1]):
            p, q = P[f[a]], P[f[b]]
            mean = nc[ci] + nc[nb[a]] if nb[a] >= 0 else nc[ci]
            m = np.cross(q - p, mean)
            m /= np.linalg.norm(m)
            sides.append((m, m @ (p + q) / 2))
        centre = P[f].mean(0)
        top, bottom = [], []
        for s, k in enumerate(K):
            (n0, d0), (n1, d1) = sides[s - 1], sides[s]
            for offset, out in ((thick / 2, top), (-thick / 2, bottom)):
                A = np.array([n0, n1, nc[ci]])
                x = None
                if abs(np.linalg.det(A)) > 1e-3:
                    x = np.linalg.solve(A, [d0, d1, nc[ci] @ centre + offset])
                    if np.linalg.norm(x - P[f[k]]) > 0.3:
                        x = None
                if x is None:
                    x = P[f[k]] + (offset + nc[ci] @ (centre - P[f[k]])) * nc[ci]
                out.append(x)
        top, bottom = np.array(top), np.array(bottom)
        m = len(K)
        faces = [list(range(m)), [m + k for k in range(m)][::-1]]
        faces += [[(k + 1) % m, k, m + k, m + (k + 1) % m] for k in range(m)]
        edges = [top, bottom] + [np.array([top[k], bottom[k]]) for k in range(m)]   # top, bottom, side edges
        blocks.append(("cell", Mesh.from_vertices_and_faces(np.vstack([top, bottom]).tolist(), faces), edges))
    return blocks


def uniform_planar_blocks(X, faces, supports, thick=THICK, cell=CELL, depth=EDGE_DEPTH, seed=0, levels=LEVELS):
    """Tiling 2: uniform cells, a fixed row along every edge, relaxed by agents, then planar blocks.
    cell = hexagon width, depth = edge block depth, seed = random start. Returns the blocks (label, Mesh, edges)."""
    h = cell
    V, Q, _ = smooth(X, faces, levels)
    T = np.array([[f[0], f[i], f[i + 1]] for f in Q for i in range(1, len(f) - 1)])
    loops = boundary_loops(Q)
    S = sources(X, supports, V, loops)
    big = max(loops, key=len)
    UV = lscm(V, T, [big[0], big[len(big) // 2]])
    a3 = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    e1, e2 = UV[T[:, 1]] - UV[T[:, 0]], UV[T[:, 2]] - UV[T[:, 0]]
    a2 = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    density = a3 / np.maximum(a2, 1e-12)                   # 3D area per map area
    finder = Triangulation(UV[:, 0], UV[:, 1], T).get_trifinder()
    tree = cKDTree(UV)
    nt = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    nt[nt[:, 2] < 0] *= -1
    nv = np.zeros_like(V)
    for k in range(3):
        np.add.at(nv, T[:, k], nt)
    nv /= np.linalg.norm(nv, axis=1)[:, None]
    tri_of = {}
    for t, f in enumerate(T):
        for v in f:
            tri_of.setdefault(v, []).append(t)

    def locate(xy):
        """Triangle and barycentric weights of map points (outside: nearest triangle, weights clipped)."""
        xy = np.atleast_2d(xy)
        _, near = tree.query(xy)
        out = []
        for p, ti, n in zip(xy, finder(xy[:, 0], xy[:, 1]), near):
            best = None
            for tj in ([ti] if ti >= 0 else tri_of[n]):
                A0, B0, C0 = UV[T[tj]]
                w = np.linalg.solve(np.c_[B0 - A0, C0 - A0], p - A0)
                w = np.r_[1 - w.sum(), w]
                err = np.abs(np.minimum(w, 0)).sum()
                if best is None or err < best[0]:
                    best = (err, tj, np.clip(w, 0, 1) / np.clip(w, 0, 1).sum())
            out.append(best[1:])
        return out

    def lift(xy):
        L = locate(xy)
        P = np.array([w @ V[T[t]] for t, w in L])
        N = np.array([w @ nv[T[t]] for t, w in L])
        return P, N / np.linalg.norm(N, axis=1)[:, None]

    def scale(xy):
        return np.sqrt(np.array([density[t] for t, _ in locate(xy)]))  # metres per map unit

    def area3_of(c):
        return sum(g.area * scale(np.array(g.exterior.coords)[:3].mean(0))[0] ** 2
                   for g in constrained_delaunay_triangles(c).geoms)

    rings = sorted([Polygon(UV[L]).buffer(0) for L in loops], key=lambda p: -p.area)
    outline = rings[0]
    for r in rings[1:]:
        outline = outline.difference(r)
    # corners: outline points where the boundary turns sharply (interior angle below CORNER, measured in the map,
    # which keeps angles, over 0.3 m of edge both ways); every corner gets one fixed agent on its bisector, half of
    # EDGE_DEPTH from both sides (tips stay sharp, one vertex)
    corners = []
    for L in loops:
        n_ = len(L)
        seg = np.linalg.norm(V[L] - V[np.roll(L, -1)], axis=1)
        found = []
        for i in range(n_):
            ends = []
            for step in (-1, 1):
                j, acc = i, 0.0
                while acc < 0.3:
                    acc += seg[j if step > 0 else (j - 1) % n_]
                    j = (j + step) % n_
                ends.append(j)
            p = UV[L[i]]
            u, w = UV[L[ends[0]]] - p, UV[L[ends[1]]] - p
            u, w = u / np.linalg.norm(u), w / np.linalg.norm(w)
            ang = np.degrees(np.arccos(np.clip(u @ w, -1, 1)))
            bis = u + w
            if np.linalg.norm(bis) < 1e-9:
                continue
            bis /= np.linalg.norm(bis)
            k = 1 / scale(p)[0]
            if not outline.contains(Point(p + 0.05 * k * bis)):
                bis, ang = -bis, 360 - ang
            if ang < CORNER or ang > REFLEX:
                found.append((ang, i, p, bis, k))
        for ang, i, p, bis, k in sorted(found, key=lambda f: min(f[0], 360 - f[0])):  # sharpest first, 0.6 m apart
            if all(np.linalg.norm(p - q) / k > 0.6 for _, _, q, _, _ in corners):
                corners.append((ang, i, p, bis, k))
    # a tip (sharper than TIP) is one block, decided first: a straight joint across the wedge, square to its
    # bisector, cuts off one hexagon area (3D); the rest of the pattern is laid out on what is left, so it stays uniform
    target = 0.866 * h * h
    tips, corner_agents = [], []
    for ang, i, p, bis, k in corners:
        if ang < TIP:
            normal = np.array([-bis[1], bis[0]])
            span = 10 * max(outline.bounds[2] - outline.bounds[0], outline.bounds[3] - outline.bounds[1])

            def piece(D):
                c = p + D * bis
                box = Polygon([c + span * normal, c - span * normal, c - span * normal - span * bis, c + span * normal - span * bis])
                cut = outline.intersection(box)
                parts = [g for g in getattr(cut, "geoms", [cut]) if g.geom_type == "Polygon"]
                return min(parts, key=lambda g: g.distance(Point(p))) if parts else None

            lo, hi = 0.0, 3 * h * k
            for _ in range(30):
                D = (lo + hi) / 2
                g = piece(D)
                lo, hi = (D, hi) if g is None or area3_of(g) < target else (lo, D)
            tips.append(piece(hi))
            continue
        r = min(depth / 2 / np.sin(np.radians(min(ang, 180)) / 2), 0.5 * h)
        q = p + r * k * bis
        if outline.contains(Point(q)):
            corner_agents.append(q)
    for g in tips:
        outline = outline.difference(g.buffer(1e-9))
    if outline.geom_type != "Polygon":
        outline = max(outline.geoms, key=lambda g: g.area)
    minx, miny, maxx, maxy = outline.bounds

    # 1. edge agents: one row along every boundary piece, every h, half of depth (free edge) or half of SUPPORT
    #    (support) inside; they only slide along their row
    rows = []
    for r, closed, free in boundary_pieces(loops, S):
        P = UV[r]
        seg3 = np.linalg.norm(np.diff(V[r], axis=0), axis=1)
        s = np.r_[0, np.cumsum(seg3)]
        if s[-1] < 0.3 * h:
            continue
        n = max(1, int(round(s[-1] / h)))
        for k in range(n):
            t = (k + 0.5) * s[-1] / n
            if t > s[-1] - (0.0 if closed else 0.3 * h):
                if not closed:
                    continue
                t -= s[-1]
            rows.append([P, s, seg3, closed, t, (depth if free else SUPPORT) / 2])

    def place(row):
        P, s, seg3, closed, t, dist = row
        t = t % s[-1] if closed else min(max(t, 0.25 * h), s[-1] - 0.25 * h)
        row[4] = t
        i = min(np.searchsorted(s, t, side="right") - 1, len(P) - 2)
        p = P[i] + (t - s[i]) / seg3[i] * (P[i + 1] - P[i])
        d = (P[i + 1] - P[i]) / np.linalg.norm(P[i + 1] - P[i])
        k = np.linalg.norm(P[i + 1] - P[i]) / seg3[i]
        inward = np.array([-d[1], d[0]])
        if not outline.buffer(1e-9).contains(Point(p + 0.05 * k * inward)):
            inward = -inward
        return p + dist * k * inward, d, k

    edge, kept = [], []
    for row in rows:
        t = row[4]
        q = place(row)[0]
        row[4] = t
        if outline.contains(Point(q)) and all(np.linalg.norm(q - e) * scale(q)[0] > 0.6 * h for e in edge) \
                and all(np.linalg.norm(q - e) * scale(q)[0] > 0.6 * h for e in corner_agents):
            edge.append(q)
            kept.append(row)
    rows, edge = kept + [None] * len(corner_agents), np.array(edge + corner_agents)
    ne = len(edge)

    # 2. inner agents: random by 3D area, as many as hexagons of width h fit in the area the rows leave
    rng = np.random.default_rng(seed)
    area3 = a3.sum() / 2
    sample = rng.uniform(outline.bounds[:2], outline.bounds[2:], size=(60000, 2))
    sample = sample[[outline.contains(Point(p)) for p in sample]]
    w = scale(sample) ** 2
    near, _ = cKDTree(edge).query(sample)
    taken = w[near * scale(sample) < 0.5 * max(h, depth / 2 + 0.3)].sum() / w.sum()
    n_inner = max(10, int(area3 * (1 - taken) / (0.866 * h * h)))
    edge_tree = cKDTree(edge)
    inner = []
    while len(inner) < n_inner:
        c = rng.uniform([minx, miny], [maxx, maxy], size=(4000, 2))
        c = c[[outline.contains(Point(p)) for p in c]]
        if not len(c):
            continue
        sc = scale(c)
        keep = rng.uniform(0, density.max() ** 0.5 + 1e-9, len(c)) ** 2 < sc ** 2
        c, sc = c[keep], sc[keep]
        d, _ = edge_tree.query(c)
        c = c[d * sc > 0.5 * h]
        inner += list(c[: n_inner - len(inner)])
    inner = np.array(inner)

    def cells(seeds):
        """Voronoi cells of the agents in the map, clipped to the outline."""
        span = max(maxx - minx, maxy - miny)
        far = np.array([[minx - 3 * span, miny - 3 * span], [maxx + 3 * span, miny - 3 * span],
                        [maxx + 3 * span, maxy + 3 * span], [minx - 3 * span, maxy + 3 * span]])
        vor = Voronoi(np.vstack([seeds, far]))
        out = []
        for i in range(len(seeds)):
            region = vor.regions[vor.point_region[i]]
            if -1 in region or not region:
                out.append(None)
                continue
            c = Polygon(vor.vertices[region]).intersection(outline)
            if c.geom_type != "Polygon":
                parts = [g for g in getattr(c, "geoms", []) if g.geom_type == "Polygon"]
                c = max(parts, key=lambda g: g.area) if parts else None
            out.append(c)
        return out

    def centroid(c):
        """Centroid of a cell, weighted so the cells come out of equal 3D area (density squared)."""
        num, den = np.zeros(2), 0.0
        for g in constrained_delaunay_triangles(c).geoms:
            m = np.array(g.exterior.coords)[:3].mean(0)
            w = g.area * scale(m)[0] ** 4
            num += w * m
            den += w
        return num / den if den > 0 else np.array(c.centroid.coords[0])

    # 3. Lloyd relaxation of the inner agents (edge rows stay); the count is corrected twice to the hexagon area
    target = 0.866 * h * h
    for rnd in range(3):
        for it in range(12 if rnd < 2 else LLOYD):
            cs = cells(np.vstack([edge, inner]))
            inner = np.array([centroid(c) if c is not None and c.area > 0 else p for c, p in zip(cs[ne:], inner)])
        if rnd == 2:
            break
        cs = cells(np.vstack([edge, inner]))
        A = np.array([area3_of(c) if c is not None else 0 for c in cs[ne:]])
        want = int(round(A.sum() / target))
        order = np.argsort(A)
        if want < len(inner):
            inner = np.delete(inner, order[: len(inner) - want], axis=0)
        else:
            extra = [np.array(cs[ne + i].representative_point().coords[0]) * 0.5 + inner[i] * 0.5
                     for i in order[::-1][: want - len(inner)]]
            inner = np.vstack([inner, extra]) if extra else inner

    def joints(seeds, sc):
        """Voronoi edges inside the outline as (agent, agent, 3D length)."""
        vor = Voronoi(seeds)
        out = []
        for (i, j), rv in zip(vor.ridge_points, vor.ridge_vertices):
            if -1 in rv:
                continue
            seg = outline.intersection(MultiPoint([vor.vertices[rv[0]], vor.vertices[rv[1]]]).convex_hull)
            if not seg.is_empty and seg.length > 0:
                out.append((i, j, seg.length * (sc[i] + sc[j]) / 2))
        return out

    # 4. agents: every step each agent collects one move per behaviour and goes to their weighted average:
    #    to its cell's centroid; away from neighbours closer than h (half the overlap); toward the neighbour across
    #    a joint shorter than SHORT (lengthens it); every joint toward the hexagon edge h / sqrt(3); a small cell
    #    toward a bigger neighbour (grows). Edge agents only slide along their row.
    seeds = np.vstack([edge, inner])
    for it in range(AGENT_STEPS):
        cs = cells(seeds)
        sc = scale(seeds)
        tree_s = cKDTree(seeds)
        across = {}
        for i, j, L in joints(seeds, sc):
            across.setdefault(i, []).append((j, L))
            across.setdefault(j, []).append((i, L))
        A3 = np.array([area3_of(c) if c is not None and c.area > 0 else 0.0 for c in cs])
        new = seeds.copy()
        for i, p in enumerate(seeds):
            moves, weights = [], []
            if cs[i] is not None and cs[i].area > 0:
                moves.append(centroid(cs[i]) - p)
                weights.append(1.0)
            for j in tree_s.query_ball_point(p, 1.5 * h / sc[i]):
                v = p - seeds[j]
                d3 = np.linalg.norm(v) * sc[i]
                if j != i and 0 < d3 < h:
                    moves.append(v / np.linalg.norm(v) * (h - d3) / 2 / sc[i])
                    weights.append(1.0)
            for j, L in across.get(i, []):
                u = (seeds[j] - p) / np.linalg.norm(seeds[j] - p)
                if L < SHORT:
                    moves.append(u * (SHORT - L) / sc[i])
                    weights.append(4.0)
            for j, L in across.get(i, []):
                moves.append((seeds[j] - p) / np.linalg.norm(seeds[j] - p) * (h / np.sqrt(3) - L) / 2 / sc[i])
                weights.append(1.0)
            if A3[i] > 0:
                for j, L in across.get(i, []):
                    if A3[j] > 0:
                        moves.append((seeds[j] - p) * 0.25 * (A3[j] - A3[i]) / (A3[j] + A3[i]))
                        weights.append(1.0)
            if i < ne and rows[i] is not None:
                # stagger: an edge agent sits midway between its two nearest inner agents, so its block meets two
                # inner blocks (a pentagon, not a rectangle)
                inn = sorted((np.linalg.norm(seeds[j] - p), j) for j in tree_s.query_ball_point(p, 1.6 * h / sc[i]) if j >= ne)[:2]
                if len(inn) == 2:
                    _, d, k = place(rows[i])
                    mid = (seeds[inn[0][1]] + seeds[inn[1][1]]) / 2
                    moves.append(((mid - p) @ d) * d)
                    weights.append(STAGGER)
            if not moves:
                continue
            move = np.average(np.array(moves), axis=0, weights=weights)
            if i < ne and rows[i] is None:                      # corner agents stay
                continue
            if i < ne:
                _, d, k = place(rows[i])
                rows[i][4] += move @ d / k
                new[i] = place(rows[i])[0]
            else:
                new[i] = p + move
        seeds = new

    # 5. final cells; a cell smaller than MERGE of the hexagon area (3D), or thin (compactness 4 pi A / P^2 below
    #    THIN, in the map, which keeps shapes), joins the neighbour that gives the most compact block, as long as
    #    the merged block is not too big or stretched (exact union, the shared Voronoi vertices stay)
    final = [c for c in cells(seeds) if c is not None and c.area > 1e-6]
    # a cell bigger than SPLIT hexagons (left where the rows end, next to a tip) is cut in two across its long axis
    out = []
    for c in final:
        if area3_of(c) > SPLIT * target:
            xy = np.array(c.exterior.coords)[:-1]
            m = centroid(c)
            axis = np.linalg.svd(xy - m)[2][0]
            side = np.array([-axis[1], axis[0]])
            span = 10 * np.ptp(xy, axis=0).max()
            for sgn in (1, -1):
                box = Polygon([m + span * side, m - span * side, m - span * side + sgn * span * axis, m + span * side + sgn * span * axis])
                g = c.intersection(box)
                if g.geom_type == "Polygon" and g.area > 0:
                    out.append(g)
        else:
            out.append(c)
    final = out

    def compact(c):
        return 4 * np.pi * c.area / c.length ** 2

    merged = True
    while merged:
        merged = False
        A3 = [area3_of(c) for c in final]
        def sketchy(c, a3):
            xy = np.array(c.exterior.coords)[:-1]
            sv = np.linalg.svd(xy - xy.mean(0))[1]
            sc_ = scale(xy)
            e3 = np.linalg.norm(xy - np.roll(xy, -1, 0), axis=1) * (sc_ + np.roll(sc_, -1)) / 2
            on_outline = c.boundary.intersection(outline.boundary).length > 0
            return (a3 < MERGE * target or compact(c) < THIN or sv[0] > STRETCH * sv[1]
                    or (on_outline and e3.min() < COLLAPSE))

        bad = [i for i in np.argsort(A3) if sketchy(final[i], A3[i])]
        for i in bad:
            c = final[i]
            options = []
            for j, g in enumerate(final):
                if j == i or A3[i] + A3[j] > 1.45 * target or c.boundary.intersection(g.boundary).length <= 0:
                    continue
                u = unary_union([g, c])
                if u.geom_type == "Polygon" and not u.interiors:
                    xy = np.array(u.exterior.coords)[:-1]
                    sv = np.linalg.svd(xy - xy.mean(0))[1]
                    if sv[0] <= STRETCH * sv[1]:                # the merged block must not be stretched itself
                        options.append((compact(u), j, u))
            if options:
                _, j, u = max(options, key=lambda o: o[0])
                final = [g for k, g in enumerate(final) if k not in (i, j)] + [u]
                merged = True
                break
    return planar_blocks(final + tips, lift, thick)


# 4. every vault: both tilings
results = {}
for name, url in VAULTS.items():
    X, faces, supports, force = load_thrust(url)
    V, blocks, courses = staggered_voussoirs(X, faces, supports)
    dual_blocks = uniform_planar_blocks(X, faces, supports, seed=SEEDS.get(name, 0))
    results[name] = V, blocks, dual_blocks
    print(f"{name}: {courses} courses, {len(blocks)} voussoirs | {len(dual_blocks)} planar blocks")
# viewer: one column per vault, the staggered voussoirs above, the uniform planar blocks below
if SHOW:
    from compas.colors import Color
    from compas.geometry import Polyline
    from compas.geometry import Translation
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    black, grey = Color.black(), Color.grey().lightened(70)
    x = 0.0
    for name, (V, blocks, dual_blocks) in results.items():
        middle = (V.min(0) + V.max(0)) / 2
        for title, solids, y in (("staggered voussoirs", blocks, 12.0), ("planar blocks", dual_blocks, -12.0)):
            T = Translation.from_vector([x - V.min(0)[0], y - middle[1], 0.0])
            group = viewer.scene.add_group(name=f"{name}: {title}")
            for _, mesh, loops in solids:
                group.add(mesh.transformed(T), facecolor=grey, show_lines=False)
                for L in loops:
                    group.add(Polyline(np.vstack([L, L[:1]]).tolist()).transformed(T), linecolor=black, linewidth=1.0)
        x += np.ptp(V[:, 0]) + 4.0
    viewer.show()
