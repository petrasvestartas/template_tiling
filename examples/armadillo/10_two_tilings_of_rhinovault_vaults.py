"""Step 10: two tilings of RhinoVAULT vaults, staggered courses and the dual blocks of the Materialization chapter.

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
   (a staggered bond); pieces smaller than a third of a voussoir at a free edge join their neighbour; the course at
   a summit is one keystone; every voussoir is cut from the surface and offset by half of THICK to both sides.

Tiling 2, the dual blocks of RhinoVAULT's Materialization chapter, held by edge arches:

1. the thrust surface (one Catmull-Clark level) split into triangles and remeshed to TARGET, the new vertices pulled
   back onto the smooth surface, all boundary loops fixed; its dual with the boundary, the corners moved onto the
   supports, the 2-valent straight boundary vertices removed;
2. edge arches: along every free edge, from support to support, a band ARCH deep (heat-method distance to the free
   edge) cut into voussoirs of equal length (about ARCH_LENGTH) by joints square to the edge;
3. the dual cells fill the surface inside the arches (cut on a least squares conformal map of the surface, as the
   drop-downs vault folds over itself in plan); a piece of a cell smaller than half a cell joins its neighbour;
4. every arch voussoir and cell offset by half of THICK to both sides.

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
from compas.datastructures.mesh.remesh import trimesh_remesh
from matplotlib.tri import Triangulation
from scipy.spatial import cKDTree
from shapely import STRtree
from shapely import constrained_delaunay_triangles
from shapely import segmentize
from shapely.geometry import Polygon
from shapely.ops import unary_union

THICK = 0.14                                          # m, block thickness
LEVELS = 4                                            # Catmull-Clark levels of the surface the courses are cut on
SMOOTHING = 30.0                                      # heat-method time step (x mean edge length squared)
CROWN = 0.25                                          # m, radius of the crown disk round every summit
COURSE = 0.45                                         # m, mean course height
LENGTH = 0.7                                          # m, voussoir length along the course
TARGET = 0.55                                         # m, edge length of the remeshed triangles (dual blocks)
ARCH = 0.5                                            # m, depth of the edge arches
ARCH_LENGTH = 0.6                                     # m, voussoir length along the edge arches
ASSETS = "https://raw.githubusercontent.com/BlockResearchGroup/compas-RV/main/gitbook/.gitbook/assets/"
VAULTS = {
    "creases": ASSETS + "examples_creases_8.json",
    "drop-downs": ASSETS + "examples_dropdowns_5.json",
    "lips": ASSETS + "examples_lips_7.json",
    "calgary": ASSETS + "rhinovault_session.json",
}
SHOW = globals().get("SHOW", True)


# 1. a RhinoVAULT session: the thrust diagram, its loaded faces, supports and |force| per edge (cm turned into m)
def load_thrust(url):
    items = json.load(urlopen(url))["scene"]["data"]["items"]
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


# 2. smooth surface (as in step 9)
def catmull_clark_step(V, faces, corner_angle):
    nv = len(V)
    edge_faces, nxt = {}, {}
    for fi, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
            nxt[(a, b)] = True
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
    s_out = np.empty(len(Q)); d_out = np.empty(len(Q))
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
                key[k] = len(V); V.append(x); N.append(np.zeros(3))
            N[key[k]] = N[key[k]] + n
            if not f or f[-1] != key[k]:
                f.append(key[k])
        if len(f) > 2 and f[0] == f[-1]:
            f.pop()
        if len(set(f)) >= 3:
            F.append(f)
    V = np.array(V); N = np.array(N)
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
            seen.add(v); loop.append(v); v = nxt[v]
        loops.append(loop)
    n = len(V)
    top, bot = V + N * thick / 2, V - N * thick / 2
    faces = [list(f) for f in F] + [[v + n for v in f[::-1]] for f in F] + [[b, a, a + n, b + n] for a, b in bnd]
    # outline: keep corners (drop points on straight runs)
    outl = [top[max(loops, key=len)]] if loops else []
    return Mesh.from_vertices_and_faces(np.vstack([top, bot]).tolist(), faces), outl


def smooth_vertex(f, tris, iters):
    import scipy.sparse as sp
    n = len(f)
    I = sp.csr_matrix((np.ones(tris.size), (np.repeat(np.arange(len(tris)), 3), tris.ravel())), shape=(len(tris), n))
    A = (I.T @ I).tocsr()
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
    import scipy.sparse as sp
    import scipy.sparse.linalg as sla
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
    bad[E[j, 0]] = True; bad[E[j, 1]] = True
    for _ in range(2):                                   # grow the unreliable zone by two rings
        g = bad[E[:, 0]] | bad[E[:, 1]]
        bad[E[g, 0]] = True; bad[E[g, 1]] = True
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


def course_voussoirs(V, T, phi, levels, H, W, thick, boundary):
    bset = np.zeros(len(V), bool)
    bset[list(boundary)] = True
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    nt = np.cross(b - a, c - a); nt /= np.linalg.norm(nt, axis=1)[:, None]
    nt[nt[:, 2] < 0] *= -1
    pmin, pmax = phi[T].min(1), phi[T].max(1)
    blocks, prev_joints = [], np.zeros((0, 3))
    nb = len(levels) - 1
    for k in range(nb):
        lo, hi = levels[k], levels[k + 1]
        if k == nb - 1:
            hi = phi.max() + 1
        tri = np.where((pmax >= lo) & (pmin <= hi))[0]
        mid = isolines(V, T, phi, (levels[k] + levels[k + 1]) / 2)
        mid = [(P, closed) for P, closed in mid if len(P) > 2]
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
            elif closed:
                n = max(3, int(round(L / W)))
                sp = L / n
                best = None
                for o in np.linspace(0, sp, 24, endpoint=False):
                    js = o + sp * np.arange(n)
                    pts = pts_at(P, js)
                    sc = mindist(pts, prev_joints)
                    if best is None or sc > best[0]:
                        best = (sc, js)
                cuts = list(best[1])
            else:
                n = max(1, int(round(L / W)))
                sp = L / n
                best = None
                for o in np.linspace(0, sp, 24, endpoint=False):
                    js = o + sp * np.arange(n + 1)
                    js = js[(js > 0.45 * sp) & (js < L - 0.45 * sp)]
                    if len(js) == 0:
                        continue
                    sc = mindist(pts_at(P, js), prev_joints)
                    if best is None or sc > best[0]:
                        best = (sc, js)
                cuts = list(best[1]) if best else []
            if cuts:
                new_joints.append(pts_at(P, np.array(cuts)))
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
                        pieces[j] = pieces[j] + pieces[i]; area[j] += area[i]; pieces[i] = []; area[i] = 0
            for polys in pieces:
                if polys:
                    mesh, loops = solid(polys, thick)
                    blocks.append((len(blocks), mesh, loops))
        prev_joints = np.vstack(new_joints) if new_joints else np.zeros((0, 3))
    return blocks


def courses_type(X, faces, supports, thick):
    """Tiling 1: smooth course lines from the supports to the crown, staggered voussoirs."""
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


# tiling 2: dual blocks (RhinoVAULT Materialization)
def dual_type(X, faces, supports, target=None):
    """RhinoVAULT Materialization: triangles, remeshed, dual with boundary, corners on the supports."""
    # a smooth surface to remesh on: 2 Catmull-Clark levels of the thrust diagram
    V, F, _ = smooth(X, faces, 2)
    tris = [[f[0], f[i], f[i + 1]] for f in F for i in range(1, len(f) - 1)]
    V1, F1, _ = smooth(X, faces, 1)
    trimesh = Mesh.from_vertices_and_faces(V1.tolist(), [[f[0], f[i], f[i + 1]] for f in F1 for i in range(1, len(f) - 1)])
    bnd = set(v for loop in trimesh.vertices_on_boundaries() for v in loop)
    length = target or np.mean([trimesh.edge_length(e) for e in trimesh.edges()])
    tree = cKDTree(V)
    tri_of = {}
    for t, f in enumerate(tris):
        for v in f:
            tri_of.setdefault(v, []).append(t)
    TV = V[np.array(tris)]

    def project(mesh, k, args):
        for v in mesh.vertices():
            if v in bnd or mesh.is_vertex_on_boundary(v):
                continue
            p = np.array(mesh.vertex_coordinates(v))
            _, i = tree.query(p)
            best = None
            for t in tri_of[i]:
                a, b, c = TV[t]
                n = np.cross(b - a, c - a); n /= np.linalg.norm(n)
                q = p - np.dot(p - a, n) * n
                d = np.linalg.norm(q - p)
                if best is None or d < best[0]:
                    best = (d, q)
            mesh.vertex_attributes(v, "xyz", best[1].tolist())

    # boundary: the smooth boundary of the refined surface, sampled at the target length
    trimesh_remesh(trimesh, length, kmax=300, tol=0.1, allow_boundary_split=False, fixed=list(bnd), callback=project)
    dual = trimesh.dual(include_boundary=True)
    # corners onto the supports
    keys = list(dual.vertices())
    P = np.array([dual.vertex_coordinates(v) for v in keys])
    dtree = cKDTree(P)
    corners = set()
    for s in supports:
        _, i = dtree.query(X[s])
        dual.vertex_attributes(keys[i], "xyz", X[s].tolist())
        corners.add(keys[i])
    # simplification: 2-valent straight boundary vertices go
    for v in list(dual.vertices_on_boundary()):
        if v in corners or not dual.has_vertex(v) or dual.vertex_degree(v) != 2:
            continue
        a, b = dual.vertex_neighbors(v)
        e0 = np.subtract(dual.vertex_coordinates(a), dual.vertex_coordinates(v))
        e1 = np.subtract(dual.vertex_coordinates(b), dual.vertex_coordinates(v))
        ang = np.degrees(np.arccos(np.clip(np.dot(e0, e1) / np.linalg.norm(e0) / np.linalg.norm(e1), -1, 1)))
        if abs(ang - 180) > 30 or np.linalg.norm(e0) + np.linalg.norm(e1) > 1.3 * length:
            continue
        try:
            nb = a if dual.has_edge((v, a)) else b
            dual.collapse_edge((v, nb), t=1, allow_boundary=True)
        except Exception:
            pass
    return dual



def lscm(V, T, pin):
    """Least squares conformal map (Levy et al. 2002); pin = two vertex indices -> (0, 0) and (1, 0) scaled."""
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
        k, l = (j + 1) % 3, (j + 2) % 3
        rows.append(np.arange(len(T))); cols.append(T[:, j])
        wr.append((P[:, l, 0] - P[:, k, 0]) * s); wi.append((P[:, l, 1] - P[:, k, 1]) * s)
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


def free_runs(loops, S):
    """Runs of free boundary between supports (each run includes the support vertex at both ends)."""
    S = set(S)
    runs = []
    for L in loops:
        sup = [i for i, v in enumerate(L) if v in S]
        if not sup:
            runs.append((L + L[:1], True))
            continue
        order = L[sup[0]:] + L[:sup[0]] + [L[sup[0]]]
        cur = [order[0]]
        for v in order[1:]:
            cur.append(v)
            if v in S:
                if any(u not in S for u in cur[1:-1]):
                    runs.append((cur, False))
                cur = [v]
    return runs


def arch_dual(X, faces, supports, thick, target, A, Wa, levels):
    """Tiling 2: edge arches along the free edges, the dual cells of the remeshed surface inside them."""
    V, Q, _ = smooth(X, faces, levels)
    T = np.array([[f[0], f[i], f[i + 1]] for f in Q for i in range(1, len(f) - 1)])
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    nt = np.cross(b - a, c - a); nt /= np.linalg.norm(nt, axis=1)[:, None]; nt[nt[:, 2] < 0] *= -1
    nv = np.zeros_like(V)
    for k in range(3):
        np.add.at(nv, T[:, k], nt)
    nv /= np.linalg.norm(nv, axis=1)[:, None]
    loops = boundary_loops(Q)
    S = sources(X, supports, V, loops)
    big = max(loops, key=len)
    UV = lscm(V, T, [big[0], big[len(big) // 2]])
    runs = free_runs(loops, S)
    free = sorted({v for r, _ in runs for v in r if v not in set(S)})
    solver = pp3d.MeshHeatMethodDistanceSolver(V, T, t_coef=10.0)
    dB = solver.compute_distance_multisource(free)
    blocks, band_polys = [], []
    # 1. the arches
    band = np.where(dB[T].min(1) <= A)[0]
    bv = np.unique(T[band])
    Dv = np.full((len(V), len(runs)), 1e6)
    SV = np.zeros((len(V), len(runs)))
    lens = []
    for ri, (r, closed) in enumerate(runs):
        s, d, L = project(V[bv], V[r])
        Dv[bv, ri] = d; SV[bv, ri] = s; lens.append(L)
    for ri, (r, closed) in enumerate(runs):
        other = np.delete(Dv, ri, axis=1).min(1) if len(runs) > 1 else np.full(len(V), 1e6)
        gap = np.clip(Dv[:, ri] - other, -1e3, 1e3)
        tt = band[(gap[T[band]] <= 0).any(1)]
        L = lens[ri]
        n = max(2, int(round(L / Wa)))
        cuts = np.linspace(0, L, n + 1)
        if closed:
            iv = [(cuts[i], cuts[i + 1]) for i in range(n)]
        else:
            iv = [(-1e9 if i == 0 else cuts[i], 1e9 if i == n - 1 else cuts[i + 1]) for i in range(n)]
        for s0, s1 in iv:
            polys = []
            for t in tt:
                tv = T[t]
                ss = SV[tv, ri].copy()
                shifts = [0.0]
                if closed:
                    if np.ptp(ss) > L / 2:
                        ss = np.where(ss < L / 2, ss + L, ss)
                    shifts = [-L, 0.0, L]
                for sh in shifts:
                    s2 = ss + sh
                    if s2.max() < s0 or s2.min() > s1:
                        continue
                    poly = [(V[v], np.array([s2[i], dB[v], gap[v], UV[v, 0], UV[v, 1]]), nt[t]) for i, v in enumerate(tv)]
                    poly = clip_half(poly, 2, 0.0, False)
                    poly = clip_half(poly, 1, A, False) if poly else poly
                    if poly and s0 > -1e8:
                        poly = clip_half(poly, 0, s0, True)
                    if poly and s1 < 1e8:
                        poly = clip_half(poly, 0, s1, False)
                    if len(poly) >= 3:
                        polys.append(poly)
            if polys:
                m, l = solid(polys, thick)
                blocks.append(("arch", m, l))
                band_polys += [Polygon([p[1][3:5] for p in poly]).buffer(1e-6) for poly in polys]
    n_arch = len(blocks)
    # 2. the dual cells inside the arches
    dual = dual_type(X, faces, supports, target)
    band = unary_union(band_polys).buffer(1e-5)
    rings = [Polygon(UV[L]).buffer(0) for L in loops]
    rings.sort(key=lambda p: -p.area)
    outline = rings[0]
    for h in rings[1:]:
        outline = outline.difference(h)
    inside = outline.difference(band)
    tri2 = Triangulation(UV[:, 0], UV[:, 1], T)
    finder = tri2.get_trifinder()
    tree = cKDTree(UV)
    tree3 = cKDTree(V)
    tri_of = {}
    for t, f in enumerate(T):
        for v in f:
            tri_of.setdefault(v, []).append(t)

    def to_uv(p):
        _, i = tree3.query(p)
        best = None
        for t in tri_of[i]:
            A0, B0, C0 = V[T[t]]
            n = nt[t]
            q = p - np.dot(p - A0, n) * n
            M = np.c_[B0 - A0, C0 - A0]
            uv = np.linalg.lstsq(M, q - A0, rcond=None)[0]
            w = np.r_[1 - uv.sum(), uv]
            err = np.abs(np.minimum(w, 0)).sum()
            if best is None or err < best[0]:
                best = (err, np.clip(w, 0, 1) / np.clip(w, 0, 1).sum() @ UV[T[t]])
        return best[1]

    def lift(xy):
        """Plan points onto the smooth surface (with the vertex normal of the nearest vertex)."""
        xy = np.asarray(xy)
        t = finder(xy[:, 0], xy[:, 1])
        out = np.zeros((len(xy), 3))
        _, near = tree.query(xy)
        for i, (p, ti) in enumerate(zip(xy, t)):
            if ti < 0:
                out[i] = V[near[i]]
                continue
            A0, B0, C0 = UV[T[ti]]
            M = np.c_[B0 - A0, C0 - A0]
            u, v = np.linalg.solve(M, p - A0)
            P3 = V[T[ti]]
            out[i] = P3[0] + u * (P3[1] - P3[0]) + v * (P3[2] - P3[0])
        return out, nv[near]

    keys = list(dual.vertices())
    pid = {v: i for i, v in enumerate(keys)}
    P0 = np.array([dual.vertex_coordinates(v) for v in keys])
    Q0 = np.array([to_uv(p) for p in P0])
    cells = []
    for f in dual.faces():
        poly = Polygon(Q0[[pid[v] for v in dual.face_vertices(f)]])
        if not poly.is_valid:
            poly = poly.buffer(0)
        rest = poly.intersection(inside)
        for g in getattr(rest, "geoms", [rest]):
            if g.geom_type == "Polygon" and g.area > 1e-4 and outline.buffer(0.02).contains(g.representative_point()):
                cells.append(g)
    full = np.median([c.area for c in cells])
    covered = unary_union([c.buffer(1e-6) for c in cells])
    holes_left = inside.difference(covered)
    for g in getattr(holes_left, "geoms", [holes_left]):
        if g.geom_type == "Polygon" and g.area > 0.005 and g.area / g.length > 0.02:
            cells.append(g)
    tree_c = STRtree(cells)
    order = sorted(range(len(cells)), key=lambda i: cells[i].area)
    owner = list(range(len(cells)))
    def root(i):
        while owner[i] != i:
            i = owner[i]
        return i
    geoms = {i: cells[i] for i in range(len(cells))}
    for i in order:
        if cells[i].area >= 0.45 * full or root(i) != i:
            continue
        best = None
        for j in tree_c.query(cells[i].buffer(1e-3)):
            j = root(int(j))
            if j == i:
                continue
            L = geoms[i].buffer(1e-3).intersection(geoms[j]).area
            if L > 0 and (best is None or geoms[j].area < best[1]):
                best = (j, geoms[j].area)
        if best:
            j = best[0]
            u = unary_union([geoms[j].buffer(2e-3), geoms[i].buffer(2e-3)]).buffer(-2e-3)
            if u.geom_type == "Polygon":
                geoms[j] = u
                owner[i] = j
                del geoms[i]
    for i, g in geoms.items():
        g = segmentize(g, 0.05)
        tris = constrained_delaunay_triangles(g)
        polys = []
        for tr in tris.geoms:
            c = np.array(tr.exterior.coords)[:-1]
            pts, nrm = lift(c)
            polys.append([(pts[k], None, nrm[k]) for k in range(3)])
        m, l = solid(polys, thick)
        blocks.append(("cell", m, l))
    return V, blocks, n_arch


# 4. every vault: both tilings
results = {}
for name, url in VAULTS.items():
    X, faces, supports, force = load_thrust(url)
    V, blocks, courses = courses_type(X, faces, supports, THICK)
    _, dual_blocks, arches = arch_dual(X, faces, supports, THICK, TARGET, ARCH, ARCH_LENGTH, LEVELS)
    results[name] = V, blocks, dual_blocks
    print(f"{name}: {courses} courses, {len(blocks)} voussoirs | {arches} arch voussoirs, {len(dual_blocks) - arches} dual blocks")
# viewer: one column per vault, the staggered voussoirs above, the dual blocks with edge arches below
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
        for title, solids, y in (("staggered voussoirs", blocks, 12.0), ("dual blocks", dual_blocks, -12.0)):
            T = Translation.from_vector([x - V.min(0)[0], y - middle[1], 0.0])
            group = viewer.scene.add_group(name=f"{name}: {title}")
            for _, mesh, loops in solids:
                group.add(mesh.transformed(T), facecolor=grey, show_lines=False)
                for L in loops:
                    group.add(Polyline(np.vstack([L, L[:1]]).tolist()).transformed(T), linecolor=black, linewidth=1.0)
        x += np.ptp(V[:, 0]) + 4.0
    viewer.show()
