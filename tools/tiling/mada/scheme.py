"""MADA surface scheme: the geometry under the tiles, as NURBS.

  S        the shell: one bicubic B-spline height field z = f(x, y), fitted to the faired surface of develop_geometry
           (x = u and y = v exactly, so a plan point is its own surface parameter).
  ribs     every rib segment is straight in plan and lies on S. Its two edges are geodesic offsets on S at +-70 mm:
           from every centreline point a geodesic is shot perpendicular to the rib, in the tangent plane, for 70 mm
           (the geodesic equation of a height field, solved with the exact derivatives of S). The rib surface is the
           strip of geodesic parallels between them; along a continuous rib the strips of two segments meet on the
           mitre line through the crossing of their edges.
  patches  every patch between its ribs is one four-sided NURBS surface. Its sides are the inner rib edges, cut at
           their crossings (on S, so the corners close exactly), and the support line where the patch stands on the
           floor or the wall. A Coons map of the four sides in plan, lifted onto S, is fitted with a bicubic B-spline.
  falsework one planar stud wall per rib segment under the rib surface (develop_geometry.falsework on the new strips).

Everything else (tile layers) is built on top of this scheme.
"""
import os
import sys

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import BSpline, NdBSpline

import develop_geometry as dg

HALF = 0.5 * dg.RIB_WIDTH     # rib edge: geodesic distance from the rib centreline (70 mm)
S_KNOT = 0.10                 # knot spacing of S (m)
S_SMOOTH = 1e-4               # second-difference weight on the control net of S
EXT = 0.6                     # rib edges are carried on this far past the segment ends, to find their crossings
DS = 0.01                     # sampling step along the ribs
G_STEP = 0.002                # step of the geodesic integration
ROWS = 7                      # geodesic parallels across a rib strip
PATCH_SPAN = 0.15             # knot spacing of the patch surfaces
RIB_SPAN = 0.08               # knot spacing of the rib surfaces along the rib


# ---------------------------------------------------------------------------------------------- S
class Shell:
    """S as a bicubic B-spline height field over the plan bounding box."""

    def __init__(self, V, h=S_KNOT, smooth=S_SMOOTH):
        def knots(lo, hi):
            n = max(1, int(np.ceil((hi - lo) / h)))
            return np.r_[[lo] * 3, np.linspace(lo, hi, n + 1), [hi] * 3]
        pad = 0.3
        ku = knots(V[:, 0].min() - pad, V[:, 0].max() + pad); kv = knots(V[:, 1].min() - pad, V[:, 1].max() + pad)
        Bu = BSpline.design_matrix(V[:, 0], ku, 3).tocsr(); Bv = BSpline.design_matrix(V[:, 1], kv, 3).tocsr()
        nu, nv = Bu.shape[1], Bv.shape[1]
        B = sp.csr_matrix((len(V), nu * nv))
        rows = np.repeat(np.arange(len(V)), 16)
        iu = Bu.indices.reshape(-1, 4); wu = Bu.data.reshape(-1, 4)
        iv = Bv.indices.reshape(-1, 4); wv = Bv.data.reshape(-1, 4)
        cols = (iu[:, :, None] * nv + iv[:, None, :]).reshape(-1)
        vals = (wu[:, :, None] * wv[:, None, :]).reshape(-1)
        B = sp.csr_matrix((vals, (rows, cols)), shape=(len(V), nu * nv))
        D1 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(nu - 2, nu)); D2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(nv - 2, nv))
        Rg = sp.vstack([sp.kron(D1, sp.eye(nv)), sp.kron(sp.eye(nu), D2)])
        c = spla.spsolve((B.T @ B + smooth * Rg.T @ Rg).tocsc(), B.T @ V[:, 2])
        self.ku, self.kv, self.C = ku, kv, c.reshape(nu, nv)
        self.spl = NdBSpline((ku, kv), self.C, 3)
        self.err = B @ c - V[:, 2]

    def f(self, xy, d=(0, 0)):
        return self.spl(np.atleast_2d(xy)[:, :2], nu=d)

    def point(self, xy):
        xy = np.atleast_2d(xy)[:, :2]
        return np.column_stack([xy, self.f(xy)])

    def grad(self, xy):
        return np.column_stack([self.f(xy, (1, 0)), self.f(xy, (0, 1))])

    def normal(self, xy):
        g = self.grad(xy)
        N = np.column_stack([-g, np.ones(len(g))])
        return N / np.linalg.norm(N, axis=1)[:, None]

    def lift(self, xy, w):
        """3D vectors of the plan velocities w at plan points xy (dz = grad f . w)."""
        return np.column_stack([w, (self.grad(xy) * w).sum(1)])

    def geodesic(self, xy, w, length, step=G_STEP):
        """End points (plan) of the geodesics of S from xy with initial unit 3D direction lift(xy, w), after `length`:
        x'' = -grad f (x'^T Hess f x') / (1 + |grad f|^2), RK4 in arc length."""
        x = np.array(xy, float)[:, :2].copy(); p = np.array(w, float).copy()
        p /= np.linalg.norm(self.lift(x, p), axis=1)[:, None]
        L = np.broadcast_to(np.asarray(length, float), (len(x),))
        n = max(1, int(np.ceil(np.abs(L).max() / step)))
        h = (L / n)[:, None]

        def acc(x, p):
            fx, fy = self.f(x, (1, 0)), self.f(x, (0, 1))
            fxx, fxy, fyy = self.f(x, (2, 0)), self.f(x, (1, 1)), self.f(x, (0, 2))
            q = fxx * p[:, 0] ** 2 + 2 * fxy * p[:, 0] * p[:, 1] + fyy * p[:, 1] ** 2
            return -np.column_stack([fx, fy]) * (q / (1 + fx ** 2 + fy ** 2))[:, None]
        for _ in range(n):
            k1x, k1p = p, acc(x, p)
            k2x, k2p = p + 0.5 * h * k1p, acc(x + 0.5 * h * k1x, p + 0.5 * h * k1p)
            k3x, k3p = p + 0.5 * h * k2p, acc(x + 0.5 * h * k2x, p + 0.5 * h * k2p)
            k4x, k4p = p + h * k3p, acc(x + h * k3x, p + h * k3p)
            x = x + h / 6 * (k1x + 2 * k2x + 2 * k3x + k4x)
            p = p + h / 6 * (k1p + 2 * k2p + 2 * k3p + k4p)
        return x


# ---------------------------------------------------------------------------------------------- ribs
def rib_strip(S, r, rows=ROWS, ext=EXT, ds=DS):
    """Geodesic parallels of rib r on S: rows x n plan points at geodesic distance s (-HALF..HALF, + is the left side,
    r['n']) from the centreline samples u (-ext..L+ext)."""
    L = r['L']
    u = np.unique(np.r_[np.arange(-ext, L + ext, ds), 0.0, L, L + ext])
    C = r['A'] + np.outer(u, r['d'])
    T = S.lift(C, np.tile(r['d'], (len(u), 1))); T /= np.linalg.norm(T, axis=1)[:, None]
    N = S.normal(C)
    B = np.cross(N, T); B /= np.linalg.norm(B, axis=1)[:, None]
    B[(B[:, :2] @ r['n']) < 0] *= -1
    s = np.linspace(-HALF, HALF, rows)
    grid = np.empty((rows, len(u), 2))
    for i, si in enumerate(s):
        grid[i] = C if si == 0 else S.geodesic(C, np.sign(si) * B[:, :2], abs(si))
    return dict(u=u, s=s, grid=grid, T=T, N=N, B=B)


def crossing(P, Q, near):
    """Crossing of plan polylines P, Q nearest to the point `near`: (parameter along P, along Q, point)."""
    a0, da = P[:-1], np.diff(P, axis=0); b0, db = Q[:-1], np.diff(Q, axis=0)
    den = da[:, None, 0] * db[None, :, 1] - da[:, None, 1] * db[None, :, 0]
    w = b0[None] - a0[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        s = (w[..., 0] * db[None, :, 1] - w[..., 1] * db[None, :, 0]) / den
        t = (w[..., 0] * da[:, None, 1] - w[..., 1] * da[:, None, 0]) / den
    ok = (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1) & (np.abs(den) > 1e-16)
    I, J = np.where(ok)
    if not len(I):
        return None
    X = a0[I] + s[I, J][:, None] * da[I]
    m = np.argmin(np.linalg.norm(X - near, axis=1))
    return I[m] + s[I[m], J[m]], J[m] + t[I[m], J[m]], X[m]


def at_param(P, s):
    i = min(int(np.floor(s)), len(P) - 2)
    return P[i] + (s - i) * (P[i + 1] - P[i])


def cut_polyline(P, s0, s1):
    i0, i1 = int(np.floor(s0)) + 1, int(np.ceil(s1))
    return np.vstack([at_param(P, s0), P[i0:i1], at_param(P, s1)])


def rib_ends(M, strips):
    """Where every segment's strip ends, as a plan cut line per end: the mitre line through the crossings of the left
    and of the right edges where the rib continues through a node, else the geodesic through the end node."""
    segs, X = M['segs'], M['X']
    ends = {}
    for chain in M['lines']:
        for (k1, rev1), (k2, rev2) in zip(chain[:-1], chain[1:]):
            g1, g2 = strips[k1]['grid'], strips[k2]['grid']
            # chain direction: the left side of the chain is the left (+n) side of a segment that is not reversed
            L1, R1 = (g1[-1], g1[0]) if not rev1 else (g1[0], g1[-1])
            L2, R2 = (g2[-1], g2[0]) if not rev2 else (g2[0], g2[-1])
            node = X[segs[k1][0 if rev1 else 2]]
            cl, cr = crossing(L1, L2, node), crossing(R1, R2, node)
            if cl is None or cr is None:
                continue
            line = (cl[2], cr[2])
            ends[(k1, 0 if rev1 else 1)] = line; ends[(k2, 1 if rev2 else 0)] = line
    return ends


def rib_surface_grid(M, k, st, ends, m=None):
    """The rib strip of segment k cut at both ends: rows x m plan points."""
    r = M['ribs'][k]; g = st['grid']; u = st['u']
    out = []
    for i in range(len(g)):
        P = g[i]; lim = []
        for end, uu in ((0, 0.0), (1, r['L'])):
            if (k, end) in ends:
                a, b = ends[(k, end)]
                c = crossing(P, np.vstack([a + 5 * (a - b), b + 5 * (b - a)]), 0.5 * (a + b))
                lim.append(c[0] if c is not None else np.interp(uu, u, np.arange(len(u))))
            else:
                lim.append(np.interp(uu, u, np.arange(len(u))))
        out.append(cut_polyline(P, min(lim), max(lim)))
    m = m or max(8, int(np.ceil(max(arclen(o)[-1] for o in out) / 0.02)) + 1)
    return np.stack([resample(o, m) for o in out])


# ---------------------------------------------------------------------------------------------- patches
def arclen(P):
    return np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]


def resample(P, n, S=None):
    s = arclen(S.point(P) if S is not None else P)
    t = np.linspace(0, s[-1], n)
    return np.column_stack([np.interp(t, s, P[:, c]) for c in range(P.shape[1])])


def seg_of(M, p, q):
    for k, (a, e, b) in enumerate(M['segs']):
        if {p, q} == {a, b}:
            return k
    return None


def patch_sides(M, f, strips, ext=EXT):
    """The outline of patch f in plan: the inner rib edges (left or right geodesic edge of each rib) and the support
    lines, cut at their crossings. A piece squeezed out by its neighbours (a short support line between two converging
    ribs) is dropped. Returns the pieces (kind, rib or None, plan polyline) in order, counter-clockwise."""
    cls, X = M['cls'], M['X']; p = M['patches'][f]
    C = [v for v in p['poly'] if cls[v] != 'E']
    cen = p['V'][:p['nb'], :2].mean(0)
    pieces = []
    for v, w in zip(C, C[1:] + C[:1]):
        k = seg_of(M, v, w)
        if k is None:
            n = max(2, int(np.linalg.norm(X[w] - X[v]) / DS) + 1)
            pieces.append(['support', None, X[v] + np.outer(np.linspace(0, 1, n), X[w] - X[v])])
        else:
            r = M['ribs'][k]; g = strips[k]['grid']
            E = g[-1] if (cen - r['A']) @ r['n'] > 0 else g[0]
            if np.linalg.norm(r['A'] - X[v]) > 1e-9:          # runs from b to a
                E = E[::-1]
            pieces.append(['rib', k, E.copy()])
    i = 0
    while i < len(pieces) and len(pieces) > 1:                # one support line per run of supports
        j = (i + 1) % len(pieces)
        if pieces[i][0] == 'support' and pieces[j][0] == 'support':
            pieces[i][2] = np.vstack([pieces[i][2], pieces[j][2][1:]]); del pieces[j]; del C[j]
            i = 0; continue
        i += 1
    for pc in pieces:                                         # support lines carried on too
        if pc[0] == 'support':
            P = pc[2]; d0 = P[0] - P[1]; d1 = P[-1] - P[-2]
            pc[2] = np.vstack([P[0] + ext * d0 / np.linalg.norm(d0), P, P[-1] + ext * d1 / np.linalg.norm(d1)])
    H = [X[c] for c in C]
    while True:
        n = len(pieces); cuts = [dict() for _ in range(n)]
        for i in range(n):
            j = (i + 1) % n
            c = crossing(pieces[i][2], pieces[j][2], H[j])
            if c is None:
                raise RuntimeError(f'patch {f}: pieces {i} and {j} do not cross')
            cuts[i]['end'] = c[0]; cuts[j]['start'] = c[1]
        bad = [i for i in range(n) if cuts[i]['end'] <= cuts[i]['start']]
        if not bad:
            break
        i = bad[0]
        hint = 0.5 * (H[i] + H[(i + 1) % n])
        del pieces[i]; del H[i]; H[i % len(H)] = hint
    return [(pc[0], pc[1], cut_polyline(pc[2], cuts[i]['start'], cuts[i]['end'])) for i, pc in enumerate(pieces)]


def four_sides(pieces):
    """Four sides for the patch surface: neighbouring pieces at the flattest corner are joined until four are left."""
    sides = [pc[2] for pc in pieces]; kinds = [pc[0] for pc in pieces]
    while len(sides) > 4:
        ang = []
        for i in range(len(sides)):
            a = sides[i][-2] - sides[i][-1]; b = sides[(i + 1) % len(sides)][1] - sides[(i + 1) % len(sides)][0]
            ang.append(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))
        i = int(np.argmax(ang)); j = (i + 1) % len(sides)
        sides[i] = np.vstack([sides[i], sides[j][1:]]); kinds[i] += '+' + kinds[j]
        del sides[j]; del kinds[j]
    return sides, kinds


def coons_grid(S, sides, h=0.02):
    """Coons map in plan of the four sides (s0: c0->c1, s1: c1->c2, s2: c2->c3, s3: c3->c0), each resampled by its
    arc length on S; returns the plan grid (nu x nv x 2)."""
    s0, s1, s2, s3 = sides
    Ls = [arclen(S.point(s))[-1] for s in sides]
    nu = max(4, int(np.ceil(max(Ls[0], Ls[2]) / h)) + 1); nv = max(4, int(np.ceil(max(Ls[1], Ls[3]) / h)) + 1)
    B0 = resample(s0, nu, S); T0 = resample(s2[::-1], nu, S); L0 = resample(s3[::-1], nv, S); R0 = resample(s1, nv, S)
    u = np.linspace(0, 1, nu)[:, None, None]; v = np.linspace(0, 1, nv)[None, :, None]
    return ((1 - v) * B0[:, None] + v * T0[:, None] + (1 - u) * L0[None] + u * R0[None]
            - ((1 - u) * (1 - v) * B0[0] + u * (1 - v) * B0[-1] + (1 - u) * v * T0[0] + u * v * T0[-1]))


# ---------------------------------------------------------------------------------------------- skeleton
TILE_W = 0.065                # tile width: the cells of an edge quad hold one tile each, laid across the rib
JOINT = 0.010
JOINT_MIN, JOINT_MAX = 0.005, 0.015
WALL_X = dg.WALL_X
FACADE = (71, 74)


def edge_rows(st, end):
    """Right and left edge rows of a strip going away from its end 0 (anchor a) or 1 (anchor b), as (polyline, u)."""
    g, u = st['grid'], st['u']
    if end == 0:
        return (g[0], u), (g[-1], u)
    return (g[-1][::-1], u[::-1]), (g[0][::-1], u[::-1])


def u_of(Pu, sidx):
    P, u = Pu
    i = min(int(np.floor(sidx)), len(u) - 2)
    return u[i] + (sidx - i) * (u[i + 1] - u[i])


def ruling(st, u):
    """The geodesic across the strip at centreline distance u: plan points from the right edge to the left edge."""
    g, uu = st['grid'], st['u']
    return np.array([[np.interp(u, uu, g[i][:, c]) for c in range(2)] for i in range(len(g))])


def edge_between(st, side, u0, u1):
    """The left (side=1) or right (side=0) edge of a strip between centreline distances u0 < u1."""
    P = st['grid'][-1 if side else 0]; uu = st['u']
    inner = (uu > u0) & (uu < u1)
    return np.vstack([[np.interp(u0, uu, P[:, c]) for c in range(2)], P[inner], [np.interp(u1, uu, P[:, c]) for c in range(2)]])


def skeleton(M, strips, pieces):
    """compas_skeleton-style decomposition of the shell on S: node faces at the rib crossings, one edge quad per rib
    segment (one tile wide, from node face to node face, split into cells of exactly one tile and one joint), and the
    patch faces inside. All boundaries are rib edges (geodesic offsets on S) or geodesic rulings across the ribs."""
    segs, X, cls = M['segs'], M['X'], M['cls']
    inc = {}
    for k, (a, e, b) in enumerate(segs):
        inc.setdefault(a, []).append((k, 0)); inc.setdefault(b, []).append((k, 1))
    away = lambda k, end: M['ribs'][k]['d'] * (1 if end == 0 else -1)
    corner = {}                                  # (k, end, side) -> distance u from the node along the rib to the corner
    node_corners = {}
    for v, ks in inc.items():
        ks = sorted(ks, key=lambda ke: np.arctan2(*away(*ke)[::-1]))
        cs = []
        if len(ks) > 1:
            for i, (kA, eA) in enumerate(ks):
                kB, eB = ks[(i + 1) % len(ks)]
                dA, dB = away(kA, eA), away(kB, eB)
                th = np.degrees(np.arctan2(dA[0] * dB[1] - dA[1] * dB[0], dA @ dB)) % 360
                _, AL = edge_rows(strips[kA], eA); BR, _ = edge_rows(strips[kB], eB)
                if abs(th - 180) < 5:
                    uA = 0.0 if eA == 0 else M['ribs'][kA]['L']; uB = 0.0 if eB == 0 else M['ribs'][kB]['L']
                    pA = ruling(strips[kA], uA)[-1 if eA == 0 else 0]; pB = ruling(strips[kB], uB)[0 if eB == 0 else -1]
                    c = (None, None, 0.5 * (pA + pB)); sa = sb = None
                    corner[(kA, eA, 'L')] = 0.0; corner[(kB, eB, 'R')] = 0.0
                else:
                    c = crossing(AL[0], BR[0], X[v])
                    corner[(kA, eA, 'L')] = abs(u_of(AL, c[0]) - (0.0 if eA == 0 else M['ribs'][kA]['L']))
                    corner[(kB, eB, 'R')] = abs(u_of(BR, c[1]) - (0.0 if eB == 0 else M['ribs'][kB]['L']))
                cs.append(((kA, eA), (kB, eB), c[2]))
        node_corners[v] = (ks, cs)
    # feet: ribs to different supports whose facing edges cross before the support line (the patch lost that piece)
    feet = []
    for f, pcs in pieces.items():
        n = len(pcs)
        for i in range(n):
            (ka, A, PA), (kb, B, PB) = pcs[i], pcs[(i + 1) % n]
            if ka != 'rib' or kb != 'rib' or set(segs[A][::2]) & set(segs[B][::2]):
                continue
            c = PA[-1]
            ends = []
            for k in (A, B):
                e = 0 if cls[segs[k][0]] == 'S' and np.linalg.norm(X[segs[k][0]] - c) < np.linalg.norm(X[segs[k][2]] - c) else 1
                t, side = edge_distance(M, strips, k, e, c)
                corner[(k, e, side)] = max(corner.get((k, e, side), 0.0), t)
                ends.append((k, e, side))
            feet.append(dict(patch=f, ends=ends, c=c))
    # edge quads: from the farther corner at each end, a whole number of cells of one tile and one joint
    quads = {}
    for k, r in enumerate(M['ribs']):
        a, _, b = segs[k]
        lo = max(corner.get((k, 0, 'L'), 0.0), corner.get((k, 0, 'R'), 0.0))
        hi = r['L'] - max(corner.get((k, 1, 'L'), 0.0), corner.get((k, 1, 'R'), 0.0))
        for end, node in ((0, a), (1, b)):       # supports on the wall or the facade: the quad stops where both edges are inside
            if cls[node] == 'S' and len(inc[node]) == 1:
                wall = wall_line(M, node)
                if wall is not None:
                    m_, c_ = wall
                    us = []
                    for row in (strips[k]['grid'][0], strips[k]['grid'][-1]):
                        h_ = row @ m_ - c_
                        sgn = np.sign(h_[np.argmin(np.abs(strips[k]['u'] - r['L'] / 2))])
                        ins = np.where(np.sign(h_) == sgn)[0]
                        us.append(strips[k]['u'][ins.min()] if end == 0 else strips[k]['u'][ins.max()])
                    if end == 0: lo = max(lo, max(us))
                    else: hi = min(hi, min(us))
        L = hi - lo
        cand = [n for n in range(1, int(L / (TILE_W + JOINT_MIN)) + 2) if JOINT_MIN <= L / n - TILE_W <= JOINT_MAX]
        if cand:                                   # whole tiles, the joint evened out within the mortar tolerance
            n = min(cand, key=lambda n: abs(L / n - TILE_W - JOINT))
        else:                                      # else whole tiles with 10 mm joints, the rest to both ends
            n = max(1, int(L // (TILE_W + JOINT))); rest = L - n * (TILE_W + JOINT)
            lo, hi = lo + rest / 2, hi - rest / 2
        uc = np.linspace(lo, hi, n + 1)
        quads[k] = dict(lo=lo, hi=hi, n=n, joint=(hi - lo) / n - TILE_W, u=uc, rulings=[ruling(strips[k], x) for x in uc])
    # node faces: around each node, counter-clockwise: out along the right edge of a rib from the corner before it to
    # its quad end, across the quad end, back along its left edge to the corner after it, and on to the next rib
    def side_path(k, e, side, t0, t1):
        """Edge `side` ('R' or 'L', looking away from end e) of rib k from distance t0 to t1 from that end."""
        r = M['ribs'][k]; idx = (0 if side == 'R' else 1) if e == 0 else (1 if side == 'R' else 0)
        u0, u1 = (t0, t1) if e == 0 else (r['L'] - t0, r['L'] - t1)
        E = edge_between(strips[k], idx, min(u0, u1), max(u0, u1))
        return E if u0 <= u1 else E[::-1]

    def end_ruling(k, e):
        """Quad end of rib k at end e, from its right to its left edge (looking away from that end)."""
        q = quads[k]
        return q['rulings'][0] if e == 0 else q['rulings'][-1][::-1]

    def t_end(k, e):
        q = quads[k]; return q['lo'] if e == 0 else M['ribs'][k]['L'] - q['hi']
    faces = {}
    for v, (ks, cs) in node_corners.items():
        if len(ks) < 2:
            continue
        poly = []
        for i, (k, e) in enumerate(ks):
            poly += [side_path(k, e, 'R', corner[(k, e, 'R')], t_end(k, e)), end_ruling(k, e),
                     side_path(k, e, 'L', t_end(k, e), corner[(k, e, 'L')]), cs[i][2][None]]
        faces[('node', v)] = dedupe(np.vstack(poly))
    # leg feet: ribs landing on neighbouring supports, chained by the crossings of their facing edges. The face runs
    # like a node face around the crossings, and is closed below by the outer edges down to the supports
    foot_ends = set()
    chains = []
    for ft in feet:
        chains.append([ft])
    merged = True
    while merged:
        merged = False
        for i in range(len(chains)):
            for j in range(i + 1, len(chains)):
                ei = {(k, e) for ft in chains[i] for k, e, _ in ft['ends']}; ej = {(k, e) for ft in chains[j] for k, e, _ in ft['ends']}
                if ei & ej:
                    chains[i] += chains.pop(j); merged = True; break
            if merged:
                break
    for ci, ch in enumerate(chains):
        ends = sorted({(k, e) for ft in ch for k, e, _ in ft['ends']})
        foot_ends |= set(ends)
        cen = np.mean([X[segs[k][0 if e == 0 else 2]] for k, e in ends], axis=0)
        up = np.mean([away(k, e) for k, e in ends], axis=0); up /= np.linalg.norm(up)
        side_of = lambda ke: float(dg.cross2(up, X[segs[ke[0]][0 if ke[1] == 0 else 2]] - cen))
        ends = sorted(ends, key=side_of)          # from right to left, looking up the leg
        poly = []
        # left-most rib: up its left (outer) edge; then for each rib from left to right: ruling, edge down to the crossing
        kl, el = ends[-1]
        poly.append(side_path(kl, el, 'L', 0.0, t_end(kl, el)))
        for idx in range(len(ends) - 1, -1, -1):
            k, e = ends[idx]
            R_ = end_ruling(k, e)[::-1]           # left to right
            poly.append(R_)
            if idx > 0:
                poly.append(side_path(k, e, 'R', t_end(k, e), corner.get((k, e, 'R'), 0.0)))
                kn, en = ends[idx - 1]
                poly.append(side_path(kn, en, 'L', corner.get((kn, en, 'L'), 0.0), t_end(kn, en)))
        kr, er = ends[0]
        poly.append(side_path(kr, er, 'R', t_end(kr, er), 0.0))
        P = dedupe(np.vstack(poly))
        faces[('foot', ci)] = P if signed_area(P) > 0 else P[::-1]
    for k, r in enumerate(M['ribs']):            # ends against the wall or the facade
        for e, node in ((0, segs[k][0]), (1, segs[k][2])):
            if cls[node] != 'S' or len(inc[node]) != 1 or wall_line(M, node) is None or (k, e) in foot_ends:
                continue
            m_, c_ = wall_line(M, node)
            ends = []
            for side in ('R', 'L'):
                E = side_path(k, e, side, t_end(k, e), -EXT + 1e-6)
                h_ = E @ m_ - c_
                j = np.where(np.sign(h_) != np.sign(h_[0]))[0]
                if not len(j):
                    ends.append(E); continue
                j = j[0]; lam = h_[j - 1] / (h_[j - 1] - h_[j])
                ends.append(np.vstack([E[:j], E[j - 1] + lam * (E[j] - E[j - 1])]))
            P = dedupe(np.vstack([end_ruling(k, e)[::-1], ends[0], ends[1][::-1]]))
            if len(P) >= 3 and abs(signed_area(P)) > 1e-6:
                faces[('wall', k, e)] = P if signed_area(P) > 0 else P[::-1]
    return dict(quads=quads, faces=faces, feet=feet, corner=corner)


def dedupe(P, tol=1e-7):
    keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > tol]
    P = P[keep]
    return P[:-1] if np.linalg.norm(P[0] - P[-1]) < tol else P


def signed_area(P):
    x, y = P[:, 0], P[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def edge_distance(M, strips, k, e, c):
    """Distance from end e of rib k, along its centreline, of the ruling through the plan point c on one of its edges,
    and which edge ('R' or 'L', looking away from that end)."""
    st = strips[k]; best = None
    for idx in (0, -1):
        P = st['grid'][idx]; A, D = P[:-1], np.diff(P, axis=0)
        t = np.clip(((c - A) * D).sum(1) / np.maximum((D ** 2).sum(1), 1e-30), 0, 1)
        dist = np.linalg.norm(A + t[:, None] * D - c, axis=1); i = int(np.argmin(dist))
        if best is None or dist[i] < best[0]:
            best = (dist[i], st['u'][i] + t[i] * (st['u'][i + 1] - st['u'][i]), idx)
    _, u, idx = best
    L = M['ribs'][k]['L']
    side = ('R' if idx == 0 else 'L') if e == 0 else ('L' if idx == 0 else 'R')
    return (u if e == 0 else L - u), side


def wall_line(M, node):
    """(m, c): the plan line m . x = c of the wall or the facade a support stands on, or None."""
    X = M['X']
    if abs(X[node][0] - WALL_X) < 0.01:
        return np.array([1.0, 0.0]), WALL_X
    if node in FACADE:
        p, q = X[FACADE[0]], X[FACADE[1]]; d = (q - p) / np.linalg.norm(q - p); m = np.array([-d[1], d[0]])
        return m, m @ p
    return None


# ---------------------------------------------------------------------------------------------- B-spline fits
def clamped(n_spans, deg=3):
    return np.r_[[0.0] * deg, np.linspace(0, 1, n_spans + 1), [1.0] * deg]


def fit_grid(P, span_u, span_v, deg_v=3):
    """Bicubic (degree deg_v across) B-spline surface through a grid of 3D points P (nu x nv x 3), parameters by mean
    chord length; separable least squares (exact for data on the grid). Returns (ku, kv, CV) and the max error."""
    nu, nv = P.shape[:2]
    su = arclen(P[:, nv // 2]); su /= su[-1]
    sv = arclen(P[nu // 2]); sv /= sv[-1]
    ku = clamped(span_u); kv = clamped(span_v, deg_v)
    Bu = BSpline.design_matrix(np.clip(su, 0, 1), ku, 3).toarray(); Bv = BSpline.design_matrix(np.clip(sv, 0, 1), kv, deg_v).toarray()
    Pu, Pv = np.linalg.pinv(Bu), np.linalg.pinv(Bv)
    CV = np.einsum('ia,abk,jb->ijk', Pu, P, Pv)
    E = np.einsum('ai,ijk,bj->abk', Bu, CV, Bv) - P
    return dict(ku=ku, kv=kv, CV=CV, du=3, dv=deg_v), float(np.linalg.norm(E, axis=2).max())


def eval_surface(F, n=(30, 10)):
    u = np.linspace(0, 1, n[0]); v = np.linspace(0, 1, n[1])
    Bu = BSpline.design_matrix(u, F['ku'], F['du']).toarray(); Bv = BSpline.design_matrix(v, F['kv'], F['dv']).toarray()
    return np.einsum('ai,ijk,bj->abk', Bu, F['CV'], Bv)


# ---------------------------------------------------------------------------------------------- the scheme
def apply(M, log=print):
    """Put the scheme into the develop_geometry model M: S (M['S']), the rib frames and edges from S, the falsework
    under them, the patch meshes lifted onto S, and the patch outlines (M['scheme_pieces'])."""
    S = Shell(M['fair']['V'])
    if log:
        e = np.abs(S.err)
        log(f'S: bicubic B-spline height field, {S.C.shape[0]} x {S.C.shape[1]} control points, knots every {S_KNOT * 1000:.0f} mm;'
            f' to the faired surface rms {np.sqrt(np.mean(e ** 2)) * 1000:.2f} mm, p99 {np.percentile(e, 99) * 1000:.2f} mm, max {e.max() * 1000:.1f} mm')
    strips = [rib_strip(S, r) for r in M['ribs']]
    pieces = {f: patch_sides(M, f, strips) for f in sorted(M['patches'])}
    for k, r in enumerate(M['ribs']):                    # rib frames from S at the rib samples
        st = strips[k]; u = r['u']
        idx = [int(np.argmin(np.abs(st['u'] - x))) for x in u]
        r['P'] = S.point(r['A'] + np.outer(u, r['d']))
        r['t'], r['b'], r['N'] = st['T'][idx], st['B'][idx], st['N'][idx]
        r['sigma'] = r['b'][:, 2] / np.linalg.norm(r['b'][:, :2], axis=1)
        r['left'], r['right'] = S.point(st['grid'][-1][idx]), S.point(st['grid'][0][idx])
        Nl, Nr = S.normal(st['grid'][-1][idx]), S.normal(st['grid'][0][idx])
        r['left_in'], r['right_in'] = r['left'] - dg.C_INTRADOS * Nl, r['right'] - dg.C_INTRADOS * Nr
    for p in M['patches'].values():
        p['V'][:, 2] = S.f(p['V'])
    M['fair']['V'][:, 2] = S.f(M['fair']['V'])
    M['walls'] = dg.falsework(M['D'], M['segs'], M['ribs'], M['cls'], M['X'])
    M['S'], M['scheme_strips'], M['scheme_pieces'] = S, strips, pieces
    if log:
        twist = [np.degrees(np.ptp(np.arctan(r['sigma']))) for r in M['ribs']]
        log(f'falsework: {len(M["walls"])} planar stud walls, {sum(len(w["studs"]) for w in M["walls"])} studs;'
            f' rib twist along a segment median {np.median(twist):.0f} deg, max {np.max(twist):.0f} deg')
    return M


def build(log=print):
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        M = dg.main()
    apply(M, log)
    S, strips = M['S'], M['scheme_strips']
    sk = skeleton(M, strips, M['scheme_pieces'])
    ribs = {}
    for k, q in sk['quads'].items():                   # edge quads: one knot span per tile cell
        uu = np.linspace(q['lo'], q['hi'], 4 * q['n'] + 1)
        G = np.stack([ruling(strips[k], x) for x in uu], axis=1)     # rows x m
        P3 = np.stack([S.point(row) for row in G])
        F, err = fit_grid(np.transpose(P3, (1, 0, 2)), q['n'], 1, deg_v=3)
        ribs[k] = dict(grid=G, P3=P3, nurbs=F, fit=err, n=q['n'], joint=q['joint'])
    J = np.array([q['joint'] for q in sk['quads'].values()])
    log(f'skeleton: {len(ribs)} edge quads of one tile (140 mm) across, {sum(q["n"] for q in sk["quads"].values())} cells of one tile'
        f' and one joint ({J.min() * 1000:.1f}-{J.max() * 1000:.1f} mm); {sum(1 for k in sk["faces"] if k[0] == "node")} node faces,'
        f' {sum(1 for k in sk["faces"] if k[0] == "foot")} leg feet, {sum(1 for k in sk["faces"] if k[0] == "wall")} wall ends;'
        f' edge quad surfaces fit to their strips within {max(r["fit"] for r in ribs.values()) * 1000:.2f} mm')
    patches = {}
    for f in sorted(M['patches']):
        pieces = M['scheme_pieces'][f]
        sides, kinds = four_sides(pieces)
        G = coons_grid(S, sides)
        P3 = S.point(G.reshape(-1, 2)).reshape(G.shape[0], G.shape[1], 3)
        L = [arclen(S.point(s))[-1] for s in sides]
        F, err = fit_grid(P3, max(2, int(np.ceil(max(L[0], L[2]) / PATCH_SPAN))), max(2, int(np.ceil(max(L[1], L[3]) / PATCH_SPAN))))
        Q = eval_surface(F, (60, 60)).reshape(-1, 3)
        dev = Q[:, 2] - S.f(Q[:, :2])
        patches[f] = dict(pieces=pieces, sides=sides, kinds=kinds, grid=G, P3=P3, nurbs=F, fit=err, dev=float(np.abs(dev).max()))
        log(f'  P{f}: sides {" | ".join(kinds)}; surface {F["CV"].shape[0]} x {F["CV"].shape[1]} control points,'
            f' off S at most {patches[f]["dev"] * 1000:.2f} mm')
    return dict(M=M, S=S, strips=strips, ribs=ribs, patches=patches, skeleton=sk)


# ---------------------------------------------------------------------------------------------- export (laika)
def to_laika(F):
    """A laika NurbsSurface from a fit (clamped knots: laika stores order + cv_count - 2 knots, no end repeats)."""
    from laika_py import NurbsSurface, Point
    CV = F['CV']; nu, nv = CV.shape[:2]
    srf = NurbsSurface()
    srf.create_raw(3, False, F['du'] + 1, F['dv'] + 1, nu, nv)
    for d, kn in ((0, F['ku'][1:-1]), (1, F['kv'][1:-1])):
        for i, x in enumerate(kn):
            srf.set_nurbsknot(d, i, float(x))
    for i in range(nu):
        for j in range(nv):
            srf.set_cv(i, j, Point(*map(float, CV[i, j])))
    return srf


def sub_surface(S, P, pad=0.0):
    """The part of S over the plan box of P as a fit dict (its own knot spans, unclamped; same surface there)."""
    k = 3; out = {}
    for d, (t, lo, hi) in enumerate(((S.ku, P[:, 0].min() - pad, P[:, 0].max() + pad), (S.kv, P[:, 1].min() - pad, P[:, 1].max() + pad))):
        ja = max(k, int(np.searchsorted(t, lo, side='right')) - 1); jb = min(len(t) - k - 2, int(np.searchsorted(t, hi, side='right')) - 1)
        out[d] = (t[ja - k:jb + k + 2], slice(ja - k, jb + 1))
    C = S.C[out[0][1], out[1][1]]
    gu = np.array([out[0][0][i + 1:i + 4].mean() for i in range(C.shape[0])])
    gv = np.array([out[1][0][j + 1:j + 4].mean() for j in range(C.shape[1])])
    CV = np.stack(np.broadcast_arrays(gu[:, None], gv[None, :], C), axis=-1)
    return dict(ku=out[0][0], kv=out[1][0], CV=CV, du=3, dv=3)


def write_step(scheme, path):
    """One open shell (AP214, millimetres) written by laika: the edge quads and patch surfaces as untrimmed faces, the
    node faces, leg feet and wall ends as S trimmed by their outline (S is a height field, so its UV is the plan)."""
    from laika_py import NurbsCurve, NurbsSurfaceTrimmed, Point
    from laika_py.file_step import write_file_step_nurbssurfaces_trimmed
    faces = []
    for F in [r['nurbs'] for r in scheme['ribs'].values()] + [p['nurbs'] for p in scheme['patches'].values()]:
        loop = NurbsCurve.create(False, 1, [Point(0, 0, 0), Point(1, 0, 0), Point(1, 1, 0), Point(0, 1, 0), Point(0, 0, 0)])
        faces.append(NurbsSurfaceTrimmed.create(to_laika(dict(F, CV=1000.0 * F['CV'])), loop))
    for key, P in scheme['skeleton']['faces'].items():
        F = sub_surface(scheme['S'], P, 0.01)
        F['CV'] = F['CV'] * [1000.0, 1000.0, 1000.0]
        F['ku'], F['kv'] = F['ku'] * 1000.0, F['kv'] * 1000.0        # parameters in mm too: UV = plan in mm
        loop = NurbsCurve.create(False, 1, [Point(float(x) * 1000, float(y) * 1000, 0) for x, y in np.vstack([P, P[:1]])])
        faces.append(NurbsSurfaceTrimmed.create(to_laika(F), loop))
    return write_file_step_nurbssurfaces_trimmed(faces, path)


def write_skeleton_obj(scheme, path):
    """The skeleton as a polygon mesh on S: edge-quad cells, node faces, leg feet, wall ends and patch faces."""
    S = scheme['S']; V, F, groups = [], [], []
    def add(P, g):
        P3 = S.point(P); i0 = len(V); V.extend(P3.tolist()); F.append(list(range(i0 + 1, i0 + len(P3) + 1))); groups.append(g)
    for k, q in scheme['skeleton']['quads'].items():
        for i in range(q['n']):
            R0, R1 = q['rulings'][i], q['rulings'][i + 1]
            add(np.vstack([R0[[0, -1]], R1[[-1, 0]]]), f'rib_R{k + 1:02d}')
    for key, P in scheme['skeleton']['faces'].items():
        add(P, '_'.join(map(str, key)))
    for f, p in scheme['patches'].items():
        add(np.vstack([pc[2][:-1] for pc in p['pieces']]), f'patch_P{f}')
    with open(path, 'w') as fh:
        fh.write('# MADA skeleton on S (metres)\n')
        for v in V:
            fh.write('v %.6f %.6f %.6f\n' % tuple(v))
        cur = None
        for face, g in zip(F, groups):
            if g != cur:
                fh.write(f'g {g}\n'); cur = g
            fh.write('f ' + ' '.join(map(str, face)) + '\n')


def write_iges(scheme, path):
    """Surfaces, rib centrelines and edges, and the masonite profile outlines (IGES 5.3, metres)."""
    from iges import IgesWriter
    from export_fabrication import profile_outline
    w = IgesWriter()
    for F in [r['nurbs'] for r in scheme['ribs'].values()] + [p['nurbs'] for p in scheme['patches'].values()]:
        w.surface(F['CV'].shape[0], F['CV'].shape[1], F['du'], F['dv'], F['ku'], F['kv'], F['CV'].tolist())
    for k, r in enumerate(scheme['M']['ribs']):
        for C in (r['P'], r['left'], r['right']):
            w.polyline(C)
    for P in scheme.get('skeleton', {}).get('faces', {}).values():      # node faces, leg feet, wall ends: outlines on S
        P3 = scheme['S'].point(P); w.polyline(np.vstack([P3, P3[:1]]))
    for wall in scheme['M']['walls']:
        for nm in ('L', 'R'):
            P3, _ = profile_outline(wall, nm)
            if P3 is not None:
                w.polyline(np.vstack([P3, P3[:1]]))
    w.write(path)


if __name__ == '__main__':
    lp = os.environ.get('LAIKA_PY')
    if lp:
        sys.path.insert(0, lp)
    sc = build()
