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
JOINT = dg.JOINT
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


def skeleton(M, strips, pieces, prev=None):
    """compas_skeleton-style decomposition of the shell on S: node faces at the rib crossings, one edge quad per rib
    segment (one tile wide, from node face to node face, split into cells of exactly one tile and one joint), and the
    patch faces inside. All boundaries are rib edges (geodesic offsets on S) or geodesic rulings across the ribs."""
    segs, X, cls, S = M['segs'], M['X'], M['cls'], M['S']
    inc = {}
    for k, (a, e, b) in enumerate(segs):
        inc.setdefault(a, []).append((k, 0)); inc.setdefault(b, []).append((k, 1))
    away = lambda k, end: M['ribs'][k]['d'] * (1 if end == 0 else -1)
    corner = {}                                  # (k, end, side) -> distance u from the node along the rib to the corner
    node_corners = {}
    for v, ks in inc.items():
        ks = sorted(ks, key=lambda ke: np.arctan2(*away(*ke)[::-1]))
        cs = []
        if prev is not None:                     # corners kept from the first pass (the network goes through them)
            node_corners[v] = (ks, cs)
            continue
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
                    if th > 180 and np.linalg.norm(c[2] - X[v]) > MITRE * HALF:   # the outside of a sharp bend: chamfer
                        c = (None, None, None)
                        corner[(kA, eA, 'L')] = 0.0; corner[(kB, eB, 'R')] = 0.0
                    else:
                        uA, uB = u_of(AL, c[0]), u_of(BR, c[1])            # signed: a mitre lies behind the end
                        corner[(kA, eA, 'L')] = uA if eA == 0 else M['ribs'][kA]['L'] - uA
                        corner[(kB, eB, 'R')] = uB if eB == 0 else M['ribs'][kB]['L'] - uB
                cs.append(((kA, eA), (kB, eB), c[2]))
        node_corners[v] = (ks, cs)
    # feet: ribs to different supports whose facing edges cross before the support line (the patch lost that piece)
    feet = []
    if prev is not None:
        corner, feet = dict(prev['corner']), list(prev['feet'])
    for f, pcs in (pieces.items() if prev is None else []):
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
                corner[(k, e, side)] = max(corner[(k, e, side)], t) if (k, e, side) in corner else t   # signed
                ends.append((k, e, side))
            feet.append(dict(patch=f, ends=ends, c=c))
    # edge quads: each end is the chord between the corners of its two edges (the edge crossings: sharp corners for
    # the patches and convex node faces); against the wall or the facade the chord lies on the wall line. The quad is
    # split into a whole number of cells of one tile and one joint, measured along each edge on S, so a skewed end is
    # taken up by the joints fanning out (5-15 mm) over the cells.
    quads = {}
    for k, r in enumerate(M['ribs']):
        a, _, b = segs[k]
        st = strips[k]
        # (row, end) -> u of the quad end on that edge; row 0 = right edge, -1 = left edge
        uend = {(0, 0): corner.get((k, 0, 'R'), 0.0), (-1, 0): corner.get((k, 0, 'L'), 0.0),
                (0, 1): r['L'] - corner.get((k, 1, 'L'), 0.0), (-1, 1): r['L'] - corner.get((k, 1, 'R'), 0.0)}
        for end, node in ((0, a), (1, b)):       # supports on the wall or the facade: the quad ends on the wall line
            if cls[node] == 'S' and len(inc[node]) == 1:
                wall = wall_line(M, node)
                if wall is not None:
                    m_, c_ = wall
                    for row in (0, -1):
                        P = st['grid'][row]; h_ = P @ m_ - c_
                        sgn = np.sign(h_[np.argmin(np.abs(st['u'] - r['L'] / 2))])
                        mid = np.argmin(np.abs(st['u'] - r['L'] / 2))
                        j = np.where(np.sign(h_) != sgn)[0]
                        j = j[j < mid] if end == 0 else j[j > mid]
                        if not len(j):
                            continue
                        j = j.max() if end == 0 else j.min()
                        j0, j1 = (j, j + 1) if end == 0 else (j - 1, j)
                        lam = h_[j0] / (h_[j0] - h_[j1])
                        uw = st['u'][j0] + lam * (st['u'][j1] - st['u'][j0])
                        uend[(row, end)] = max(uend[(row, end)], uw) if end == 0 else min(uend[(row, end)], uw)
        # the tiles stay square to the rib: whole cells (one tile and one joint, the joint evened out within 5-15 mm)
        # between the square rulings just inside the two end chords; the skew of an end chord is a wedge cell there
        # (a cut tile), not a fan of turned tiles
        cg = st['grid'][len(st['grid']) // 2]                  # cells measured where layer 1 lies (below S)
        sc = arclen(S.point(cg) + CELL_LEVEL * S.normal(cg))
        s_of = lambda uu: np.interp(uu, st['u'], sc); u_of_s = lambda ss: np.interp(ss, sc, st['u'])
        ua = max(uend[(0, 0)], uend[(-1, 0)]); ub = min(uend[(0, 1)], uend[(-1, 1)])
        Lc = s_of(ub) - s_of(ua)
        cand = [n for n in range(1, int(Lc / (TILE_W + JOINT_MIN)) + 2) if JOINT_MIN <= Lc / n - TILE_W <= JOINT_MAX]
        if cand:
            n = min(cand, key=lambda n: abs(Lc / n - TILE_W - JOINT))
        else:                                      # whole tiles with 10 mm joints, the rest to both wedges
            n = max(1, int(Lc // (TILE_W + JOINT))); rest = Lc - n * (TILE_W + JOINT)
            ua, ub = u_of_s(s_of(ua) + rest / 2), u_of_s(s_of(ub) - rest / 2)
            Lc = s_of(ub) - s_of(ua)
        um = u_of_s(s_of(ua) + np.arange(n + 1) * Lc / max(n, 1))
        uR = list(um); uL = list(um); kinds = ['tile'] * n
        if max(abs(uend[(0, 0)] - ua), abs(uend[(-1, 0)] - ua)) > 1e-4:
            uR.insert(0, uend[(0, 0)]); uL.insert(0, uend[(-1, 0)]); kinds.insert(0, 'wedge')
        if max(abs(uend[(0, 1)] - ub), abs(uend[(-1, 1)] - ub)) > 1e-4:
            uR.append(uend[(0, 1)]); uL.append(uend[(-1, 1)]); kinds.append('wedge')
        uR, uL = np.array(uR), np.array(uL)
        rul = [ruling2(st, a_, b_) for a_, b_ in zip(uR, uL)]
        joint = Lc / n - TILE_W
        quads[k] = dict(lo=ua, hi=ub, n=n, joint=joint, joint_max=joint, u=um, uR=uR, uL=uL, rulings=rul, cells=kinds,
                        wedge=max(abs(uend[(0, 0)] - uend[(-1, 0)]), abs(uend[(0, 1)] - uend[(-1, 1)])))

    def end_ruling(k, e):
        """Quad end of rib k at end e, from its right to its left edge (looking away from that end)."""
        q = quads[k]
        return q['rulings'][0] if e == 0 else q['rulings'][-1][::-1]

    def low_polygon(pts):
        P = dedupe(np.array(pts))
        if len(P) < 3 or abs(signed_area(P)) < 1e-6:
            return None
        P = P if signed_area(P) > 0 else P[::-1]
        return P if is_convex(P) else hull(P)

    faces = {}
    for v, (ks, cs) in node_corners.items():     # node faces: the quad-end corners around the node (low, convex)
        if len(ks) < 2:
            continue
        pts = []
        for k, e in ks:
            R_ = end_ruling(k, e); pts += [R_[0], R_[-1]]
        P = low_polygon(pts)
        if P is not None:
            faces[('node', v)] = P
    # leg feet: ribs landing on neighbouring supports whose facing edges cross before the support line; the face is
    # the polygon of their quad ends, closed along the supports
    chains = [[ft] for ft in feet]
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
        cen = np.mean([X[segs[k][0 if e == 0 else 2]] for k, e in ends], axis=0)
        up = np.mean([away(k, e) for k, e in ends], axis=0); up /= np.linalg.norm(up)
        side_of = lambda ke: float(dg.cross2(up, X[segs[ke[0]][0 if ke[1] == 0 else 2]] - cen))
        pts = []
        for k, e in sorted(ends, key=side_of, reverse=True):     # from left to right, looking up the leg
            pts += list(end_ruling(k, e)[::-1][[0, -1]])
        P = low_polygon(pts)
        if P is not None:
            faces[('foot', ci)] = P
    return dict(quads=quads, faces=faces, feet=feet, corner=corner)


def hull(P):
    """Convex hull of plan points, counter-clockwise."""
    from scipy.spatial import ConvexHull
    return P[ConvexHull(P).vertices]


def simplify(P, tol=0.002):
    """Douglas-Peucker on a closed plan polygon: keep only the corners (straight sides within tol)."""
    def dp(Q):
        if len(Q) < 3:
            return Q
        a, b = Q[0], Q[-1]; d = b - a; L = np.linalg.norm(d)
        h = np.abs(dg.cross2(np.broadcast_to(d, Q.shape), Q - a)) / L if L > 1e-12 else np.linalg.norm(Q - a, axis=1)
        i = int(np.argmax(h))
        if h[i] <= tol:
            return np.vstack([a, b])
        return np.vstack([dp(Q[:i + 1])[:-1], dp(Q[i:])])
    i0 = int(np.argmax(np.linalg.norm(P - P.mean(0), axis=1)))       # start at an extreme point (a sure corner)
    Q = np.roll(P, -i0, axis=0)
    return dp(np.vstack([Q, Q[:1]]))[:-1]


def is_convex(P, tol=1e-9):
    n = len(P)
    return all(dg.cross2(P[i] - P[i - 1], P[(i + 1) % n] - P[i]) >= -tol for i in range(n))


CELL_LEVEL = -(dg.T_FILL / 2 + dg.BED + dg.TILE_T / 2) + (dg.C_REF if dg.REF_INTRADOS else 0.0)   # the layer-1 mid-surface below S (tiling.OFFSET[1]): the cells hold its tiles
QUAD_TOL = 0.005              # an edge quad: degree-2 fit of S within this


def ruling2_dense(st, uR, uL, m):
    """ruling2 with m points (a straight line in plan between the edges)."""
    R = ruling2(st, uR, uL)
    return R[0] + np.outer(np.linspace(0, 1, m), R[-1] - R[0])


def ruling2(st, uR, uL):
    """A straight cut across the strip (a straight line in plan, lifted onto S) from the right edge at uR to the left
    edge at uL."""
    g, uu = st['grid'], st['u']
    a = np.array([np.interp(uR, uu, g[0][:, c]) for c in range(2)]); b = np.array([np.interp(uL, uu, g[-1][:, c]) for c in range(2)])
    return a + np.outer(np.linspace(0, 1, len(g)), b - a)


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


def fit_grid(P, span_u, span_v, deg_v=3, deg_u=3, w_rows=None):
    """Bicubic (degree deg_v across) B-spline surface through a grid of 3D points P (nu x nv x 3), parameters by mean
    chord length; separable least squares (exact for data on the grid). Returns (ku, kv, CV) and the max error."""
    nu, nv = P.shape[:2]
    su = arclen(P[:, nv // 2]); su /= su[-1]
    sv = arclen(P[nu // 2]); sv /= sv[-1]
    ku = clamped(span_u, deg_u); kv = clamped(span_v, deg_v)
    Bu = BSpline.design_matrix(np.clip(su, 0, 1), ku, deg_u).toarray(); Bv = BSpline.design_matrix(np.clip(sv, 0, 1), kv, deg_v).toarray()
    if w_rows is None:
        Pu, Pv = np.linalg.pinv(Bu), np.linalg.pinv(Bv)
    else:                                              # weighted: the first and last rows and columns held
        wu = np.ones(nu); wu[[0, -1]] = w_rows; wv = np.ones(nv); wv[[0, -1]] = w_rows
        Pu = np.linalg.pinv(Bu * wu[:, None]) * wu[None, :]; Pv = np.linalg.pinv(Bv * wv[:, None]) * wv[None, :]
    CV = np.einsum('ia,abk,jb->ijk', Pu, P, Pv)
    E = np.einsum('ai,ijk,bj->abk', Bu, CV, Bv) - P
    return dict(ku=ku, kv=kv, CV=CV, du=deg_u, dv=deg_v), float(np.linalg.norm(E, axis=2).max())


def eval_surface(F, n=(30, 10)):
    u = np.linspace(0, 1, n[0]); v = np.linspace(0, 1, n[1])
    Bu = BSpline.design_matrix(u, F['ku'], F['du']).toarray(); Bv = BSpline.design_matrix(v, F['kv'], F['dv']).toarray()
    return np.einsum('ai,ijk,bj->abk', Bu, F['CV'], Bv)


# ---------------------------------------------------------------------------------------------- simple ribs
SIMPLE = True                 # refit S so that every rib is a simple strip (smooth centre curve, smoothly turning rulings)
ON_S = True                   # then everything on that one smooth S: rib edges geodesic offsets on S, quads and patches degree-2 fits of S
C_SPAN = 0.30                 # knot spacing of a rib centre curve
ROLL_DEG = 1                  # degree of the polynomial that gives the roll of the rulings along a rib (1: a uniform turn)
MITRE = 2.0                   # node corner on the outside of a bend: sharp (mitre) up to this many half widths, else chamfered


def rib_frame(S, r, Z, a, b, cls, ds=0.02):
    """The simple strip of rib r: centre heights a cubic B-spline (C_SPAN) fitted to S and through the node heights,
    rulings straight and square to the centre curve, rolled about it by a polynomial (ROLL_DEG) fitted to the roll of
    the tangent plane of S (leaving out the rounded tip at a point support). Returns u, the centre points and rulings."""
    from scipy.interpolate import make_lsq_spline
    L = r['L']
    u = np.linspace(0, L, max(8, int(np.ceil(L / ds)) + 1))
    C = r['A'] + np.outer(u, r['d'])
    z = S.f(C)
    n_sp = max(1, int(round(L / C_SPAN)))
    t = np.r_[[0.0] * 4, np.linspace(0, L, n_sp + 1)[1:-1], [L] * 4]
    w = np.ones_like(u); w[0] = w[-1] = 100.0
    z[0], z[-1] = Z[a], Z[b]
    spl = make_lsq_spline(u, z, t, k=3, w=w)
    zc, dz = spl(u), spl(u, 1)
    T = np.column_stack([np.outer(np.ones_like(u), r['d']), dz]); T /= np.linalg.norm(T, axis=1)[:, None]
    H = np.tile(np.r_[r['n'], 0.0], (len(u), 1))
    W = np.cross(T, H); W /= np.linalg.norm(W, axis=1)[:, None]
    BS = np.cross(S.normal(C), T)
    psi = np.arctan2((BS * W).sum(1), (BS * H).sum(1))
    keep = np.ones(len(u), bool)
    if cls[a] == 'S': keep &= u > 0.15
    if cls[b] == 'S': keep &= u < L - 0.15
    if keep.sum() < ROLL_DEG + 2: keep[:] = True
    coef = np.polyfit(u[keep], psi[keep], ROLL_DEG)
    psi_f = np.polyval(coef, u)
    B = np.cos(psi_f)[:, None] * H + np.sin(psi_f)[:, None] * W
    r['frame'] = dict(spl=spl, roll=coef)
    return u, np.column_stack([C, zc]), B, psi, psi_f


def ruled_strip(S, r, rows=ROWS, ext=EXT, ds=DS):
    """The simple strip of rib r as a strip grid (see rib_strip): straight rulings of half width HALF square to the
    centre curve, rolled by the fitted roll (held at its end values past the segment ends, where the centre runs on S).
    A straight line on a surface is a geodesic of it, so the edges are exact offsets on the strip surface."""
    L, fr = r['L'], r['frame']
    u = np.unique(np.r_[np.arange(-ext, L + ext, ds), 0.0, L, L + ext])
    C = r['A'] + np.outer(u, r['d'])
    inside = (u >= 0) & (u <= L)
    uc = np.clip(u, 0, L)
    z = np.where(inside, fr['spl'](uc), S.f(C) - S.f(r['A'] + np.outer(uc, r['d'])) + fr['spl'](uc))
    dz = np.where(inside, fr['spl'](uc, 1), (S.lift(C, np.tile(r['d'], (len(u), 1)))[:, 2]))
    T = np.column_stack([np.outer(np.ones_like(u), r['d']), dz]); T /= np.linalg.norm(T, axis=1)[:, None]
    H = np.tile(np.r_[r['n'], 0.0], (len(u), 1))
    W = np.cross(T, H); W /= np.linalg.norm(W, axis=1)[:, None]
    psi = np.polyval(fr['roll'], uc)
    B = np.cos(psi)[:, None] * H + np.sin(psi)[:, None] * W
    N = np.cross(T, B)
    C3 = np.column_stack([C, z])
    s = np.linspace(-HALF, HALF, rows)
    grid = np.stack([(C3 + si * B)[:, :2] for si in s])
    return dict(u=u, s=s, grid=grid, T=T, N=N, B=B, P3=np.stack([C3 + si * B for si in s]))


def simple_shell(M, S, log=print):
    """S refitted so that it carries the simple strips of all ribs: the faired surface away from the ribs, the strips
    on the ribs, the node heights at the supports."""
    segs, Z, cls, X = M['segs'], M['Z'], M['cls'], M['X']
    V = M['fair']['V']
    far = np.ones(len(V), bool)
    pts, rolls = [], []
    for k, r in enumerate(M['ribs']):
        a, _, b = segs[k]
        q = V[:, :2] - r['A']; t = np.clip(q @ r['d'], 0, r['L'])
        far &= np.linalg.norm(q - np.outer(t, r['d']), axis=1) > HALF + 0.04
        u, C3, B, psi, psi_f = rib_frame(S, r, Z, a, b, cls)
        rolls.append((np.degrees(np.ptp(psi)), np.degrees(np.ptp(psi_f)), np.degrees(np.abs(psi - psi_f).max())))
        for s in np.linspace(-HALF - 0.03, HALF + 0.03, 9):
            pts.append(C3 + s * B)
    pins = [np.tile(np.r_[X[v], Z[v]], (40, 1)) for v in range(len(X)) if cls[v] == 'S']
    S2 = Shell(np.vstack([V[far]] + pts + pins))
    if log:
        d = S2.f(V) - V[:, 2]
        R = np.array(rolls)
        log(f'simple ribs: centre curves with knots every {C_SPAN * 1000:.0f} mm, rulings rolled by a degree-{ROLL_DEG} polynomial;'
            f' roll along a rib median {np.median(R[:, 0]):.0f} -> {np.median(R[:, 1]):.0f} deg, max {R[:, 0].max():.0f} -> {R[:, 1].max():.0f} deg;'
            f' S moved by p99 {np.percentile(np.abs(d), 99) * 1000:.0f} mm, max {np.abs(d).max() * 1000:.0f} mm')
    return S2


# ---------------------------------------------------------------------------------------------- parabolas (petras: at most 3 control points)
def quad_edge(u0, P0, u1, P1, u, X):
    """The parabola E(u) (a quadratic in u) through (u0, P0) and (u1, P1) closest to the samples X(u)."""
    lin = P0 + np.outer((u - u0) / (u1 - u0), P1 - P0)
    w = (u - u0) * (u - u1)
    Q = (w[:, None] * (X - lin)).sum(0) / max(float((w ** 2).sum()), 1e-30)
    return dict(u0=float(u0), u1=float(u1), P0=np.asarray(P0, float), P1=np.asarray(P1, float), Q=Q)


EDGE_TOL = 0.005               # a rib edge or a patch: as few quadratic spans as keep it within this of the simple strip / S
MAX_SPANS = 5


def fit_edge(u0, P0, u1, P1, u, X, tol=EDGE_TOL):
    """The degree-2 B-spline E(u) through (u0, P0) and (u1, P1) closest to the samples X(u), with as few spans
    (1 span = one parabola, 3 control points) as keep it within tol."""
    from scipy.interpolate import make_lsq_spline
    uu = np.r_[u0, u[(u > u0) & (u < u1)], u1]; XX = np.vstack([P0, X[(u > u0) & (u < u1)], P1])
    w = np.ones(len(uu)); w[0] = w[-1] = 1e4
    for ns in range(1, MAX_SPANS + 1):
        t = np.r_[[u0] * 3, np.linspace(u0, u1, ns + 1)[1:-1], [u1] * 3]
        spl = make_lsq_spline(uu, XX, t, k=2, w=w)
        err = float(np.linalg.norm(spl(uu) - XX, axis=1).max())
        if err <= tol:
            break
    spl.extrapolate = True
    return dict(u0=float(u0), u1=float(u1), P0=np.asarray(P0, float), P1=np.asarray(P1, float), spl=spl, spans=ns, err=err)


def eval_edge(E, u):
    u = np.atleast_1d(np.asarray(u, float))
    if 'spl' in E:
        return E['spl'](u)
    return E['P0'] + np.outer((u - E['u0']) / (E['u1'] - E['u0']), E['P1'] - E['P0']) + np.outer((u - E['u0']) * (u - E['u1']), E['Q'])


def bezier_arc(E, a, b):
    """The quadratic Bezier (3 control points) of the parabola E between u = a and u = b (exact)."""
    Pa, Pb, Pm = eval_edge(E, [a, b, 0.5 * (a + b)])
    return np.array([Pa, 2 * Pm - 0.5 * (Pa + Pb), Pb])


def bern2(t):
    t = np.atleast_1d(t)
    return np.column_stack([(1 - t) ** 2, 2 * t * (1 - t), t ** 2])


def bezier_eval(CV, u, v):
    """Points of the Bezier patch CV (3 x m x 3, quadratic in u, degree m-1 in v) on the grid u x v."""
    Bu = bern2(u)
    m = CV.shape[1]
    Bv = bern2(v) if m == 3 else np.column_stack([1 - np.atleast_1d(v), np.atleast_1d(v)])
    return np.einsum('ai,ijk,bj->abk', Bu, CV, Bv)


def bezier_fit(CV):
    """A fit dict (as fit_grid returns) of a Bezier patch, for the exports."""
    m = CV.shape[1]
    return dict(ku=np.r_[0.0, 0, 0, 1, 1, 1], kv=np.r_[0.0, 0, 0, 1, 1, 1] if m == 3 else np.r_[0.0, 0, 1, 1],
                CV=CV, du=2, dv=m - 1)


def parabola_strips(M, S, strips, sk, rows=ROWS):
    """Every rib becomes a ruled strip between two parabolas: each edge is the parabola through its two quad corners
    (the edge crossings; their height on S) closest to the edge of the simple strip. A quad is then the exact
    quadratic x linear Bezier strip between its corners (3 x 2 control points)."""
    out = []
    for k, r in enumerate(M['ribs']):
        st, q = strips[k], sk['quads'][k]
        edges = []
        for row, us in ((0, q['uR']), (-1, q['uL'])):
            u0, u1 = us[0], us[-1]
            P0 = S.point(q['rulings'][0][row][None])[0]; P1 = S.point(q['rulings'][-1][row][None])[0]
            m = (st['u'] >= u0) & (st['u'] <= u1)
            edges.append(fit_edge(u0, P0, u1, P1, st['u'], st['P3'][row]))
        u = st['u']
        R, L = eval_edge(edges[0], u), eval_edge(edges[1], u)
        C = 0.5 * (R + L)
        T = np.gradient(C, u, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
        B = L - R; B /= np.linalg.norm(B, axis=1)[:, None]
        N = np.cross(T, B); N /= np.linalg.norm(N, axis=1)[:, None]
        w = np.linspace(0, 1, rows)
        P3 = np.stack([R + wi * (L - R) for wi in w])
        out.append(dict(u=u, s=np.linspace(-HALF, HALF, rows), grid=P3[:, :, :2].copy(), T=T, N=N, B=B, P3=P3,
                        edges=edges, width=np.linalg.norm(L - R, axis=1)))
    return out


def edge_u(E, p, lo, hi):
    """The u of the parabola E whose plan point is nearest to p (searched in lo..hi)."""
    u = np.linspace(lo, hi, 4001)
    i = int(np.argmin(np.linalg.norm(eval_edge(E, u)[:, :2] - p, axis=1)))
    u2 = np.linspace(u[max(i - 1, 0)], u[min(i + 1, len(u) - 1)], 201)
    return float(u2[np.argmin(np.linalg.norm(eval_edge(E, u2)[:, :2] - p, axis=1))])


def bezier_patch(M, S, strips, pieces):
    """The patch as one biquadratic Bezier (3 x 3 control points): its sides are the parabolas of the rib edges
    between the corners (a support line: straight), the middle control point fitted to S."""
    if len(pieces) == 4:
        sides = [pc[2] for pc in pieces]; kinds = [pc[0] for pc in pieces]; ribs_ = [pc[1] for pc in pieces]
    else:
        sides, kinds = four_sides(pieces); ribs_ = [None] * 4
    arcs, meta = [], []
    for P, kind, k in zip(sides, kinds, ribs_):
        if kind == 'rib' and k is not None:
            st = strips[k]
            row = 0 if np.linalg.norm(st['grid'][0] - P[len(P) // 2], axis=1).min() < np.linalg.norm(st['grid'][-1] - P[len(P) // 2], axis=1).min() else 1
            E = st['edges'][row]
            ua, ub = edge_u(E, P[0], st['u'][0], st['u'][-1]), edge_u(E, P[-1], st['u'][0], st['u'][-1])
            arcs.append(bezier_arc(E, ua, ub)); meta.append((k, row, ua, ub))
        else:
            arcs.append(None); meta.append(None)
    for i, (a, P) in enumerate(zip(arcs, sides)):    # straight or merged sides: between the corners of their neighbours
        if a is None:
            p0 = arcs[i - 1][-1] if arcs[i - 1] is not None else S.point(P[:1])[0]
            p1 = arcs[(i + 1) % 4][0] if arcs[(i + 1) % 4] is not None else S.point(P[-1:])[0]
            X = S.point(P); t = arclen(X); t /= t[-1]
            b = bern2(t)
            mid = ((b[:, 1:2] * (X - np.outer(b[:, 0], p0) - np.outer(b[:, 2], p1))).sum(0) / (b[:, 1] ** 2).sum()) if kind != 'support' else 0.5 * (p0 + p1)
            arcs[i] = np.array([p0, mid, p1])
    for i in range(4):                                # the corners shared
        c = 0.5 * (arcs[i][-1] + arcs[(i + 1) % 4][0]); arcs[i][-1] = c; arcs[(i + 1) % 4][0] = c
    CV = np.zeros((3, 3, 3))
    CV[:, 0] = arcs[0]; CV[2, :] = arcs[1]; CV[:, 2] = arcs[2][::-1]; CV[0, :] = arcs[3][::-1]
    # the middle control point: closest to S over the Coons map of the sides
    t = np.linspace(0, 1, 21)
    E = bezier_eval(CV, t, t)
    u = t[:, None, None]; v = t[None, :, None]
    G = ((1 - v) * E[:, :1] + v * E[:, -1:] + (1 - u) * E[:1] + u * E[-1:]
         - ((1 - u) * (1 - v) * E[0, 0] + u * (1 - v) * E[-1, 0] + (1 - u) * v * E[0, -1] + u * v * E[-1, -1]))
    X = S.point(G[..., :2].reshape(-1, 2)).reshape(G.shape)
    w = np.outer(bern2(t)[:, 1], bern2(t)[:, 1])[..., None]
    CV[1, 1] = (w * (X - E)).sum((0, 1)) / (w ** 2).sum()
    return CV, kinds, meta


def edge_normal(strips, k, u):
    """Normal of the parabola strip of rib k at its edges at u (rows 0 and -1), pointing up."""
    st = strips[k]; ER, EL = st['edges']
    out = []
    for E in (ER, EL):
        d = E['spl'].derivative()(np.atleast_1d(u)) if 'spl' in E else \
            (E['P1'] - E['P0']) / (E['u1'] - E['u0']) + np.outer(2 * np.atleast_1d(u) - E['u0'] - E['u1'], E['Q'])
        b = eval_edge(EL, u) - eval_edge(ER, u)
        n = np.cross(d, b); n /= np.linalg.norm(n, axis=1)[:, None]
        out.append(n * np.sign(n[:, 2:3]))
    return out


def patch_kinks(CV, meta, strips):
    """Angle (deg) between the patch and the rib strip along each rib side, sampled."""
    t = np.linspace(0.05, 0.95, 19)
    out = []
    for side, mt in enumerate(meta):
        if mt is None:
            continue
        k, row, ua, ub = mt
        if side == 0:   uv = (t, np.zeros_like(t))
        elif side == 1: uv = (np.ones_like(t), t)
        elif side == 2: uv = (1 - t, np.ones_like(t))
        else:           uv = (np.zeros_like(t), 1 - t)
        h = 1e-4
        P = np.array([bezier_eval(CV, [a], [b])[0, 0] for a, b in zip(*uv)])
        Pu = np.array([(bezier_eval(CV, [min(a + h, 1)], [b]) - bezier_eval(CV, [max(a - h, 0)], [b]))[0, 0] for a, b in zip(*uv)])
        Pv = np.array([(bezier_eval(CV, [a], [min(b + h, 1)]) - bezier_eval(CV, [a], [max(b - h, 0)]))[0, 0] for a, b in zip(*uv)])
        n = np.cross(Pu, Pv); n /= np.linalg.norm(n, axis=1)[:, None]; n *= np.sign(n[:, 2:3])
        ne = edge_normal(strips, k, ua + t * (ub - ua))[0 if row == 0 else 1]
        out.append(np.degrees(np.arccos(np.clip(np.abs((n * ne).sum(1)), 0, 1))))
    return np.concatenate(out) if out else np.zeros(1)


def eval_uv(F, u, v):
    """Points of a fit dict at the parameter pairs (u[i], v[i])."""
    Bu = BSpline.design_matrix(np.clip(np.atleast_1d(u), 0, 1), F['ku'], F['du']).toarray()
    Bv = BSpline.design_matrix(np.clip(np.atleast_1d(v), 0, 1), F['kv'], F['dv']).toarray()
    return np.einsum('ai,ijk,aj->ak', Bu, F['CV'], Bv)


def side_points(strips, S, kind, k, P):
    """3D points of a patch side given in plan: on the rib edge spline (nearest point) or on S (support line)."""
    if kind != 'rib' or k is None or ON_S:
        return S.point(P)
    st = strips[k]
    row = 0 if np.linalg.norm(st['grid'][0] - P[len(P) // 2], axis=1).min() < np.linalg.norm(st['grid'][-1] - P[len(P) // 2], axis=1).min() else 1
    E = st['edges'][row]
    uu = np.linspace(st['u'][0], st['u'][-1], 8001); Q = eval_edge(E, uu)
    from scipy.spatial import cKDTree
    _, i = cKDTree(Q[:, :2]).query(P)
    return Q[i], (k, row, uu[i])


def spline_patch(M, S, strips, pieces, tol=EDGE_TOL):
    """The patch as one degree-2 B-spline surface: a single biquadratic (3 x 3 control points) where it stays within
    tol of the target, more spans only where needed. Target: the Coons map of its sides in plan lifted onto S, the
    sides themselves on the rib edges (held by weight)."""
    sides, kinds = four_sides(pieces)
    if len(pieces) == 4:
        ks = [pc[1] for pc in pieces]
    else:
        ks = [None] * 4
    G = coons_grid(S, sides, h=0.03)
    P3 = S.point(G.reshape(-1, 2)).reshape(G.shape[0], G.shape[1], 3)
    meta = []
    for idx, (sl, kind, k) in enumerate(zip((np.s_[:, 0], np.s_[-1, :], np.s_[::-1, -1], np.s_[0, ::-1]), kinds, ks)):
        res = side_points(strips, S, kind, k, G[sl])
        if isinstance(res, tuple):
            P3[sl] = res[0]; meta.append(res[1])
        else:
            P3[sl] = res; meta.append(None)
    Lu = max(arclen(P3[:, 0])[-1], arclen(P3[:, -1])[-1]); Lv = max(arclen(P3[0])[-1], arclen(P3[-1])[-1]); Lm = max(Lu, Lv)
    for ns in range(1, MAX_SPANS + 1):
        su, sv = max(1, int(round(ns * Lu / Lm))), max(1, int(round(ns * Lv / Lm)))
        F, err = fit_grid(P3, su, sv, deg_v=2, deg_u=2, w_rows=1e3)
        if err <= tol:
            break
    if err > tol:                                      # more spans where one direction needs them
        for ns2 in range(MAX_SPANS + 1, 4 * MAX_SPANS + 1):
            su, sv = max(1, int(round(ns2 * Lu / Lm))), max(1, int(round(ns2 * Lv / Lm)))
            F, err = fit_grid(P3, su, sv, deg_v=2, deg_u=2, w_rows=1e3)
            if err <= tol:
                break
    return F, err, kinds, meta, P3


PATCH_TOL = 0.005             # a patch: degree-2 fit of S within this


def seam_kinks(F, P3, S):
    """Angle (deg) between the patch and S along its four sides (S carries the rib strips: the seam angle)."""
    nu, nv = P3.shape[:2]
    su = arclen(P3[:, nv // 2]); su /= su[-1]; sv = arclen(P3[nu // 2]); sv /= sv[-1]
    a = np.r_[su, np.ones(nv), su, np.zeros(nv)]; b = np.r_[np.zeros(nu), sv, np.ones(nu), sv]
    h = 1e-4
    Pu = eval_uv(F, np.minimum(a + h, 1), b) - eval_uv(F, np.maximum(a - h, 0), b)
    Pv = eval_uv(F, a, np.minimum(b + h, 1)) - eval_uv(F, a, np.maximum(b - h, 0))
    n = np.cross(Pu, Pv); n /= np.linalg.norm(n, axis=1)[:, None]; n *= np.sign(n[:, 2:3])
    ns = S.normal(eval_uv(F, a, b)[:, :2])
    return np.degrees(np.arccos(np.clip(np.abs((n * ns).sum(1)), 0, 1)))


def spline_kinks(F, meta, strips, P3):
    """Angle (deg) between the patch and the rib strip along each rib side."""
    nu, nv = P3.shape[:2]
    su = arclen(P3[:, nv // 2]); su /= su[-1]; sv = arclen(P3[nu // 2]); sv /= sv[-1]
    out = []
    for side, mt in enumerate(meta):
        if mt is None:
            continue
        k, row, us = mt
        sel = slice(2, -2)
        if side == 0:   uv = (su, np.zeros(nu))
        elif side == 1: uv = (np.ones(nv), sv)
        elif side == 2: uv = (su[::-1], np.ones(nu))
        else:           uv = (np.zeros(nv), sv[::-1])
        a, b = uv[0][sel], uv[1][sel]; h = 1e-4
        Pu = eval_uv(F, np.minimum(a + h, 1), b) - eval_uv(F, np.maximum(a - h, 0), b)
        Pv = eval_uv(F, a, np.minimum(b + h, 1)) - eval_uv(F, a, np.maximum(b - h, 0))
        n = np.cross(Pu, Pv); n /= np.linalg.norm(n, axis=1)[:, None]; n *= np.sign(n[:, 2:3])
        ne = edge_normal(strips, k, us[sel])[0 if row == 0 else 1]
        out.append(np.degrees(np.arccos(np.clip(np.abs((n * ne).sum(1)), 0, 1))))
    return np.concatenate(out) if out else np.zeros(1)


# ---------------------------------------------------------------------------------------------- strict: 3 control points
STRICT = True                 # petras: every edge one parabola (3 control points), every patch 3 x 3, every edge quad
                              # 3 x 2 (parabola x line), nothing more anywhere; the form moves where it must
NET_G1 = 0.1                  # weight of the tangent ties across the rib edges (against the fit to S)
NET_ITERS = 12
NET_PLAN = 10.0               # weight holding the plan of each edge's middle control point
NET_RISE = {12: 0.22,          # petras 2026-11-30 22:00 CET, on the control points: the rise (m) of a rib's middle
            25: 0.06}          # control point over its chord, both edges. R12 lower (was 0.43-0.45: less curved), R25
                               # higher (was -0.01 / -0.08: sagging) so it curves up (positive curvature)
NET_RISE_W = 100.0
NET_COONS = True               # petras 22:12 CET: no free inner point; each patch = Coons patch of its 4 parabolas (no bumps)


def bern2t(t):
    t = np.atleast_1d(np.asarray(t, float))
    return np.column_stack([(1 - t) ** 2, 2 * t * (1 - t), t ** 2])


def dbern2t(t):
    t = np.atleast_1d(np.asarray(t, float))
    return np.column_stack([-2 * (1 - t), 2 - 4 * t, 2 * t])


def bern1t(t):
    t = np.atleast_1d(np.asarray(t, float))
    return np.column_stack([1 - t, t])


def bez_eval(CV, u, v, du=0, dv=0):
    """Point (or partial derivative) of the Bezier patch CV (3 x m x 3, m = 2 or 3) at the parameter pairs (u, v)."""
    Bu = (dbern2t if du else bern2t)(u)
    if CV.shape[1] == 3:
        Bv = (dbern2t if dv else bern2t)(v)
    else:
        Bv = np.column_stack([-np.ones_like(np.atleast_1d(v)), np.ones_like(np.atleast_1d(v))]) if dv else bern1t(v)
    return np.einsum('ai,ijk,aj->ak', Bu, CV, Bv)


class LSQ:
    """Sparse least squares over 3D unknowns: rows on whole points (eq) or on single coordinates (eqs)."""

    def __init__(self):
        self.n, self.rows, self.rhs, self.w = 0, [], [], []

    def new(self):
        self.n += 1
        return self.n - 1

    def eq(self, coef, rhs, w):
        rhs = np.broadcast_to(np.asarray(rhs, float), (3,))
        for c in range(3):
            self.rows.append({(j, c): a for j, a in coef.items()}); self.rhs.append(float(rhs[c])); self.w.append(w)

    def eqs(self, coef, rhs, w):
        self.rows.append(coef); self.rhs.append(float(rhs)); self.w.append(w)

    def mark(self):
        return len(self.rows)

    def reset(self, m):
        del self.rows[m:], self.rhs[m:], self.w[m:]

    def solve(self):
        r, c, v = [], [], []
        for i, (coef, w) in enumerate(zip(self.rows, self.w)):
            for (j, cc), a in coef.items():
                r.append(i); c.append(3 * j + cc); v.append(a * w)
        A = sp.csr_matrix((v, (r, c)), shape=(len(self.rows), 3 * self.n))
        b = np.array(self.rhs) * np.array(self.w)
        return spla.spsolve((A.T @ A).tocsc(), A.T @ b).reshape(-1, 3)


def bezier_network(M, S, strips, sk, wg=NET_G1, iters=NET_ITERS, nd=9, log=print):
    """The scheme with nothing but 3-point edges: every edge quad a parabola x line Bezier strip (3 x 2 control
    points) between two parabola edges through its four corners (the skeleton's edge crossings), every patch a
    biquadratic Bezier (3 x 3) whose sides are the quad edges themselves (shared control points: no gaps), and a
    support side a straight line. One least-squares solve for all control points: the surfaces as close to S as
    they can be (closest-point parameter correction), the corners held in plan, and the patch and quad tangent
    planes tied along every shared edge (G1, the normals of the previous round)."""
    quads = sk['quads']
    corners = []

    def cid(p, tol=0.003):
        for i, c in enumerate(corners):
            if np.linalg.norm(c - p) < tol:
                return i
        corners.append(np.asarray(p, float))
        return len(corners) - 1
    edges = {}
    for k, q in quads.items():                   # (k, 0): right edge, (k, 1): left edge, from end 0 to end 1
        edges[(k, 0)] = [cid(q['rulings'][0][0]), None, cid(q['rulings'][-1][0])]
        edges[(k, 1)] = [cid(q['rulings'][0][-1]), None, cid(q['rulings'][-1][-1])]
    L = LSQ()
    cX = [L.new() for _ in corners]
    for key, e in edges.items():
        e[0], e[2] = cX[e[0]], cX[e[2]]
        e[1] = L.new()
    surf = {}
    for k, q in quads.items():
        st = strips[k]
        t = np.linspace(0, 1, nd)
        ur = q['uR'][0] + t * (q['uR'][-1] - q['uR'][0]); ul = q['uL'][0] + t * (q['uL'][-1] - q['uL'][0])
        G = np.stack([ruling2_dense(st, a, b, 5) for a, b in zip(ur, ul)])
        surf[('q', k)] = dict(ids=np.array([edges[(k, 0)], edges[(k, 1)]]).T, T=S.point(G.reshape(-1, 2)).reshape(nd, 5, 3))
    pinfo = {}
    for f, pcs in sorted(M['scheme_pieces'].items()):
        sides = []
        for kind, k, E in pcs:
            if kind == 'rib':
                g = strips[k]['grid']; mid = E[len(E) // 2]
                sd = 0 if np.linalg.norm(g[0] - mid, axis=1).min() < np.linalg.norm(g[-1] - mid, axis=1).min() else 1
                ids = list(edges[(k, sd)])
                if np.linalg.norm(E[0] - corners[cX.index(ids[0])]) > np.linalg.norm(E[-1] - corners[cX.index(ids[0])]):
                    ids = ids[::-1]
                sides.append(['rib', (k, sd), E, ids])
            elif arclen(E)[-1] >= 0.05:            # a support line (a short one closes over the corner)
                sides.append(['support', None, E, None])
        if len(sides) != 4:
            raise RuntimeError(f'patch {f}: {len(sides)} sides, a 3 x 3 patch needs four')
        for i, sd in enumerate(sides):
            if sd[0] == 'support':
                a, b = sides[i - 1][3][-1], sides[(i + 1) % 4][3][0]
                m = L.new(); sd[3] = [a, m, b]
                L.eq({m: 1.0, a: -0.5, b: -0.5}, 0.0, 1e3)     # straight
        s0, s1, s2, s3 = [sd[3] for sd in sides]
        for a, b in ((s0[-1], s1[0]), (s1[-1], s2[0]), (s2[-1], s3[0]), (s3[-1], s0[0])):
            if a != b:                                       # a corner the skeleton did not share (a leg foot)
                L.eq({a: 1.0, b: -1.0}, 0.0, 30.0)
        ids = -np.ones((3, 3), int)
        ids[:, 0] = s0; ids[2, :] = s1; ids[::-1, 2] = s2; ids[0, ::-1] = s3
        ids[1, 1] = L.new()
        if NET_COONS:                                # petras: a patch is the network surface of its four boundary
            cc = {ids[1, 1]: 1.0}                    # parabolas: the bilinearly blended Coons patch, biquadratic, its
            for a in (ids[1, 0], ids[0, 1], ids[2, 1], ids[1, 2]):      # centre control point fixed by the boundary
                cc[a] = cc.get(a, 0.0) - 0.5
            for a in (ids[0, 0], ids[0, 2], ids[2, 0], ids[2, 2]):
                cc[a] = cc.get(a, 0.0) + 0.25
            L.eq(cc, 0.0, 1e4)
        Gp = coons_grid(S, [sd[2] for sd in sides])
        iu = np.linspace(0, Gp.shape[0] - 1, nd).round().astype(int); iv = np.linspace(0, Gp.shape[1] - 1, nd).round().astype(int)
        surf[('p', f)] = dict(ids=ids, T=S.point(Gp[iu][:, iv].reshape(-1, 2)).reshape(nd, nd, 3))
        pinfo[f] = sides
    for s in surf.values():                          # chord-length parameters of the target grid
        T = s['T']
        cu = np.cumsum(np.r_[np.zeros((1, T.shape[1])), np.linalg.norm(np.diff(T, axis=0), axis=2)], axis=0)
        cv = np.cumsum(np.c_[np.zeros((T.shape[0], 1)), np.linalg.norm(np.diff(T, axis=1), axis=2)], axis=1)
        s['U'], s['V'] = cu / cu[-1], cv / cv[:, -1:]
    for i, c in enumerate(corners):                  # corners held in plan; their height comes from the fit
        L.eqs({(cX[i], 0): 1.0}, c[0], 100.0); L.eqs({(cX[i], 1): 1.0}, c[1], 100.0)
        L.eqs({(cX[i], 2): 1.0}, S.f(c[None])[0], 1.0)
    for (k, row), e in edges.items():                # the edges keep their plan (no strip folds over in plan): the
        st, q = strips[k], quads[k]                  # middle control point over the plan parabola through the edge
        us = q['uR'] if row == 0 else q['uL']
        g = st['grid'][0 if row == 0 else -1]
        pm = np.array([np.interp(0.5 * (us[0] + us[-1]), st['u'], g[:, c]) for c in range(2)])
        p0 = np.array([np.interp(us[0], st['u'], g[:, c]) for c in range(2)]); p1 = np.array([np.interp(us[-1], st['u'], g[:, c]) for c in range(2)])
        mxy = 2 * pm - 0.5 * (p0 + p1)
        L.eqs({(e[1], 0): 1.0}, mxy[0], NET_PLAN); L.eqs({(e[1], 1): 1.0}, mxy[1], NET_PLAN)
        if k + 1 in NET_RISE:                        # a rise set by hand: z_mid - (z_0 + z_1) / 2 = rise
            L.eqs({(e[1], 2): 1.0, (e[0], 2): -0.5, (e[2], 2): -0.5}, NET_RISE[k + 1], NET_RISE_W)
    base = L.mark()
    X = None
    for it in range(iters + 1):
        L.reset(base)
        for s in surf.values():
            ids, T, U, V = s['ids'], s['T'], s['U'], s['V']
            if X is not None:                        # closest points on the current surface (Newton steps)
                CV = X[ids]
                for _ in range(3):
                    u, v = U.ravel(), V.ravel()
                    P, Su, Sv = bez_eval(CV, u, v), bez_eval(CV, u, v, 1, 0), bez_eval(CV, u, v, 0, 1)
                    r = T.reshape(-1, 3) - P
                    a11, a12, a22 = (Su * Su).sum(1), (Su * Sv).sum(1), (Sv * Sv).sum(1)
                    b1, b2 = (Su * r).sum(1), (Sv * r).sum(1); det = a11 * a22 - a12 ** 2 + 1e-12
                    U = np.clip(u + (a22 * b1 - a12 * b2) / det, 0, 1).reshape(U.shape)
                    V = np.clip(v + (a11 * b2 - a12 * b1) / det, 0, 1).reshape(V.shape)
                    U[0], U[-1], V[:, 0], V[:, -1] = 0, 1, 0, 1
                s['U'], s['V'] = U, V
            w = 1.0 / np.sqrt(T.size / 3)
            Bu = bern2t(U.ravel()); Bv = bern2t(V.ravel()) if ids.shape[1] == 3 else bern1t(V.ravel())
            for a, p in enumerate(T.reshape(-1, 3)):
                coef = {}
                for i in range(ids.shape[0]):
                    for j in range(ids.shape[1]):
                        coef[ids[i, j]] = coef.get(ids[i, j], 0.0) + Bu[a, i] * Bv[a, j]
                L.eq(coef, p, w)
        if X is not None and wg > 0:                 # G1 along the shared edges, linearised on the last normals
            for f, sides in pinfo.items():
                ids = surf[('p', f)]['ids']
                for side, sd in enumerate(sides):
                    if sd[0] != 'rib':
                        continue
                    E, A = [(ids[:, 0], ids[:, 1]), (ids[2, :], ids[1, :]), (ids[::-1, 2], ids[::-1, 1]), (ids[0, ::-1], ids[1, ::-1])][side]
                    k, row = sd[1]
                    O = list(edges[(k, 1 - row)])
                    if list(edges[(k, row)]) != list(E):
                        O = O[::-1]
                    for tt in np.linspace(0.1, 0.9, 5):
                        b = bern2t(tt)[0]; db = dbern2t(tt)[0]
                        te = sum(db[i] * X[E[i]] for i in range(3))
                        dp = sum(b[i] * (X[E[i]] - X[A[i]]) for i in range(3)); dq = sum(b[i] * (X[O[i]] - X[E[i]]) for i in range(3))
                        nq = np.cross(te, dq); nq /= np.linalg.norm(nq) + 1e-12
                        npp = np.cross(te, dp); npp /= np.linalg.norm(npp) + 1e-12
                        lp, lq = np.linalg.norm(dp) + 1e-6, np.linalg.norm(dq) + 1e-6
                        for (P1, P0, nn, ll) in ((E, A, nq, lp), (O, E, npp, lq)):
                            coef = {}
                            for i in range(3):
                                for c in range(3):
                                    coef[(P1[i], c)] = coef.get((P1[i], c), 0.0) + b[i] * nn[c] / ll
                                    coef[(P0[i], c)] = coef.get((P0[i], c), 0.0) - b[i] * nn[c] / ll
                            L.eqs(coef, 0.0, wg)
        X = L.solve()
    net = dict(X=X, surf=surf, edges=edges, pinfo=pinfo, corners=corners)
    net['CV'] = {key: X[s['ids']] for key, s in surf.items()}
    net['dev'] = {key: net_deviation(CV, S) for key, CV in net['CV'].items()}
    net['seam'] = net_seams(net)
    if log:
        dq = max(v for k_, v in net['dev'].items() if k_[0] == 'q'); dpch = max(v for k_, v in net['dev'].items() if k_[0] == 'p')
        a = net['seam']
        log(f'strict 3-point scheme: {len(quads)} edge quads (3 x 2 control points), {len(pinfo)} patches (3 x 3);'
            f' off the TNA surface: quads up to {dq * 1000:.0f} mm, patches up to {dpch * 1000:.0f} mm (median'
            f' {np.median(list(net["dev"].values())) * 1000:.0f} mm); patch to quad along the edges median {np.median(a):.1f},'
            f' p90 {np.percentile(a, 90):.1f}, max {a.max():.1f} deg')
    return net


def net_deviation(CV, S, n=21):
    """Largest distance (along the normal of S, approximately) of the Bezier surface CV from S."""
    u, v = [x.ravel() for x in np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n if CV.shape[1] == 3 else 5), indexing='ij')]
    P = bez_eval(CV, u, v)
    g = S.grad(P[:, :2])
    return float(np.abs((P[:, 2] - S.f(P[:, :2])) / np.sqrt(1 + (g ** 2).sum(1))).max())


def bez_normal(CV, u, v):
    n = np.cross(bez_eval(CV, u, v, 1, 0), bez_eval(CV, u, v, 0, 1))
    return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-15)


def net_seams(net, n=11):
    """Angle (deg) between each patch and its edge quad along their shared edges (inner samples)."""
    out = []
    t = np.linspace(0, 1, n)[1:-1]
    for f, sides in net['pinfo'].items():
        CVp = net['CV'][('p', f)]; ids = net['surf'][('p', f)]['ids']
        for side, sd in enumerate(sides):
            if sd[0] != 'rib':
                continue
            k, row = sd[1]
            E = [ids[:, 0], ids[2, :], ids[::-1, 2], ids[0, ::-1]][side]
            uv = [(t, 0 * t), (1 + 0 * t, t), (1 - t, 1 + 0 * t), (0 * t, 1 - t)][side]
            rev = list(net['edges'][(k, row)]) != list(E)
            Np = bez_normal(CVp, *uv)
            Nq = bez_normal(net['CV'][('q', k)], 1 - t if rev else t, float(row) + 0 * t)
            out.append(np.degrees(np.arccos(np.clip(np.abs((Np * Nq).sum(1)), 0, 1))))
    return np.concatenate(out)


def net_edge(net, k, row, u0, u1):
    """The parabola of edge (k, row) as a quad_edge dict over the rib parameter u0..u1 (eval_edge evaluates it)."""
    c0, m, c1 = net['X'][net['edges'][(k, row)]]
    return dict(u0=float(u0), u1=float(u1), P0=c0, P1=c1, Q=-2.0 * (m - 0.5 * (c0 + c1)) / (u1 - u0) ** 2, cv=np.array([c0, m, c1]))


def net_strips(M, net, sk, strips, rows=ROWS):
    """Rib strips (as rib_strip returns) on the network: the two parabola edges, rows between them."""
    out = []
    for k, r in enumerate(M['ribs']):
        st, q = strips[k], sk['quads'][k]
        ER = net_edge(net, k, 0, q['uR'][0], q['uR'][-1]); EL = net_edge(net, k, 1, q['uL'][0], q['uL'][-1])
        u = st['u']
        R, Lf = eval_edge(ER, u), eval_edge(EL, u)
        C = 0.5 * (R + Lf)
        T = np.gradient(C, axis=0); T /= np.linalg.norm(T, axis=1)[:, None] + 1e-15
        B = Lf - R; B /= np.linalg.norm(B, axis=1)[:, None]
        N = np.cross(T, B); N /= np.linalg.norm(N, axis=1)[:, None]
        P3 = np.stack([R + wi * (Lf - R) for wi in np.linspace(0, 1, rows)])
        out.append(dict(u=u, s=np.linspace(-HALF, HALF, rows), grid=P3[:, :, :2].copy(), T=T, N=N, B=B, P3=P3,
                        edges=[ER, EL], width=np.linalg.norm(Lf - R, axis=1)))
    return out


def net_pieces(net, n=41):
    """Patch outlines from the network: each side the plan of its parabola (or support line), in order."""
    out = {}
    t = np.linspace(0, 1, n)
    for f, sides in net['pinfo'].items():
        pcs = []
        for sd in sides:
            P = bern2t(t) @ net['X'][sd[3]]
            pcs.append(('rib' if sd[0] == 'rib' else 'support', sd[1][0] if sd[0] == 'rib' else None, P[:, :2]))
        out[f] = pcs
    return out


class NetSurf:
    """The strict network itself as the surface for the tiles (point, normal, lift over plan points, as Shell): a plan
    point on a quad or a patch is mapped back to its Bezier parameters (Newton on the plan map) and evaluated there
    exactly; a point in a node face or a leg foot, which no surface covers, gets the mean value interpolation of the
    face's 3D outline (whose sides are quad end rulings, straight lines); a point outside everything (a tile laid past
    the edge, before it is cut) extrapolates the nearest surface."""

    def __init__(self, net, faces=None, nd=21):
        from scipy.spatial import cKDTree
        from matplotlib.path import Path
        self.keys, CVs, xy, own, uv = [], [], [], [], []
        for key, CV in net['CV'].items():
            if CV.shape[1] == 2:                       # degree elevation in v: the line as a 3-point parabola
                CV = np.stack([CV[:, 0], 0.5 * (CV[:, 0] + CV[:, 1]), CV[:, 1]], axis=1)
            u, v = [x.ravel() for x in np.meshgrid(np.linspace(0, 1, nd), np.linspace(0, 1, nd), indexing='ij')]
            xy.append(bez_eval(CV, u, v)[:, :2]); own.append(np.full(len(u), len(self.keys))); uv.append(np.c_[u, v])
            self.keys.append(key); CVs.append(CV)
        self.CV = np.array(CVs)
        self.xy, self.own, self.uv = np.vstack(xy), np.concatenate(own), np.vstack(uv)
        self.tree = cKDTree(self.xy)
        self.faces = []
        for P in (faces or {}).values():
            P = np.asarray(P, float)[:, :2]
            z = self._surf(P)[0]
            self.faces.append((Path(P), P, z))

    def _newton(self, xy, idx, uv):
        CV = self.CV[idx]
        for _ in range(12):
            Bu, Bv, dBu, dBv = bern2t(uv[:, 0]), bern2t(uv[:, 1]), dbern2t(uv[:, 0]), dbern2t(uv[:, 1])
            P = np.einsum('ai,aijk,aj->ak', Bu, CV, Bv)
            Pu = np.einsum('ai,aijk,aj->ak', dBu, CV, Bv); Pv = np.einsum('ai,aijk,aj->ak', Bu, CV, dBv)
            J = np.stack([Pu[:, :2], Pv[:, :2]], axis=2)
            r = xy - P[:, :2]
            det = J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            du = (J[:, 1, 1] * r[:, 0] - J[:, 0, 1] * r[:, 1]) / det
            dv = (-J[:, 1, 0] * r[:, 0] + J[:, 0, 0] * r[:, 1]) / det
            uv = np.clip(uv + np.c_[du, dv], -0.6, 1.6)
        return uv, P, Pu, Pv, np.abs(r).max(1)

    def _surf(self, xy, kn=6):
        """z and plan gradient of z on the network surfaces, and whether the point lies on one (inside its domain)."""
        xy = np.atleast_2d(xy)[:, :2]; n = len(xy)
        _, nb = self.tree.query(xy, k=kn)
        z, g = np.zeros(n), np.zeros((n, 2)); inside = np.zeros(n, bool); best = np.full(n, np.inf)
        tried = [set() for _ in range(n)]
        for c in range(kn):
            idx = self.own[nb[:, c]]
            todo = np.array([not inside[i] and idx[i] not in tried[i] for i in range(n)])
            if not todo.any():
                continue
            for i in np.flatnonzero(todo):
                tried[i].add(idx[i])
            uv, P, Pu, Pv, res = self._newton(xy[todo], idx[todo], self.uv[nb[todo, c]].copy())
            out = np.maximum(np.maximum(-uv, uv - 1), 0).max(1) + (res > 1e-7)
            J = np.stack([Pu[:, :2], Pv[:, :2]], axis=1)          # rows: d(xy)/du, d(xy)/dv
            gz = np.linalg.solve(J, np.c_[Pu[:, 2], Pv[:, 2]][..., None])[..., 0]   # dz/dxy
            ii = np.flatnonzero(todo)
            better = out < best[ii]
            sel = ii[better]
            z[sel], g[sel], best[sel] = P[better, 2], gz[better], out[better]
            inside[sel] = out[better] < 1e-6
        return z, g, inside

    def _mvc(self, P, z, q):
        d = P - q; r = np.linalg.norm(d, axis=1)
        if r.min() < 1e-12:
            return z[np.argmin(r)]
        n = len(P); w = np.zeros(n)
        a = np.array([np.arctan2(d[i, 0] * d[(i + 1) % n, 1] - d[i, 1] * d[(i + 1) % n, 0], d[i] @ d[(i + 1) % n]) for i in range(n)])
        t = np.tan(a / 2)
        for i in range(n):
            w[i] = (t[i - 1] + t[i]) / r[i]
        return float(w @ z / w.sum())

    def _eval(self, xy):
        xy = np.atleast_2d(xy)[:, :2]
        z, g, inside = self._surf(xy)
        for i in np.flatnonzero(~inside):
            for path, P, zf in self.faces:
                if path.contains_point(xy[i], radius=1e-9) or path.contains_point(xy[i], radius=-1e-9):
                    e = 1e-4
                    f = lambda p: self._mvc(P, zf, p)
                    z[i] = f(xy[i])
                    g[i] = [(f(xy[i] + [e, 0]) - f(xy[i] - [e, 0])) / (2 * e), (f(xy[i] + [0, e]) - f(xy[i] - [0, e])) / (2 * e)]
                    break
        return z, g

    def f(self, xy, d=(0, 0)):
        z, g = self._eval(xy)
        return z if d == (0, 0) else (g[:, 0] if d == (1, 0) else g[:, 1])

    def point(self, xy):
        xy = np.atleast_2d(xy)[:, :2]
        return np.column_stack([xy, self._eval(xy)[0]])

    def grad(self, xy):
        return self._eval(xy)[1]

    def normal(self, xy):
        g = self.grad(xy)
        N = np.column_stack([-g, np.ones(len(g))])
        return N / np.linalg.norm(N, axis=1)[:, None]

    def lift(self, xy, w):
        return np.column_stack([w, (self.grad(xy) * w).sum(1)])


def net_shell(net, S0):
    """S refitted to the network (a height field for the tiling): dense samples of every quad and patch."""
    P = []
    for CV in net['CV'].values():
        u, v = [x.ravel() for x in np.meshgrid(np.linspace(0, 1, 41), np.linspace(0, 1, 41 if CV.shape[1] == 3 else 9), indexing='ij')]
        P.append(bez_eval(CV, u, v))
    P = np.vstack(P)
    return Shell(P, h=0.05, smooth=1e-7), P


# ---------------------------------------------------------------------------------------------- the scheme
def apply(M, log=print):
    """Put the scheme into the develop_geometry model M: S (M['S']), the rib frames and edges from S, the falsework
    under them, the patch meshes lifted onto S, and the patch outlines (M['scheme_pieces'])."""
    S = Shell(M['fair']['V'])
    if SIMPLE:
        S = simple_shell(M, S, log)
    if log:
        e = np.abs(S.err)
        log(f'S: bicubic B-spline height field, {S.C.shape[0]} x {S.C.shape[1]} control points, knots every {S_KNOT * 1000:.0f} mm;'
            f' to the faired surface rms {np.sqrt(np.mean(e ** 2)) * 1000:.2f} mm, p99 {np.percentile(e, 99) * 1000:.2f} mm, max {e.max() * 1000:.1f} mm')
    strips = [ruled_strip(S, r) if (SIMPLE and not ON_S and 'frame' in r) else rib_strip(S, r) for r in M['ribs']]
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
    M['skeleton'] = skeleton(M, strips, pieces)
    if STRICT:                                           # second pass: the 3-point network becomes the form
        net = bezier_network(M, S, strips, M['skeleton'], log=log)
        S2, _ = net_shell(net, S)
        if log:
            e = np.abs(S2.err)
            log(f'S refitted to the network (height field, knots every 50 mm): rms {np.sqrt(np.mean(e ** 2)) * 1000:.2f} mm,'
                f' p99 {np.percentile(e, 99) * 1000:.1f} mm, max {e.max() * 1000:.1f} mm')
        M['S_tna'], M['S'], M['net'] = S, S2, net
        S = S2
        strips = net_strips(M, net, M['skeleton'], strips)
        pieces = net_pieces(net)
        M['scheme_strips'], M['scheme_pieces'] = strips, pieces
        M['skeleton'] = skeleton(M, strips, pieces, prev=M['skeleton'])
        for k, r in enumerate(M['ribs']):
            st = strips[k]; idx = [int(np.argmin(np.abs(st['u'] - x))) for x in r['u']]
            r['P'] = S.point(r['A'] + np.outer(r['u'], r['d']))
            r['t'], r['b'], r['N'] = st['T'][idx], st['B'][idx], st['N'][idx]
            r['sigma'] = r['b'][:, 2] / np.linalg.norm(r['b'][:, :2], axis=1)
            r['left'], r['right'] = st['P3'][-1][idx], st['P3'][0][idx]
            r['left_in'], r['right_in'] = r['left'] - dg.C_INTRADOS * st['N'][idx], r['right'] - dg.C_INTRADOS * st['N'][idx]
        for p in M['patches'].values():
            p['V'][:, 2] = S.f(p['V'])
        M['fair']['V'][:, 2] = S.f(M['fair']['V'])
        M['walls'] = dg.falsework(M['D'], M['segs'], M['ribs'], M['cls'], M['X'])
    if SIMPLE and not ON_S and not STRICT:                              # second pass: the ribs as parabola strips through the corners
        strips = parabola_strips(M, S, strips, M['skeleton'])
        pieces = {f: patch_sides(M, f, strips) for f in sorted(M['patches'])}
        M['scheme_strips'], M['scheme_pieces'] = strips, pieces
        M['skeleton'] = skeleton(M, strips, pieces)
        for k, r in enumerate(M['ribs']):
            st = strips[k]; idx = [int(np.argmin(np.abs(st['u'] - x))) for x in r['u']]
            r['t'], r['b'], r['N'] = st['T'][idx], st['B'][idx], st['N'][idx]
            r['sigma'] = r['b'][:, 2] / np.linalg.norm(r['b'][:, :2], axis=1)
            r['left'], r['right'] = st['P3'][-1][idx], st['P3'][0][idx]
            r['left_in'], r['right_in'] = r['left'] - dg.C_INTRADOS * st['N'][idx], r['right'] - dg.C_INTRADOS * st['N'][idx]
        M['walls'] = dg.falsework(M['D'], M['segs'], M['ribs'], M['cls'], M['X'])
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
    sk = M['skeleton']
    ribs = {}
    for k, q in sk['quads'].items():
        nr = len(q['rulings']) - 1
        x = np.linspace(0, nr, 4 * nr + 1); i = np.arange(nr + 1)
        uR, uL = np.interp(x, i, q['uR']), np.interp(x, i, q['uL'])   # the cell chords and three between each two
        if STRICT:                                     # the network's quad: parabola x line, 3 x 2 control points
            CV = M['net']['CV'][('q', k)]
            F = bezier_fit(CV)
            P3 = bez_eval(CV, *[x.ravel() for x in np.meshgrid(np.linspace(0, 1, 4 * nr + 1), np.linspace(0, 1, 4), indexing='ij')]).reshape(4 * nr + 1, 4, 3)
            wid = np.linalg.norm(CV[:, 1] - CV[:, 0], axis=1)
            ribs[k] = dict(G=P3, P3=P3, nurbs=F, fit=M['net']['dev'][('q', k)], n=q['n'], joint=q['joint'], width=(wid.min(), wid.max()))
            continue
        if SIMPLE and ON_S:                            # the strip of S between the quad ends: degree 2, few spans
            xx = np.linspace(0, nr, 16 * nr + 1)
            G = np.stack([ruling2_dense(strips[k], a, b, 9) for a, b in zip(np.interp(xx, i, q['uR']), np.interp(xx, i, q['uL']))])
            P3f = S.point(G.reshape(-1, 2)).reshape(G.shape[0], G.shape[1], 3)
            for ns in range(1, 4 * MAX_SPANS + 1):
                F, err = fit_grid(P3f, ns, 1, deg_v=2, deg_u=2)
                if err <= QUAD_TOL:
                    break
            P3 = P3f[::4, ::(G.shape[1] - 1) // 3]
            wid = np.array([arclen(S.point(ruling2_dense(strips[k], a, a, 41)))[-1] for a in q['u']])
            ribs[k] = dict(G=P3, P3=P3, nurbs=F, fit=err, n=q['n'], joint=q['joint'], width=(wid.min(), wid.max()))
            continue
        if SIMPLE:                                     # a ruled degree-2 strip: as few spans as its edges need
            ER, EL = strips[k]['edges']
            xx = np.linspace(0, nr, 16 * nr + 1)
            R3, L3 = eval_edge(ER, np.interp(xx, i, q['uR'])), eval_edge(EL, np.interp(xx, i, q['uL']))
            P3f = np.stack([R3 + w * (L3 - R3) for w in np.linspace(0, 1, 4)], axis=1)
            for ns in range(max(ER['spans'], EL['spans']), 3 * MAX_SPANS + 1):
                F, err = fit_grid(P3f, ns, 1, deg_v=1, deg_u=2)
                if err <= 0.001:
                    break
            P3 = P3f[::4]
            wid = np.linalg.norm(eval_edge(EL, q['u']) - eval_edge(ER, q['u']), axis=1)
            ribs[k] = dict(G=P3, P3=P3, nurbs=F, fit=err, n=q['n'], joint=q['joint'], width=(wid.min(), wid.max()))
            continue
        G = np.stack([ruling2(strips[k], a, b) for a, b in zip(uR, uL)], axis=1)     # rows x m
        P3 = np.stack([S.point(row) for row in G])
        F, err = fit_grid(np.transpose(P3, (1, 0, 2)), q['n'], 1, deg_v=3)
        ribs[k] = dict(grid=G, P3=P3, nurbs=F, fit=err, n=q['n'], joint=q['joint'])
    J = np.array([q['joint'] for q in sk['quads'].values()])
    log(f'skeleton: {len(ribs)} edge quads of one tile (140 mm) across, {sum(q["n"] for q in sk["quads"].values())} cells of one tile'
        f' and one joint ({J.min() * 1000:.1f}-{max(q["joint_max"] for q in sk["quads"].values()) * 1000:.1f} mm); {sum(1 for k in sk["faces"] if k[0] == "node")} node faces,'
        f' {sum(1 for k in sk["faces"] if k[0] == "foot")} leg feet')
    if SIMPLE and not STRICT:
        W = np.array([r['width'] for r in ribs.values()])
        C = np.array([r['nurbs']['CV'].shape[0] for r in ribs.values()])
        log(f'  edge quads: degree 2 along and across, {C.min()}-{C.max()} x 3 control points (median {int(np.median(C))}),'
            f' within {max(r["fit"] for r in ribs.values()) * 1000:.1f} mm of S')
    patches = {}
    allk = []
    for f in sorted(M['patches']):
        pieces = M['scheme_pieces'][f]
        if STRICT:
            CV = M['net']['CV'][('p', f)]
            F = bezier_fit(CV)
            u, v = [x.ravel() for x in np.meshgrid(np.linspace(0, 1, 31), np.linspace(0, 1, 31), indexing='ij')]
            P3 = bez_eval(CV, u, v).reshape(31, 31, 3)
            patches[f] = dict(pieces=pieces, sides=None, kinds=[sd[0] for sd in M['net']['pinfo'][f]], grid=P3[..., :2], P3=P3,
                              nurbs=F, fit=M['net']['dev'][('p', f)], dev=M['net']['dev'][('p', f)], kink=0.0)
            log(f'  P{f}: 3 x 3 control points, off the TNA surface at most {patches[f]["dev"] * 1000:.0f} mm')
            continue
        if SIMPLE:
            F, err, kinds, meta, P3 = spline_patch(M, S, strips, pieces, tol=PATCH_TOL if ON_S else EDGE_TOL)
            kk = spline_kinks(F, meta, strips, P3) if not ON_S else seam_kinks(F, P3, S); allk.append(kk)
            Q = eval_surface(F, (60, 60)).reshape(-1, 3)
            dev = Q[:, 2] - S.f(Q[:, :2])
            patches[f] = dict(pieces=pieces, sides=None, kinds=kinds, grid=P3[..., :2], P3=P3, nurbs=F, fit=err,
                              dev=float(np.abs(dev).max()), kink=float(kk.max()))
            log(f'  P{f}: degree 2, {F["CV"].shape[0]} x {F["CV"].shape[1]} control points; fit {err * 1000:.1f} mm, off S at most'
                f' {patches[f]["dev"] * 1000:.1f} mm; angle to the rib strips along its sides median {np.median(kk):.1f}, max {kk.max():.1f} deg')
            continue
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
    if allk:
        a = np.concatenate(allk)
        log(f'  patch to rib strip along the seams: median {np.median(a):.1f}, p90 {np.percentile(a, 90):.1f}, max {a.max():.1f} deg')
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
