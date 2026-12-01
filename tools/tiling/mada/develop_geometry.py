"""MADA ribbed tile vault (Block et al., FABRICATE 2014): fabrication geometry from the compas_tna thrust network.

The steps follow the paper ('Form Finding', 'Falsework', 'Assembly and Decentring') and its exploded view, Fig. 2b:

  1. classify    rib crossings V, rib mid-nodes E and patch centres F. The network is a stretched quad grid of ribs
                 subdivided once: one mid-node per rib segment and one node in the middle of each patch.
  2. straighten  every rib segment in plan: its mid-node moves onto the line between its two anchors (crossings or
                 supports), so each segment lies in one vertical plane ("the rib arches in between patches were
                 straightened, made possible through the in-plane arch action achievable in the ribs' widths").
  3. rib curves  "interpolating curves through the nodes": along each continuous rib a cubic spline z(s) through the
                 node heights, s = length in plan. Straight in plan per segment, smooth in elevation.
  4. patches     the infills between the ribs: the patch lines E-F-E become interpolating curves as well (smooth,
                 shape-preserving through the three node heights), and each patch is the smoothest surface (thin plate)
                 that contains its rib curves on the boundary and its two patch curves inside.
  5. rib strips  RIB_WIDTH wide, tangent to the surface (cross slope = mean of the two neighbouring patches). This is
                 the rib twist that the two masonite profiles of the falsework reproduce.
  6. falsework   one planar stud wall per rib segment: two masonite profiles (one on each face of the studs) whose top
                 edges follow the rib underside on their side, and studs cut to length.
  7. export      3D DXF, 1:1 plan sheet DXF, profile cutting sheets DXF, OBJ, CSV stud and wall lists, JSON, pictures.

Run:  python develop_geometry.py          (needs numpy, scipy, matplotlib, networkx, ezdxf)
Input: ../mada_form_diagram.json (plan, supports, openings) and ../mada_thrust_network.json (heights, compas_tna).
"""
import csv
import json
import os
import sys
sys.dont_write_bytecode = True                 # keep the folder free of __pycache__

import networkx as nx
import numpy as np
import matplotlib.tri as mtri
from matplotlib.path import Path
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import Delaunay, cKDTree
import scipy.sparse as sp
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))                  # the repository
DATA = os.environ.get('MADA_DATA', os.path.join(ROOT, 'data', 'templates', 'mada'))
OUT = os.environ.get('MADA_OUT', os.path.join(ROOT, 'build', 'mada', 'fabrication'))

# ---------------------------------------------------------------------------------------------- parameters (metres)
TILE_L = 0.140         # tile length; one tile spans the rib (Fig. 2b draws the same 140 x 65 mm tile in all three layers)
TILE_W = 0.065         # tile width; 2 x 65 + 10 = 140, so two tiles side by side match one tile length
TILE_T = 0.020         # tile thickness (not given in the paper; assumed)
JOINT = float(os.environ.get("MADA_JOINT", 0.006))   # mortar joint between neighbouring tiles of one layer: petras 2026-12-01, as thin
                       # as the mortar allows (6 mm; the joints stay at JOINT_MIN 5 mm or more on the bends). Fig. 2b draws about 10 mm
BED = 0.010            # mortar bed between two layers
FILL_LAYERS = 2        # "three layers along the ribs, transitioning to two layers for the fills"
RIB_LAYERS = 3         # rib layer, patch layer, top layer; the rib layer stays visible below the fills
RIB_WIDTH = TILE_L     # one tile across the rib
STUD_T = 0.045         # stud thickness along the wall
STUD_D = 0.070         # stud depth across the wall; the two masonite profiles are screwed to its two faces
MASONITE = 0.006       # profile board thickness
STUD_SPACING = 0.30    # largest centre-to-centre stud distance along a wall
PROFILE_DEPTH = 0.15   # depth of a profile board below its top edge (the board reaches the floor where it is lower)
TOP_CLEAR = 0.02       # stud tops stop this far below the lowest point of the profile edges above them
MIN_STUD = 0.10        # shorter studs are left out; the profile stands on the floor there
END_MARGIN = 0.02      # first and last stud stand this far inside the wall ends
WALL_X = 0.0           # face of the existing wall that carries supports 0-4 (x = 0 in the data)
H_RIB = 0.025          # sampling step along the ribs
H_PATCH = 0.05         # mesh size inside the patches
CURVE_FREE = 0.15      # the patch curves are not imposed within this distance of the ribs (smooth join at the rib)
SURFACE = 'fair'       # 'fair': one smooth surface over the whole shell, fitted to the heights of all network nodes, the ribs
                       # are curves on it (as in the paper: ribs tangent to the compression surface) and there is no crease at a
                       # rib; 'patch': every patch solved on its own through the rib splines and its patch curves (creases at
                       # the ribs, bumps at the patch centres)
FAIR_WEIGHT = 3000.0   # weight of a node height against the bending energy of the faired surface: 3000 keeps the nodes
                       # within 4 mm rms, 19 mm at most, of the thrust network
SLOPE_STEP = 0.06      # cross slope of a patch at a rib: finite difference over this distance into the patch (a quarter of it on
                       # the faired surface, which has no crease: the left and right slopes then differ only by curvature x step)
SLOPE_SMOOTH = 0.05    # and smoothed along the rib with a Gaussian of this width

T_FILL = FILL_LAYERS * TILE_T + (FILL_LAYERS - 1) * BED      # fills: reference surface +- T_FILL / 2 (50 mm)
C_REF = T_FILL / 2 + (RIB_LAYERS - FILL_LAYERS) * (TILE_T + BED)   # rib underside (falsework top) below the mid-surface (55 mm)
REF_INTRADOS = True    # the reference surface S (the strict 3-point network of scheme.py) is the inner face: the rib
                       # underside and falsework top; the layers stack outward on it with their real thickness
C_INTRADOS = 0.0 if REF_INTRADOS else C_REF                          # rib underside below the reference surface
E_PROFILE = STUD_D / 2 + MASONITE / 2        # profile mid-planes on either side of the rib's vertical plane


# ---------------------------------------------------------------------------------------------- 0. input
def load():
    D = json.load(open(os.path.join(DATA, 'mada_form_diagram.json')))
    XY = np.array(D['nodes'], float)
    T = json.load(open(os.path.join(DATA, 'mada_thrust_network.json')))['data']['vertex']
    P = np.array([[v['x'], v['y'], v['z']] for v in T.values()])
    d, idx = cKDTree(P[:, :2]).query(XY)
    assert d.max() < 1e-4 and len(set(idx)) == len(XY), 'thrust network does not match the form diagram'
    return D, XY, P[idx, 2]


def ccw_neighbours(G, XY):
    return {u: sorted(G[u], key=lambda v: np.arctan2(XY[v][1] - XY[u][1], XY[v][0] - XY[u][0])) for u in G}


def faces_of(G, XY):
    """All faces of the plane graph, each a CCW node cycle (the outer face comes out CW)."""
    nb = ccw_neighbours(G, XY)
    seen, faces = set(), []
    for u in G:
        for v in G[u]:
            if (u, v) in seen:
                continue
            f, a, b = [], u, v
            while (a, b) not in seen:
                seen.add((a, b)); f.append(a)
                n = nb[b]; c = n[(n.index(a) - 1) % len(n)]   # next half-edge: turn to the neighbour clockwise from a
                a, b = b, c
            faces.append(f)
    return faces


def cross2(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def area(P):
    P = np.asarray(P)
    return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1])


# ---------------------------------------------------------------------------------------------- 1. classify
def classify(D, XY):
    """V (rib crossings), E (rib mid-nodes), F (patch centres), S (supports).
    Edges always join an E node to a V or F node, so the graph is bipartite. At each E node the two neighbours along
    the rib (boundary edges, or the most opposite pair) are V, the others F. A two-colouring with these constraints,
    seeded at an opening corner (a rib crossing), separates V from F."""
    G = nx.Graph(); G.add_edges_from(map(tuple, D['edges']))
    sup = {int(i) for i in D['supports']}
    A, B = nx.bipartite.sets(G)
    corner = next(v for o in D['openings'] for v in o if G.degree(v) == 4 and v not in sup)
    VF, Es = (A, B) if corner in A else (B, A)
    VF, Es = set(VF) - sup, set(Es) - sup
    H = G.copy(); H.add_edges_from(map(tuple, D['support_closing_edges']))
    faces = faces_of(H, XY)
    outer = min(faces, key=lambda f: area(XY[f]))
    bnd = {frozenset(e) for e in zip(outer, outer[1:] + outer[:1])}
    for o in D['openings']:
        bnd |= {frozenset(e) for e in zip(o, o[1:] + o[:1])}
    C = nx.Graph(); C.add_nodes_from(VF)
    for e in Es:
        nb = list(G[e])                                    # supports count as rib ends here
        bn = [v for v in nb if frozenset((e, v)) in bnd]
        if len(bn) == 2:
            rib = bn
        else:
            ang = lambda v: np.arctan2(XY[v][1] - XY[e][1], XY[v][0] - XY[e][0])
            pairs = sorted((abs((ang(a) - ang(b)) % (2 * np.pi) - np.pi), a, b) for i, a in enumerate(nb) for b in nb[i + 1:])
            rib = [pairs[0][1], pairs[0][2]]
        cross = [v for v in nb if v not in rib]
        rib, cross = [v for v in rib if v not in sup], [v for v in cross if v not in sup]
        if len(rib) == 2: C.add_edge(*rib, s=0)
        if len(cross) == 2: C.add_edge(*cross, s=0)
        for r in rib:
            for c in cross: C.add_edge(r, c, s=1)
    col, bad = {}, 0
    corners = {v for o in D['openings'] for v in o if G.degree(v) == 4 and v in VF}
    for comp in nx.connected_components(C):
        seed = next((v for v in comp if v in corners), next(iter(comp)))
        col[seed] = 0
        for u, v in nx.bfs_edges(C, seed): col[v] = col[u] ^ C[u][v]['s']
        bad += sum(col[u] ^ col[v] != C[u][v]['s'] for u, v in C.subgraph(comp).edges())
    assert bad == 0, f'{bad} conflicts in the rib / patch classification'
    cls = {v: ('V' if col[v] == 0 else 'F') for v in VF}
    cls.update({e: 'E' for e in Es}); cls.update({s: 'S' for s in sup})
    return G, cls


# ---------------------------------------------------------------------------------------------- 2. rib segments
def rib_segments(G, cls, XY):
    """Rib segments (a, e, b): anchors a, b are crossings or supports, e the mid-node (None for a segment without one).
    Returns the segments and the straightened plan positions."""
    segs = []
    for e in sorted(i for i in cls if cls[i] == 'E'):
        a, b = sorted(j for j in G[e] if cls[j] in 'VS')
        segs.append((a, e, b))
    for u, v in G.edges():
        if cls[u] in 'VS' and cls[v] in 'VS':
            segs.append((min(u, v), None, max(u, v)))
    X = XY.copy()
    for a, e, b in segs:
        if e is not None:
            d = XY[b] - XY[a]; X[e] = XY[a] + d * ((XY[e] - XY[a]) @ d) / (d @ d)
    # number the segments left to right (by midpoint x, then y), as wall / rib ids R01, R02, ...
    segs.sort(key=lambda s: (round((XY[s[0]][0] + XY[s[2]][0]) / 2, 1), -(XY[s[0]][1] + XY[s[2]][1]) / 2))
    return segs, X


def rib_lines(segs, cls, X, max_turn=45.0):
    """Continuous ribs: at every crossing the most opposite pair of segments continues the rib, if it turns by less
    than max_turn degrees in plan. Ribs end at supports. Returns lists of (segment index, reversed?)."""
    at = {}
    for k, (a, e, b) in enumerate(segs):
        at.setdefault(a, []).append((k, 0)); at.setdefault(b, []).append((k, 1))
    link = {}
    for v, inc in at.items():
        if cls[v] != 'V':
            continue
        def direction(k, end):
            a, _, b = segs[k]; d = (X[b] - X[a]) if end == 0 else (X[a] - X[b]); return d / np.linalg.norm(d)
        cand = sorted(((float(direction(k1, e1) @ direction(k2, e2)), (k1, e1), (k2, e2))
                       for i, (k1, e1) in enumerate(inc) for (k2, e2) in inc[i + 1:]))
        used = set()
        for c, p, q in cand:
            if c > -np.cos(np.radians(max_turn)) or p[0] in used or q[0] in used:
                continue
            used |= {p[0], q[0]}; link[p] = q; link[q] = p
    lines, done = [], set()
    for k in range(len(segs)):
        if k in done:
            continue
        # walk back to the start of this rib
        cur, end = k, 0
        while (cur, end) in link and link[(cur, end)][0] != k:
            nk, ne = link[(cur, end)]; cur, end = nk, 1 - ne
            if cur == k: break
        chain, cur, rev = [], cur, (end == 1)
        while True:
            chain.append((cur, rev)); done.add(cur)
            out_end = 0 if rev else 1
            nxt = link.get((cur, out_end))
            if nxt is None or nxt[0] in done:
                break
            cur, rev = nxt[0], (nxt[1] == 1)
        lines.append(chain)
    return lines


def sample_ribs(segs, lines, X, Z):
    """Centreline samples per segment: plan straight, z from the cubic spline of its rib.
    Returns per segment: dict(u, P (n x 3), ue (u of the mid-node), L, A, d, n)."""
    out = [None] * len(segs)
    for chain in lines:
        nodes = []
        for k, rev in chain:
            a, e, b = segs[k]
            seq = [a] + ([e] if e is not None else []) + [b]
            nodes += (seq[::-1] if rev else seq)[(1 if nodes else 0):]
        Pn = X[nodes]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Pn, axis=0), axis=1))])
        spl = CubicSpline(s, Z[nodes], bc_type='natural') if len(nodes) > 2 else None
        pos = 0
        for k, rev in chain:
            a, e, b = segs[k]
            A, B = X[a], X[b]; L = np.linalg.norm(B - A); d = (B - A) / L; n = np.array([-d[1], d[0]])
            ue = float((X[e] - A) @ d) if e is not None else None
            # arc-length position of anchor a along the rib
            ia = nodes.index(a, pos) if not rev else nodes.index(b, pos)
            s0 = s[ia]
            knots = [0.0, L] if ue is None else [0.0, ue, L]
            u = np.unique(np.concatenate([np.linspace(knots[i], knots[i + 1], max(2, int(np.ceil((knots[i + 1] - knots[i]) / H_RIB)) + 1))
                                          for i in range(len(knots) - 1)]))
            su = (s0 + u) if not rev else (s0 + (L - u))
            z = spl(su) if spl is not None else np.interp(u, [0, L], [Z[a], Z[b]])
            z = np.maximum(z, 0.0)                         # the spline may dip a fraction of a mm under the floor
            P = np.column_stack([A + np.outer(u, d), z])
            out[k] = dict(u=u, P=P, ue=ue, L=L, A=A, d=d, n=n)
            pos = ia + (2 if e is not None else 1)
    return out


# ---------------------------------------------------------------------------------------------- 4. patches
def patch_polygons(D, G, cls, XY):
    H = G.copy(); H.add_edges_from(map(tuple, D['support_closing_edges']))
    faces = faces_of(H, XY)
    polys = {}
    for f in sorted(i for i in cls if cls[i] == 'F'):
        nb = ccw_neighbours(H, XY)[f]
        poly = []
        for a in nb:                       # the face to the left of f -> a runs from a to the next neighbour (CCW)
            face = next(fc for fc in faces if any(fc[i] == f and fc[(i + 1) % len(fc)] == a for i in range(len(fc))))
            i = face.index(f); path = (face[i + 1:] + face[:i])
            poly += path[:-1]
        polys[f] = poly
    return polys


def boundary_piece(p, q, segs, ribs, Z, X):
    """Samples from node p to node q along the patch boundary: a rib half-segment, or a straight closing line."""
    for k, (a, e, b) in enumerate(segs):
        ends = [a, b] + ([e] if e is not None else [])
        if p in ends and q in ends and (e is None or e in (p, q)):
            r = ribs[k]
            upos = {a: 0.0, b: r['L']}
            if e is not None: upos[e] = r['ue']
            u0, u1 = upos[p], upos[q]
            m = (r['u'] >= min(u0, u1) - 1e-9) & (r['u'] <= max(u0, u1) + 1e-9)
            idx = np.where(m)[0]
            if u0 > u1: idx = idx[::-1]
            return r['P'][idx], [(k, i) for i in idx]
    # closing line between two supports: straight, linear z
    n = max(2, int(np.ceil(np.linalg.norm(X[q] - X[p]) / H_RIB)) + 1)
    t = np.linspace(0, 1, n)
    P = np.column_stack([X[p] + np.outer(t, X[q] - X[p]), Z[p] + t * (Z[q] - Z[p])])
    return P, [None] * n


def cot_laplacian(V2, T):
    n = len(V2); I, J, W = [], [], []
    Mdiag = np.zeros(n)
    for (i, j, k) in T:
        for (a, b, c) in ((i, j, k), (j, k, i), (k, i, j)):   # angle at c, opposite edge a-b
            u, v = V2[a] - V2[c], V2[b] - V2[c]
            cot = (u @ v) / abs(u[0] * v[1] - u[1] * v[0])
            I += [a, b]; J += [b, a]; W += [0.5 * cot, 0.5 * cot]
        A = 0.5 * abs(cross2(V2[j] - V2[i], V2[k] - V2[i]))
        Mdiag[[i, j, k]] += A / 3
    Wm = sp.csr_matrix((W, (I, J)), shape=(n, n))
    L = sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm
    return L, Mdiag


def grad_operator(V2, T):
    """per-face gradient of the piecewise linear interpolant: Gx, Gy (m x n) and face areas"""
    m, n = len(T), len(V2)
    P0, P1, P2 = V2[T[:, 0]], V2[T[:, 1]], V2[T[:, 2]]
    A2 = (P1[:, 0] - P0[:, 0]) * (P2[:, 1] - P0[:, 1]) - (P1[:, 1] - P0[:, 1]) * (P2[:, 0] - P0[:, 0])   # twice the signed area
    rows = np.repeat(np.arange(m), 3); cols = T.ravel()
    # grad phi_i = perp(opposite edge) / (2A), opposite edge oriented ccw
    E = [P2 - P1, P0 - P2, P1 - P0]                      # edge opposite vertex 0, 1, 2
    gx = np.column_stack([-e[:, 1] for e in E]) / A2[:, None]
    gy = np.column_stack([e[:, 0] for e in E]) / A2[:, None]
    Gx = sp.csr_matrix((gx.ravel(), (rows, cols)), shape=(m, n))
    Gy = sp.csr_matrix((gy.ravel(), (rows, cols)), shape=(m, n))
    return Gx, Gy, 0.5 * np.abs(A2)

def boundary_edges(T):
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); f = np.tile(np.arange(len(T)), 3)
    key = np.sort(E, axis=1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = cnt[inv.ravel()] == 1
    return E[b], f[b]                                    # oriented as in their face (ccw), so the outward normal is to the right

def hessian_energy(V2, T):
    """Q (n x n) with z' Q z = sum over a, b of int (d_a d_b z)^2, the vertex Hessians found from the weak form
    int V : W = - int grad z . div W + int_boundary grad z . W n, with lumped mass; also returns the lumped mass."""
    n = len(V2)
    Gx, Gy, A = grad_operator(V2, T)
    G = {0: Gx, 1: Gy}
    Mk = np.zeros(n); np.add.at(Mk, T.ravel(), np.repeat(A / 3, 3))
    Eb, fb = boundary_edges(T)
    d = V2[Eb[:, 1]] - V2[Eb[:, 0]]; le = np.linalg.norm(d, axis=1)
    nout = np.column_stack([d[:, 1], -d[:, 0]]) / le[:, None]          # ccw face: outward normal is the edge turned clockwise
    Q = sp.csr_matrix((n, n)); Minv = sp.diags(1.0 / Mk)
    for a in (0, 1):
        for b in (0, 1):
            Dint = -(G[a].T @ sp.diags(A) @ G[b])
            w = 0.5 * le * nout[:, a]
            S = sp.csr_matrix((np.concatenate([w, w]), (np.concatenate([Eb[:, 0], Eb[:, 1]]), np.concatenate([fb, fb]))), shape=(n, len(T)))
            D = (Dint + S @ G[b]).tocsr()
            Q = Q + D.T @ Minv @ D
    return Q.tocsr(), Mk


def cross_curves(f, G, cls, X, Z):
    """The patch lines through the patch centre f as interpolating curves: each pair of opposite neighbours
    (a, f, c) gives a plan polyline a-f-c with z(s) a shape-preserving cubic (PCHIP) through the three node heights.
    Returns the points (n x 3) imposed on the patch (not f itself, nor the parts within CURVE_FREE of the ribs) and
    the full curves for drawing."""
    nb = sorted(G[f], key=lambda v: np.arctan2(X[v][1] - X[f][1], X[v][0] - X[f][0]))
    pts, full = [], []
    for a, c in zip(nb[:len(nb) // 2], nb[len(nb) // 2:]):
        P = X[[a, f, c]]; zz = Z[[a, f, c]]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        zc = PchipInterpolator(s, zz)                     # smooth, no overshoot: a crown at f stays at f
        ss = np.linspace(0, s[2], max(3, int(np.ceil(s[2] / H_RIB)) + 1))
        full.append(np.column_stack([np.interp(ss, s, P[:, 0]), np.interp(ss, s, P[:, 1]), zc(ss)]))
        for i in (0, 1):
            n = max(2, int(np.ceil((s[i + 1] - s[i]) / (H_PATCH / 2))) + 1)
            for t in np.linspace(0, 1, n)[1:-1]:
                si = s[i] + t * (s[i + 1] - s[i])
                if min(si, s[2] - si) < CURVE_FREE: continue   # leave the curve free next to the ribs
                q = P[i] + t * (P[i + 1] - P[i]); pts.append([q[0], q[1], float(zc(si))])
    return np.array(pts).reshape(-1, 3), full


def mesh_patch(B2, Fxy, C2=np.zeros((0, 2))):
    """Triangulate the plan polygon B2 (closed, CCW) with an interior grid, the patch centre and the points C2
    of the curves through it. Vertex order: boundary, centre, curve points, grid."""
    path = Path(np.vstack([B2, B2[:1]]))
    x0, y0 = B2.min(0); x1, y1 = B2.max(0)
    h = H_PATCH; xs = np.arange(x0, x1 + h, h); ys = np.arange(y0, y1 + h, h * np.sqrt(3) / 2)
    G2 = np.array([[x + (h / 2 if r % 2 else 0), y] for r, y in enumerate(ys) for x in xs])
    G2 = G2[path.contains_points(G2)]
    seg_a, seg_b = B2, np.roll(B2, -1, axis=0)
    def dist(P):
        AB = seg_b - seg_a; t = np.clip(np.einsum('pij,ij->pi', P[:, None] - seg_a[None], AB) / np.einsum('ij,ij->i', AB, AB), 0, 1)
        C = seg_a[None] + t[..., None] * AB[None]; return np.linalg.norm(P[:, None] - C, axis=2).min(1)
    G2 = G2[dist(G2) > 0.6 * h]
    K2 = np.vstack([[Fxy], C2])
    G2 = G2[np.min(np.linalg.norm(G2[:, None] - K2[None], axis=2), axis=1) > 0.6 * h]
    V2 = np.vstack([B2, [Fxy], C2, G2])
    T = Delaunay(V2).simplices
    cen = V2[T].mean(1)
    T = T[path.contains_points(cen)]
    a2 = cross2(V2[T[:, 1]] - V2[T[:, 0]], V2[T[:, 2]] - V2[T[:, 0]])
    T = T[np.abs(a2) > 1e-12]
    T[a2[np.abs(a2) > 1e-12] < 0] = T[a2[np.abs(a2) > 1e-12] < 0][:, [0, 2, 1]]
    return V2, T


def solve_patch(V2, T, fixed, zfix):
    L, Md = cot_laplacian(V2, T)
    Q = (L.T @ sp.diags(1.0 / Md) @ L).tocsr()
    n = len(V2); free = np.setdiff1d(np.arange(n), fixed)
    z = np.zeros(n); z[fixed] = zfix
    z[free] = spla.spsolve(Q[free][:, free].tocsc(), -Q[free][:, fixed] @ zfix)
    return z


# ---------------------------------------------------------------------------------------------- 6. falsework
def falsework(D, segs, ribs, cls, X):
    """One planar stud wall per rib segment, in the vertical plane of the straightened rib.
    Each wall: two masonite profiles screwed to the two faces of the studs, at +-E_PROFILE from the rib plane. The top
    edge of a profile is the rib underside (C_INTRADOS below the reference surface, along the rib strip normal) where it
    crosses the profile plane, so left and right edges differ by the rib's cross slope: the twist.
    Wall ends: at a crossing, cut back so that walls of half thickness h do not overlap (h / tan(angle / 2)); at a
    floor support, where the profile edge reaches the floor; at the wall supports, at the wall face."""
    h = STUD_D / 2 + MASONITE
    at = {}
    for k, (a, e, b) in enumerate(segs):
        at.setdefault(a, []).append((k, ribs[k]['d'])); at.setdefault(b, []).append((k, -ribs[k]['d']))
    trim = {}
    for v, inc in at.items():
        for k, dk in inc:
            t = 0.0
            for k2, d2 in inc:
                if k2 == k: continue
                th = np.arccos(np.clip(dk @ d2, -1, 1))
                if th > 1e-6: t = max(t, h / np.tan(th / 2))
            trim[(k, v)] = t if len(inc) > 1 else 0.0          # crossings, and supports where several ribs meet (91)
    walls = []
    for k, ((a, e, b), r) in enumerate(zip(segs, ribs)):
        n3 = np.array([r['n'][0], r['n'][1], 0.0])
        u_lo, u_hi = trim[(k, a)], r['L'] - trim[(k, b)]
        prof = {}
        for name, sgn in (('L', 1), ('R', -1)):
            lam = (sgn * E_PROFILE + C_INTRADOS * (r['N'] @ n3)) / (r['b'] @ n3)
            Q = r['P'] + lam[:, None] * r['b'] - C_INTRADOS * r['N']
            u = (Q[:, :2] - r['A']) @ r['d']; z = Q[:, 2]
            o = np.argsort(u); u, z = u[o], z[o]
            xy = r['A'] + np.outer(u, r['d']) + sgn * E_PROFILE * r['n']
            keep = (u >= u_lo) & (u <= u_hi) & (z > 0) & (xy[:, 0] >= WALL_X)
            if keep.sum() < 2:
                prof[name] = None; continue
            uu = u[keep]
            def at_u(x): return float(np.interp(x, u, z))
            # ends: the cuts at crossings, where the top edge reaches the floor, where the plane meets the wall face
            cand_lo = [u_lo]; cand_hi = [u_hi]
            neg = np.where(z <= 0)[0]
            if len(neg):
                left = neg[u[neg] < uu[0]]; right = neg[u[neg] > uu[-1]]
                if len(left): i = left[-1]; cand_lo.append(u[i] + (u[i + 1] - u[i]) * (0 - z[i]) / (z[i + 1] - z[i]))
                if len(right): i = right[0]; cand_hi.append(u[i - 1] + (u[i] - u[i - 1]) * (0 - z[i - 1]) / (z[i] - z[i - 1]))
            dx = r['d'][0]
            if abs(dx) > 1e-9:
                uw = (WALL_X - (r['A'][0] + sgn * E_PROFILE * r['n'][0])) / dx
                if dx > 0: cand_lo.append(uw)
                else: cand_hi.append(uw)
            u0, u1 = max(cand_lo), min(cand_hi)
            ui = np.concatenate([[u0], uu[(uu > u0) & (uu < u1)], [u1]])
            zi = np.array([max(0.0, at_u(x)) for x in ui])
            prof[name] = dict(u=ui, z=zi, zb=np.maximum(0.0, zi - PROFILE_DEPTH))
        P_ok = [p for p in prof.values() if p is not None]
        if not P_ok:
            walls.append(dict(id=f'R{k + 1:02d}', seg=(a, e, b), profiles=prof, studs=[], profile_area=0.0, u0=0, u1=0)); continue
        u0 = max(p['u'][0] for p in P_ok); u1 = min(p['u'][-1] for p in P_ok)
        studs = []
        span = u1 - u0 - 2 * END_MARGIN - STUD_T
        if span > 0:
            n = int(np.ceil(span / STUD_SPACING)) + 1
            for us in np.linspace(u0 + END_MARGIN + STUD_T / 2, u1 - END_MARGIN - STUD_T / 2, n):
                xs = np.linspace(us - STUD_T / 2, us + STUD_T / 2, 5)
                top = min(np.interp(xs, p['u'], p['z']).min() for p in P_ok)
                L = np.floor((top - TOP_CLEAR) * 1000) / 1000
                if L >= MIN_STUD:
                    c = r['A'] + us * r['d']
                    studs.append(dict(u=float(us), x=float(c[0]), y=float(c[1]), length=float(L)))
        area_ = sum(float(np.trapezoid(p['z'] - p['zb'], p['u'])) for p in P_ok)
        walls.append(dict(id=f'R{k + 1:02d}', seg=(a, e, b), profiles=prof, studs=studs, profile_area=area_,
                          u0=float(u0), u1=float(u1), A=r['A'], d=r['d'], n=r['n']))
    return walls


# ---------------------------------------------------------------------------------------------- main
def fair_surface(patches, ribs, cls, X, Z, weight):
    """One smooth surface over all patches (welded at their shared rib samples): the heights z minimise the thin-plate
    Hessian energy int |Hess z|^2 in plan (natural boundary conditions, so the free edge arches keep their shape) plus
    weight x the squared misfit to the network heights of
    every rib crossing, rib mid-node and patch centre, with the supports and the closing lines between them held.
    The patch meshes and the rib samples take their heights from it, so the ribs become curves on the surface and two
    patches meet at a rib without a crease. Returns the welded mesh, its heights and the misfit per node."""
    offs, Vs, Ts, off = {}, [], [], 0
    for f in sorted(patches):
        p = patches[f]
        offs[f] = off; Vs.append(p['V'][:, :2]); Ts.append(p['T'] + off); off += len(p['V'])
    V2 = np.vstack(Vs); T = np.vstack(Ts)
    parent = np.arange(len(V2))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for i, j in cKDTree(V2).query_pairs(1e-9):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    root = np.array([find(i) for i in range(len(V2))])
    keep, glob = np.unique(root, return_inverse=True)
    VW, TW = V2[keep], glob[T]
    n = len(VW)
    zcur = np.zeros(n); fixed = set()
    for f, p in patches.items():
        g = glob[offs[f] + np.arange(len(p['V']))]
        zcur[g] = p['V'][:, 2]
        fixed.update(int(g[i]) for i, tg in enumerate(p['tags']) if tg is None)    # closing line between two supports
    tree = cKDTree(VW)
    for v in (v for v in cls if cls[v] == 'S'):
        d, i = tree.query(X[v]); assert d < 1e-9; fixed.add(int(i)); zcur[i] = Z[v]
    nodes = [v for v in sorted(cls) if cls[v] in 'VEF']
    d, vid = tree.query(X[nodes]); assert d.max() < 1e-9, 'a network node is not a mesh vertex'
    fixed = np.array(sorted(fixed)); free = np.setdiff1d(np.arange(n), fixed)
    Q, _ = hessian_energy(VW, TW)          # not L' M^-1 L: that one flattens the free edges (dz/dn -> 0 at the arches)
    Wd = sp.coo_matrix((np.full(len(vid), weight), (vid, vid)), shape=(n, n))
    A = (Q + Wd).tocsr()
    rhs = np.zeros(n); np.add.at(rhs, vid, weight * Z[nodes])
    z = zcur.copy()
    z[free] = spla.spsolve(A[free][:, free].tocsc(), rhs[free] - A[free][:, fixed] @ z[fixed])
    for f, p in patches.items():
        p['V'][:, 2] = z[glob[offs[f] + np.arange(len(p['V']))]]
    for k, r in enumerate(ribs):
        d, idx = tree.query(r['P'][:, :2]); assert d.max() < 1e-9, f'rib {k}: a sample is not a mesh vertex'
        r['P'][:, 2] = np.maximum(z[idx], 0.0)
    return dict(V=np.column_stack([VW, z]), T=TW, misfit={v: float(z[i] - Z[v]) for v, i in zip(nodes, vid)})


def main():
    D, XY, Z = load()
    G, cls = classify(D, XY)
    n_cls = {k: sum(1 for v in cls.values() if v == k) for k in 'VEFS'}
    print('1. classify:', n_cls)

    segs, X = rib_segments(G, cls, XY)
    moved = np.linalg.norm(X - XY, axis=1)
    print(f'2. straighten: {len(segs)} rib segments; mid-nodes moved median {np.median(moved[[s[1] for s in segs if s[1] is not None]]):.3f} m, max {moved.max():.3f} m')

    lines = rib_lines(segs, cls, X)
    ribs = sample_ribs(segs, lines, X, Z)
    over = max(r['P'][:, 2].max() - max(Z[[a for a in (s[0], s[2])]].max(), Z[s[1]] if s[1] is not None else -1) for s, r in zip(segs, ribs))
    print(f'3. rib curves: {len(lines)} continuous ribs; spline rises at most {over:.3f} m above the highest node of its segment;'
          f' lowest point {min(r["P"][:, 2].min() for r in ribs):.3f} m')

    # 4. patches ------------------------------------------------------------------------------------------------
    polys = patch_polygons(D, G, cls, XY)
    patches = {}
    for f, poly in polys.items():
        B3, tags = [], []
        for p, q in zip(poly, poly[1:] + poly[:1]):
            P, tg = boundary_piece(p, q, segs, ribs, Z, X)
            B3.append(P[:-1]); tags += tg[:-1]
        B3 = np.vstack(B3)
        assert area(B3[:, :2]) > 0, f'patch {f}: boundary is not counter-clockwise'
        C3, curve_lines = cross_curves(f, G, cls, X, Z)
        V2, T = mesh_patch(B3[:, :2], X[f], C3[:, :2])
        a_mesh = 0.5 * np.abs(cross2(V2[T[:, 1]] - V2[T[:, 0]], V2[T[:, 2]] - V2[T[:, 0]])).sum()
        assert abs(a_mesh - area(B3[:, :2])) < 1e-6 * max(1, area(B3[:, :2])) + 1e-6, f'patch {f}: mesh does not fill the polygon'
        nb = len(B3)
        z = solve_patch(V2, T, np.arange(nb + 1 + len(C3)), np.concatenate([B3[:, 2], [Z[f]], C3[:, 2]]))
        patches[f] = dict(V=np.column_stack([V2, z]), T=T, nb=nb, tags=tags, poly=poly, curves=curve_lines)
    fair = None
    if SURFACE == 'fair':
        fair = fair_surface(patches, ribs, cls, X, Z, FAIR_WEIGHT)
        mis = fair['misfit']
        print(f'4a. faired surface: one thin-plate surface over {len(fair["V"])} vertices, fitted to {len(mis)} network heights'
              f' (weight {FAIR_WEIGHT:g}): misfit rms {np.sqrt(np.mean(np.square(list(mis.values())))) * 1000:.0f} mm,'
              f' at most {max(abs(v) for v in mis.values()) * 1000:.0f} mm (node {max(mis, key=lambda v: abs(mis[v]))})')
    nv = sum(len(p['V']) for p in patches.values()); nt = sum(len(p['T']) for p in patches.values())
    itp = {f: mtri.LinearTriInterpolator(mtri.Triangulation(p['V'][:, 0], p['V'][:, 1], p['T']), p['V'][:, 2]) for f, p in patches.items()}
    dev = []                                             # surface vs the straight patch lines of the network
    for f in patches:
        for e in G[f]:
            for t in (0.25, 0.5, 0.75):
                q = X[f] * (1 - t) + X[e] * t; zq = float(np.ma.filled(itp[f](q[0], q[1]), np.nan))
                if np.isfinite(zq): dev.append(zq - (Z[f] * (1 - t) + Z[e] * t))
    dev = np.array(dev)
    print(f'4. patches: {len(patches)} patches, {nv} vertices, {nt} triangles; highest point'
          f' {max(p["V"][:, 2].max() for p in patches.values()):.3f} m (network {Z.max():.3f} m); surface minus the straight'
          f' patch lines of the network: median {np.median(dev):+.3f}, range {dev.min():+.3f} to {dev.max():+.3f} m')

    # 5. rib strips ---------------------------------------------------------------------------------------------
    side = {}                                            # segment -> {+1: patches on the left, -1: on the right}
    for f, pt in patches.items():
        for tg in pt['tags']:
            if tg is None: continue
            k = tg[0]; r = ribs[k]
            side.setdefault(k, {}).setdefault(1 if (X[f] - r['A']) @ r['n'] > 0 else -1, set()).add(f)
    crease = []
    for k, r in enumerate(ribs):
        n_s = len(r['u']); sig = np.full((n_s, 2), np.nan)        # cross slope dz/dn seen from the left / right patch
        for sgn, fs in side.get(k, {}).items():
            col = 0 if sgn > 0 else 1
            for i in range(n_s):
                C = r['P'][i]
                for step in ((SLOPE_STEP / 4, SLOPE_STEP / 8) if SURFACE == 'fair' else (SLOPE_STEP, SLOPE_STEP / 2, SLOPE_STEP / 4)):
                    q = C[:2] + sgn * step * r['n']
                    zq = [float(np.ma.filled(itp[f](q[0], q[1]), np.nan)) for f in fs]
                    zq = [v for v in zq if np.isfinite(v)]
                    if zq:
                        sig[i, col] = (zq[0] - C[2]) / (sgn * step); break
        has = ~np.isnan(sig)
        r['sides'] = [bool(has[:, 0].any()), bool(has[:, 1].any())]
        W = np.exp(-0.5 * ((r['u'][:, None] - r['u'][None]) / SLOPE_SMOOTH) ** 2)
        for c in (0, 1):                                  # fill gaps, then smooth along the rib
            if has[:, c].any():
                v = np.interp(r['u'], r['u'][has[:, c]], sig[has[:, c], c])
                sig[:, c] = (W @ v) / W.sum(1)
        sigma = np.nanmean(sig, axis=1)
        if np.isnan(sigma).any(): sigma = np.where(np.isnan(sigma), 0.0, sigma)
        if all(r['sides']): crease += list(np.degrees(np.arctan(sig[:, 0]) - np.arctan(sig[:, 1])))
        P = r['P']
        t = np.gradient(P, r['u'], axis=0); t /= np.linalg.norm(t, axis=1)[:, None]
        b = np.column_stack([np.tile(r['n'], (len(P), 1)), sigma]); b /= np.linalg.norm(b, axis=1)[:, None]
        N = np.cross(t, b); N /= np.linalg.norm(N, axis=1)[:, None]
        N[N[:, 2] < 0] *= -1
        r.update(sigma=sigma, t=t, b=b, N=N, crease=(sig[:, 0] - sig[:, 1]) if all(r['sides']) else None,
                 left=P + 0.5 * RIB_WIDTH * b, right=P - 0.5 * RIB_WIDTH * b,
                 left_in=P + 0.5 * RIB_WIDTH * b - C_INTRADOS * N, right_in=P - 0.5 * RIB_WIDTH * b - C_INTRADOS * N)
    crease = np.abs(np.array(crease))
    twist = [np.degrees(np.ptp(np.arctan(r['sigma']))) for r in ribs]
    edge_off = [0.5 * RIB_WIDTH / np.sqrt(1 + r['sigma'] ** 2) for r in ribs if not all(r['sides'])]
    print(f'5. rib strips: {RIB_WIDTH:.2f} m wide; twist along a segment median {np.median(twist):.1f} deg, max {np.max(twist):.1f} deg;'
          f' crease between neighbouring patches at a rib median {np.median(crease):.1f} deg, p90 {np.percentile(crease, 90):.1f} deg;'
          f' shell edge {np.median(np.concatenate(edge_off)):.3f} m outside the boundary-rib centreline in plan (median)')

    # 6. falsework ----------------------------------------------------------------------------------------------
    walls = falsework(D, segs, ribs, cls, X)
    ns = sum(len(w['studs']) for w in walls)
    print(f'6. falsework: {len(walls)} planar stud walls, {ns} studs ({sum(st["length"] for w in walls for st in w["studs"]):.1f} m of timber),'
          f' {2 * len(walls)} masonite profiles ({sum(w["profile_area"] for w in walls):.2f} m2);'
          f' stud lengths {min(st["length"] for w in walls for st in w["studs"]):.3f}-{max(st["length"] for w in walls for st in w["studs"]):.3f} m')
    stats = dict(patch_dev_median=float(np.median(dev)), patch_dev_min=float(dev.min()), patch_dev_max=float(dev.max()),
                 moved_median=float(np.median(moved[[s_[1] for s_ in segs if s_[1] is not None]])), moved_max=float(moved.max()),
                 n_ribs=len(lines), spline_over=float(over), patch_top=float(max(p['V'][:, 2].max() for p in patches.values())),
                 twist_median=float(np.median(twist)), twist_max=float(np.max(twist)), crease_median=float(np.median(crease)),
                 crease_p90=float(np.percentile(crease, 90)), edge_offset_median=float(np.median(np.concatenate(edge_off))),
                 n_studs=ns, timber_m=float(sum(st['length'] for w in walls for st in w['studs'])),
                 masonite_m2=float(sum(w['profile_area'] for w in walls)))
    if fair is not None:
        mv = np.array(list(fair['misfit'].values()))
        stats.update(fair_weight=FAIR_WEIGHT, fair_misfit_rms=float(np.sqrt(np.mean(mv ** 2))), fair_misfit_max=float(np.abs(mv).max()))
    return dict(D=D, XY=XY, Z=Z, G=G, cls=cls, segs=segs, X=X, lines=lines, ribs=ribs, patches=patches, walls=walls, stats=stats,
                fair=fair)


if __name__ == '__main__':
    M = main()
    if '--no-export' not in sys.argv:
        from export_fabrication import export_all
        export_all(M, OUT)
