"""Geodesic distance on triangle meshes, for the tile courses.

heat_idt     the heat method (Crane, Weischedel, Wardetzky 2013/2017) on the intrinsic Delaunay triangulation of the
             mesh (Fisher, Springborn, Schroeder, Desbrun 2007), with the source set held at d = 0 in the Poisson step.
             This is CGAL's Heat_method_3 in its Intrinsic_Delaunay mode; the intrinsic flips make the cotan Laplacian
             an M-matrix (no negative weights inside), which keeps the heat flow positive and accurate far from the
             source even where the 3D mesh has obtuse or very thin triangles (steep springings).
steiner      shortest paths through a graph of Steiner points on the mesh edges (Lanthier, Maheshwari, Sack 2001):
             every graph path is a path on the surface, so the result is an upper bound of the exact polyhedral
             distance and converges to it as the number of points per edge grows. Used to check heat_idt.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.sparse.csgraph import dijkstra


# ---------------------------------------------------------------------------------------------- intrinsic Delaunay
def _halfedges(T):
    """Half-edge h = 3 f + i runs from T[f, i] to T[f, (i + 1) % 3]. Returns twin (-1 on the boundary)."""
    nf = len(T)
    src = T.ravel(); dst = np.roll(T, -1, axis=1).ravel()
    key = {}
    for h, (a, b) in enumerate(zip(src.tolist(), dst.tolist())):
        key[(a, b)] = h
    twin = np.full(3 * nf, -1, dtype=np.int64)
    for h, (a, b) in enumerate(zip(src.tolist(), dst.tolist())):
        t = key.get((b, a))
        if t is not None:
            twin[h] = t
    return twin


def intrinsic_delaunay(V, T, max_flips=None):
    """Flip edges (intrinsically: the surface is unchanged, only the triangulation of its metric) until every interior
    edge is Delaunay (the two opposite angles add up to at most pi). Returns the triangles, the length of the edge
    opposite each corner (nf x 3: corner i is opposite the edge from vertex i+1 to i+2) and the number of flips."""
    T = np.array(T, dtype=np.int64).copy()
    nf = len(T)
    twin = _halfedges(T)
    # length of half-edge h (from T[f,i] to T[f,i+1])
    hl = np.linalg.norm(V[np.roll(T, -1, axis=1)] - V[T], axis=2).ravel()
    Tl = T.tolist(); tw = twin.tolist(); L = hl.tolist()

    def cot_opp(h):
        """cot of the angle opposite half-edge h in its face."""
        f, i = divmod(h, 3)
        a = L[h]; b = L[3 * f + (i + 1) % 3]; c = L[3 * f + (i + 2) % 3]
        s = 0.5 * (a + b + c)
        area = max(s * (s - a) * (s - b) * (s - c), 0.0) ** 0.5
        return (b * b + c * c - a * a) / (4.0 * area) if area > 0 else -1e30

    stack = [h for h in range(3 * nf) if tw[h] > h]
    instack = set(stack)
    flips = 0
    limit = max_flips or 50 * len(stack) + 1000
    while stack and flips < limit:
        h = stack.pop(); instack.discard(h)
        t = tw[h]
        if t < 0:
            continue
        if cot_opp(h) + cot_opp(t) >= -1e-12:
            continue
        # faces f (h: i -> j, opposite vertex k) and g (t: j -> i, opposite vertex l)
        f, a = divmod(h, 3); g, b = divmod(t, 3)
        i, j, k = Tl[f][a], Tl[f][(a + 1) % 3], Tl[f][(a + 2) % 3]
        l = Tl[g][(b + 2) % 3]
        h_jk, h_ki = 3 * f + (a + 1) % 3, 3 * f + (a + 2) % 3
        h_il, h_lj = 3 * g + (b + 1) % 3, 3 * g + (b + 2) % 3
        l_ij, l_jk, l_ki, l_il, l_lj = L[h], L[h_jk], L[h_ki], L[h_il], L[h_lj]
        # new diagonal k-l: lay out i=(0,0), j=(l_ij,0), k above, l below
        xk = (l_ij ** 2 + l_ki ** 2 - l_jk ** 2) / (2 * l_ij); yk = max(l_ki ** 2 - xk ** 2, 0.0) ** 0.5
        xl = (l_ij ** 2 + l_il ** 2 - l_lj ** 2) / (2 * l_ij); yl = -max(l_il ** 2 - xl ** 2, 0.0) ** 0.5
        l_kl = ((xk - xl) ** 2 + (yk - yl) ** 2) ** 0.5
        tw_jk, tw_ki, tw_il, tw_lj = tw[h_jk], tw[h_ki], tw[h_il], tw[h_lj]
        # new faces: f = (k, l, j)? keep orientation: old f = (i, j, k) ccw, g = (j, i, l) ccw
        # new f = (l, j, k): half-edges l->j, j->k, k->l ; new g = (k, i, l): k->i, i->l, l->k
        Tl[f] = [l, j, k]; Tl[g] = [k, i, l]
        F0, G0 = 3 * f, 3 * g
        L[F0 + 0], L[F0 + 1], L[F0 + 2] = l_lj, l_jk, l_kl
        L[G0 + 0], L[G0 + 1], L[G0 + 2] = l_ki, l_il, l_kl
        # twins
        def link(x, y):
            tw[x] = y
            if y >= 0:
                tw[y] = x
        link(F0 + 0, tw_lj); link(F0 + 1, tw_jk); link(F0 + 2, G0 + 2)
        link(G0 + 0, tw_ki); link(G0 + 1, tw_il)
        flips += 1
        for x in (F0 + 0, F0 + 1, G0 + 0, G0 + 1):
            y = min(x, tw[x]) if tw[x] >= 0 else -1
            if y >= 0 and y not in instack:
                stack.append(y); instack.add(y)
    T2 = np.array(Tl, dtype=np.int64)
    Lh = np.array(L).reshape(-1, 3)                       # Lh[f, i] = length of half-edge i -> i+1
    opp = np.column_stack([Lh[:, 1], Lh[:, 2], Lh[:, 0]])  # opp[f, i] = edge opposite corner i
    return T2, opp, flips


# ---------------------------------------------------------------------------------------------- heat method
def _operators(T, opp):
    """Cotan Laplacian (positive semi-definite), lumped mass, triangle areas and corner cotangents from edge lengths."""
    a, b, c = opp[:, 0], opp[:, 1], opp[:, 2]
    s = 0.5 * (a + b + c)
    A = np.sqrt(np.maximum(s * (s - a) * (s - b) * (s - c), 1e-300))
    cot = np.column_stack([(b ** 2 + c ** 2 - a ** 2), (c ** 2 + a ** 2 - b ** 2), (a ** 2 + b ** 2 - c ** 2)]) / (4 * A[:, None])
    n = T.max() + 1
    I, J, W = [], [], []
    for i in range(3):                                     # corner i weights the opposite edge (i+1, i+2)
        p, q = T[:, (i + 1) % 3], T[:, (i + 2) % 3]
        I += [p, q]; J += [q, p]; W += [0.5 * cot[:, i]] * 2
    Wm = sp.csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    Lc = (sp.diags(np.asarray(Wm.sum(1)).ravel()) - Wm).tocsc()
    Mv = np.zeros(n)
    for i in range(3):
        np.add.at(Mv, T[:, i], A / 3)
    return Lc, Mv, A, cot


def _layout(opp):
    """2D positions of the three corners of each intrinsic triangle (corner 0 at the origin, corner 1 on +x)."""
    a, b, c = opp[:, 0], opp[:, 1], opp[:, 2]               # c = |01|, b = |20|, a = |12|
    P = np.zeros((len(opp), 3, 2))
    P[:, 1, 0] = c
    x2 = (c ** 2 + b ** 2 - a ** 2) / (2 * c)
    P[:, 2, 0] = x2; P[:, 2, 1] = np.sqrt(np.maximum(b ** 2 - x2 ** 2, 0.0))
    return P


def heat_idt(V, T, sources, t_factor=1.0, return_info=False):
    """Geodesic distance from the source vertices (heat method on the intrinsic Delaunay triangulation)."""
    T2, opp, flips = intrinsic_delaunay(np.asarray(V, float), np.asarray(T))
    n = len(V)
    Lc, Mv, A, cot = _operators(T2, opp)
    h = np.mean(opp)
    t = t_factor * h * h
    src = np.unique(np.asarray(sources, dtype=np.int64))
    delta = np.zeros(n); delta[src] = 1.0
    K = (sp.diags(Mv) + t * Lc).tocsc()
    u = spla.splu(K, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(delta)
    # gradient of u per triangle in the 2D layout
    P = _layout(opp)
    G = np.zeros((len(T2), 2))
    for i in range(3):
        e = P[:, (i + 2) % 3] - P[:, (i + 1) % 3]           # edge opposite corner i, counter-clockwise
        G += u[T2[:, i]][:, None] * np.column_stack([-e[:, 1], e[:, 0]])
    G /= (2 * A)[:, None]
    gn = np.linalg.norm(G, axis=1)
    X = np.where(gn[:, None] > 0, -G / np.maximum(gn, 1e-300)[:, None], 0.0)
    # right-hand side b_j = sum_f A_f grad(B_j) . X_f, grad(B_j) = rot90(e_j) / (2 A)
    b = np.zeros(n)
    for i in range(3):
        e = P[:, (i + 2) % 3] - P[:, (i + 1) % 3]
        np.add.at(b, T2[:, i], 0.5 * (-e[:, 1] * X[:, 0] + e[:, 0] * X[:, 1]))
    free = np.setdiff1d(np.arange(n), src)
    phi = np.zeros(n)
    Lff = Lc[free][:, free].tocsc()
    phi[free] = spla.splu(Lff, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True)).solve(b[free])
    if return_info:
        return phi, dict(flips=flips, t=t, h=h, neg_weights=int((cot < -1e-12).sum()), umin=float(u.min()), u=u)
    return phi


def heat_idt_far(V, T, sources, u_min=1e-200, margin=1.0, overlap=(0.1, 0.6), log=None):
    """heat_idt for a domain many heat lengths across. The heat u decays like exp(-d / sqrt(t)), sqrt(t) = mean edge
    length, and underflows to 0 about 380 edge lengths from the source (7 m on a 20 mm mesh): beyond, d is meaningless.
    Then restart: the vertices with d <= D (D = margin before the first underflowed vertex) become the source of a new
    heat solve, d2 = distance from that region, and beyond D the distance is d2 + c, c fitted where both are valid
    (overlap band above D), blended linearly across that band. Repeats until no vertex underflows."""
    d, info = heat_idt(V, T, sources, return_info=True)
    stages = []
    while True:
        bad = info['u'] <= u_min
        if not bad.any():
            break
        D = d[bad].min() - margin
        region = np.where(d <= D)[0]
        d2, info = heat_idt(V, T, region, return_info=True)
        lo, hi = D + overlap[0], D + overlap[1]
        band = (d >= lo) & (d <= hi) & (info['u'] > u_min)
        c = float(np.median(d[band] - d2[band]))
        res = d[band] - d2[band] - c
        w = np.clip((d - lo) / (hi - lo), 0.0, 1.0)          # 0 below the band (keep d), 1 above (take d2 + c)
        valid_old = ~bad
        dn = np.where(valid_old, (1 - w) * d + w * (d2 + c), d2 + c)
        stages.append(dict(D=float(D), c=float(c), overlap_rms=float(np.sqrt(np.mean(res ** 2))), overlap_max=float(np.abs(res).max())))
        if log:
            log(f'    heat restart at d = {D:.2f} m: overlap misfit rms {stages[-1]["overlap_rms"] * 1000:.1f} mm, max {stages[-1]["overlap_max"] * 1000:.1f} mm')
        d = dn
    return d, stages


# ---------------------------------------------------------------------------------------------- Steiner graph reference
def steiner(V, T, sources, m=4):
    """Upper bound of the exact polyhedral geodesic distance at the vertices: Dijkstra on a graph with m Steiner points
    on every edge, linked by straight segments across every triangle."""
    V = np.asarray(V, float); T = np.asarray(T, np.int64)
    n = len(V)
    E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    Eu, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.ravel().reshape(3, -1).T                     # face f, local edge (0: 01, 1: 12, 2: 20) -> edge id
    ne = len(Eu)
    tt = np.arange(1, m + 1) / (m + 1)
    SP = V[Eu[:, 0]][:, None] + tt[None, :, None] * (V[Eu[:, 1]] - V[Eu[:, 0]])[:, None]   # ne x m x 3
    Pall = np.vstack([V, SP.reshape(-1, 3)])
    sid = n + np.arange(ne * m).reshape(ne, m)            # node ids of the Steiner points of each edge
    # nodes of each face: 3 corners + 3 m Steiner points
    nodes = [T[:, 0:1], T[:, 1:2], T[:, 2:3]]
    for k in range(3):
        nodes.append(sid[inv[:, k]])
    Nf = np.hstack(nodes)                                  # nf x (3 + 3m)
    # which edge each local node lies on (corners lie on two edges)
    on = np.zeros((3 + 3 * m, 3), bool)
    on[0, [0, 2]] = True; on[1, [0, 1]] = True; on[2, [1, 2]] = True
    for k in range(3):
        on[3 + k * m: 3 + (k + 1) * m, k] = True
    pairs = [(i, j) for i in range(3 + 3 * m) for j in range(i + 1, 3 + 3 * m)]
    I = np.concatenate([Nf[:, i] for i, j in pairs]); J = np.concatenate([Nf[:, j] for i, j in pairs])
    w = np.linalg.norm(Pall[I] - Pall[J], axis=1)
    G = sp.coo_matrix((w, (I, J)), shape=(len(Pall), len(Pall))).tocsr()
    G = G.minimum(G.T) if False else G
    d = dijkstra(G, directed=False, indices=np.unique(sources), min_only=True)
    return d[:n]
