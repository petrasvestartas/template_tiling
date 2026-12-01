"""Boundary First Flattening (Sawhney and Crane, ACM TOG 2017) of a disk-like triangle mesh, in numpy / scipy.

A line-by-line port of the parts of github.com/GeometryCollective/boundary-first-flattening (src/project/Bff.cpp) that
flatten a disk: the cotan Laplacian A, the angle defects K (inside) and k (boundary), the Dirichlet-to-Neumann map that
turns boundary scale factors u into compatible boundary curvatures k~ (and back), the best-fit closed curve with those
curvatures and lengths, and its conformal extension (the real part harmonic, the imaginary part its conjugate).

flatten(V, T)                  u = 0 on the boundary: every boundary edge keeps its length, area distortion lowest
flatten(V, T, straight=idx)    the boundary vertices idx (a run along the boundary) get k~ = 0, so that side maps to a
                               straight line; the turning taken off them goes to the run's two end vertices

Returns uv (n x 2) and the log scale factor u per vertex (a length near vertex i is scaled by exp(u_i) in the plane).
Checked against the reference bff-command-line on the MADA patches (examples/mada/05_sdf_vs_bff.py says how).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


def boundary_loop(T):
    """Boundary vertices of a disk mesh in the order of its triangles' boundary edges (counter-clockwise when the
    triangles are)."""
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    inner = set(map(tuple, E.tolist()))
    nxt = {}
    for a, b in E.tolist():
        if (b, a) not in inner:
            nxt[a] = b
    start = min(nxt)
    loop = [start]
    while nxt[loop[-1]] != start:
        loop.append(nxt[loop[-1]])
    return np.array(loop)


def corner_angles(V, T):
    """Angle at every corner of every triangle (nf x 3)."""
    A = np.zeros(T.shape)
    for i in range(3):
        a = V[T[:, (i + 1) % 3]] - V[T[:, i]]
        b = V[T[:, (i + 2) % 3]] - V[T[:, i]]
        cos = np.einsum('ij,ij->i', a, b) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        A[:, i] = np.arccos(np.clip(cos, -1.0, 1.0))
    return A


def cotan_laplacian(V, T, angles):
    """Positive semi-definite cotan Laplacian (plus 1e-8 I, as the reference)."""
    n = len(V)
    I, J, W = [], [], []
    for i in range(3):
        a, b = T[:, (i + 1) % 3], T[:, (i + 2) % 3]
        w = 0.5 / np.tan(angles[:, i])
        I += [a, b, a, b]; J += [a, b, b, a]; W += [w, w, -w, -w]
    A = sp.csr_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), shape=(n, n))
    return (A + 1e-8 * sp.identity(n)).tocsc()


def flatten(V, T, straight=None):
    V = np.asarray(V, float); T = np.asarray(T, int)
    n = len(V)
    B = boundary_loop(T)
    nb = len(B)
    is_b = np.zeros(n, bool); is_b[B] = True
    Iv = np.flatnonzero(~is_b)
    angles = corner_angles(V, T)

    # angle sums: K = 2 pi - sum inside, k = pi - sum on the boundary
    angle_sum = np.bincount(T.ravel(), angles.ravel(), minlength=n)
    K = 2 * np.pi - angle_sum[Iv]
    k = np.pi - angle_sum[B]

    # Laplacian blocks, the boundary in loop order
    A = cotan_laplacian(V, T, angles)
    Aii = A[Iv][:, Iv].tocsc(); Aib = A[Iv][:, B].tocsc(); Abb = A[B][:, B].tocsc()
    solve_ii = spla.factorized(Aii)
    order = np.concatenate([Iv, B])
    Afull = A[order][:, order].tocsc()
    solve_full = spla.factorized(Afull)

    # boundary edge lengths: edge i from B[i] to B[i + 1]
    l = np.linalg.norm(V[np.roll(B, -1)] - V[B], axis=1)

    # target boundary scale factors u = 0, their compatible curvatures k~ = k - du/dn (Dirichlet to Neumann)
    u_b = np.zeros(nb)
    a = solve_ii(-K - Aib @ u_b)
    dudn = -(Aib.T @ a + Abb @ u_b)
    kt = k - dudn

    if straight is not None:
        # the run straight: no turning at its inner vertices; the turning moves to its two ends (total stays 2 pi)
        pos = {v: i for i, v in enumerate(B.tolist())}
        run = [pos[v] for v in straight]
        inner = run[1:-1]
        moved = kt[inner].sum()
        kt[inner] = 0.0
        kt[run[0]] += 0.5 * moved
        kt[run[-1]] += 0.5 * moved
        # the scale factors these curvatures ask for (Neumann to Dirichlet), shifted to mean zero
        sol = solve_full(np.concatenate([-K, -(k - kt)]))
        u_b = sol[len(Iv):] - sol[len(Iv):].mean()

    # target lengths, the best-fit closed curve: tangents from the cumulative turning, lengths closed in the l-weighted sense
    # (turning at B[i] comes before edge i)
    lstar = np.exp(0.5 * (u_b + np.roll(u_b, -1))) * l
    phi = np.cumsum(kt)
    Tt = np.vstack([np.cos(phi), np.sin(phi)])
    Ninv = l
    m = (Tt * Ninv) @ Tt.T
    lt = lstar - Ninv * (Tt.T @ (np.linalg.solve(m, Tt @ lstar)))
    gamma = np.vstack([np.zeros(2), np.cumsum((lt * Tt).T, axis=0)[:-1]])

    # extend: real part harmonic, imaginary part its conjugate harmonic
    re = np.zeros(n); re[B] = gamma[:, 0]
    re[Iv] = solve_ii(-(Aib @ gamma[:, 0]))
    h = np.zeros(n)
    h[B] = 0.5 * (re[np.roll(B, -1)] - re[np.roll(B, 1)])
    sol = solve_full(np.concatenate([h[Iv], h[B]]))
    im = np.zeros(n); im[Iv] = sol[:len(Iv)]; im[B] = sol[len(Iv):]

    # orientation: the conjugate follows the curve's imaginary part up to sign; triangles come out counter-clockwise
    uv = np.column_stack([re, im])
    d1 = uv[T[:, 1]] - uv[T[:, 0]]; d2 = uv[T[:, 2]] - uv[T[:, 0]]
    if np.median(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) < 0:
        uv[:, 1] *= -1
    uv -= uv.mean(0)

    # the scale factor per vertex the map ended with: area in the plane over area on the surface, per vertex
    a3 = 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    d1 = uv[T[:, 1]] - uv[T[:, 0]]; d2 = uv[T[:, 2]] - uv[T[:, 0]]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    A3 = np.bincount(T.ravel(), np.repeat(a3, 3), minlength=n)
    A2 = np.bincount(T.ravel(), np.repeat(a2, 3), minlength=n)
    u = 0.5 * np.log(A2 / A3)
    return uv, u
