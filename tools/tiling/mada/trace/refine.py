"""Sub-pixel refinement: every edge is a straight drawn line. Fit each line to the ridge of the picture
(cross-section peaks, nearest peak to the current edge), then put every node at the least-squares
intersection of its incident lines. Leaf nodes (supports) sit where their line ends (half-max)."""
import json, sys, numpy as np
from scipy import ndimage as ndi
S = 8
src, dst = sys.argv[1], sys.argv[2]
D = json.load(open(src)); N = {int(k): np.array(v, float) for k, v in D['nodes'].items()}
E = [tuple(e) for e in D['edges']]
st = ndi.spline_filter(np.load('strength8.npy').astype(float), order=3)
deg = {k: 0 for k in N}
for u, v in E: deg[u] += 1; deg[v] += 1
def val(P):  # P in orig px coords (x, y) -> strength (8x map, pixel centres at x*S+(S-1)/2)
    P = np.atleast_2d(P)
    return ndi.map_coordinates(st, [P[:, 1] * S + (S - 1) / 2, P[:, 0] * S + (S - 1) / 2], order=3, mode='nearest', prefilter=False)
offs = np.arange(-1.6, 1.6001, 0.0625)
def fit_edge(a, b, end_a_leaf, end_b_leaf):
    L = np.linalg.norm(b - a); d = (b - a) / L; n = np.array([-d[1], d[0]])
    ma = 1.0 if end_a_leaf else min(2.2, 0.3 * L); mb = 1.0 if end_b_leaf else min(2.2, 0.3 * L)
    ss = np.arange(ma, L - mb + 1e-9, 0.4)
    if len(ss) < 3: ss = np.linspace(0.35 * L, 0.65 * L, 3)
    pts, w = [], []
    for s in ss:
        P = a + s * d + offs[:, None] * n
        v = val(P)
        k = [i for i in range(1, len(v) - 1) if v[i] >= v[i - 1] and v[i] >= v[i + 1] and v[i] > 0.5 * v.max()]
        if not k: continue
        i = min(k, key=lambda i: abs(offs[i]))
        y0, y1, y2 = v[i - 1], v[i], v[i + 1]
        den = y0 - 2 * y1 + y2
        dx = 0.5 * (y0 - y2) / den if den < 0 else 0.0
        o = offs[i] + np.clip(dx, -0.5, 0.5) * (offs[1] - offs[0])
        pts.append(a + s * d + o * n); w.append(y1)
    pts, w = np.array(pts), np.array(w)
    c = (w[:, None] * pts).sum(0) / w.sum()
    X = (pts - c) * np.sqrt(w)[:, None]
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    dd = Vt[0]; nn = np.array([-dd[1], dd[0]])
    res = (pts - c) @ nn
    return c, nn, dd, np.sqrt(np.average(res ** 2, weights=w)), len(pts)
for it in range(int(sys.argv[3]) if len(sys.argv) > 3 else 12):
    lines = {}
    for u, v in E:
        lines[(u, v)] = fit_edge(N[u], N[v], deg[u] == 1, deg[v] == 1)
    # a very short edge is the continuation of a longer drawn line through one of its ends: use that line
    for u, v in E:
        L = np.linalg.norm(N[v] - N[u])
        if L >= 4.5: continue
        d0 = (N[v] - N[u]) / L; best = None
        for e in E:
            if e == (u, v) or not (set(e) & {u, v}): continue
            Le = np.linalg.norm(N[e[1]] - N[e[0]]); de = (N[e[1]] - N[e[0]]) / Le
            ang = np.degrees(np.arccos(min(1, abs(d0 @ de))))
            if ang < 40 and Le > 6 and (best is None or ang < best[0]): best = (ang, e)
        if best: lines[(u, v)] = lines[best[1]]
        else: lines[(u, v)] = (lines[(u, v)][0], lines[(u, v)][1] * 0, lines[(u, v)][2], 0, 0)
        if it == 0: print('short edge', (u, v), 'uses line of', best)
    newN = {}
    for k in N:
        inc = [(e, lines[e]) for e in E if k in e]
        A = np.zeros((2, 2)); r = np.zeros(2); lam = 0.02
        for e, (c, nn, dd, rms, npt) in inc:
            A += np.outer(nn, nn); r += nn * (nn @ c)
        A += lam * np.eye(2); r += lam * N[k]
        p = np.linalg.solve(A, r)
        if deg[k] == 1:   # slide along the line to where the drawn line ends (half of its median strength)
            (e, (c, nn, dd, rms, npt)), = inc
            m = e[0] if e[1] == k else e[1]
            u = dd * np.sign((N[k] - N[m]) @ dd)
            f = c + ((N[m] - c) @ u) * u            # foot of the neighbour on the fitted line
            t0 = (N[k] - f) @ u
            med = np.median(val(f[None] + np.linspace(0.3 * t0, 0.8 * t0, 25)[:, None] * u[None]))
            ts = np.arange(t0 - 3.0, t0 + 4.0, 0.05)
            vv = val(f[None] + ts[:, None] * u[None])
            idx = np.where(vv < 0.5 * med)[0]
            tend = ts[idx[0]] if len(idx) else t0
            p = f + tend * u
        newN[k] = p
    mv = max(np.linalg.norm(newN[k] - N[k]) for k in N)
    N = newN
    print('iteration', it, 'max node move %.3f px' % mv)
rms = sorted(((lines[e][3], e) for e in E), reverse=True)[:8]
print('worst line-fit rms (px):', [(round(a, 2), e) for a, e in rms])
json.dump({'nodes': {str(k): [round(float(p[0]), 3), round(float(p[1]), 3)] for k, p in N.items()}, 'edges': [list(e) for e in E]}, open(dst, 'w'))
