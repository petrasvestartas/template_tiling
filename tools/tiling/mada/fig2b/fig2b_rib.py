import sys, json, numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, '.'); sys.path.insert(0, '../fab'); sys.dont_write_bytecode = True
from fig2b_layers import proj, XYB, ZB, D
import develop_geometry as dg
XY = np.array(D['nodes'], float)
G, cls = dg.classify(D, XY)
segs, _ = dg.rib_segments(G, cls, XY)
P3 = np.column_stack([XYB, ZB])
def seg_poly(sg, n=60):
    a, e, b = sg
    nodes = [a] + ([e] if e is not None else []) + [b]
    P = P3[nodes]; t = np.linspace(0, 1, n)
    if len(nodes) == 3:
        d1 = np.linalg.norm(P[1] - P[0]); d2 = np.linalg.norm(P[2] - P[1]); tm = d1 / (d1 + d2)
        l0 = (t - tm) * (t - 1) / tm; l1 = t * (t - 1) / (tm * (tm - 1)); l2 = t * (t - tm) / (1 - tm)
        return l0[:, None] * P[0] + l1[:, None] * P[1] + l2[:, None] * P[2]
    return P[0] + np.outer(t, P[1] - P[0])
polys = [seg_poly(sg) for sg in segs]
def fit_tv(mid, polys, lo, hi, tol=1.0):
    tree = cKDTree(mid)
    S0 = np.vstack([proj(p, 0.0) for p in polys])
    best = None
    for tv in np.arange(lo, hi, 0.1):
        d, _ = tree.query(S0 + [0, -tv])
        sc = np.mean(np.minimum(d, 3.0))
        if best is None or sc < best[0]: best = (sc, tv)
    return best
if __name__ == '__main__':
    rib = np.load('rib_segs.npy'); mid = rib.mean(1)
    sc, tv = fit_tv(mid, polys, -700, -100)
    print('rib layer tv %.2f (mean clipped distance %.2f pt)' % (tv, sc))
    vec = rib[:, 1] - rib[:, 0]; L = np.linalg.norm(vec, axis=1); u = vec / np.maximum(L, 1e-9)[:, None]
    out = []
    for k, (sg, p) in enumerate(zip(segs, polys)):
        Q = proj(p, tv); cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
        A, Bq = Q[:-1], Q[1:]; AB = Bq - A
        t = np.clip(np.einsum('pij,ij->pi', mid[:, None] - A[None], AB) / np.einsum('ij,ij->i', AB, AB), 0, 1)
        C = A[None] + t[..., None] * AB[None]; dd = np.linalg.norm(mid[:, None] - C, axis=2)
        j = dd.argmin(1); d = dd[np.arange(len(mid)), j]; tj = t[np.arange(len(mid)), j]
        dirs = AB / np.linalg.norm(AB, axis=1)[:, None]
        cosang = np.abs(np.einsum('ij,ij->i', u, dirs[j]))
        inner = (j > 2) & (j < len(A) - 3)                  # leave out the crossings
        rung = (d < 1.6) & (cosang < 0.7) & (L > 0.5) & inner
        if rung.sum() < 4: continue
        spos = np.sort(cum[j[rung]] + tj[rung] * np.linalg.norm(AB[j[rung]], axis=1))
        g = np.diff(spos)
        # rungs come in pairs (two edges of the joint gap)? cluster by gap
        l3 = np.linalg.norm(np.diff(p, axis=0), axis=1)
        l3_inner = l3[3:len(A) - 3].sum(); lp_inner = (cum[len(A) - 3] - cum[3])
        out.append((k, sg, l3.sum(), rung.sum(), np.median(L[rung]), np.median(g), np.percentile(g, 10), np.percentile(g, 90), l3_inner, lp_inner))
    for r in out:
        k, sg, l3, n, rl, gm, g10, g90, l3i, lpi = r
        print('R%02d %-16s 3D %.2f m | rungs %3d, rung %.2f pt, gaps median %.3f (p10 %.3f, p90 %.3f) pt | inner 3D %.2f m / proj %.1f pt -> %.1f pt/m -> pitch %.1f mm' % (
            k + 1, str(sg), l3, n, rl, gm, g10, g90, l3i, lpi, lpi / l3i, 1000 * gm / (lpi / l3i)))

def clusters(x, tol):
    x = np.sort(x); groups = [[x[0]]]
    for v in x[1:]:
        if v - groups[-1][-1] < tol: groups[-1].append(v)
        else: groups.append([v])
    return groups
if __name__ == '__main__':
    print('\nclustered joints (positions within 0.3 pt = one joint)')
    pit, gapw = [], []
    for k, (sg, p) in enumerate(zip(segs, polys)):
        Q = proj(p, tv); cum = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])
        A, Bq = Q[:-1], Q[1:]; AB = Bq - A
        t = np.clip(np.einsum('pij,ij->pi', mid[:, None] - A[None], AB) / np.einsum('ij,ij->i', AB, AB), 0, 1)
        C = A[None] + t[..., None] * AB[None]; dd = np.linalg.norm(mid[:, None] - C, axis=2)
        j = dd.argmin(1); d = dd[np.arange(len(mid)), j]; tj = t[np.arange(len(mid)), j]
        dirs = AB / np.linalg.norm(AB, axis=1)[:, None]
        cosang = np.abs(np.einsum('ij,ij->i', u, dirs[j]))
        inner = (j > 2) & (j < len(A) - 3)
        rung = (d < 1.6) & (cosang < 0.7) & (L > 0.5) & inner
        if rung.sum() < 6: continue
        spos = cum[j[rung]] + tj[rung] * np.linalg.norm(AB[j[rung]], axis=1)
        gr = clusters(spos, 0.3)
        cen = np.array([np.mean(g) for g in gr]); wid = np.array([np.ptp(g) for g in gr])
        if len(cen) < 4: continue
        l3 = np.linalg.norm(np.diff(p, axis=0), axis=1); ptm = (cum[len(A) - 3] - cum[3]) / l3[3:len(A) - 3].sum()
        if ptm < 14: continue                                # strongly foreshortened ribs: skip
        dc = np.diff(cen)
        pit.append(np.median(dc) / ptm); gapw += list(wid[wid > 0.02] / ptm)
        print('R%02d joints %3d  pitch median %.1f mm (p25 %.1f, p75 %.1f)  joint width median %.1f mm  [%.1f pt/m]' % (
            k + 1, len(cen), 1000 * np.median(dc) / ptm, 1000 * np.percentile(dc, 25) / ptm, 1000 * np.percentile(dc, 75) / ptm,
            1000 * np.median(wid[wid > 0.02]) / ptm if (wid > 0.02).any() else 0, ptm))
    print('ALL: pitch median %.1f mm, joint (double line) width median %.1f mm' % (1000 * np.median(pit), 1000 * np.median(gapw)))
