"""Tile sizes of the patch layer and the top layer of Fig. 2b, back-projected onto a smooth surface through network B."""
import sys, json, numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import CloughTocher2DInterpolator
sys.path.insert(0, '.'); sys.dont_write_bytecode = True
from fig2b_layers import proj, XYB, ZB, D, objs, s, tu, a, b
from fig2b_rib import polys, fit_tv, segs
SURF = CloughTocher2DInterpolator(XYB, ZB)
def backproject(Pp, tv):
    """page points (pdfplumber, y down) -> 3D points on the B surface (first hit along the view ray)."""
    out = np.full((len(Pp), 3), np.nan)
    lam = np.linspace(-8, 8, 1601)
    for i, (x, y) in enumerate(Pp):
        uu = (x - tu) / s; vv = (-y - tv) / s
        X = uu * np.cos(a) - lam * np.sin(a); Y = uu * np.sin(a) + lam * np.cos(a)
        zr = (vv - np.sin(b) * lam) / np.cos(b)
        g = zr - SURF(X, Y)
        ok = np.isfinite(g)
        idx = np.where(ok[:-1] & ok[1:] & (g[:-1] > 0) & (g[1:] <= 0))[0]
        if len(idx) == 0: continue
        k = idx[0]; t = g[k] / (g[k] - g[k + 1])
        out[i] = [X[k] + t * (X[k + 1] - X[k]), Y[k] + t * (Y[k + 1] - Y[k]), zr[k] + t * (zr[k + 1] - zr[k])]
    return out
def layer_segments(x0, x1, y0, y1, lw, stroke):
    out = []
    for o in objs:
        bx = o['bbox']; cx = (bx[0] + bx[2]) / 2; cy = (bx[1] + bx[3]) / 2
        if x0 < cx < x1 and y0 < cy < y1 and abs(o['lw'] - lw) < 1e-6 and str(o['stroke']).strip('[]()').replace(' ', '') == stroke:
            P = np.array(o['pts'], float)
            for p, q in zip(P[:-1], P[1:]): out.append((p, q))
    return np.array(out)
def measure(name, segs2, outline, tv_range):
    sc, tv = fit_tv(outline.mean(1), polys, *tv_range)
    print(f'{name}: tv {tv:.2f}, outline fit {sc:.2f} pt')
    E = backproject(segs2.reshape(-1, 2), tv).reshape(-1, 2, 3)
    ok = np.isfinite(E).all(axis=(1, 2))
    L3 = np.linalg.norm(E[ok, 1] - E[ok, 0], axis=1)
    h, edges = np.histogram(L3 * 1000, bins=np.arange(0, 260, 10))
    print(f'  {ok.sum()} of {len(E)} segments back-projected; 3D length (mm) histogram:')
    for c, e0 in zip(h, edges[:-1]):
        if c: print('   %4d-%4d %5d %s' % (e0, e0 + 10, c, '#' * int(60 * c / h.max())))
    return E[ok], L3
if __name__ == '__main__':
    out_p = layer_segments(355, 550, 328, 425, 0.267, '0.0,0.0,0.0')
    tl_p = layer_segments(355, 550, 328, 425, 0.133, '0.0,0.0,0.0')
    Ep, Lp = measure('patch layer', tl_p, out_p, (-500, -150))
    np.save('patch_E.npy', Ep)
    out_t = layer_segments(355, 535, 225, 330, 0.267, '0.0,0.0,0.0')
    tl_t = layer_segments(355, 535, 225, 330, 0.1, '0.8')
    Et, Lt = measure('top layer', tl_t, out_t, (-450, -100))
    np.save('top_E.npy', Et)
