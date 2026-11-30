"""Measure tile sizes of the three tile layers of FABRICATE Fig. 2b (page 25) against the page-25 network B."""
import json, numpy as np
from scipy.spatial import cKDTree
S = '/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/'
objs = json.load(open(S + 'pdf/page25_objs.json'))
B = json.load(open(S + 'pdf/page25_exact2.json'))
H = json.load(open(S + 'pdf/page25_heights.json'))
D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
XYB = np.array(B['plan']); ZB = np.array(B['z'])
a = b = np.radians(30.0); s = H['view']['scale_pt_per_m']; tu = H['view']['tu']
def proj(P, tv):
    X, Y, Z = P[..., 0], P[..., 1], P[..., 2]
    u = s * (np.cos(a) * X + np.sin(a) * Y) + tu
    v = s * (np.sin(b) * (-np.sin(a) * X + np.cos(a) * Y) + np.cos(b) * Z) + tv
    return np.stack([u, -v], -1)            # pdfplumber: y down
def segs_in(x0, x1, y0, y1, pred):
    out = []
    for o in objs:
        bx = o['bbox']; cx = (bx[0] + bx[2]) / 2; cy = (bx[1] + bx[3]) / 2
        if x0 < cx < x1 and y0 < cy < y1 and pred(o):
            P = np.array(o['pts'], float)
            for p, q in zip(P[:-1], P[1:]): out.append((p, q))
    return np.array(out)
if __name__ == '__main__':
    rib = segs_in(355, 550, 420, 515, lambda o: abs(o['lw'] - 0.133) < 1e-6 and o['kind'] == 'lines' and o['stroke'] == [0.0, 0.0, 0.0])
    L = np.linalg.norm(rib[:, 1] - rib[:, 0], axis=1)
    print('rib layer segments', len(rib), 'length pct', np.percentile(L, [5, 25, 50, 75, 95]).round(3))
    np.save('rib_segs.npy', rib)
    patch = segs_in(355, 550, 328, 425, lambda o: abs(o['lw'] - 0.133) < 1e-6 and o['stroke'] == [0.0, 0.0, 0.0])
    L = np.linalg.norm(patch[:, 1] - patch[:, 0], axis=1)
    print('patch layer segments', len(patch), 'length pct', np.percentile(L, [5, 25, 50, 75, 95]).round(3))
    np.save('patch_segs.npy', patch)
    top = segs_in(355, 535, 225, 330, lambda o: abs(o['lw'] - 0.1) < 1e-6 and str(o['stroke']).strip('[]()') in ('0.8',))
    L = np.linalg.norm(top[:, 1] - top[:, 0], axis=1)
    print('top layer segments', len(top), 'length pct', np.percentile(L, [5, 25, 50, 75, 95]).round(3))
    np.save('top_segs.npy', top)
    print('network B: nodes', len(XYB), 'z range', ZB.min().round(2), ZB.max().round(2))
