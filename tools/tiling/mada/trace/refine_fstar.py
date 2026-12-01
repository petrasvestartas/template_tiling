"""Read the published Gamma* vertex positions from the picture: every Gamma* edge is a straight drawn line;
fit each to the ridge near the current guess, put every vertex at the least-squares intersection of its lines."""
import json, numpy as np
from PIL import Image
from scipy import ndimage as ndi
from model3 import EF, ALLF, faces
S = 8
im = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')
c = np.asarray(im.crop((1780, 0, 2074, 330)).resize((294 * S, 330 * S), Image.BICUBIC)).astype(float)
st = 255 - c.min(2); st[int(255 * S):, :int(70 * S)] = 0
stf = ndi.spline_filter(st, order=3)
def val(P):   # P: (x, y_up) in crop pixel-centre coords
    P = np.atleast_2d(P)
    return ndi.map_coordinates(stf, [-P[:, 1] * S + (S - 1) / 2, P[:, 0] * S + (S - 1) / 2], order=3, mode='nearest', prefilter=False)
P = np.array(json.load(open('fstar_init.json'))['Pt']); nv = len(P)
E = [tuple(e) for e in EF]
offs = np.arange(-1.8, 1.8001, 0.0625)
def fit_edge(a, b):
    L = np.linalg.norm(b - a); d = (b - a) / L; nrm = np.array([-d[1], d[0]])
    mg = min(2.5, 0.25 * L)
    ss = np.arange(mg, L - mg + 1e-9, 0.4)
    pts, w = [], []
    for s in ss:
        Q = a + s * d + offs[:, None] * nrm; v = val(Q)
        k = [i for i in range(1, len(v) - 1) if v[i] >= v[i - 1] and v[i] >= v[i + 1] and v[i] > 0.5 * v.max() and v[i] > 25]
        if not k: continue
        i = min(k, key=lambda i: abs(offs[i]))
        y0, y1, y2 = v[i - 1], v[i], v[i + 1]; den = y0 - 2 * y1 + y2
        o = offs[i] + (np.clip(0.5 * (y0 - y2) / den, -0.5, 0.5) if den < 0 else 0) * (offs[1] - offs[0])
        pts.append(a + s * d + o * nrm); w.append(y1)
    if len(pts) < 4: return None
    pts, w = np.array(pts), np.array(w)
    cc = (w[:, None] * pts).sum(0) / w.sum(); X = (pts - cc) * np.sqrt(w)[:, None]
    _, _, Vt = np.linalg.svd(X, full_matrices=False); dd = Vt[0]; nn = np.array([-dd[1], dd[0]])
    return cc, nn, np.sqrt(np.average(((pts - cc) @ nn) ** 2, weights=w)), len(pts)
for it in range(12):
    lines = {}
    for (a, b) in E:
        if np.linalg.norm(P[b] - P[a]) < 5.0: continue
        r = fit_edge(P[a], P[b])
        if r is not None and r[2] < 0.6: lines[(a, b)] = r
    newP = P.copy()
    for k in range(nv):
        inc = [lines[e] for e in E if k in e and e in lines]
        Am = 0.05 * np.eye(2); rhs = 0.05 * P[k]
        for cc, nn, rms, npt in inc: Am += np.outer(nn, nn); rhs += nn * (nn @ cc)
        newP[k] = np.linalg.solve(Am, rhs)
    mv = np.linalg.norm(newP - P, axis=1).max(); P = newP
    print('iteration', it, 'max move %.3f px' % mv, 'lines used', len(lines), 'of', len(E))
    if mv < 0.01: break
nl = {k: sum(1 for e in E if k in e and e in lines) for k in range(nv)}
print('vertices with fewer than 2 fitted lines:', [k for k in range(nv) if nl[k] < 2])
print('worst line rms', sorted(((round(v[2], 2), e) for e, v in lines.items()), reverse=True)[:6])
json.dump({'Pt': P.tolist(), 'nlines': nl}, open('fstar_pub.json', 'w'))
