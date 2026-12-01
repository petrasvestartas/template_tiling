"""Hue of every edge of the corrected Gamma, sampled on its fitted centre line, away from other lines."""
import json, colorsys, numpy as np
from PIL import Image
from scipy import ndimage as ndi
D = json.load(open('gamma4.json'))
N = {int(k): np.array(v) for k, v in D['nodes'].items()}
E = [tuple(e) for e in D['edges']]
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(float) / 255
OX, OY = 1330, 20
def rgb(P):  # pixel-centre convention, Gamma-crop coords
    return np.stack([ndi.map_coordinates(im[:, :, c], [P[:, 1] + OY, P[:, 0] + OX], order=1) for c in range(3)], 1)
A = np.array([N[u] for u, v in E]); B = np.array([N[v] for u, v in E])
def dist_other(P, i):
    best = np.full(len(P), 1e9)
    for j in range(len(E)):
        if j == i or set(E[j]) & set(E[i]) and False: continue
        if j == i: continue
        ab = B[j] - A[j]; t = np.clip(((P - A[j]) @ ab) / (ab @ ab), 0, 1)
        best = np.minimum(best, np.linalg.norm(P - (A[j] + t[:, None] * ab), axis=1))
    return best
out = {}
for i, (u, v) in enumerate(E):
    L = np.linalg.norm(B[i] - A[i])
    ts = np.linspace(0.15, 0.85, max(9, int(L * 2)))
    P = A[i] + ts[:, None] * (B[i] - A[i])
    ok = dist_other(P, i) > 1.6
    if ok.sum() < 3:
        out[f'{u}-{v}'] = None; continue
    C = rgb(P[ok])
    hs, ss = [], []
    for r, g, b in C:
        h, l, s = colorsys.rgb_to_hls(r, g, b)
        sat = max(r, g, b) - min(r, g, b)
        if sat > 0.12: hs.append(h * 360); ss.append(sat)
    if len(hs) < 3:
        out[f'{u}-{v}'] = None; continue
    hs = np.array(hs); hs[hs > 300] -= 360
    out[f'{u}-{v}'] = [float(np.median(hs)), float(np.median(ss)), int(len(hs))]
json.dump(out, open('edge_hue3.json', 'w'))
vals = [h[0] for h in out.values() if h]
print(len(out), 'edges,', sum(h is None for h in out.values()), 'without a reliable colour:', [k for k, h in out.items() if h is None])
print('hue range %.0f..%.0f' % (min(vals), max(vals)), np.histogram(vals, bins=[-60, 20, 45, 75, 105, 150, 190, 215, 260])[0].tolist())
