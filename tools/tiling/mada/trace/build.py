import json, math
import numpy as np
from PIL import Image, ImageDraw

D = json.load(open('gamma1.json'))
N = {int(k): np.array(v, float) for k, v in D['nodes'].items()}
E = [tuple(e) for e in D['edges']]
deg = {k: 0 for k in N}
for u, v in E:
    deg[u] += 1; deg[v] += 1
leaves = sorted(k for k in N if deg[k] == 1)
print('leaves', [(k, N[k].round(1).tolist()) for k in leaves])
m = lambda *ks: np.mean([N[k] for k in ks], 0)
src = np.array([m(82,83), m(77,86), m(59,75), m(71,72), m(80,84), N[70], N[76]])
dst = np.array([[200,113],[530,760],[822,20],[1142,250],[868,725],[20,320],[20,520]], float)
# similarity fit (Umeyama)
mu_s, mu_d = src.mean(0), dst.mean(0)
S, Dd = src-mu_s, dst-mu_d
U, sig, Vt = np.linalg.svd(Dd.T @ S)
R = U @ Vt
if np.linalg.det(R) < 0: raise SystemExit('reflection')
s = sig.sum() / (S**2).sum()
t = mu_d - s * R @ mu_s
fit = (s * (R @ src.T)).T + t
PXM = 131.0  # plan px per metre at 600 dpi (from 1.75 m figures)
print('scale', s, 'rot deg', math.degrees(math.atan2(R[1,0], R[0,0])))
print('residuals m', (np.linalg.norm(fit-dst, axis=1)/PXM).round(2))
P = {k: (s * R @ v + t) for k, v in N.items()}
print('middle leaves in plan px', [P[k].round(0) for k in (36,38,88)])
json.dump({'s': s, 'R': R.tolist(), 't': t.tolist()}, open('fit.json','w'))
# overlay on plan
pl = Image.open('pdfimg/plan_z.png').convert('RGB')
dr = ImageDraw.Draw(pl)
for u, v in E:
    dr.line([tuple(P[u]), tuple(P[v])], fill=(220,0,0), width=3)
for k in leaves:
    x, y = P[k]; dr.ellipse([x-6,y-6,x+6,y+6], fill=(0,0,255))
pl.save('overlay_plan.png')
