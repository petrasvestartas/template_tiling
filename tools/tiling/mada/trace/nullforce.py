"""Gamma* of the untouched trace: q = near-null vector of the equilibrium matrix (no fitting at all)."""
import json, numpy as np
from model3 import *
from PIL import Image
from scipy.spatial import cKDTree
from scipy.optimize import minimize
q = np.load('q_null3.npy'); q = np.maximum(q, 0.05 * np.median(q))
P = force_xy(q, XYtr)
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(int)
crop = im[0:330, 1780:2074]; mask = (crop.max(2) - crop.min(2)) > 45; mask[260:, :70] = False
py, px = np.nonzero(mask); TP = np.c_[px, -py].astype(float)[::2]; tree = cKDTree(TP)
EFa = np.array([a for a, b in EF]); EFb = np.array([b for a, b in EF]); samp = np.linspace(0.04, 0.96, 10)
def sample(P): a, b = P[EFa], P[EFb]; return (a[:, None, :] + samp[None, :, None] * (b - a)[:, None, :]).reshape(-1, 2)
def tf(P, p):
    s, th, tx, ty = p; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return np.exp(s) * P @ R.T + [tx, ty]
def cost(p):
    S = sample(tf(P, p)); return tree.query(S)[0].mean() + cKDTree(S).query(TP)[0].mean()
best = None
for th in np.radians(np.arange(0, 360, 5)):
    Pr = tf(P, (0, th, 0, 0)); s = np.log(np.ptp(TP[:, 1]) / np.ptp(Pr[:, 1])); Pr = tf(P, (s, th, 0, 0)); t = TP.mean(0) - Pr.mean(0)
    c = cost((s, th, *t))
    if best is None or c < best[0]: best = (c, (s, th, *t))
r = minimize(cost, best[1], method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-4, fatol=1e-5))
Pt = tf(P, r.x); S = sample(Pt)
print('null-vector Gamma*: chamfer mine->paper %.2f  paper->mine %.2f px, rotation %.1f deg' % (tree.query(S)[0].mean(), cKDTree(S).query(TP)[0].mean(), np.degrees(r.x[1]) % 360))
json.dump({'Pt': Pt.tolist(), 'EF': EF}, open('null_out.json', 'w'))
