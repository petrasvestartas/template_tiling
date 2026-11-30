"""Initial guess of the published Gamma* vertices: bottom part from the fit, top part from the
untouched-trace forces aligned to the top part of the picture on its own."""
import json, numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from scipy.optimize import minimize
from model3 import *
Pf = np.array(json.load(open('fit3null_out.json'))['Pt'])
q = np.load('q_null3.npy'); q = np.maximum(q, 0.05 * np.median(q))
Pn = force_xy(q, XYtr)
top = Pf[:, 1] > -150                      # picture y < 150: the right lobe's part of Gamma*
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(int)
crop = im[0:330, 1780:2074]; mask = (crop.max(2) - crop.min(2)) > 45; mask[260:, :70] = False
py, px = np.nonzero(mask); TP = np.c_[px, -py].astype(float); TPt = TP[TP[:, 1] > -145]; tree = cKDTree(TPt)
Et = [(a, b) for a, b in EF if top[a] and top[b]]
A_ = np.array([a for a, b in Et]); B_ = np.array([b for a, b in Et]); samp = np.linspace(0.04, 0.96, 12)
def tf(P, p):
    s, th, tx, ty = p; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return np.exp(s) * P @ R.T + [tx, ty]
def cost(p):
    P = tf(Pn, p); a, b = P[A_], P[B_]; S = (a[:, None] + samp[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    return tree.query(S)[0].mean() + cKDTree(S).query(TPt)[0].mean()
# start: similarity mapping the null-vector top vertices onto the fitted ones
X1, X2 = Pn[top], Pf[top]
mu1, mu2 = X1.mean(0), X2.mean(0); U, S_, Vt = np.linalg.svd((X2 - mu2).T @ (X1 - mu1)); R = U @ Vt
th = np.arctan2(R[1, 0], R[0, 0]); s = S_.sum() / ((X1 - mu1) ** 2).sum(); t = mu2 - s * mu1 @ R.T
r = minimize(cost, [np.log(s), th, *t], method='Nelder-Mead', options=dict(maxiter=6000, xatol=1e-5, fatol=1e-6))
print('top part alone: chamfer both ways %.2f px' % r.fun)
P0 = Pf.copy(); P0[top] = tf(Pn, r.x)[top]
json.dump({'Pt': P0.tolist(), 'top': top.tolist()}, open('fstar_init.json', 'w'))
