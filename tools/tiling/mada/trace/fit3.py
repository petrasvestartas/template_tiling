"""Equilibrium of the corrected Gamma: force densities q such that
  - the form (exact FDM equilibrium, supports fixed) stays on the traced Gamma,
  - the force diagram lies on the published Gamma*,
  - every horizontal force stays well above zero (no edge or force-diagram edge collapses)."""
import sys, json, time
from model3 import *
from PIL import Image
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
L0 = np.linalg.norm(C @ XYtr, axis=1)
ok = ~np.isnan(TCOL)
# ---- 1. start: equilibrium in the traced geometry + colours (linear, q >= 0)
A = eq_matrix(XYtr)
a_, b_ = 0.171, 3.641
Ht = np.where(ok, a_ + b_ * np.nan_to_num(TCOL), 1.0)
w = 0.05
Ab = np.vstack([A / np.median(L0), w * np.diag(np.where(ok, L0 / Ht, 0.0))])
bb = np.r_[np.zeros(A.shape[0]), w * np.where(ok, 1.0, 0.0)]
q0 = lsq_linear(Ab, bb, bounds=(0.05 / np.median(L0), np.inf)).x
if len(sys.argv) > 2 and sys.argv[2] == 'null':
    qn = np.load('q_null3.npy'); qn = qn / np.median(qn) * np.median(q0)
    q0 = np.maximum(qn, 0.1 * np.median(qn))
X0 = form_xy(q0)
print('start: drift max %.2f px mean %.2f px' % (np.linalg.norm(X0 - XYtr, axis=1).max() / MPX, np.linalg.norm(X0 - XYtr, axis=1)[free].mean() / MPX))
# ---- 2. published Gamma*: coloured pixels of the screenshot
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(int)
crop = im[0:330, 1780:2074]
mask = (crop.max(2) - crop.min(2)) > 45
mask[260:, :70] = False
py, px = np.nonzero(mask)
TP = np.c_[px, -py].astype(float)
TP = TP[::2]; tree = cKDTree(TP)
EFa = np.array([a for a, b in EF]); EFb = np.array([b for a, b in EF])
samp = np.linspace(0.04, 0.96, 10)
def sample(P):
    a, b = P[EFa], P[EFb]
    return (a[:, None, :] + samp[None, :, None] * (b - a)[:, None, :]).reshape(-1, 2)
def transform(P, s, th, tx, ty):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return s * P @ R.T + [tx, ty]
P0 = force_xy(q0, X0)
best = None
for th in np.radians(np.arange(0, 360, 5)):
    Pr = transform(P0, 1, th, 0, 0)
    s = np.ptp(TP[:, 1]) / np.ptp(Pr[:, 1]); Pr = Pr * s; t = TP.mean(0) - Pr.mean(0)
    d = tree.query(sample(Pr + t))[0].mean() + cKDTree(sample(Pr + t)).query(TP)[0].mean()
    if best is None or d < best[0]: best = (d, s, th, *t)
print('start: Gamma* chamfer (both ways, px) %.2f at rotation %.0f deg' % (best[0], np.degrees(best[2])))
_, s0, th0, tx0, ty0 = best
SIG_X = 0.35          # px, accuracy of the trace
WCOL = float(sys.argv[3]) if len(sys.argv) > 3 else 4.0
def unpack(p):
    q = np.exp(p[:m]); ls, th, tx, ty = p[m:]
    return q, ls, th, tx, ty
def resid(p, detail=False):
    q, ls, th, tx, ty = unpack(p)
    X = form_xy(q); P = force_xy(q, X)
    Pt = transform(P, s0 * np.exp(ls), th, tx, ty)
    S = sample(Pt)
    r1 = tree.query(S)[0]
    r2 = cKDTree(S).query(TP)[0]
    drift = (X[free] - XYtr[free]).ravel() / MPX / SIG_X
    Hh = q * np.linalg.norm(C @ X, axis=1); Hn = Hh / np.median(Hh)
    guard = 10.0 * np.maximum(0, 0.10 - Hn)
    norm = [3.0 * np.log(np.median(q) * np.median(L0))]       # fixes the free scale of q
    Am = np.c_[np.ones(ok.sum()), TCOL[ok]]; ab = np.linalg.lstsq(Am, Hn[ok], rcond=None)[0]
    rc = (Hn[ok] - Am @ ab) / 0.3
    col = WCOL * np.sign(rc) * np.sqrt(2 * (np.sqrt(1 + rc ** 2) - 1)) / np.sqrt(len(rc))   # soft-l1 colour residual
    if detail: return X, P, Pt, S, r1, r2, Hh
    return np.concatenate([np.minimum(r1, 6) / np.sqrt(len(r1)) * 6, np.minimum(r2, 6) / np.sqrt(len(r2)) * 6,
                           drift / np.sqrt(len(drift)) * 3, guard, norm, col])
p0 = np.r_[np.log(q0), 0.0, th0, tx0, ty0]
t0 = time.time()
lb = np.r_[np.log(q0) - 4, -0.7, th0 - 0.5, tx0 - 80, ty0 - 80]; ub = np.r_[np.log(q0) + 4, 0.7, th0 + 0.5, tx0 + 80, ty0 + 80]
r = least_squares(resid, p0, bounds=(lb, ub), method='trf', x_scale=np.r_[np.ones(m), 0.05, 0.02, 5, 5], max_nfev=int(sys.argv[1]) if len(sys.argv) > 1 else 60, diff_step=1e-4, verbose=0)
q, ls, th, tx, ty = unpack(r.x)
X, P, Pt, S, r1, r2, Hh = resid(r.x, detail=True)
sh = np.linalg.norm(X - XYtr, axis=1) / MPX
print('fit %.0f s, nfev %d' % (time.time() - t0, r.nfev))
print('Gamma* chamfer px: mine->paper mean %.2f p95 %.2f | paper->mine mean %.2f p95 %.2f' % (r1.mean(), np.percentile(r1, 95), r2.mean(), np.percentile(r2, 95)))
print('form vs trace px: mean %.2f max %.2f' % (sh[free].mean(), sh.max()))
Hn = Hh / np.median(Hh)
print('H/median min %.3f | colour corr pearson %.3f spearman %.3f' % (Hn.min(), np.corrcoef(Hn[ok], TCOL[ok])[0, 1], spearmanr(Hn[ok], TCOL[ok])[0]))
Lx = np.linalg.norm(C @ X, axis=1); Lf = np.linalg.norm(Pt[EFb] - Pt[EFa], axis=1)
print('shortest form edge %.3f m (%.2f px) | shortest force edge %.2f px' % (Lx.min(), Lx.min() / MPX, Lf.min()))
tag = sys.argv[2] if len(sys.argv) > 2 else ''
np.save(f'fit3{tag}_q.npy', q); np.save(f'fit3{tag}_X.npy', X)
json.dump({'Pt': Pt.tolist(), 'sim': [float(s0 * np.exp(ls)), float(th), float(tx), float(ty)], 'EF': EF}, open(f'fit3{tag}_out.json', 'w'))
