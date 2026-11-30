"""fit4 with nodes 41, 44, 50 (data ids) allowed off the trace: their Gamma sigma = argv[5] px (others 0.3 px).
Starts from fit4_final.
Reciprocal Gamma / Gamma* closest to BOTH traced pictures.
Unknowns: force densities q (exact horizontal equilibrium by the force density method, supports fixed)
and the similarity placing the force diagram on the picture. Targets: every free node of the traced Gamma
and every vertex of the traced Gamma*. Bounds: lmin (form edge >= 80 % of traced length) and
hmin (force-diagram edge >= 50 % of its published length), so nothing can collapse."""
import sys, json, time, numpy as np
from scipy.optimize import least_squares
from scipy.stats import spearmanr
from model3 import *
SIG_G = 0.3
ids_td = {int(k): v for k, v in json.load(open('ids_trace_to_data.json')).items()}; d2t = {v: k for k, v in ids_td.items()}
LOCIDS = [int(x) for x in sys.argv[6].split(',')] if len(sys.argv) > 6 else [41, 44, 50]
LOC = [ki[d2t[i]] for i in LOCIDS]
SIG_LOC = float(sys.argv[5]) if len(sys.argv) > 5 else 0.3
sg = np.full(n, SIG_G); sg[LOC] = SIG_LOC
SIG_F = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5      # px: accuracy of the two traces
WF = np.ones(73); WF[64] = 0.0; WF[71] = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0     # Gamma* vertex 64 sits on top of 63 in the picture (zero-length edge 43-80): no target
LMIN_F, HMIN_F = 0.8, 0.5
Ppub = np.array(json.load(open('fstar_pub.json'))['Pt'])
EFa = np.array([a for a, b in EF]); EFb = np.array([b for a, b in EF])
L_tr = np.linalg.norm(C @ XYtr, axis=1)
f_pub = np.linalg.norm(Ppub[EFb] - Ppub[EFa], axis=1)
q0 = f_pub / L_tr
def procrustes(A, B):        # B ~ s R A + t
    ma, mb = A.mean(0), B.mean(0); U, S_, Vt = np.linalg.svd((B - mb).T @ (A - ma))
    D = np.diag([1, np.sign(np.linalg.det(U @ Vt))]); R = U @ D @ Vt
    s = np.trace(np.diag(S_) @ D) / ((A - ma) ** 2).sum(); return s, np.arctan2(R[1, 0], R[0, 0]), mb - s * ma @ R.T
s0, th0, t0 = procrustes(force_xy(q0, form_xy(q0)), Ppub)
print('start (q from published force lengths): reflection-free similarity, rotation %.1f deg' % np.degrees(th0))
def tf(P, ls, th, tx, ty):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return s0 * np.exp(ls) * P @ R.T + [tx, ty]
def parts(p):
    q = np.exp(p[:m]); X = form_xy(q); P = tf(force_xy(q, X), *p[m:]); return q, X, P
def resid(p):
    q, X, P = parts(p)
    rg = ((X[free] - XYtr[free]) / MPX / sg[free][:, None]).ravel()
    rf = ((P - Ppub) * WF[:, None]).ravel() / SIG_F
    L = np.linalg.norm(C @ X, axis=1); fl = np.linalg.norm(P[EFb] - P[EFa], axis=1)
    rl = 50 * np.maximum(0, LMIN_F * L_tr - L) / MPX
    rh = 50 * np.maximum(0, HMIN_F * f_pub - fl)
    return np.concatenate([rg, rf, rl, rh, [10 * np.log(np.median(q) / np.median(q0))]])
SF = json.load(open('fit4_final_out.json'))['sim']
p0 = np.r_[np.log(np.load('fit4_final_q.npy')), np.log(SF[0] / s0), SF[1], SF[2], SF[3]]
r0 = resid(p0)
t1 = time.time()
res = least_squares(resid, p0, method='trf', x_scale=np.r_[np.ones(m), 0.05, 0.02, 3, 3], diff_step=1e-6, max_nfev=int(sys.argv[1]) if len(sys.argv) > 1 else 300, xtol=1e-12, ftol=1e-12, gtol=1e-12, verbose=0)
q, X, P = parts(res.x)
dg = np.linalg.norm(X - XYtr, axis=1)[free] / MPX; df = np.linalg.norm(P - Ppub, axis=1)
L = np.linalg.norm(C @ X, axis=1); fl = np.linalg.norm(P[EFb] - P[EFa], axis=1); H = q * L
print('fit %.0f s, %d evaluations, cost %.1f -> %.1f' % (time.time() - t1, res.nfev, 0.5 * (r0 ** 2).sum(), res.cost))
print('Gamma  vs your picture: mean %.2f  p95 %.2f  max %.2f px' % (dg.mean(), np.percentile(dg, 95), dg.max()))
print('Gamma* vs your picture: mean %.2f  p95 %.2f  max %.2f px' % (df.mean(), np.percentile(df, 95), df.max()))
print('lmin: shortest form edge %.2f of its traced length | hmin: smallest force %.2f of its published value' % ((L / L_tr).min(), (fl / f_pub).min()))
ok = ~np.isnan(TCOL)
print('all q > 0: %s | H min/median %.3f | colour check spearman %.3f' % ((q > 0).all(), H.min() / np.median(H), spearmanr(H[ok], TCOL[ok])[0]))
worst = np.argsort(-np.linalg.norm(X - XYtr, axis=1))[:6]
print('largest Gamma moves:', [(keys[i], round(float(np.linalg.norm(X[i] - XYtr[i]) / MPX), 2)) for i in worst])
worstf = np.argsort(-df)[:6]; print('largest Gamma* moves:', [(int(i), ALLF[i] if i >= len(faces) else '', round(float(df[i]), 2)) for i in worstf])
tag = sys.argv[3] if len(sys.argv) > 3 else ''
np.save(f'fit4c{tag}_q.npy', q); np.save(f'fit4c{tag}_X.npy', X)
json.dump({'Pt': P.tolist(), 'sim': [float(s0 * np.exp(res.x[m])), *map(float, res.x[m + 1:])], 'EF': EF}, open(f'fit4c{tag}_out.json', 'w'))
print('nodes', LOCIDS, 'off the trace (px):', [round(float(np.linalg.norm(X[i] - XYtr[i]) / MPX), 2) for i in LOC], '| Gamma* vertex 71 (south boundary) miss %.2f px' % df[71], '| other free nodes mean %.2f max %.2f px' % (np.mean([dg_ for i_, dg_ in zip(free, dg) if i_ not in LOC]), np.max([dg_ for i_, dg_ in zip(free, dg) if i_ not in LOC])))
