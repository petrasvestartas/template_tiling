"""Force densities from the colours of Gamma, equilibrium in the exact traced geometry."""
import json, numpy as np
from scipy.optimize import lsq_linear
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from compas.matrices import connectivity_matrix

D = json.load(open('gamma1.json')); HUE = json.load(open('edge_hue.json'))
N = {int(k): np.array(v, float) for k, v in D['nodes'].items()}
EDG = [tuple(e) for e in D['edges']]
M_PER_PX = 2.9215 / 131.0          # only the absolute scale comes from Fig. 6 (1.75 m figures)
WALL = (70, 28, 74, 85, 76); FACADE = (59, 75)
FLOOR = (82, 83, 77, 86, 80, 84, 71, 72, 36, 38, 88)
SUP = set(WALL + FACADE + FLOOR)
x0 = np.mean([N[k][0] for k in WALL]); y0 = min(v[1] for v in N.values())
X = {k: np.array([(v[0]-x0)*M_PER_PX, -(v[1]-y0)*M_PER_PX]) for k, v in N.items()}

def t_of(h):
    h = h - 360 if h > 300 else h
    return float(np.clip((240.0 - h) / 240.0, 0, 1))
T = np.array([t_of(HUE[f'{u}-{v}']) for u, v in EDG])

keys = sorted(N); k_i = {k: i for i, k in enumerate(keys)}
free = [k_i[k] for k in keys if k not in SUP]; fixed = [k_i[k] for k in keys if k in SUP]
XY = np.array([X[k] for k in keys])
C = connectivity_matrix([(k_i[u], k_i[v]) for u, v in EDG], 'csr')
Ci, Cf = C[:, free], C[:, fixed]

def eq_matrix(XY):
    U = C @ XY                                         # edge vectors
    return np.vstack([Ci.T.multiply(U[:, 0]).tocsr().toarray(), Ci.T.multiply(U[:, 1]).tocsr().toarray()])

L = np.linalg.norm(C @ XY, axis=1)
A = eq_matrix(XY)
best = None
for r in [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0]:
    H = r + T                                          # target horizontal force per edge (colour)
    for w in (0.3,):
        Ab = np.vstack([A, w * np.diag(L / H)])        # relative error on H
        bb = np.concatenate([np.zeros(A.shape[0]), w * np.ones(len(EDG))])
        res = lsq_linear(Ab, bb, bounds=(0.05 * (r + 0) / L.max() * 0 + 1e-3, np.inf))
        q = res.x; Hq = q * L
        eq = np.abs(A @ q).max() / np.median(Hq)
        corr = np.corrcoef(Hq, H)[0, 1]
        print(f'r={r:<5} eq_resid/medianH={eq:.3f}  corr(H, colour)={corr:.3f}  Hmin/Hmed={Hq.min()/np.median(Hq):.3f}')
        if best is None or eq - 0.2*corr < best[0]:
            best = (eq - 0.2*corr, r, q)
_, r, q = best
print('chosen r', r)
# re-equilibrate the free nodes with these q (exact horizontal equilibrium, all q > 0)
Q = diags(q)
XYn = XY.copy()
XYn[free] = spsolve((Ci.T @ Q @ Ci).tocsc(), -(Ci.T @ Q @ Cf) @ XY[fixed])
mv = np.linalg.norm(XYn - XY, axis=1)
print('node shift: max %.3f m (%.1f px), mean %.3f m' % (mv.max(), mv.max()/M_PER_PX, mv[free].mean()))
json.dump({'keys': keys, 'xy_traced': XY.tolist(), 'xy_eq': XYn.tolist(), 'q': q.tolist(), 'edges': EDG,
           't_colour': T.tolist(), 'r': r}, open('fitq.json', 'w'))
