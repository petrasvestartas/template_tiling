import numpy as np, json
from scipy.optimize import lsq_linear
from scipy.stats import spearmanr
exec(open('fitq.py').read().split('best = None')[0])
m = len(EDG)
out = {}
for w in (0.02, 0.05, 0.1, 0.2):
    # variables: q (m), a, b
    rows_eq = np.hstack([A, np.zeros((A.shape[0], 2))])
    rows_col = w * np.hstack([np.diag(L), -np.ones((m, 1)), -T.reshape(-1, 1)])
    rows_norm = 10 * np.hstack([L.reshape(1, -1) / m, [[0, 0]]])
    Ab = np.vstack([rows_eq, rows_col, rows_norm]); bb = np.concatenate([np.zeros(A.shape[0] + m), [10]])
    sol = lsq_linear(Ab, bb, bounds=(np.r_[np.full(m, 1e-3), 0, 0], np.inf)).x
    q, a, b = sol[:m], sol[m], sol[m+1]; H = q * L
    Q = diags(q); XYn = XY.copy()
    XYn[free] = spsolve((Ci.T @ Q @ Ci).tocsc(), -(Ci.T @ Q @ Cf) @ XY[fixed])
    mv = np.linalg.norm(XYn - XY, axis=1)
    print(f'w={w}: eq {np.abs(A@q).max()/np.median(H):.3f} | colour pearson {np.corrcoef(H,T)[0,1]:.3f} spearman {spearmanr(H,T)[0]:.3f} | a/b {a/b:.3f} | Hmin/Hmed {H.min()/np.median(H):.3f} | shift max {mv.max()/M_PER_PX:.1f}px mean {mv[free].mean()/M_PER_PX:.1f}px')
    out[w] = (q, XYn, a, b)
w = 0.1
q, XYn, a, b = out[w]
json.dump({'keys': keys, 'xy_traced': XY.tolist(), 'xy_eq': XYn.tolist(), 'q': q.tolist(), 'edges': EDG,
           't_colour': T.tolist(), 'a': a, 'b': b, 'w': w, 'm_per_px': M_PER_PX}, open('fitq.json', 'w'))
