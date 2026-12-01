import numpy as np, json
from scipy.optimize import lsq_linear
from scipy.stats import spearmanr
exec(open('fitq.py').read().split('best = None')[0])
for lam in (0.01, 0.05):
    Ab = np.vstack([A, lam*np.diag(L)]); bb = np.concatenate([np.zeros(A.shape[0]), lam*np.ones(len(EDG))])
    q = lsq_linear(Ab, bb, bounds=(1e-3, np.inf)).x; H = q*L
    print(lam, 'eq', (np.abs(A@q).max()/np.median(H)).round(3), 'pearson', np.corrcoef(H, T)[0,1].round(3), 'spearman', spearmanr(H, T)[0].round(3), 'corr log', np.corrcoef(np.log(H), T)[0,1].round(3))
# leaf vs interior
