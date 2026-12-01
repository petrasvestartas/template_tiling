from model3 import *
from scipy.stats import spearmanr
A = eq_matrix(XYtr)
U_, sv, Vt = np.linalg.svd(A)
q = Vt[-1]; q = q * np.sign(np.median(q))
L = np.linalg.norm(C @ XYtr, axis=1); Hh = q * L
print('negative q:', int((q < 0).sum()), 'of', m, [E_ids[i] for i in np.where(q < 0)[0]])
ok = ~np.isnan(TCOL)
print('corr(H, colour t): pearson %.3f spearman %.3f' % (np.corrcoef(Hh[ok], TCOL[ok])[0, 1], spearmanr(Hh[ok], TCOL[ok])[0]))
Hn = Hh / np.median(Hh)
print('H/median: min %.3f max %.3f' % (Hn.min(), Hn.max()))
# fit H = a + b t
Am = np.c_[np.ones(ok.sum()), TCOL[ok]]; (a, b), *_ = np.linalg.lstsq(Am, Hn[ok], rcond=None)
print('H = %.3f + %.3f t  (Hmin/Hmax of colour scale %.3f)' % (a, b, a / (a + b)))
res = Hn[ok] - (a + b * TCOL[ok])
worst = np.argsort(-np.abs(res))[:10]
idx = np.where(ok)[0]
for w in worst: print('  edge', E_ids[idx[w]], 'H %.2f colour-pred %.2f  t %.2f' % (Hn[idx[w]], a + b * TCOL[idx[w]], TCOL[idx[w]]))
np.save('q_null3.npy', q)
