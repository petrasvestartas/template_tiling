"""Read the z of every node off the published G: camera of a G fit held fixed, one free z per node,
weak pull to the equilibrium z. Then the loads the published network implies with our q:
p_i = sum_j q_ij (z_i - z_j) at every free node, compared with the tributary loads.
usage: python3 recon_G.py <fitG7 json tag> <w_reg>"""
import sys, json, numpy as np
exec(open('fit_G5.py').read().split('# ---- 1. global camera search')[0])
from scipy.optimize import least_squares
tag = sys.argv[1]; WREG = float(sys.argv[2]) if len(sys.argv) > 2 else 0.1
F = json.load(open(f'fitG7_{tag}.json')); p = np.array(F['p'])
R0 = Rotation.from_rotvec(F['R0'])
R = (Rotation.from_rotvec(p[:3]) * R0).as_matrix(); s = np.exp(p[3]); t = p[4:6]
Xeq = np.load(f'fitG7_{tag}_Xyz.npy')
dn = {i: k_i[node_v[i]] for i in range(len(D['nodes']))}
v2d = {v: i for i, v in dn.items()}
def proj(Xyz): return s * (Xyz @ R.T)[:, :2] + t
samp12 = np.linspace(0.03, 0.97, 12)
def dense(P2, step=0.5):
    out = []
    for a, b in zip(P2[I], P2[J]):
        m = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        out.append(a + np.linspace(0, 1, m)[:, None] * (b - a))
    return np.vstack(out)
LMS = [([3, 1], (23.5, 144.2)), ([4, 0], (76.0, 157.5)), ([15, 18], (39.9, 173.1)), ([43, 46], (311.3, 231.0)),
       ([71, 74], (220.8, 31.3)), ([99, 100], (395.3, 97.3)), ([77, 79], (416.5, 191.0)), ([53, 54, 55], (233.0, 149.4))]
LMi = [[dn[i] for i in st] for st, _ in LMS]; LMt = np.array([[x, -y] for _, (x, y) in LMS])
def build(z):
    Xyz = Xeq.copy(); Xyz[:, 2] = z; return Xyz, proj(Xyz)
def res(z):
    Xyz, P2 = build(z); a, b = P2[I], P2[J]
    S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    r1 = np.minimum(tree.query(S)[0], 8.0); r2 = np.minimum(cKDTree(dense(P2)).query(T)[0], 8.0)
    lm = (np.array([P2[st].mean(0) for st in LMi]) - LMt)
    reg = WREG * 54.0 * (z - Xeq[:, 2])
    return np.r_[r1 / np.sqrt(len(r1)), r2 / np.sqrt(len(r2)), 0.5 * lm.ravel() / np.sqrt(len(LMS)), reg / np.sqrt(n)]
z0 = Xeq[:, 2].copy()
rr = least_squares(res, z0, diff_step=1e-4, x_scale=0.1, max_nfev=60)
z = rr.x; Xyz, P2 = build(z)
a, b = P2[I], P2[J]; S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
d1 = tree.query(S)[0]; d2 = cKDTree(dense(P2)).query(T)[0]
print(f'read-off network: model->paper {d1.mean():.2f} px (p90 {np.percentile(d1, 90):.2f}), paper->model {d2.mean():.2f} px (p90 {np.percentile(d2, 90):.2f})')
dz = z - Xeq[:, 2]
order = np.argsort(-np.abs(dz))
print('largest z changes vs equilibrium (data id: dz m):', [(v2d[i], round(float(dz[i]), 3)) for i in order[:25]])
# implied loads with our q (force densities are scaled by the fitted load factor w: q_true = q / w)
Qm = (C.T @ diags(q) @ C).tocsr()
p_impl = -(Qm @ z)                      # equilibrium: (C^T Q C z)_i + p_i = 0 at free nodes (p down < 0)
p_eq = -(Qm @ Xeq[:, 2])
print('free nodes: implied load / equilibrium load (median, 10%, 90%):',
      np.round(np.percentile(p_impl[free] / p_eq[free], [50, 10, 90]), 2))
rat = p_impl[free] / p_eq[free]
o = np.argsort(rat)
print('lowest ratios:', [(v2d[free[i]], round(float(rat[i]), 2)) for i in o[:12]])
print('highest ratios:', [(v2d[free[i]], round(float(rat[i]), 2)) for i in o[-12:]])
np.save(f'recon_{tag}_z.npy', z); np.save(f'recon_{tag}_P2.npy', P2)
