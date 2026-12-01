"""Final compas_tna network vs the G screenshot (only the parallel view is fitted) and vs page 25."""
import sys, json, numpy as np
exec(open('fit_G5.py').read().split('# ---- 1. global camera search')[0])
from scipy.optimize import least_squares
Xf = np.array(form.vertices_attributes('xyz'))          # the network just written by formfind_mada.py
dn = np.array([k_i[node_v[i]] for i in range(len(D['nodes']))])
F9 = json.load(open('fitG9_area.json')); p9 = np.array(F9['p']); R0 = Rotation.from_rotvec(json.load(open('fitG4_start.json'))['p'][:3])
samp12 = np.linspace(0.03, 0.97, 12)
def dense(P2, step=0.5):
    out = []
    for a, b in zip(P2[I], P2[J]):
        m = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1); out.append(a + np.linspace(0, 1, m)[:, None] * (b - a))
    return np.vstack(out)
def proj(p):
    R = (Rotation.from_rotvec(p[:3]) * R0).as_matrix(); return np.exp(p[3]) * (Xf @ R.T)[:, :2] + p[4:6]
def res(p):
    P2 = proj(p); a, b = P2[I], P2[J]; S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    return np.r_[np.minimum(tree.query(S)[0], 8) / np.sqrt(len(S)), np.minimum(cKDTree(dense(P2)).query(T)[0], 8) / np.sqrt(len(T))]
rr = least_squares(res, p9[:6], x_scale='jac', diff_step=1e-4)
P2 = proj(rr.x); a, b = P2[I], P2[J]; S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
d1 = tree.query(S)[0]; d2 = cKDTree(dense(P2)).query(T)[0]
eul = (Rotation.from_rotvec(rr.x[:3]) * R0).as_euler('zxz', degrees=True)
print('final network vs G screenshot (view fitted, nothing else): network->picture mean %.2f px (p95 %.2f), picture->network mean %.2f px (p95 %.2f) | view zxz %s' % (d1.mean(), np.percentile(d1, 95), d2.mean(), np.percentile(d2, 95), np.round(eul, 1)))
np.save('final_G_P2.npy', P2); np.save('final_Xyz_data.npy', Xf[dn])
H = json.load(open('pdf/page25_heights.json')); zB = np.array(H['z_page25'])
dz = Xf[dn, 2] - zB; sup = [int(k) for k in D['supports']]; fr = [i for i in range(len(dn)) if i not in sup]
print('final network vs page-25 node heights (other design iteration): free nodes rms %.3f m, max %.3f m; crown %.3f vs %.3f m' % (np.sqrt((dz[fr] ** 2).mean()), np.abs(dz[fr]).max(), Xf[dn, 2][fr].max(), zB[fr].max()))
json.dump({'G_view': rr.x.tolist(), 'G_network_to_picture': float(d1.mean()), 'G_picture_to_network': float(d2.mean()), 'p25_rms': float(np.sqrt((dz[fr] ** 2).mean()))}, open('final_check.json', 'w'))
