"""G screenshot vs our vertical equilibrium with the page-25 supports: node 91 (right octagon) on the floor,
support heights fixed from page 25. Free: the parallel view of G (6) and the load factor (1) only.
usage: python3 fit_G9.py <load model: area | area_left> [free_heights 0/1]"""
import sys, json, numpy as np
exec(open('fit_G5_prev.py').read().split('# ---- 1. global camera search')[0])
from scipy.optimize import least_squares
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'area'
FREEH = len(sys.argv) > 2 and sys.argv[2] == '1'
H = json.load(open('pdf/page25_heights.json')); zsd = {int(k): v for k, v in H['support_z'].items()}
dn = np.array([k_i[node_v[i]] for i in range(len(D['nodes']))]); inv = {int(v): i for i, v in enumerate(dn)}
sup = sorted(int(dn[i]) for i in zsd); free = [i for i in range(n) if i not in set(sup)]
Ci, Cf = C[:, free], C[:, sup]; K = (Ci.T @ diags(q) @ Ci).tocsc(); Kf = Ci.T @ diags(q) @ Cf
zf0 = np.array([zsd[inv[s]] for s in sup])
if MODEL == 'area_left':
    f2 = FormDiagram.from_json(P_ + 'mada_thrust_network.json')
    for f in f2.faces():
        vs = f2.face_vertices(f)
        if not f2.face_attribute(f, '_is_loaded') and len(vs) == 8 and np.mean([f2.vertex_coordinates(v)[0] for v in vs]) < 4.0:
            f2.face_attribute(f, '_is_loaded', True)
    u2 = LoadUpdater(f2, np.zeros((n, 3)), thickness=thick, density=1.0)
    def loads(Xyz):
        p = np.zeros((n, 3)); u2(p, Xyz); return p[:, 2]
G4 = json.load(open('fitG4_start.json')); p4 = np.array(G4['p']); R0 = Rotation.from_rotvec(p4[:3])
F7 = json.load(open('fitG7_area_group.json')); p7 = np.array(F7['p'])
samp12 = np.linspace(0.03, 0.97, 12)
def dense(P2, step=0.5):
    out = []
    for a, b in zip(P2[I], P2[J]):
        m = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1); out.append(a + np.linspace(0, 1, m)[:, None] * (b - a))
    return np.vstack(out)
LMS = [([3, 1], (23.5, 144.2)), ([4, 0], (76.0, 157.5)), ([15, 18], (39.9, 173.1)), ([43, 46], (311.3, 231.0)),
       ([71, 74], (220.8, 31.3)), ([99, 100], (395.3, 97.3)), ([77, 79], (416.5, 191.0)), ([53, 54, 55], (233.0, 149.4))]
LMi = [[int(dn[i]) for i in st] for st, _ in LMS]; LMt = np.array([[x, -y] for _, (x, y) in LMS])
pz = loads(np.c_[X[:, :2], np.zeros(n)])
def build(p):
    zf = zf0 + (p[7:] if FREEH else 0.0)
    Xyz = X.copy(); Xyz[sup, 2] = zf; Xyz[free, 2] = spsolve(K, np.exp(p[6]) * pz[free] - Kf @ zf)
    R = (Rotation.from_rotvec(p[:3]) * R0).as_matrix()
    return Xyz, np.exp(p[3]) * (Xyz @ R.T)[:, :2] + p[4:6]
def res(p):
    try:
        Xyz, P2 = build(p)
    except Exception:
        return np.full(len(I) * 12 + len(T) + 2 * len(LMS) + (len(sup) if FREEH else 0), 10.0)
    a, b = P2[I], P2[J]; S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    r1 = np.minimum(tree.query(S)[0], 8.0); r2 = np.minimum(cKDTree(dense(P2)).query(T)[0], 8.0)
    lm = (np.array([P2[s].mean(0) for s in LMi]) - LMt).ravel()
    out = [r1 / np.sqrt(len(r1)), r2 / np.sqrt(len(r2)), 0.5 * lm / np.sqrt(len(LMS))]
    if FREEH: out.append(0.5 * p[7:] / 0.05 / np.sqrt(len(sup)))       # heights may move ~5 cm
    return np.concatenate(out)
best = None
for lw in np.linspace(-1.5, 2.5, 41):                    # load factor scan with the earlier view
    p0 = np.r_[p7[:3], p7[3], p7[4], p7[5], lw, np.zeros(len(sup) if FREEH else 0)]
    r = res(p0); c = float(r @ r)
    if best is None or c < best[0]: best = (c, p0)
p0 = best[1]
for it in range(4):
    rr = least_squares(res, p0, x_scale='jac', diff_step=1e-4, max_nfev=300)
    Xyz, _ = build(rr.x); pz = loads(Xyz); p0 = rr.x
Xyz, P2 = build(rr.x)
a, b = P2[I], P2[J]; S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
d1 = tree.query(S)[0]; d2 = cKDTree(dense(P2)).query(T)[0]
lme = np.linalg.norm(np.array([P2[s].mean(0) for s in LMi]) - LMt, axis=1)
print(f'{MODEL} (heights {"+-5cm" if FREEH else "fixed"}): G model->paper {d1.mean():.2f} px (p90 {np.percentile(d1, 90):.2f}), paper->model {d2.mean():.2f} px (p90 {np.percentile(d2, 90):.2f}) | line ends {np.round(lme, 1)} | crown {Xyz[free, 2].max():.3f} m | view zxz {np.round((Rotation.from_rotvec(rr.x[:3]) * R0).as_euler("zxz", degrees=True), 1)}')
if FREEH: print('   height changes (m):', {inv[s]: round(float(d), 3) for s, d in zip(sup, rr.x[7:])})
tag = MODEL + ('_fh' if FREEH else '')
np.save(f'fitG9_{tag}_P2.npy', P2); np.save(f'fitG9_{tag}_Xyz.npy', Xyz)
json.dump({'p': rr.x.tolist(), 'crown': float(Xyz[free, 2].max()), 'model_to_paper': float(d1.mean()), 'paper_to_model': float(d2.mean()), 'line_ends': lme.tolist()}, open(f'fitG9_{tag}.json', 'w'))
