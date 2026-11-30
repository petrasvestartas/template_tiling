"""Vertical equilibrium fitted to the published G with the view held near the first fit (fit_G4).

usage: python3 fit_G7.py <load model> <height mode> [tag]
  load model : area (octagons unloaded) | area_all (octagons loaded) | rib (rib self-weight, same total)
  height mode: group (one z per support group) | sets (one z per support pair / wall end)
The z of every free node always comes from vertical equilibrium with the q of horizontal equilibrium:
z_free = K^-1 (w p - Kf z_sup); w = load factor = 1 / force-diagram scale (relative)."""
import sys, json, numpy as np
exec(open('fit_G5.py').read().split('# ---- 1. global camera search')[0])
from scipy.optimize import least_squares
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'area'
MODE = sys.argv[2] if len(sys.argv) > 2 else 'group'
TAG = sys.argv[3] if len(sys.argv) > 3 else ''
PERSP = 'persp' in TAG          # perspective camera (Rhino's Perspective viewport) instead of parallel
ids = json.load(open('ids_trace_to_data.json')) if False else None
# data node id -> network vertex index
dn = {i: k_i[node_v[i]] for i in range(len(D['nodes']))}

# ---- loads --------------------------------------------------------------------------------
if MODEL == 'area_all':
    f2 = FormDiagram.from_json(P_ + 'mada_thrust_network.json')
    for f in f2.faces():
        if not f2.face_attribute(f, '_is_loaded') and len(f2.face_vertices(f)) == 8:
            f2.face_attribute(f, '_is_loaded', True)
    upd2 = LoadUpdater(f2, np.zeros((n, 3)), thickness=thick, density=1.0)
    def loads(Xyz):
        p = np.zeros((n, 3)); upd2(p, Xyz); return p[:, 2]
elif MODEL == 'rib':
    p_area = loads(X).sum()
    def loads(Xyz):
        L3 = np.linalg.norm(Xyz[J] - Xyz[I], axis=1); p = np.zeros(n)
        np.add.at(p, I, -0.5 * L3); np.add.at(p, J, -0.5 * L3)
        return p * (p_area / p.sum())
pz = loads(X)

# ---- support height sets -----------------------------------------------------------------------
if MODE == 'group':
    SETS = [[dn[int(i)] for i, s in D['supports'].items() if s['group'] == g] for g in gnames]
    SNAMES = gnames
else:
    SD = {'wall north end (3,1)': [3, 1], 'wall middle (2)': [2], 'wall south end (4,0)': [4, 0],
          'left lobe north arm': [15, 18], 'left lobe south arm': [43, 46], 'neck': [53, 54, 55],
          'facade': [71, 74], 'east arm': [99, 100], 'right lobe south arm': [77, 79]}
    SNAMES = list(SD); SETS = [[dn[i] for i in SD[s]] for s in SNAMES]
ns = len(SETS)
posn = {i: r for r, i in enumerate(sup)}

# ---- landmarks: line ends read off the published G (G-crop px, y down) ---------------------------
LMS = [([3, 1], (23.5, 144.2)), ([4, 0], (76.0, 157.5)), ([15, 18], (39.9, 173.1)), ([43, 46], (311.3, 231.0)),
       ([71, 74], (220.8, 31.3)), ([99, 100], (395.3, 97.3)), ([77, 79], (416.5, 191.0)), ([53, 54, 55], (233.0, 149.4))]
LMi = [[dn[i] for i in s] for s, _ in LMS]; LMt = np.array([[x, -y] for _, (x, y) in LMS])
LMw = np.array([1, 1, 1, 1, 1, 1, 1, 0.5])

# ---- view: rotation = small rotation * fit_G4 rotation ---------------------------------------------
G4 = json.load(open('fitG4_start.json')); p4 = np.array(G4['p'])
R0 = Rotation.from_rotvec(p4[:3])
CTR = X.mean(0)
NPE = 3 if PERSP else 0          # perspective: kappa = 1 / camera distance (1/m) and the principal point (m, camera frame)
def proj(Xyz, drv, ls, tx, ty, pe=None):
    R = (Rotation.from_rotvec(drv) * R0).as_matrix()
    Xc = (Xyz - CTR) @ R.T
    uv = Xc[:, :2]
    if pe is not None:
        kap, pu, pv = pe
        dep = -Xc[:, 2]                                  # positive = farther from the viewer
        uv = (uv - [pu, pv]) / (1.0 + kap * dep)[:, None] + [pu, pv]
    return np.exp(ls) * uv + [tx, ty]

samp12 = np.linspace(0.03, 0.97, 12)
def dense(P2, step=0.5):
    out = []
    for a, b in zip(P2[I], P2[J]):
        m = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        out.append(a + np.linspace(0, 1, m)[:, None] * (b - a))
    return np.vstack(out)

def build(p):
    drv, ls, tx, ty, lw = p[:3], p[3], p[4], p[5], p[6]
    zs = np.r_[0.0, p[7:7 + ns - 1]]
    pe = p[7 + ns - 1:7 + ns - 1 + 3] if PERSP else None
    zf = np.zeros(len(sup))
    for z, st in zip(zs, SETS):
        for i in st: zf[posn[i]] = z
    Xyz = X.copy(); Xyz[sup, 2] = zf
    Xyz[free, 2] = spsolve(K, np.exp(lw) * pz[free] - Kf @ zf)
    return Xyz, proj(Xyz, drv, ls, tx, ty, pe)

NR = len(E) * len(samp12) + len(T) + 2 * len(LMS)
def res(p):
    try:
        Xyz, P2 = build(p)
        if not np.all(np.isfinite(P2)): raise ValueError
    except Exception:
        return np.full(NR, 10.0)
    a, b = P2[I], P2[J]
    S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    r1 = np.minimum(tree.query(S)[0], 8.0)
    r2 = np.minimum(cKDTree(dense(P2)).query(T)[0], 8.0)
    lm = (np.array([P2[s].mean(0) for s in LMi]) - LMt) * LMw[:, None]
    return np.r_[r1 / np.sqrt(len(r1)), r2 / np.sqrt(len(r2)), 0.5 * lm.ravel() / np.sqrt(len(LMS))]

def report(p, label):
    Xyz, P2 = build(p)
    a, b = P2[I], P2[J]
    S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    d1 = tree.query(S)[0]; d2 = cKDTree(dense(P2)).query(T)[0]
    lme = np.linalg.norm(np.array([P2[s].mean(0) for s in LMi]) - LMt, axis=1)
    zs = np.r_[0.0, p[7:7 + ns - 1]]; zmin = zs.min()
    eul = (Rotation.from_rotvec(p[:3]) * R0).as_euler('zxz', degrees=True)
    print(f'{label}: model->paper mean {d1.mean():.2f} px (p90 {np.percentile(d1, 90):.2f}) | paper->model mean {d2.mean():.2f} px '
          f'(p90 {np.percentile(d2, 90):.2f}) | line ends {np.round(lme, 1)} px | view zxz {np.round(eul, 1)} | '
          f'scale {np.exp(p[3]):.1f} px/m | crown {Xyz[free, 2].max() - zmin:.3f} m')
    print('   heights:', {s: round(float(z - zmin), 3) for s, z in zip(SNAMES, zs)})
    if PERSP: print('   perspective: camera distance %.1f m from the vault centre, principal point %s m' % (1 / max(p[7 + ns - 1], 1e-9), np.round(p[7 + ns:7 + ns + 2], 2)))
    return Xyz, P2, d1, d2, lme

# start: fit_G4 view and group heights, shifted so that the first set sits at z = 0
z4 = dict(zip(G4['gnames'], p4[7:]))
zg_abs = {g: z4[g] for g in gnames}
zset = []
for st in SETS:
    gs = {s['group'] for i, s in D['supports'].items() if dn[int(i)] in st}
    zset.append(np.mean([zg_abs[g] for g in gs]))
zset = np.array(zset); z0 = zset[0]
R0m = R0.as_matrix(); s4 = np.exp(p4[3])
shift = s4 * (R0m @ (np.array([0, 0, z0]) + CTR))[:2]
PE0 = [float(a) for a in sys.argv[4:7]] if len(sys.argv) > 6 else [0.0, 0.0, 0.0]
NROUND = int(sys.argv[7]) if len(sys.argv) > 7 else 4
p0 = np.r_[0, 0, 0, p4[3], p4[4] + shift[0], p4[5] + shift[1], p4[6], zset[1:] - z0, PE0[:NPE]]
# the load factor: best chamfer on a grid (needed for the other load models)
best = None
for lw in np.linspace(p4[6] - 1.5, p4[6] + 1.5, 31):
    pp = p0.copy(); pp[6] = lw; r = res(pp); c = float(r @ r)
    if best is None or c < best[0]: best = (c, lw)
p0[6] = best[1]
lb = np.r_[[-0.3] * 3, p4[3] - 0.3, -np.inf, -np.inf, p0[6] - 2.0, np.full(ns - 1, -2.0), [0.0, -6.0, -6.0][:NPE]]
ub = np.r_[[0.3] * 3, p4[3] + 0.3, np.inf, np.inf, p0[6] + 2.0, np.full(ns - 1, 4.5), [0.25, 6.0, 6.0][:NPE]]
p0 = np.clip(p0, lb + 1e-9, ub - 1e-9)
report(p0, f'{MODEL}/{MODE} start')
for it in range(NROUND):
    rr = least_squares(res, p0, bounds=(lb, ub), x_scale='jac', diff_step=1e-4, max_nfev=400)
    Xyz, _ = build(rr.x); pz = loads(Xyz); p0 = rr.x
Xyz, P2, d1, d2, lme = report(rr.x, f'{MODEL}/{MODE} fit  ')
zs = np.r_[0.0, rr.x[7:7 + ns - 1]]; zmin = zs.min()
out = {'model': MODEL, 'mode': MODE, 'sets': {s: [int(i) for i in st] for s, st in zip(SNAMES, SETS)},
       'heights': {s: float(z - zmin) for s, z in zip(SNAMES, zs)}, 'zmax': float(Xyz[free, 2].max() - zmin),
       'p': rr.x.tolist(), 'model_to_paper': float(d1.mean()), 'paper_to_model': float(d2.mean()), 'line_ends': lme.tolist(),
       'R0': p4[:3].tolist(), 'CTR': CTR.tolist(), 'persp': PERSP}
out['cost'] = float(rr.cost); out['PE0'] = PE0
json.dump(out, open(f'fitG7_{MODEL}_{MODE}{TAG}.json', 'w'), indent=1)
np.save(f'fitG7_{MODEL}_{MODE}{TAG}_P2.npy', P2); np.save(f'fitG7_{MODEL}_{MODE}{TAG}_Xyz.npy', Xyz)
