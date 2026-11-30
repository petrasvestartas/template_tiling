"""Joint fit of all three published diagrams with one set of force densities q.
Unknowns: q (horizontal equilibrium is exact: Gamma from q by the force density method, Gamma* the dual),
the similarity placing Gamma* on the picture, the parallel view of G, support heights per group, load factor.
Targets: traced Gamma nodes, published Gamma* vertices, published G pixels + line ends.
usage: python3 joint_fit.py <SIG_GG px> <rounds> <tag>"""
import sys, json, time, numpy as np
import model3 as M
exec(open('fit_G5.py').read().split('# ---- 1. global camera search')[0])
from scipy.optimize import least_squares
SIG_GG = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
NROUND = int(sys.argv[2]) if len(sys.argv) > 2 else 2
TAG = sys.argv[3] if len(sys.argv) > 3 else ''
SIG_G, SIG_F = 0.3, 1.0
m = M.m
ids = {int(k): v for k, v in json.load(open('ids_trace_to_data.json')).items()}
d2t = {v: k for k, v in ids.items()}
m3n = np.array([k_i[node_v[ids[k]]] for k in M.keys])            # model3 node -> network index
enet = {frozenset((int(a), int(b))): e for e, (a, b) in enumerate(zip(I, J))}
m3e = np.array([enet[frozenset((int(m3n[a]), int(m3n[b])))] for a, b in M.E])   # model3 edge -> network edge
q_net = q.copy()
# ---- Gamma* targets (as fit4) ----------------------------------------------------------------
Ppub = np.array(json.load(open('fstar_pub.json'))['Pt'])
WF = np.ones(M.nF); WF[64] = 0.0
EFa = np.array([a for a, b in M.EF]); EFb = np.array([b for a, b in M.EF])
L_tr = np.linalg.norm(M.C @ M.XYtr, axis=1)
f_pub = np.linalg.norm(Ppub[EFb] - Ppub[EFa], axis=1)
q0f = f_pub / L_tr
qA = np.load('fit4_final_q.npy'); simA = json.load(open('fit4_final_out.json'))['sim']
def tf(P, lsc, th, tx, ty):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return np.exp(lsc) * P @ R.T + [tx, ty]
# ---- G: view, heights, loads -----------------------------------------------------------------------
F7 = json.load(open('fitG7_area_group.json')); p7 = np.array(F7['p']); R0 = Rotation.from_rotvec(F7['R0'])
gn = list(M.GROUPS)                         # 'left wall' first: z = 0
assert gn[0] == 'left wall'
gidx = [[M.ki[k] for k in M.GROUPS[g]] for g in gn]
z7 = dict(zip(gnames, np.r_[0.0, p7[7:7 + len(gnames) - 1]]))
cq = np.median(q_net[m3e] / qA)              # network q = cq * model3 q
LMS = [([3, 1], (23.5, 144.2)), ([4, 0], (76.0, 157.5)), ([15, 18], (39.9, 173.1)), ([43, 46], (311.3, 231.0)),
       ([71, 74], (220.8, 31.3)), ([99, 100], (395.3, 97.3)), ([77, 79], (416.5, 191.0)), ([53, 54, 55], (233.0, 149.4))]
LMi = [[M.ki[d2t[i]] for i in st] for st, _ in LMS]; LMt = np.array([[x, -y] for _, (x, y) in LMS])
LMw = np.array([1, 1, 1, 1, 1, 1, 1, 0.5])
I3 = np.array([a for a, b in M.E]); J3 = np.array([b for a, b in M.E])
T2 = T[::2]
samp12 = np.linspace(0.03, 0.97, 12)
def dense(P2, step=0.6):
    out = []
    for a, b in zip(P2[I3], P2[J3]):
        k = max(2, int(np.ceil(np.linalg.norm(b - a) / step)) + 1)
        out.append(a + np.linspace(0, 1, k)[:, None] * (b - a))
    return np.vstack(out)
def loads_m3(Xyz3):
    Xn = np.zeros((n, 3)); Xn[m3n] = Xyz3; p = np.zeros((n, 3)); upd(p, Xn); return p[m3n, 2]
ng = len(gn)
iS = m; iC = m + 4; iW = m + 10; iZ = m + 11
def unpack(th):
    q3 = np.exp(th[:m]); Xp = M.form_xy(q3)
    zs = np.r_[0.0, th[iZ:iZ + ng - 1]]
    z = np.zeros(M.n)
    for zz, gi in zip(zs, gidx): z[gi] = zz
    Q = diags(q3)
    Kz = (M.Ci.T @ Q @ M.Ci).tocsc()
    z[M.free] = spsolve(Kz, np.exp(th[iW]) * PZ[M.free] - (M.Ci.T @ Q @ M.Cf) @ z[M.sup])
    Xyz3 = np.c_[Xp, z]
    R = (Rotation.from_rotvec(th[iC:iC + 3]) * R0).as_matrix()
    P2 = np.exp(th[iC + 3]) * (Xyz3 @ R.T)[:, :2] + th[iC + 4:iC + 6]
    return q3, Xp, Xyz3, P2
def resid(th):
    q3, Xp, Xyz3, P2 = unpack(th)
    P = tf(M.force_xy(q3, Xp), *th[iS:iS + 4])
    rg = (Xp[M.free] - M.XYtr[M.free]).ravel() / M.MPX / SIG_G
    rf = ((P - Ppub) * WF[:, None]).ravel() / SIG_F
    L = np.linalg.norm(M.C @ Xp, axis=1); fl = np.linalg.norm(P[EFb] - P[EFa], axis=1)
    rl = 50 * np.maximum(0, 0.8 * L_tr - L) / M.MPX
    rh = 50 * np.maximum(0, 0.5 * f_pub - fl)
    if not np.all(np.isfinite(P2)):
        return np.full(len(rg) + len(rf) + 2 * m + 1 + len(I3) * 12 + len(T2) + 2 * len(LMS), 50.0)
    a, b = P2[I3], P2[J3]
    S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    r1 = np.minimum(tree.query(S)[0], 8.0) / SIG_GG / np.sqrt(12)
    r2 = np.minimum(cKDTree(dense(P2)).query(T2)[0], 8.0) / SIG_GG / np.sqrt(len(T2) / m)
    lm = ((np.array([P2[s].mean(0) for s in LMi]) - LMt) * LMw[:, None]).ravel() / SIG_GG
    return np.concatenate([rg, rf, rl, rh, [10 * np.log(np.median(q3) / np.median(qA))], r1, r2, lm])
def report(th, label):
    q3, Xp, Xyz3, P2 = unpack(th)
    P = tf(M.force_xy(q3, Xp), *th[iS:iS + 4])
    dg = np.linalg.norm(Xp - M.XYtr, axis=1)[M.free] / M.MPX; df = np.linalg.norm(P - Ppub, axis=1) * (WF > 0)
    a, b = P2[I3], P2[J3]; S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    d1 = tree.query(S)[0]; d2 = cKDTree(dense(P2)).query(T)[0]
    lme = np.linalg.norm(np.array([P2[s].mean(0) for s in LMi]) - LMt, axis=1)
    zs = np.r_[0.0, th[iZ:iZ + ng - 1]]; zmin = zs.min()
    print(f'{label}: Gamma mean {dg.mean():.2f} max {dg.max():.2f} px | Gamma* mean {df.sum() / (WF > 0).sum():.2f} max {df.max():.2f} px | '
          f'G model->paper {d1.mean():.2f} (p90 {np.percentile(d1, 90):.2f}) paper->model {d2.mean():.2f} (p90 {np.percentile(d2, 90):.2f}) | '
          f'line ends {np.round(lme, 1)}')
    print('   heights', {g: round(float(z - zmin), 3) for g, z in zip(gn, zs)}, 'crown %.3f m' % (Xyz3[M.free, 2].max() - zmin),
          '| q change vs Gamma*-only fit: median %.2f, range %.2f..%.2f' % (np.median(q3 / qA), (q3 / qA).min(), (q3 / qA).max()))
    return q3, Xp, Xyz3, P2, P
th0 = np.r_[np.log(qA), np.log(simA[0]), simA[1], simA[2], simA[3], p7[:6], p7[6] - np.log(cq), [z7[g] for g in gn[1:]]]
# start loads: the fit_G7 network
q3, Xp, _, _ = (np.exp(th0[:m]), M.form_xy(np.exp(th0[:m])), None, None)
Xyz7 = np.load('fitG7_area_group_Xyz.npy')
PZ = loads_m3(Xyz7[m3n])
report(th0, 'start (q of the Gamma/Gamma* fit)')
lb = np.r_[np.log(qA) - 3, -np.inf, -np.inf, -np.inf, -np.inf, [-0.4] * 3, p7[3] - 0.3, -np.inf, -np.inf, th0[iW] - 2, np.full(ng - 1, -2.5)]
ub = np.r_[np.log(qA) + 3, np.inf, np.inf, np.inf, np.inf, [0.4] * 3, p7[3] + 0.3, np.inf, np.inf, th0[iW] + 2, np.full(ng - 1, 4.5)]
th = np.clip(th0, lb + 1e-9, ub - 1e-9)
t0 = time.time()
for rnd in range(NROUND):
    rr = least_squares(resid, th, bounds=(lb, ub), x_scale=np.r_[np.ones(m), 0.02, 0.02, 2, 2, [0.02] * 3, 0.02, 2, 2, 0.1, [0.1] * (ng - 1)],
                       diff_step=1e-5, max_nfev=int(sys.argv[4]) if len(sys.argv) > 4 else 60)
    th = rr.x
    q3, Xp, Xyz3, P2, P = report(th, f'round {rnd + 1} ({time.time() - t0:.0f} s)')
    PZ = loads_m3(Xyz3)
np.save(f'joint{TAG}_th.npy', th)
json.dump({'q': q3.tolist(), 'X': Xp.tolist(), 'Xyz': Xyz3.tolist(), 'P2': P2.tolist(), 'Pt': P.tolist(), 'gn': gn,
           'th': th.tolist(), 'm3n': m3n.tolist()}, open(f'joint{TAG}.json', 'w'))
