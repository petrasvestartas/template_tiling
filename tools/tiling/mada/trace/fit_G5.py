"""Vertical equilibrium fitted to the published G (orthographic view):
camera (rotation, scale, shift) + support heights per group + load factor (= 1/scale of the force diagram).
z of the free nodes always comes from vertical equilibrium with the q of horizontal equilibrium."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from compas_tna.diagrams import FormDiagram
from compas_tna.loads import LoadUpdater
P_ = '/mnt/project-files/mada_form_diagram/'
D = json.load(open(P_ + 'mada_form_diagram.json'))
form = FormDiagram.from_json(P_ + 'mada_thrust_network.json')
k_i = form.vertex_index(); n = form.number_of_vertices()
E = list(form.edges_where(_is_edge=True))
vk = list(form.vertices()); vxy = np.array([form.vertex_coordinates(v)[:2] for v in vk])
node_v = [vk[int(np.argmin(np.linalg.norm(vxy - np.array(p), axis=1)))] for p in D['nodes']]
groups = {}
for i, s in D['supports'].items(): groups.setdefault(s['group'], []).append(k_i[node_v[int(i)]])
gnames = list(groups); ng = len(gnames)
sup = sorted(i for g in groups.values() for i in g); free = [i for i in range(n) if i not in set(sup)]
X = np.array(form.vertices_attributes('xyz'))
q = np.array(form.edges_attribute('q', keys=E))
I = np.array([k_i[u] for u, v in E]); J = np.array([k_i[v] for u, v in E])
Cm = np.zeros((len(E), n))
for e in range(len(E)): Cm[e, I[e]] = -1; Cm[e, J[e]] = 1
C = csr_matrix(Cm); Ci, Cf = C[:, free], C[:, sup]
K = (Ci.T @ diags(q) @ Ci).tocsc(); Kf = Ci.T @ diags(q) @ Cf
thick = np.array(form.vertices_attribute('t')).reshape(-1, 1)
upd = LoadUpdater(form, np.zeros((n, 3)), thickness=thick, density=1.0)
def loads(Xyz):
    p = np.zeros((n, 3)); upd(p, Xyz); return p[:, 2]
pz = loads(X)
pos = {i: r for r, i in enumerate(sup)}
def network(zg, w, pz=None):
    pz = loads(X) if pz is None else pz
    zf = np.zeros(len(sup))
    for g, z in zip(gnames, zg):
        for i in groups[g]: zf[pos[i]] = z
    Xyz = X.copy(); Xyz[sup, 2] = zf
    Xyz[free, 2] = spsolve(K, w * pz[free] - Kf @ zf)
    return Xyz
zchk = network([np.mean(X[groups[g], 2]) for g in gnames], 1.0, pz)
print('vertical model check: max dz %.4f m' % np.abs(zchk[:, 2] - X[:, 2]).max())
# published G: coloured pixels
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(int)
crop = im[330:599, 1330:1780]; mask = (crop.max(2) - crop.min(2)) > 45; mask[215:, :60] = False
py, px = np.nonzero(mask); T = np.c_[px, -py].astype(float); tree = cKDTree(T)
samp = np.linspace(0.04, 0.96, 8)
def sample(P2): a, b = P2[I], P2[J]; return (a[:, None] + samp[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
def project(Xyz, rv, ls, tx, ty):
    return np.exp(ls) * (Xyz @ Rotation.from_rotvec(rv).as_matrix().T)[:, :2] + [tx, ty]
# landmarks: support pairs that are unambiguous in G (line ends), G-crop px, y up
LM = {'right lobe north arm (facade)': (222.1, 31.5), 'right lobe east arm': (394.5, 97.0), 'right lobe south arm': (417.3, 191.1),
      'left lobe south arm': (311.7, 231.0), 'neck between the lobes': (234.0, 150.0)}
LMg = [g for g in gnames if g in LM]; LMt = np.array([[LM[g][0], -LM[g][1]] for g in LMg])
def chamfer(P2):
    S = sample(P2); return tree.query(S)[0].mean() + cKDTree(S).query(T)[0].mean()
# ---- 1. global camera search with the current network
best = []
for az in np.radians(np.arange(0, 360, 10)):
    for el in np.radians(np.arange(-90, 91, 10)):
        for roll in np.radians([-20, -10, 0, 10, 20]):
            rv = Rotation.from_euler('zxz', [az, el, roll]).as_rotvec()
            P2 = project(X, rv, 0, 0, 0); s = np.ptp(T[:, 0]) / max(np.ptp(P2[:, 0]), 1e-9); ls = np.log(s)
            P2 = P2 * s; t = T.mean(0) - P2.mean(0)
            lm = np.array([(P2 + t)[groups[g]].mean(0) for g in LMg])
            best.append((np.linalg.norm(lm - LMt, axis=1).mean() + chamfer(P2 + t), rv, ls, *t))
best.sort(key=lambda b: b[0])
print('camera search: best scores', [round(b[0], 1) for b in best[:5]])
zg0 = np.array([np.mean(X[groups[g], 2]) for g in gnames])
W_LM = 2.0
def build(p):
    rv, ls, tx, ty, lw = p[:3], p[3], p[4], p[5], p[6]
    zg = np.r_[0.0, p[7:]]                       # first group fixed at z = 0 (orthographic: only relative heights)
    Xyz = network(zg, np.exp(lw), pz); return Xyz, project(Xyz, rv, ls, tx, ty)
def res(p):
    Xyz, P2 = build(p); S = sample(P2)
    r1 = np.minimum(tree.query(S)[0], 8); r2 = np.minimum(cKDTree(S).query(T)[0], 8)
    lm = (np.array([P2[groups[g]].mean(0) for g in LMg]) - LMt).ravel()
    return np.r_[r1 / np.sqrt(len(r1)), r2 / np.sqrt(len(r2)), W_LM * lm / np.sqrt(lm.size)]
rng = np.random.default_rng(1)
results = []
for cam in best[:6]:
    for trial in range(5):
        zs = (zg0 - zg0[0])[1:] if trial == 0 else rng.uniform(-1.5, 3.0, ng - 1)
        p0 = np.r_[cam[1], cam[2], cam[3], cam[4], 0.0, zs]
        lb = np.r_[[-np.inf] * 6, -1.5, np.full(ng - 1, -4.0)]; ub = np.r_[[np.inf] * 6, 1.5, np.full(ng - 1, 6.0)]
        try:
            rr = least_squares(res, p0, bounds=(lb, ub), max_nfev=150, diff_step=1e-3)
        except Exception as ex:
            continue
        Xyz, P2 = build(rr.x); sc = chamfer(P2)
        lme = np.linalg.norm(np.array([P2[groups[g]].mean(0) for g in LMg]) - LMt, axis=1)
        results.append((sc + lme.mean() * 0.5, sc, lme, rr))
results.sort(key=lambda t: t[0])
for sc, ch, lme, rr in results[:5]:
    print('score %.2f chamfer %.2f landmarks %s z %s' % (sc, ch, np.round(lme, 1), np.round(np.r_[0, rr.x[7:]], 2)))
sc, ch, lme, rr = results[0]
# ---- 2. refine with loads updated to the fitted shape (as vertical_from_zmax does)
for it in range(3):
    Xyz, _ = build(rr.x); pz = loads(Xyz)
    rr = least_squares(res, rr.x, max_nfev=200, diff_step=1e-4)
Xyz, P2 = build(rr.x); S = sample(P2)
lme = np.linalg.norm(np.array([P2[groups[g]].mean(0) for g in LMg]) - LMt, axis=1)
print('final: G vs your picture: mine->paper %.2f px, paper->mine %.2f px | landmarks %s px' % (tree.query(S)[0].mean(), cKDTree(S).query(T)[0].mean(), np.round(lme, 1)))
zg = np.r_[0.0, rr.x[7:]]; zmin = zg.min()
for g, z in zip(gnames, zg): print('  %-32s z = %.2f m' % (g, z - zmin))
zmax = Xyz[free, 2].max() - zmin
print('crown zmax %.3f m | view euler zxz %s deg | load factor %.3f' % (zmax, np.round(Rotation.from_rotvec(rr.x[:3]).as_euler('zxz', degrees=True), 1), np.exp(rr.x[6])))
json.dump({'groups': {g: float(z - zmin) for g, z in zip(gnames, zg)}, 'zmax': float(zmax), 'p': rr.x.tolist()}, open('support_z4.json', 'w'))
np.save('fitG5_P2.npy', P2)
