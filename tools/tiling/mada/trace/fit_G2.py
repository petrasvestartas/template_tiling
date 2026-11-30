"""Fit the thrust network to the paper's G (orthographic view): camera + support heights + scale."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation
from compas_tna.diagrams import FormDiagram

P_ = '/mnt/project-files/mada_form_diagram/'
D = json.load(open(P_ + 'mada_form_diagram.json'))
form = FormDiagram.from_json(P_ + 'mada_thrust_network.json')
k_i = form.vertex_index(); n = form.number_of_vertices()
E = list(form.edges_where(_is_edge=True))
key = {tuple(np.round(form.vertex_coordinates(v)[:2], 4)): v for v in form.vertices()}
node_v = [key[(round(x, 4), round(y, 4))] for x, y in D['nodes']]
groups = {}
for i, s in D['supports'].items():
    groups.setdefault(s['group'], []).append(k_i[node_v[int(i)]])
gnames = list(groups)
INDIV = [(g, i) for g in gnames for i in groups[g]]
sup = sorted(i for g in groups.values() for i in g)
free = [i for i in range(n) if i not in set(sup)]
X = np.array(form.vertices_attributes('xyz'))
q = np.array(form.edges_attribute('q', keys=E))
from compas_tna.loads import LoadUpdater
p = np.zeros((n, 3)); thick = np.array(form.vertices_attribute('t')).reshape(-1, 1)
LoadUpdater(form, p.copy(), thickness=thick, density=1.0)(p, X)
pz = p[:, 2]
Cm = np.zeros((len(E), n))
for e, (u, v) in enumerate(E): Cm[e, k_i[u]] = -1; Cm[e, k_i[v]] = 1
C = csr_matrix(Cm); Ci, Cf = C[:, free], C[:, sup]
Q = diags(q); K = (Ci.T @ Q @ Ci).tocsc(); Kf = Ci.T @ Q @ Cf
# check: reproduces current z with current support z
zf0 = X[sup, 2]
zfree0 = spsolve(K, pz[free] - Kf @ zf0)
print('linear model check: max dz', np.abs(zfree0 - X[free, 2]).max().round(4))

def network_z(zg, w):
    zf = np.zeros(len(sup)); pos = {i: r for r, i in enumerate(sup)}
    for (g, i), z in zip(INDIV, zg):
        zf[pos[i]] = z
    z = np.zeros(n); z[sup] = zf
    z[free] = spsolve(K, w * pz[free] - Kf @ zf)
    return z

# paper G pixels
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(int)
crop = im[330:599, 1330:1780]
mask = (crop.max(2) - crop.min(2)) > 45
mask[200:, :60] = False
py, px = np.nonzero(mask)
T = np.c_[px, -py].astype(float)[::2]
tree = cKDTree(T)
samp = np.linspace(0.05, 0.95, 6)
I = np.array([k_i[u] for u, v in E]); J = np.array([k_i[v] for u, v in E])

def project(Xyz, rv, s, tx, ty):
    R = Rotation.from_rotvec(rv).as_matrix()
    return s * (Xyz @ R.T)[:, :2] + [tx, ty]

def sample(P2):
    a, b = P2[I], P2[J]
    return (a[:, None] + samp[None, :, None] * (b - a)[:, None]).reshape(-1, 2)

zg0 = np.array([X[i, 2] for g, i in INDIV])
def build(p):
    rv, ls, tx, ty, lw = p[:3], p[3], p[4], p[5], p[6]
    zg = p[7:]
    Xyz = X.copy(); Xyz[:, 2] = network_z(zg, np.exp(lw))
    return Xyz, project(Xyz, rv, np.exp(ls), tx, ty)

LM = {'right lobe north arm (facade)': (885, 130), 'right lobe east arm': (1575, 385), 'right lobe south arm': (1675, 770),
      'left lobe south arm': (1250, 925), 'left lobe north arm': (160, 690), 'neck between the lobes': (935, 605)}
LMg = [g for g in gnames if g in LM]
LMt = np.array([[LM[g][0] / 4, -LM[g][1] / 4] for g in LMg])
def res(p):
    Xyz, P2 = build(p); S = sample(P2)
    lm = np.array([P2[groups[g]].mean(0) for g in LMg]) - LMt
    r1 = tree.query(S)[0]; r2 = cKDTree(S).query(T)[0]
    grp = np.array([gnames.index(g) for g, i in INDIV]); prior = 0.3 * np.array([p[7 + k] - np.mean(p[7:][grp == grp[k]]) for k in range(len(INDIV))])          # weak pull to the first guesses
    return np.r_[r1 / np.sqrt(len(r1)), r2 / np.sqrt(len(r2)), prior, W_LM * lm.ravel() / np.sqrt(lm.size)]

# coarse camera search: elevation (tilt about x) and azimuth (about z)
best = None
cx = X[:, :2].mean(0)
for az in np.radians(np.arange(-90, 91, 10)):
    for el in np.radians(np.arange(-90, 1, 10)):
        R = Rotation.from_euler('zx', [az, el])
        rv = R.as_rotvec()
        P2 = project(X, rv, 1, 0, 0)
        s = np.ptp(T[:, 0]) / np.ptp(P2[:, 0]); P2 = P2 * s
        t = T.mean(0) - P2.mean(0)
        d = tree.query(sample(P2 + t))[0].mean() + cKDTree(sample(P2 + t)).query(T)[0].mean()
        if best is None or d < best[0]: best = (d, rv, np.log(s), *t)
print('coarse: chamfer', round(best[0], 2))
rng = np.random.default_rng(0)
W_LM = 1.0
results = []
for trial in range(1):
    zs = zg0 if trial == 0 else rng.uniform(0, 2.5, len(zg0))
    p0 = np.r_[best[1], best[2], best[3], best[4], 0.0, zs]
    lb = np.r_[[-np.inf]*6, -2.0, np.full(len(zg0), -0.5)]; ub = np.r_[[np.inf]*6, 2.0, np.full(len(zg0), 3.0)]
    rr = least_squares(res, p0, bounds=(lb, ub), max_nfev=200, diff_step=1e-3)
    Xyz, P2 = build(rr.x); S = sample(P2)
    score = tree.query(S)[0].mean() + cKDTree(S).query(T)[0].mean()
    results.append((score, rr))
results.sort(key=lambda t: t[0])
for sc, rr in results[:6]:
    print(round(sc, 2), np.round(rr.x[7:], 2))
r = results[0][1]
p0 = r.x

Xyz, P2 = build(r.x); S = sample(P2)
print('fit: mine->paper %.2f px, paper->mine %.2f px' % (tree.query(S)[0].mean(), cKDTree(S).query(T)[0].mean()))
rot = Rotation.from_rotvec(r.x[:3])
print('view: euler zxz deg', rot.as_euler('zxz', degrees=True).round(1), ' load factor', np.exp(r.x[6]).round(3))
zz = r.x[7:]; base = zz.min()
for g in gnames:
    print(f'  {g:35s}', np.round([zz[k] - base for k, (gg, i) in enumerate(INDIV) if gg == g], 2))
print('landmark errors px', np.round(np.linalg.norm(np.array([P2[groups[g]].mean(0) for g in LMg]) - LMt, axis=1), 1))
print('zmax', Xyz[:, 2].max().round(3), ' zmin free', Xyz[free, 2].min().round(3))
json.dump({'indiv': [[g, int(i), float(z)] for (g, i), z in zip(INDIV, r.x[7:])], 'groups': {g: float(np.mean([r.x[7+k] for k,(gg,i) in enumerate(INDIV) if gg==g])) for g in gnames}, 'p': r.x.tolist(), 'zmax': float(Xyz[:, 2].max())}, open('fitG2.json', 'w'))
np.save('fitG2_P2.npy', P2)
