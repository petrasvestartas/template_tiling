"""Tune the force densities so the force diagram matches the paper's Gamma*, while keeping
the form diagram within a few pixels of the traced Gamma (exact equilibrium via FDM)."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from compas_tna.diagrams import FormDiagram, ForceDiagram

D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
MPX = D['m_per_image_px']
form = FormDiagram.from_json('/mnt/project-files/mada_form_diagram/mada_thrust_network.json')
force = ForceDiagram.from_json('/mnt/project-files/mada_form_diagram/mada_force_diagram.json')
k_i = form.vertex_index(); E = list(form.edges_where(_is_edge=True)); m = len(E)
sup = sorted(k_i[v] for v in form.supports()); n = form.number_of_vertices()
free = [i for i in range(n) if i not in set(sup)]
XYeq = np.array(form.vertices_attributes('xy'))
# traced positions (to limit drift): map via data nodes order
key = {tuple(np.round(form.vertex_coordinates(v)[:2], 4)): v for v in form.vertices()}
XYtr = XYeq.copy()
for (x, y), (tx, ty) in zip(D['nodes'], D['nodes_traced']):
    XYtr[k_i[key[(round(x, 4), round(y, 4))]]] = [tx, ty]
Cm = np.zeros((m, n))
for e, (u, v) in enumerate(E): Cm[e, k_i[u]] = -1; Cm[e, k_i[v]] = 1
C = csr_matrix(Cm); Ci, Cf = C[:, free], C[:, sup]
_k_i = force.vertex_index(); _E = [(_k_i[a], _k_i[b]) for a, b in force.ordered_edges(form)]
nf = len(_k_i)
B = np.zeros((m, nf))
for e, (i, j) in enumerate(_E): B[e, i] = -1; B[e, j] = 1
B = np.vstack([B, np.eye(nf)[:1]])
Bp = np.linalg.pinv(B)

def form_xy(q):
    Q = diags(q); X = XYtr.copy()
    X[free] = spsolve((Ci.T @ Q @ Ci).tocsc(), -(Ci.T @ Q @ Cf) @ XYtr[sup])
    return X

def force_xy(q, X):
    uv = C @ X
    rhs = np.vstack([q[:, None] * uv, [[0, 0]]])
    return Bp @ rhs                          # parallel orientation (form direction)

# paper Gamma*: coloured pixels in the screenshot, crop (1780,0)-(2074,330), minus the label
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(int)
crop = im[0:330, 1780:2074]
mask = (crop.max(2) - crop.min(2)) > 45
mask[260:, :50] = False
py, px = np.nonzero(mask)
T = np.c_[px, -py].astype(float)             # y up
T = T[::2]
tree = cKDTree(T)

samp = np.linspace(0.05, 0.95, 8)
def sample(P):
    a, b = P[[i for i, j in _E]], P[[j for i, j in _E]]
    return (a[:, None, :] + samp[None, :, None] * (b - a)[:, None, :]).reshape(-1, 2)

def transform(P, s, th, tx, ty):
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return s * P @ R.T + [tx, ty]

q0 = np.array(form.edges_attribute('q', keys=E))
P0 = force_xy(q0, form_xy(q0))
# initial similarity: rotation from the visual check, then scale/translate to the bbox
best = None
for th in np.radians(np.arange(0, 360, 15)):
    Pr = transform(P0, 1, th, 0, 0)
    s = (np.ptp(T[:, 1])) / np.ptp(Pr[:, 1])
    Pr = Pr * s; t = T.mean(0) - Pr.mean(0)
    d = tree.query(sample(Pr + t))[0].mean()
    if best is None or d < best[0]: best = (d, s, th, *t)
print('initial chamfer px', round(best[0], 2), 'rotation deg', round(np.degrees(best[2])))
_, s0, th0, tx0, ty0 = best

lq0 = np.log(q0 / np.median(q0))
WMIN = 0.15
_op = set(form.faces_where(_is_loaded=False))
STRIPS = []
for f in form.faces():
    if f in _op: continue
    nb = [form.halfedge[v][u] for u, v in form.face_halfedges(f)]
    if any(x in _op for x in nb):
        STRIPS.append([k_i[v] for v in form.face_vertices(f)])
def strip_w(X):
    out = []
    for vs in STRIPS:
        Pp = X[vs]
        A = 0.5 * abs(np.dot(Pp[:, 0], np.roll(Pp[:, 1], 1)) - np.dot(Pp[:, 1], np.roll(Pp[:, 0], 1)))
        out.append(A / max(np.linalg.norm(Pp[i] - Pp[(i + 1) % len(Pp)]) for i in range(len(Pp))))
    return np.array(out)
def residuals(p, w_drift=2.0):
    lq, (ls, th, tx, ty) = p[:m], p[m:]
    q = np.exp(lq)
    X = form_xy(q); P = force_xy(q, X)
    Pt = transform(P, s0 * np.exp(ls), th, tx, ty)
    S = sample(Pt)
    r1 = tree.query(S)[0]                                   # my Gamma* -> paper
    r2 = cKDTree(S).query(T)[0]                             # paper -> my Gamma*
    drift = (X[free] - XYtr[free]).ravel() / MPX            # in image px
    Hh = q * np.linalg.norm(C @ X, axis=1); Hh = Hh / np.median(Hh)
    guard = 5.0 * np.maximum(0, 0.12 - Hh)                 # keep every horizontal force above 12 % of the median
    wpen = 3.0 * np.maximum(0, WMIN - strip_w(X)) / MPX
    return np.concatenate([r1 / np.sqrt(len(r1)), r2 / np.sqrt(len(r2)), w_drift * drift / np.sqrt(len(drift)) * 0.5, guard, wpen])

p0 = np.r_[lq0, 0.0, th0, tx0, ty0]
r0 = residuals(p0)
res = least_squares(residuals, p0, method='trf', max_nfev=80, diff_step=1e-3, verbose=0)
q = np.exp(res.x[:m]); X = form_xy(q)
P = force_xy(q, X); Pt = transform(P, s0 * np.exp(res.x[m]), *res.x[m+1:])
S = sample(Pt)
print('chamfer px  mine->paper %.2f  paper->mine %.2f' % (tree.query(S)[0].mean(), cKDTree(S).query(T)[0].mean()))
P0t = transform(P0, s0, th0, tx0, ty0); S0 = sample(P0t)
print('before      mine->paper %.2f  paper->mine %.2f' % (tree.query(S0)[0].mean(), cKDTree(S0).query(T)[0].mean()))
sh = np.linalg.norm(X - XYtr, axis=1) / MPX
print('thinnest strip before %.3f m, after %.3f m' % (strip_w(XYtr).min(), strip_w(X).min()))
print('form shift from trace: max %.2f px, mean %.2f px' % (sh.max(), sh[free].mean()))
H = q * np.linalg.norm(C @ X, axis=1); print('H min/median', round(H.min() / np.median(H), 3))
np.save('fitw_q.npy', q); np.save('fitw_X.npy', X)
json.dump({'E': [[int(u), int(v)] for u, v in E], 'Pt': Pt.tolist(), 'P0t': P0t.tolist(), '_E': [list(map(int, e)) for e in _E], 'H': H.tolist()}, open('fitw_out.json', 'w'))
