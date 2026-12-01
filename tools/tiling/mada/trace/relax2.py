"""Straight starting pattern + force-density relaxation that reproduces Gamma."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from scipy.optimize import least_squares
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from compas_tna.diagrams import FormDiagram

P = '/mnt/project-files/mada_form_diagram/'
D = json.load(open(P + 'mada_form_diagram.json'))
M = D['m_per_image_px']
TR = np.array(D['nodes_traced']); n = len(TR)
EDG = [tuple(e) for e in D['edges']]
sup = sorted(int(i) for i in D['supports']); free = [i for i in range(n) if i not in set(sup)]

# openings (unloaded faces) from the solved network, in data-node ids
net = FormDiagram.from_json(P + 'mada_thrust_network.json')
key = {tuple(np.round(net.vertex_coordinates(v)[:2], 4)): v for v in net.vertices()}
v2i = {key[(round(x, 4), round(y, 4))]: i for i, (x, y) in enumerate(D['nodes'])}
openings = []
for f in net.faces_where(_is_loaded=False):
    openings.append([v2i[v] for v in net.face_vertices(f) if v in v2i])
eset = {frozenset(e): k for k, e in enumerate(EDG)}
G = np.zeros(len(EDG), int)
for gi, loop in enumerate(openings):
    for a, b in zip(loop, loop[1:] + loop[:1]):
        k = eset.get(frozenset((a, b)))
        if k is not None: G[k] = gi + 1
ng = len(openings) + 1
holes = [gi + 1 for gi, loop in enumerate(openings) if not any(i in sup for i in loop)]
print('openings', len(openings), 'holes', holes)

Cm = np.zeros((len(EDG), n))
for k, (u, v) in enumerate(EDG): Cm[k, u] = -1; Cm[k, v] = 1
C = csr_matrix(Cm)

def fd(q, fixed, X0):
    fr = [i for i in range(n) if i not in set(fixed)]
    Ci, Cf = C[:, fr], C[:, fixed]; Q = diags(q); X = X0.copy()
    X[fr] = spsolve((Ci.T @ Q @ Ci).tocsc(), -(Ci.T @ Q @ Cf) @ X0[fixed])
    return X

# ---- 1. straight pattern: boundary nodes evenly on the chord between their two supports
X0 = TR.copy()
fixed_straight = list(sup)
for gi, loop in enumerate(openings):
    if gi + 1 in holes: continue
    s_idx = [k for k, i in enumerate(loop) if i in sup]
    L = len(loop)
    for a in range(len(s_idx)):
        i0 = s_idx[a]; i1 = s_idx[(a + 1) % len(s_idx)]
        seg = [loop[(i0 + t) % L] for t in range(((i1 - i0) % L) + 1)]
        if len(seg) <= 2: continue
        A, B = TR[seg[0]], TR[seg[-1]]
        for t, i in enumerate(seg[1:-1], 1):
            X0[i] = A + (B - A) * t / (len(seg) - 1); fixed_straight.append(i)
fixed_straight = sorted(set(fixed_straight))
STRAIGHT = fd(np.ones(len(EDG)), fixed_straight, X0)    # interior: uniform q = 1

# ---- 2. relaxation (only supports fixed): interior q = 1, one q per opening
def widths(X):
    out = []
    for f in net.faces():
        if not net.face_attribute(f, '_is_loaded'): continue
        vs = [v2i[v] for v in net.face_vertices(f) if v in v2i]
        if len(vs) < 3: continue
        Pp = X[vs]
        nb = [net.halfedge[v][u] for u, v in net.face_halfedges(f)]
        if not any(x is not None and not net.face_attribute(x, '_is_loaded') for x in nb): continue
        A = 0.5 * abs(np.dot(Pp[:, 0], np.roll(Pp[:, 1], 1)) - np.dot(Pp[:, 1], np.roll(Pp[:, 0], 1)))
        Lm = max(np.linalg.norm(Pp[i] - Pp[(i + 1) % len(Pp)]) for i in range(len(Pp)))
        out.append(A / Lm)
    return np.array(out)

def run(wmin, wpen):
    def res(lg):
        q = np.exp(np.r_[0.0, lg])[G]
        X = fd(q, sup, TR)
        r = (X[free] - TR[free]).ravel() / M
        w = widths(X)
        return np.r_[r / np.sqrt(len(r)), wpen * np.maximum(0, wmin - w) / M]
    r = least_squares(res, np.zeros(ng - 1))
    q = np.exp(np.r_[0.0, r.x])[G]
    X = fd(q, sup, TR)
    d = np.linalg.norm(X - TR, axis=1)[free] / M
    return q, X, d, widths(X), np.exp(np.r_[0.0, r.x])

for wmin, wpen in [(0.0, 0.0), (0.15, 5.0), (0.20, 5.0)]:
    q, X, d, w, qg = run(wmin, wpen)
    print(f'min strip {wmin:.2f} m: error vs your Gamma mean {d.mean():.1f}px max {d.max():.1f}px | thinnest strip {w.min():.3f} m | q per opening {np.round(qg[1:], 2)}')
    np.save(f'relax_X_{int(wmin*100)}.npy', X); np.save(f'relax_q_{int(wmin*100)}.npy', q)
print('traced Gamma thinnest strip', widths(TR).min().round(3), 'm')
np.save('straight.npy', STRAIGHT)
json.dump({'G': G.tolist(), 'holes': holes}, open('relax2_groups.json', 'w'))
