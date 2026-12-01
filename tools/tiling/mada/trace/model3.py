"""Shared model of the corrected Gamma (101 nodes, 155 edges): metres, supports, faces incl. the exterior
segment faces that compas_tna adds, FDM form, and the dual force diagram."""
import json, numpy as np, networkx as nx
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import spsolve
D = json.load(open('gamma4.json')); T3 = json.load(open('topo3.json')); HUE = json.load(open('edge_hue3.json'))
Npx = {int(k): np.array(v) for k, v in D['nodes'].items()}
E_ids = [tuple(sorted(e)) for e in D['edges']]
keys = sorted(Npx); ki = {k: i for i, k in enumerate(keys)}; n = len(keys)
GROUPS = T3['groups']; CLOSING = [tuple(c) for c in T3['closing']]
SUP_IDS = sum(GROUPS.values(), [])
sup = sorted(ki[k] for k in SUP_IDS); free = [i for i in range(n) if i not in set(sup)]
MPX = 2.9215 / 131.0                       # m per image px (only value from Fig. 6)
x_wall = np.mean([Npx[k][0] for k in GROUPS['left wall']]); y_top = min(v[1] for v in Npx.values())
def px2m(p): return np.array([(p[0] - x_wall) * MPX, -(p[1] - y_top) * MPX])
def m2px(P): P = np.atleast_2d(P); return np.c_[P[:, 0] / MPX + x_wall, -P[:, 1] / MPX + y_top]
XYtr = np.array([px2m(Npx[k]) for k in keys])
E = [(ki[u], ki[v]) for u, v in E_ids]; m = len(E)
Cm = np.zeros((m, n))
for e, (u, v) in enumerate(E): Cm[e, u] = -1; Cm[e, v] = 1
C = csr_matrix(Cm); Ci, Cf = C[:, free], C[:, sup]
def t_of(h): return float(np.clip((240.0 - h) / 240.0, 0, 1))
TCOL = np.array([t_of(HUE[f'{u}-{v}'][0]) if HUE.get(f'{u}-{v}') else np.nan for u, v in E_ids])
# ---- faces: planar embedding with the closing edges, exterior split at the supports (as compas_tna does)
H = nx.Graph(); H.add_edges_from(E_ids); H.add_edges_from(CLOSING)
emb = nx.PlanarEmbedding()
for u in H:
    nb = sorted(H[u], key=lambda v: np.arctan2(-(Npx[v][1] - Npx[u][1]), Npx[v][0] - Npx[u][0]))   # y up
    prev = None
    for v in nb:
        (emb.add_half_edge_ccw(u, v, prev) if prev is not None else emb.add_half_edge_first(u, v)); prev = v
faces, seen = [], set()
for u, v in emb.edges():
    if (u, v) in seen: continue
    faces.append(emb.traverse_face(u, v, mark_half_edges=seen))
def area(f):
    P = np.array([px2m(Npx[k]) for k in f]); return 0.5 * (np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
iext = int(np.argmax([abs(area(f)) for f in faces]))
ext = faces[iext]; faces = [f for i, f in enumerate(faces) if i != iext]
SUPSET = set(SUP_IDS)
# split the exterior cycle into open segments between consecutive supports
i0 = next(i for i, k in enumerate(ext) if k in SUPSET)
cyc = ext[i0:] + ext[:i0] + [ext[i0]]
segments, cur = [], [cyc[0]]
for k in cyc[1:]:
    cur.append(k)
    if k in SUPSET:
        if len(cur) > 2: segments.append(cur)
        cur = [k]
OPEN_FACES = [f for f in faces if len(f) == 8]
ALLF = faces + segments
hf = {}
for fi, f in enumerate(faces):
    for a, b in zip(f, f[1:] + f[:1]): hf[(a, b)] = fi
for si, s in enumerate(segments):
    for a, b in zip(s[:-1], s[1:]): hf[(a, b)] = len(faces) + si
nF = len(ALLF)
# for every edge u->v: the face on each side
EF = []
for (u, v) in E_ids:
    EF.append((hf[(u, v)], hf[(v, u)]))
Bm = np.zeros((m + 1, nF))
for e, (fa, fb) in enumerate(EF): Bm[e, fa] = -1; Bm[e, fb] = 1
Bm[m, 0] = 1
Bpinv = np.linalg.pinv(Bm)
def form_xy(q, X0=None):
    X0 = XYtr if X0 is None else X0
    X = X0.copy(); Q = diags(q)
    X[free] = spsolve((Ci.T @ Q @ Ci).tocsc(), -(Ci.T @ Q @ Cf) @ X0[sup])
    return X
def force_xy(q, X):
    uv = C @ X
    rot = np.c_[-uv[:, 1], uv[:, 0]]                 # form edge turned 90 deg
    return Bpinv @ np.vstack([q[:, None] * rot, [[0.0, 0.0]]])
def eq_matrix(X):
    U = C @ X
    return np.vstack([Ci.T.multiply(U[:, 0]).toarray(), Ci.T.multiply(U[:, 1]).toarray()])
if __name__ == '__main__':
    print('nodes', n, 'edges', m, 'supports', len(sup), 'faces', len(faces), 'open segments', len(segments), 'Gamma* vertices', nF)
    print('openings', OPEN_FACES)
    for s in segments: print('segment', s)
    A = eq_matrix(XYtr); sv = np.linalg.svd(A, compute_uv=False)
    print('equilibrium matrix', A.shape, 'smallest singular values', np.round(sv[-4:] / sv[0], 6))
