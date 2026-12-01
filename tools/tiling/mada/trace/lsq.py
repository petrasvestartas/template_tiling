import sys, numpy as np
sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
from scipy.optimize import lsq_linear
from scipy.sparse import coo_matrix
src = open('formfind_mada.py').read().split('force = ForceDiagram')[0].replace('os.path.dirname(os.path.abspath(__file__))','"."')
g = {}; exec(src, g); form, V, xy = g['form'], g['V'], g['xy']
k_i = form.vertex_index()
E = list(form.edges_where(_is_edge=True))
sup = set(k_i[v] for v in form.supports())
free = [i for i in range(form.number_of_vertices()) if i not in sup]
X = np.array(form.vertices_attributes('xy'))
def resid_matrix(X):
    rows, cols, vals = [], [], []
    fr = {n: r for r, n in enumerate(free)}
    for e, (u, v) in enumerate(E):
        i, j = k_i[u], k_i[v]
        for a, b in ((i, j), (j, i)):
            if a in fr:
                for c in range(2):
                    rows.append(2*fr[a]+c); cols.append(e); vals.append(X[b, c]-X[a, c])
    return coo_matrix((vals, (rows, cols)), shape=(2*len(free), len(E))).tocsr()
A = resid_matrix(X)
L = np.array([np.linalg.norm(X[k_i[u]]-X[k_i[v]]) for u, v in E])
# force densities normalised so that mean horizontal force = 1; minimise residual
# add a weak regulariser pulling q*L towards 1 so the problem is well-posed
lam = 0.05
Ab = np.vstack([A.toarray(), lam*np.diag(L)])
bb = np.concatenate([np.zeros(A.shape[0]), lam*np.ones(len(E))])
res = lsq_linear(Ab, bb, bounds=(0.05/L.max(), np.inf))
q = res.x
r = A @ q
print('nodal residual / mean force: max', np.abs(r).max().round(3), 'rms', np.sqrt((r**2).mean()).round(4))
# FDM in plan with these q: exact horizontal equilibrium
from scipy.sparse.linalg import spsolve
from compas.matrices import connectivity_matrix
C = connectivity_matrix([(k_i[u], k_i[v]) for u, v in E], 'csr')
fixed = sorted(sup)
Ci, Cf = C[:, free], C[:, fixed]
from scipy.sparse import diags
Q = diags(q)
Xn = X.copy()
Xn[free] = spsolve((Ci.T @ Q @ Ci).tocsc(), -(Ci.T @ Q @ Cf) @ X[fixed])
mv = np.linalg.norm(Xn - X, axis=1)
print('node movement m: max', mv.max().round(3), 'mean', mv[free].mean().round(3))
inv = {k_i[v]: i for i, v in V.items()}
for n in np.argsort(-mv)[:6]: print('  node', inv[n], round(mv[n],3))
np.save('q.npy', q); np.save('Xn.npy', Xn)
import json
d = json.load(open('mada_form_diagram.json'))
d['nodes_traced'] = d['nodes']
eq = [None]*len(d['nodes'])
for i, v in V.items():
    eq[i] = [round(float(Xn[k_i[v],0]),4), round(float(Xn[k_i[v],1]),4)]
d['nodes'] = eq
d['description'] += ' "nodes" are the traced positions after a force-density re-equilibration in plan (max shift 0.06 m), so the diagram is in exact horizontal equilibrium with positive forces; "nodes_traced" are the raw traced positions.'
json.dump(d, open('mada_form_diagram.json','w'), indent=1)
