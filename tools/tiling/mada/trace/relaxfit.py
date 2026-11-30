"""Can Gamma be reproduced as a force-density relaxation (RhinoVAULT RV_pattern_relax /
compas_tna relax_boundary_openings) with only a few q values: one for the interior and one
per open boundary (opening)?"""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from scipy.optimize import least_squares
from scipy.sparse import diags, csr_matrix
from scipy.sparse.linalg import spsolve
from compas_tna.diagrams import FormDiagram

P = '/mnt/project-files/mada_form_diagram/'
D = json.load(open(P + 'mada_form_diagram.json'))
form = FormDiagram.from_json(P + 'mada_thrust_network.json')
k_i = form.vertex_index(); n = form.number_of_vertices()
E = list(form.edges_where(_is_edge=True))
key = {tuple(np.round(form.vertex_coordinates(v)[:2], 4)): v for v in form.vertices()}
data_v = [key[(round(x, 4), round(y, 4))] for x, y in D['nodes']]
TR = np.zeros((n, 2))
for i, v in enumerate(data_v):
    TR[k_i[v]] = D['nodes_traced'][i]
sup = sorted(k_i[v] for v in form.supports()); free = [i for i in range(n) if i not in set(sup)]

# group edges: each unloaded face (opening) = its own boundary group; everything else = interior
group = {}
openings = list(form.faces_where(_is_loaded=False))
for gi, f in enumerate(openings):
    for u, v in form.face_halfedges(f):
        e = (u, v) if form.has_edge((u, v)) else (v, u)
        if form.edge_attribute(e, '_is_edge'):
            group[frozenset(e)] = gi + 1
G = np.array([group.get(frozenset(e), 0) for e in E])
ng = len(openings) + 1
print('openings', len(openings), 'boundary edges per opening', [int((G == g).sum()) for g in range(1, ng)])
Cm = np.zeros((len(E), n))
for e, (u, v) in enumerate(E): Cm[e, k_i[u]] = -1; Cm[e, k_i[v]] = 1
C = csr_matrix(Cm); Ci, Cf = C[:, free], C[:, sup]

def fd(q):
    Q = diags(q); X = TR.copy()
    X[free] = spsolve((Ci.T @ Q @ Ci).tocsc(), -(Ci.T @ Q @ Cf) @ TR[sup])
    return X

def res(lg):
    q = np.exp(np.r_[0.0, lg])[G]
    return (fd(q)[free] - TR[free]).ravel()

r = least_squares(res, np.zeros(ng - 1))
q = np.exp(np.r_[0.0, r.x])[G]
X = fd(q)
d = np.linalg.norm(X - TR, axis=1)[free] / D['m_per_image_px']
print('one interior q + one q per opening: node error vs trace  max %.1f px  mean %.1f px' % (d.max(), d.mean()))
print('boundary q / interior q:', np.round(np.exp(r.x), 2))
json.dump({'G': G.tolist(), 'qg': np.exp(np.r_[0.0, r.x]).tolist()}, open('relaxfit.json', 'w'))
