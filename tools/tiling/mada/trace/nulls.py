import sys, json, numpy as np
sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
from compas_tna.diagrams import FormDiagram
from scipy.linalg import null_space, svdvals
f = FormDiagram.from_json('/mnt/project-files/mada_form_diagram/mada_thrust_network.json')
k_i = f.vertex_index(); E = list(f.edges_where(_is_edge=True))
sup = set(k_i[v] for v in f.supports()); XY = np.array(f.vertices_attributes('xy'))
free = [i for i in range(len(XY)) if i not in sup]; fr = {n: r for r, n in enumerate(free)}
A = np.zeros((2*len(free), len(E)))
for e, (u, v) in enumerate(E):
    i, j = k_i[u], k_i[v]
    for a, b in ((i, j), (j, i)):
        if a in fr: A[2*fr[a]:2*fr[a]+2, e] = XY[b] - XY[a]
s = svdvals(A); print(A.shape, 'smallest sv', s[-12:].round(5))
