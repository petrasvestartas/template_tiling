import json, numpy as np
from compas_tna.diagrams import FormDiagram, ForceDiagram
from compas_tna.equilibrium import horizontal_nodal
exec(open('tna_test2.py').read().split('from compas_tna.diagrams import ForceDiagram')[0])
inv = {}
for k in N: inv[key[tuple(np.round(N[k][:2],4))]] = k
for kk, zz in {**{k:0.0 for k in (82,83,77,86,80,84,71,72,36,38,88)}, **{k:1.8 for k in (70,28,74,85,76)}, 59:0.92, 75:0.92}.items():
    form.vertex_attributes(key[tuple(np.round(N[kk][:2],4))], ['is_support','z'], [True, zz])
for f in [f for f in form.faces() if len(form.face_vertices(f)) == 8]:
    form.face_attribute(f, '_is_loaded', False)
form.update_boundaries()
force = ForceDiagram.from_formdiagram(form)
for k in (100,500,3000):
    horizontal_nodal(form, force, alpha=100, kmax=k)
    E = list(form.edges_where(_is_edge=True))
    a = form.edges_attribute('_a', keys=E)
    bad = [(inv.get(u,u), inv.get(v,v), round(x,1)) for (u,v), x in zip(E,a) if x > 5]
    print(k, bad)
