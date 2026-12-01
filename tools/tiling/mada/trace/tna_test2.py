import json, numpy as np
from compas_tna.diagrams import FormDiagram
D = json.load(open('gamma1.json')); F = json.load(open('fit.json'))
s, R, t = F['s'], np.array(F['R']), np.array(F['t'])
PXM = 131.0
def W(p):
    x, y = s * R @ np.array(p) + t
    return [round((x-20)/PXM, 4), round(-(y-15)/PXM, 4), 0.0]
N = {int(k): W(v) for k, v in D['nodes'].items()}
CLOSE = [(82,83),(77,86),(59,75),(71,72),(80,84),(70,28),(28,74),(74,85),(85,76),(38,36),(36,88)]
lines = [[N[u], N[v]] for u, v in D['edges']] + [[N[u], N[v]] for u, v in CLOSE]
form = FormDiagram.from_lines(lines)
print(form.number_of_vertices(), form.number_of_edges(), len(lines), form.number_of_faces())
print('face sizes', sorted(len(form.face_vertices(f)) for f in form.faces()))
from compas_tna.diagrams import ForceDiagram
from compas_tna.equilibrium import horizontal_nodal, vertical_from_zmax
key = {tuple(np.round(form.vertex_coordinates(v)[:2],4)): v for v in form.vertices()}
K = {k: key[tuple(np.round(N[k][:2],4))] for k in N}
Z = {k: 0.0 for k in (82,83,77,86,80,84,71,72,36,38,88)}
Z.update({k: 1.8 for k in (70,28,74,85,76)}); Z.update({59: 0.92, 75: 0.92})
for k, z in Z.items():
    form.vertex_attributes(K[k], ['is_support','z'], [True, z])
holes = [f for f in form.faces() if len(form.face_vertices(f)) == 8]
for f in holes:
    form.face_attribute(f, '_is_loaded', False)
print('hole areas', [round(form.face_area(f),2) for f in holes])
form.update_boundaries()
force = ForceDiagram.from_formdiagram(form)
horizontal_nodal(form, force, alpha=100, kmax=500)
print('max angle dev', max(form.edges_attribute('_a', keys=list(form.edges_where(_is_edge=True)))))
scale = vertical_from_zmax(form, 2.25)
z = {k: form.vertex_attribute(v,'z') for k, v in K.items()}
print('scale', scale)
for name, ks in [('left lobe', (4,68,66,33,5,43,13,32)), ('neck', (11,46,49,58)), ('right lobe', (30,24,52,73,40,78,39,41))]:
    print(name, [round(z[k],2) for k in ks])
form.to_json('mada_form_test.json')
