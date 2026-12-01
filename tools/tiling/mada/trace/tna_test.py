import json, numpy as np
from compas_tna.diagrams import FormDiagram
D = json.load(open('gamma1.json')); F = json.load(open('fit.json'))
s, R, t = F['s'], np.array(F['R']), np.array(F['t'])
PXM = 131.0
def W(p):
    x, y = s * R @ np.array(p) + t
    return [round((x-20)/PXM, 4), round(-(y-15)/PXM, 4), 0.0]
N = {int(k): W(v) for k, v in D['nodes'].items()}
lines = [[N[u], N[v]] for u, v in D['edges']]
form = FormDiagram.from_lines(lines)
print(form.number_of_vertices(), form.number_of_edges(), form.number_of_faces())
print('deg1', len(list(form.vertices_where(vertex_degree=1))))
key = {tuple(np.round(form.vertex_coordinates(v)[:2],3)): v for v in form.vertices()}
orig = set()
for a, b in lines:
    orig.add(frozenset((key[tuple(np.round(a[:2],3))], key[tuple(np.round(b[:2],3))])))
extra = [e for e in form.edges() if frozenset(e) not in orig]
print('extra', len(extra), extra[:5])
print('missing', len([e for e in orig if not form.has_edge(tuple(e))]))
print('face sizes', sorted(len(form.face_vertices(f)) for f in form.faces()))
