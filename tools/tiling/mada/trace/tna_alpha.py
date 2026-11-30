import numpy as np, sys
from compas_tna.diagrams import FormDiagram, ForceDiagram
from compas_tna.equilibrium import horizontal_nodal, vertical_from_zmax
for alpha in (100, 95, 80, 50):
    form = FormDiagram.from_json('mada_form_test.json')
    for v in form.vertices(): 
        if not form.vertex_attribute(v,'is_support'): form.vertex_attribute(v,'z',0.0)
    xy0 = {v: np.array(form.vertex_coordinates(v)[:2]) for v in form.vertices()}
    force = ForceDiagram.from_formdiagram(form)
    horizontal_nodal(form, force, alpha=alpha, kmax=2000)
    a = np.array(form.edges_attribute('_a', keys=list(form.edges_where(_is_edge=True))))
    d = max(np.linalg.norm(np.array(form.vertex_coordinates(v)[:2]) - xy0[v]) for v in form.vertices())
    q = np.array(form.edges_attribute('q', keys=list(form.edges_where(_is_edge=True))))
    print(alpha, 'max angle', a.max().round(2), 'n>5deg', (a>5).sum(), 'max move m', round(d,3), 'qmin', q.min().round(3))
