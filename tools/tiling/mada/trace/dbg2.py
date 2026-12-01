import json, sys, numpy as np
sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
src = open('formfind_mada.py').read().split('# alpha = 100')[0].replace('os.path.dirname(os.path.abspath(__file__))','"."')
from compas_tna.equilibrium import horizontal_nodal_numpy, horizontal_numpy
for fn, alpha, kmax in [('nodal',99,2000),('nodal',97,2000),('numpy',100,2000),('numpy',99,2000)]:
    g = {}; exec(src, g)
    form, force, V, xy = g['form'], g['force'], g['V'], g['xy']
    xy0 = {v: np.array(form.vertex_coordinates(v)[:2]) for v in form.vertices()}
    (horizontal_nodal_numpy if fn=='nodal' else horizontal_numpy)(form, force, alpha=alpha, kmax=kmax)
    E = list(form.edges_where(_is_edge=True)); a = np.array(form.edges_attribute('_a', keys=E))
    d = max(np.linalg.norm(np.array(form.vertex_coordinates(v)[:2]) - xy0[v]) for v in form.vertices())
    print(fn, alpha, 'max', a.max().round(2), 'n>2', (a>2).sum(), 'move', round(d,3))
