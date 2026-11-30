import sys, numpy as np
sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
src = open('formfind_mada.py').read().split('# alpha = 100')[0].replace('os.path.dirname(os.path.abspath(__file__))','"."')
from compas_tna.equilibrium import horizontal_nodal
g = {}; exec(src, g); form, force = g['form'], g['force']
for k in (500, 2000, 5000, 10000):
    horizontal_nodal(form, force, alpha=100, kmax=k if k==500 else k//2)
    E = list(form.edges_where(_is_edge=True)); a = np.array(form.edges_attribute('_a', keys=E))
    print(k, a.max().round(2), (a>2).sum(), (a>5).sum())
