import sys, numpy as np; sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
src = open('formfind_mada.py').read().split('# alpha = 100')[0].replace('os.path.dirname(os.path.abspath(__file__))','"."')
from compas_tna.equilibrium import horizontal_nodal
g={}; exec(src,g); form, force = g['form'], g['force']
def stats(tag):
    E = list(form.edges_where(_is_edge=True))
    L = np.array([form.edge_length(e) for e in E]); H = np.array([force.edge_length(force.ordered_edges(form)[i]) for i in range(len(E))]) if False else None
    q = np.array(form.edges_attribute('q', keys=E)); F = q*L; a = np.array(form.edges_attribute('_a', keys=E))
    fl = np.array([force.edge_length(e) for e in force.edges()])
    print(tag, 'form L min %.3f med %.3f' % (L.min(), np.median(L)), '| H=qL min/med %.4f' % (F.min()/np.median(F)), 'n<5%%: %d' % (F < 0.05*np.median(F)).sum(), '| force-diagram edge min/med %.4f' % (fl.min()/np.median(fl)), '| max angle %.2f' % a.max())
for i in range(6):
    horizontal_nodal(form, force, alpha=100, kmax=1000); stats(f'iter{i+1}')
