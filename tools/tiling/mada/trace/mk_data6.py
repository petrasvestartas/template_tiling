"""Write new nodes and q (fit4b variant) into mada_form_diagram.json, keeping supports, heights, zmax and notes."""
import json, sys, numpy as np
from model3 import *
TAG = sys.argv[1]
OUT = '/mnt/project-files/mada_form_diagram/mada_form_diagram.json'
D = json.load(open(OUT))
X = np.load(f'{TAG}_X.npy'); q = np.load(f'{TAG}_q.npy')
new = {int(k): v for k, v in json.load(open('ids_trace_to_data.json')).items()}
assert [[new[u], new[v]] for u, v in E_ids] == D['edges']
nodes = [None] * n
for k in keys: nodes[new[k]] = [round(float(v), 5) for v in X[ki[k]]]
Ppub = np.array(json.load(open('fstar_pub.json'))['Pt']); EFa = np.array([a for a, b in EF]); EFb = np.array([b for a, b in EF])
f_pub = np.linalg.norm(Ppub[EFb] - Ppub[EFa], axis=1)
scale_h = 1.0 / json.load(open(f'{TAG}_out.json'))['sim'][0]        # picture px -> q * length, from the fitted similarity
moved = max(np.linalg.norm(np.subtract(a, b)) for a, b in zip(nodes, D['nodes']))
D['nodes'] = nodes; D['q'] = [round(float(v), 6) for v in q]
D['hmin'] = [round(float(0.5 * f * scale_h), 6) for f in f_pub]
D['notes']['nodes'] = ('equilibrium positions of the reciprocal pair: every free node within 2 px of the trace except 41, 44 and 50 '
                       'on the south boundary between supports 46 and 77, which may move off the trace so that Gamma* also fits '
                       'there (your screenshot draws that boundary 8-12 deg off parallel to its Gamma* edges)')
json.dump(D, open(OUT, 'w'), indent=1)
print('written; largest node change vs previous data file %.4f m' % moved)
