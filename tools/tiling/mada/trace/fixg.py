"""Hand fixes to gamma2 after the 8x/20x raw-pixel review:
 - 41 is a skeleton artefact where the green inner line and the yellow boundary run 1.5 px apart: delete it.
 - 65 is two nodes: 65 on the green inner line, a new node on the yellow boundary 1.5 px below it; the purple
   line 71-65 continues across the strip to the boundary (same pattern as 54-63-67 and 77-19-30).
 - 7 and 50 are one node of degree 5 (all five lines meet inside the line width)."""
import json, numpy as np
D = json.load(open('gamma2.json'))
N = {int(k): list(v) for k, v in D['nodes'].items()}
E = {tuple(sorted(e)) for e in D['edges']}
def drop_node(n):
    global E
    E = {e for e in E if n not in e}; del N[n]
# 41
print('41 edges', [e for e in E if 41 in e])
drop_node(41)
# 65 split: inner (green) keeps 31, 71; boundary node 'b' gets 85; green continues to 63, yellow to 67
print('65 edges', [e for e in E if 65 in e])
E = {e for e in E if 65 not in e}
nb = max(N) + 1
N[nb] = [114.0, 210.0]          # on the yellow boundary, directly below 65 where the purple line ends
N[65] = [113.8, 208.6]          # crossing of purple and green
E |= {(31, 65), (65, 71), (65, 63), (65, nb), (85, nb), (nb, 67)}
E = {tuple(sorted(e)) for e in E}
# 7/50 merge into 7
print('7 edges', [e for e in E if 7 in e], '50 edges', [e for e in E if 50 in e])
new = set()
for u, v in E:
    u2 = 7 if u == 50 else u; v2 = 7 if v == 50 else v
    if u2 != v2: new.add(tuple(sorted((u2, v2))))
E = new; del N[50]; N[7] = [230.8, 177.4]
json.dump({'nodes': {str(k): v for k, v in N.items()}, 'edges': [list(e) for e in sorted(E)]}, open('gamma3.json', 'w'))
import networkx as nx
G = nx.Graph(); G.add_edges_from(E)
print('nodes', len(N), 'edges', len(E), 'degree hist', np.bincount([d for _, d in G.degree()]).tolist(), 'new boundary node id', nb)
