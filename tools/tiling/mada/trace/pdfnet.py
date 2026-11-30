"""Vector thrust network and force diagram of FABRICATE 2014 Fig. 2b (page 25), as graphs."""
import json, numpy as np, collections
from scipy.spatial import cKDTree
import networkx as nx
objs = json.load(open('/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/pdf/page25_objs.json'))
NET = [o for o in objs if o['kind'] == 'lines' and abs(o['lw'] - 0.2) < 1e-6 and o['bbox'][0] > 355 and o['bbox'][3] < 240]
FD = [o for o in objs if o['kind'] == 'lines' and abs(o['lw'] - 0.022) < 1e-6 and o['bbox'][0] > 355]
DASH = [o for o in objs if o['kind'] == 'lines' and o['bbox'][0] > 355 and '1.33' in o['dash']]
def graph(lines, tol=0.05):
    P = np.array([pt for o in lines for pt in (o['pts'][0], o['pts'][-1])], float)
    tree = cKDTree(P); pairs = tree.query_pairs(tol)
    G = nx.Graph(); G.add_nodes_from(range(len(P))); G.add_edges_from(pairs)
    lab = {}; cen = []
    for c, comp in enumerate(sorted(nx.connected_components(G), key=min)):
        for i in comp: lab[i] = c
        cen.append(P[list(comp)].mean(0))
    E = [(lab[2 * k], lab[2 * k + 1]) for k in range(len(lines))]
    col = [tuple(o['stroke']) for o in lines]
    return np.array(cen), E, col
NP, NE, NCOL = graph(NET)          # page points, y down (pdfplumber 'top' convention)
FP, FE, FCOL = graph(FD)
