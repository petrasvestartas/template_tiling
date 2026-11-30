"""Topology of the corrected Gamma: supports, closing edges, faces, openings, boundary segments."""
import json, numpy as np, networkx as nx
D = json.load(open('gamma4.json'))
N = {int(k): np.array(v) for k, v in D['nodes'].items()}
E = [tuple(sorted(e)) for e in D['edges']]
G = nx.Graph(); G.add_edges_from(E)
leaves = sorted(k for k in G if G.degree(k) == 1)
print('supports (leaves):', len(leaves), leaves)
GROUPS = {'left wall': [82, 95, 99, 97, 92], 'left lobe north arm': [86, 32], 'left lobe south arm': [88, 61],
          'neck between the lobes': [94, 68, 13], 'right lobe north arm (facade)': [90, 96],
          'right lobe east arm': [91, 100], 'right lobe south arm': [93, 98]}
assert sorted(sum(GROUPS.values(), [])) == leaves
CLOSING = [(82, 95), (95, 99), (99, 97), (97, 92), (86, 32), (88, 61), (94, 68), (68, 13), (90, 96), (91, 100), (93, 98)]
H = G.copy(); H.add_edges_from(CLOSING)
# planar faces: build a planar embedding from the coordinates
emb = nx.PlanarEmbedding()
for u in H:
    nb = sorted(H[u], key=lambda v: np.arctan2(N[v][1] - N[u][1], N[v][0] - N[u][0]))
    prev = None
    for v in nb:
        emb.add_half_edge_ccw(u, v, prev) if prev is not None else emb.add_half_edge_first(u, v)
        prev = v
emb.check_structure()
faces, seen = [], set()
for u, v in emb.edges():
    if (u, v) in seen: continue
    f = emb.traverse_face(u, v, mark_half_edges=seen)
    faces.append(f)
def area(f):
    P = np.array([N[k] for k in f]); return 0.5 * (np.dot(P[:, 0], np.roll(P[:, 1], -1)) - np.dot(P[:, 1], np.roll(P[:, 0], -1)))
A = [area(f) for f in faces]
ext = int(np.argmax(np.abs(A)))
print('faces incl exterior', len(faces), 'V-E+F =', H.number_of_nodes() - H.number_of_edges() + len(faces))
inner = [f for i, f in enumerate(faces) if i != ext]
sizes = np.bincount([len(f) for f in inner]); print('face sizes', {i: int(c) for i, c in enumerate(sizes) if c})
big = sorted(inner, key=lambda f: -abs(area(f)))[:4]
for f in big: print('large face', len(f), round(abs(area(f)), 1), 'px^2', f)
json.dump({'groups': GROUPS, 'closing': CLOSING, 'faces': inner}, open('topo3.json', 'w'))
