"""Second tracer for Gamma: ridge mask at 8x, skeleton, careful junction clustering.
Nodes closer than 1.5 px (original pixels) are one junction; edges are never merged by length
except crossing artefacts shorter than 2 px."""
import json, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, remove_small_objects
import networkx as nx

S = 8
THR = float(sys.argv[1]) if len(sys.argv) > 1 else 70
strength = np.load('strength8.npy')
mask = strength > THR
mask[int(255 * S):, :int(75 * S)] = False          # the Gamma label
mask = remove_small_objects(mask, max_size=400)
sk = skeletonize(mask)
ys, xs = np.nonzero(sk)
P = set(zip(ys.tolist(), xs.tolist()))
OFF = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
def nbrs(p):
    return [(p[0] + dy, p[1] + dx) for dy, dx in OFF if (p[0] + dy, p[1] + dx) in P]
deg = {p: len(nbrs(p)) for p in P}
special = [p for p in P if deg[p] != 2]
# cluster special pixels within 1.5 px (orig)
R = 1.5 * S
sp = np.array(special, float)
from scipy.spatial import cKDTree
tree = cKDTree(sp)
pairs = tree.query_pairs(R)
G0 = nx.Graph(); G0.add_nodes_from(range(len(special))); G0.add_edges_from(pairs)
lab = {}
centres = []
for ci, comp in enumerate(nx.connected_components(G0)):
    pts = sp[list(comp)]
    centres.append(pts.mean(0))
    for i in comp:
        lab[special[i]] = ci
# walk edges
edges = []
seen = set()
for p in special:
    for q in nbrs(p):
        if (p, q) in seen: continue
        path = [p, q]; seen.add((p, q))
        prev, cur = p, q
        while cur not in lab:
            nx_ = [r for r in nbrs(cur) if r != prev and r not in path[-4:]]
            if not nx_: break
            prev, cur = cur, nx_[0]; path.append(cur)
        if cur in lab:
            seen.add((cur, prev))
            if lab[cur] != lab[p]:
                edges.append((lab[p], lab[cur], path))
# dedupe by keeping the longest path per pair
E = {}
for u, v, path in edges:
    k = (min(u, v), max(u, v))
    if k not in E or len(path) > len(E[k]): E[k] = path
G = nx.Graph()
for i, c in enumerate(centres): G.add_node(i, y=c[0], x=c[1])
for (u, v), path in E.items(): G.add_edge(u, v, path=path, L=len(path) / S)
def pos(n): return np.array([G.nodes[n]['x'], G.nodes[n]['y']]) / S
# prune short spurs (< 3 px) repeatedly, merge crossing artefacts (< 2 px)
changed = True
while changed:
    changed = False
    for n in list(G.nodes):
        if G.degree(n) == 1:
            (m,) = list(G.neighbors(n))
            if G.edges[n, m]['L'] < 3.0:
                G.remove_node(n); changed = True
        elif G.degree(n) == 0:
            G.remove_node(n); changed = True
    for u, v, d in list(G.edges(data=True)):
        if not (G.has_node(u) and G.has_node(v)) or not G.has_edge(u, v): continue
        if d['L'] < 2.0 and G.degree(u) > 1 and G.degree(v) > 1:
            G.nodes[u]['x'] = (G.nodes[u]['x'] + G.nodes[v]['x']) / 2
            G.nodes[u]['y'] = (G.nodes[u]['y'] + G.nodes[v]['y']) / 2
            G = nx.contracted_nodes(G, u, v, self_loops=False); changed = True
            break
# remove degree-2 nodes whose two edges are collinear (skeleton noise), keep real kinks
def ang(a, b, c):
    v1, v2 = a - b, c - b
    return np.degrees(np.arccos(np.clip(np.dot(v1, v2) / np.linalg.norm(v1) / np.linalg.norm(v2), -1, 1)))
for n in list(G.nodes):
    if G.degree(n) == 2:
        a, c = list(G.neighbors(n))
        if ang(pos(a), pos(n), pos(c)) > 170:
            L = G.edges[a, n]['L'] + G.edges[n, c]['L']
            G.remove_node(n); G.add_edge(a, c, L=L, path=[])
G = nx.convert_node_labels_to_integers(G)
nodes = {n: [float(G.nodes[n]['x'] / S), float(G.nodes[n]['y'] / S)] for n in G.nodes}
json.dump({'nodes': nodes, 'edges': [[int(u), int(v)] for u, v in G.edges]}, open('gamma2.json', 'w'), indent=0)
degs = np.bincount([d for _, d in G.degree()])
print('threshold', THR, 'nodes', G.number_of_nodes(), 'edges', G.number_of_edges(), 'degree histogram', degs.tolist())
