import sys, json
import numpy as np
from PIL import Image, ImageDraw
from skimage.morphology import skeletonize, remove_small_objects
from scipy import ndimage as ndi
import networkx as nx

SRC = '/mnt/project-files/5804-Imagen-10039-1-17-20161209.jpg'
OUT = sys.argv[1]
S = 4
BOX = (1330, 20, 1780, 320)
im = Image.open(SRC).convert('RGB').crop(BOX)
im = im.resize((im.size[0]*S, im.size[1]*S), Image.BICUBIC)
a = np.asarray(im).astype(int)
mn, mx = a.min(2), a.max(2)
mask = ((mx - mn) > 45) | (mn < 150)
# remove the Gamma label (bottom-left, black text)
mask[int(255*S):, :int(70*S)] = False
mask = ndi.binary_closing(mask, iterations=2)
mask = remove_small_objects(mask, 200)
sk = skeletonize(mask)

ys, xs = np.nonzero(sk)
P = set(zip(ys, xs))
def nbrs(p):
    y, x = p
    return [(y+dy, x+dx) for dy in (-1,0,1) for dx in (-1,0,1) if (dy or dx) and (y+dy, x+dx) in P]
deg = {p: len(nbrs(p)) for p in P}
special = [p for p in P if deg[p] != 2]
# cluster special pixels into junctions
lab = {}
G = nx.Graph()
for p in special:
    G.add_node(p)
for p in special:
    for q in special:
        if p < q and abs(p[0]-q[0]) <= 6 and abs(p[1]-q[1]) <= 6:
            G.add_edge(p, q)
junc = []
for i, comp in enumerate(nx.connected_components(G)):
    c = np.array(list(comp))
    junc.append(c.mean(0))
    for p in comp:
        lab[p] = i
# trace edges
seen = set()
edges = []
for p in special:
    for n in nbrs(p):
        if n in lab:
            if lab[n] != lab[p] and (p, n) not in seen:
                seen.add((p, n)); seen.add((n, p))
                edges.append((lab[p], lab[n], 1))
            continue
        if (p, n) in seen:
            continue
        path = [p, n]; prev, cur = p, n
        while cur not in lab:
            nx_ = [q for q in nbrs(cur) if q != prev and q not in path[-3:]]
            if not nx_:
                break
            prev, cur = cur, nx_[0]; path.append(cur)
        seen.add((path[-1], path[-2])); seen.add((p, n))
        if cur in lab and lab[cur] != lab[p]:
            edges.append((lab[p], lab[cur], len(path)))
# dedupe
E = {}
for u, v, L in edges:
    k = (min(u, v), max(u, v))
    E[k] = max(E.get(k, 0), L)
H = nx.Graph()
for i, c in enumerate(junc):
    H.add_node(i, y=c[0], x=c[1])
for (u, v), L in E.items():
    H.add_edge(u, v, L=L)
# merge junctions joined by very short edges (line-thickness artefacts)
changed = True
while changed:
    changed = False
    for u, v, d in list(H.edges(data=True)):
        if d['L'] < 14 * S / 4 * 2:
            if H.degree(u) == 1 or H.degree(v) == 1:
                # short spur: drop the leaf
                leaf = u if H.degree(u) == 1 else v
                H.remove_node(leaf)
            else:
                H.nodes[u]['x'] = (H.nodes[u]['x'] + H.nodes[v]['x']) / 2
                H.nodes[u]['y'] = (H.nodes[u]['y'] + H.nodes[v]['y']) / 2
                H = nx.contracted_nodes(H, u, v, self_loops=False)
            changed = True
            break
# remove degree-2 nodes whose edges are collinear (skeleton kinks)
H = nx.convert_node_labels_to_integers(H)
nodes = {n: (H.nodes[n]['x'] / S, H.nodes[n]['y'] / S) for n in H}
out = {'source': 'figure b, form diagram Gamma, pixel coords of 450x300 crop at (1330,20) of 5804-Imagen-10039', 'nodes': nodes, 'edges': list(H.edges())}
json.dump(out, open(OUT + '.json', 'w'), indent=1, default=float)
print(len(nodes), 'nodes', H.number_of_edges(), 'edges', 'degree hist', np.bincount([d for _, d in H.degree()]))
# overlay
base = Image.open(SRC).convert('RGB').crop(BOX).resize((450*4, 300*4), Image.BICUBIC)
base = Image.blend(base, Image.new('RGB', base.size, 'white'), 0.6)
dr = ImageDraw.Draw(base)
for u, v in H.edges():
    (x1, y1), (x2, y2) = nodes[u], nodes[v]
    dr.line([(x1*4, y1*4), (x2*4, y2*4)], fill='black', width=3)
for n, (x, y) in nodes.items():
    c = 'red' if H.degree(n) == 1 else 'blue'
    dr.ellipse([x*4-7, y*4-7, x*4+7, y*4+7], fill=c)
    dr.text((x*4+8, y*4-14), str(n), fill='black')
base.save(OUT + '_overlay.png')
