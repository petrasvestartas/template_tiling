"""Overlay with per-edge misfit colouring and data node labels. usage: showG2.py <P2.npy> <out.png> [x0 y0 x1 y1 S]"""
import json, numpy as np, sys
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
sys.path.insert(0,'/mnt/project-files/compas_tna-main/src')
from compas_tna.diagrams import FormDiagram
form = FormDiagram.from_json('/mnt/project-files/mada_form_diagram/mada_thrust_network.json')
D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
k_i = form.vertex_index(); E = list(form.edges_where(_is_edge=True))
vk = list(form.vertices()); vxy = np.array([form.vertex_coordinates(v)[:2] for v in vk])
node_v = [vk[int(np.argmin(np.linalg.norm(vxy - np.array(p), axis=1)))] for p in D['nodes']]
v2d = {k_i[v]: i for i, v in enumerate(node_v)}
P2 = np.load(sys.argv[1]); out = sys.argv[2]
x0, y0, x1, y1, S = [int(a) for a in sys.argv[3:8]] if len(sys.argv) > 3 else (0, 0, 450, 269, 4)
full = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB').crop((1330,330,1780,599))
a = np.asarray(full).astype(int); mask = (a.max(2) - a.min(2)) > 45; mask[215:, :60] = False
py, px = np.nonzero(mask); tree = cKDTree(np.c_[px, -py].astype(float))
im = full.crop((x0, y0, x1, y1)); big = im.resize(((x1-x0)*S, (y1-y0)*S), Image.LANCZOS)
big = Image.blend(big, Image.new('RGB', big.size, 'white'), 0.25); dr = ImageDraw.Draw(big)
def T(x, y): return ((x - x0 + 0.5) * S, (-y - y0 + 0.5) * S)
bad = []
for u, v in E:
    A, B = P2[k_i[u]], P2[k_i[v]]
    s = A + np.linspace(0.05, 0.95, 10)[:, None] * (B - A)
    d = tree.query(s)[0].mean()
    col = 'black' if d < 1.5 else ('darkorange' if d < 3 else 'red')
    if d >= 3: bad.append((round(d, 1), v2d[k_i[u]], v2d[k_i[v]]))
    dr.line([T(*A), T(*B)], fill=col, width=2 if d >= 1.5 else 1)
for i in range(len(P2)):
    X_, Y_ = T(*P2[i])
    if 0 <= X_ < big.width and 0 <= Y_ < big.height and S >= 6:
        dr.text((X_ + 3, Y_ - 11), str(v2d[i]), fill='magenta')
for v in form.supports():
    X_, Y_ = T(*P2[k_i[v]]); dr.ellipse([X_-4, Y_-4, X_+4, Y_+4], outline='red', width=2)
big.save(out)
print('edges with mean distance >= 3 px:', sorted(bad, reverse=True))
