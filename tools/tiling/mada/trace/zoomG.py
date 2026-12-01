"""Close-up of the facade arm in G: before (page-25 heights) and after (raised facade pair), over the screenshot.
usage: zoomG.py <P2 before .npy> <P2 after .npy> <out.png> <label before> <label after>"""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from PIL import Image, ImageDraw, ImageFont
from compas_tna.diagrams import FormDiagram
P = '/mnt/project-files/mada_form_diagram/'
form = FormDiagram.from_json(P + 'mada_thrust_network.json'); D = json.load(open(P + 'mada_form_diagram.json'))
k_i = form.vertex_index(); E = list(form.edges_where(_is_edge=True))
vk = list(form.vertices()); vxy = np.array([form.vertex_coordinates(v)[:2] for v in vk])
node_v = [vk[int(np.argmin(np.linalg.norm(vxy - np.array(p), axis=1)))] for p in D['nodes']]
Pb, Pa = np.load(sys.argv[1]), np.load(sys.argv[2]); out = sys.argv[3]
src = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')
x0, y0, x1, y1, S = 185, 5, 345, 95, 8
c = src.crop((1330 + x0, 330 + y0, 1330 + x1, 330 + y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.BICUBIC)
c = Image.blend(c, Image.new('RGB', c.size, 'white'), 0.15)
im = Image.new('RGB', (c.width, c.height + 120), 'white'); im.paste(c, (0, 0)); dr = ImageDraw.Draw(im)
T = lambda p: ((p[0] - x0 + 0.5) * S, (-p[1] - y0 + 0.5) * S)
for P2, col, w in ((Pb, (230, 60, 0), 3), (Pa, (0, 0, 0), 3)):
    for u, v in E:
        dr.line([T(P2[k_i[u]]), T(P2[k_i[v]])], fill=col, width=w)
    for i in (71, 74):
        x, y = T(P2[k_i[node_v[i]]]); dr.ellipse([x - 7, y - 7, x + 7, y + 7], outline=col, width=3)
F = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
dr.text((12, c.height + 14), 'Facade arm in G (your screenshot, colour), 8x:', fill=(0, 0, 0), font=F(24))
dr.text((12, c.height + 48), sys.argv[4], fill=(230, 60, 0), font=F(24))
dr.text((12, c.height + 80), sys.argv[5], fill=(0, 0, 0), font=F(24))
im.save(out); print(im.size)
