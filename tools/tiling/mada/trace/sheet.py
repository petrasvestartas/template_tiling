import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from compas_tna.diagrams import FormDiagram, ForceDiagram
import ezdxf

P = '/mnt/project-files/mada_form_diagram/'
SRC = '/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg'
D = json.load(open(P + 'mada_form_diagram.json'))
form = FormDiagram.from_json(P + 'mada_thrust_network.json')
force = ForceDiagram.from_json(P + 'mada_force_diagram.json')
k_i = form.vertex_index(); E = list(form.edges_where(_is_edge=True))
src = Image.open(SRC).convert('RGB')
S = 3
def panel(box):
    c = src.crop(box); c = c.resize((c.width * S, c.height * S), Image.BICUBIC)
    return Image.blend(c, Image.new('RGB', c.size, 'white'), 0.35)

# --- Gamma: form diagram over the screenshot (image px = m / m_per_px, origin from trace)
MPX = D['m_per_image_px']
import json as _j
G1 = _j.load(open('gamma1.json'))
N = {int(k): np.array(v) for k, v in G1['nodes'].items()}
WALL = (70, 28, 74, 85, 76)
x0 = np.mean([N[k][0] for k in WALL]); y0 = min(v[1] for v in N.values())
toimg = lambda x, y: ((x / MPX + x0) * S, (-y / MPX + y0) * S)
a = panel((1330, 20, 1780, 320)); dr = ImageDraw.Draw(a)
for u, v in E:
    (x1, y1), (x2, y2) = form.vertex_attributes(u, 'xy'), form.vertex_attributes(v, 'xy')
    dr.line([toimg(x1, y1), toimg(x2, y2)], fill='black', width=2)
for v in form.supports():
    x, y = toimg(*form.vertex_attributes(v, 'xy')); dr.ellipse([x - 5, y - 5, x + 5, y + 5], fill='red')

# --- Gamma*: force diagram fitted to the screenshot (similarity from fit_force)
FO = _j.load(open('fit_force_out.json'))
b = panel((1780, 0, 2074, 330)); dr = ImageDraw.Draw(b)
Pt = np.array(FO['Pt'])
for i, j in FO['_E']:
    (x1, y1), (x2, y2) = Pt[i], Pt[j]
    dr.line([(x1 * S, -y1 * S), (x2 * S, -y2 * S)], fill='black', width=2)

# --- G: thrust network with the fitted camera
FG = _j.load(open('fitG.json')); p = np.array(FG['p'])
Xyz = np.array(form.vertices_attributes('xyz')); base = min(FG['groups'].values())
Xyz[:, 2] += base
R = Rotation.from_rotvec(p[:3]).as_matrix()
P2 = np.exp(p[3]) * (Xyz @ R.T)[:, :2] + p[4:6]
c = panel((1330, 330, 1780, 599)); dr = ImageDraw.Draw(c)
for u, v in E:
    (x1, y1), (x2, y2) = P2[k_i[u]], P2[k_i[v]]
    dr.line([(x1 * S, -y1 * S), (x2 * S, -y2 * S)], fill='black', width=2)
for v in form.supports():
    x, y = P2[k_i[v]]; dr.ellipse([x * S - 5, -y * S - 5, x * S + 5, -y * S + 5], fill='red')

W = a.width + b.width + 40; Hh = max(a.height, b.height) + c.height + 140
sheet = Image.new('RGB', (W, Hh), 'white'); d = ImageDraw.Draw(sheet)
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 28)
except Exception:
    font = None
d.text((10, 10), 'Black = my result, colour = your screenshot', fill='black', font=font)
sheet.paste(a, (0, 60)); d.text((10, 60 + a.height - 40), 'Gamma (form)', fill='black', font=font)
sheet.paste(b, (a.width + 40, 60)); d.text((a.width + 50, 60 + b.height - 40), 'Gamma* (force)', fill='black', font=font)
y = 60 + max(a.height, b.height) + 40
sheet.paste(c, (0, y)); d.text((10, y + c.height - 40), 'G (thrust network, fitted view)', fill='black', font=font)
sheet.save(P + 'mada_check_sheet.png')

# --- DXF: 2D form diagram, plus the force diagram next to it
doc = ezdxf.new(units=6); msp = doc.modelspace()
for name, col in [('FORM_EDGES', 1), ('SUPPORT_CLOSING', 8), ('SUPPORTS', 5), ('LABELS', 7), ('TRACED_RAW', 9), ('FORCE_DIAGRAM', 3)]:
    doc.layers.add(name, color=col)
xy = np.array(D['nodes']); tr = np.array(D['nodes_traced'])
for u, v in D['edges']:
    msp.add_line(tuple(xy[u]), tuple(xy[v]), dxfattribs={'layer': 'FORM_EDGES'})
    msp.add_line(tuple(tr[u]), tuple(tr[v]), dxfattribs={'layer': 'TRACED_RAW'})
for u, v in D['support_closing_edges']:
    msp.add_line(tuple(xy[u]), tuple(xy[v]), dxfattribs={'layer': 'SUPPORT_CLOSING'})
for i, (x, y_) in enumerate(xy):
    msp.add_text(str(i), height=0.06, dxfattribs={'layer': 'LABELS'}).set_placement((x + 0.03, y_ + 0.03))
for i, s in D['supports'].items():
    x, y_ = xy[int(i)]
    msp.add_circle((x, y_), 0.05, dxfattribs={'layer': 'SUPPORTS'})
    msp.add_text(f"z={s['z']:.2f}", height=0.07, dxfattribs={'layer': 'SUPPORTS'}).set_placement((x + 0.06, y_ - 0.12))
fxy = {v: np.array(force.vertex_attributes(v, 'xy')) for v in force.vertices()}
allf = np.array(list(fxy.values())); off = np.array([xy[:, 0].max() + 1.5 - allf[:, 0].min(), xy[:, 1].mean() - allf[:, 1].mean()])
sc = (np.ptp(xy[:, 1])) / np.ptp(allf[:, 1])
for u, v in force.edges():
    msp.add_line(tuple((fxy[u] - allf.mean(0)) * sc + allf.mean(0) * 0 + [xy[:, 0].max() + 1.5 + np.ptp(allf[:, 0]) * sc / 2, xy[:, 1].mean()]),
                 tuple((fxy[v] - allf.mean(0)) * sc + [xy[:, 0].max() + 1.5 + np.ptp(allf[:, 0]) * sc / 2, xy[:, 1].mean()]), dxfattribs={'layer': 'FORCE_DIAGRAM'})
doc.saveas(P + 'mada_form_diagram.dxf')
print('ok')
