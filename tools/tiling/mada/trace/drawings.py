import json, sys
import numpy as np
import ezdxf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from compas_tna.diagrams import FormDiagram

OUT = '/mnt/project-files/mada_form_diagram/'
d = json.load(open(OUT + 'mada_form_diagram.json'))
xy = np.array(d['nodes']); tr = np.array(d['nodes_traced'])
sup = {int(k): v for k, v in d['supports'].items()}

# ---------------- DXF (2D form diagram, metres) ----------------
doc = ezdxf.new(units=6)
msp = doc.modelspace()
for name, col in [('FORM_EDGES', 1), ('SUPPORT_CLOSING', 8), ('SUPPORTS', 5), ('LABELS', 7), ('TRACED_RAW', 9), ('WALLS', 3)]:
    doc.layers.add(name, color=col)
for u, v in d['edges']:
    msp.add_line(tuple(xy[u]), tuple(xy[v]), dxfattribs={'layer': 'FORM_EDGES'})
    msp.add_line(tuple(tr[u]), tuple(tr[v]), dxfattribs={'layer': 'TRACED_RAW'})
for u, v in d['support_closing_edges']:
    msp.add_line(tuple(xy[u]), tuple(xy[v]), dxfattribs={'layer': 'SUPPORT_CLOSING'})
for i, (x, y) in enumerate(xy):
    msp.add_text(str(i), height=0.06, dxfattribs={'layer': 'LABELS'}).set_placement((x + 0.03, y + 0.03))
for i, s in sup.items():
    x, y = xy[i]
    msp.add_circle((x, y), 0.05, dxfattribs={'layer': 'SUPPORTS'})
    msp.add_text(f"z={s['z']:.2f}", height=0.07, dxfattribs={'layer': 'SUPPORTS'}).set_placement((x + 0.06, y - 0.12))
msp.add_line((0, 0.3), (0, -6.0), dxfattribs={'layer': 'WALLS'})      # left party wall face
msp.add_line((-0.3, 0), (9.0, 0), dxfattribs={'layer': 'WALLS'})      # street facade face
doc.saveas(OUT + 'mada_form_diagram.dxf')

# ---------------- check sheet ----------------
form = FormDiagram.from_json(OUT + 'mada_thrust_network.json')
E = list(form.edges_where(_is_edge=True))
X = {v: form.vertex_coordinates(v) for v in form.vertices()}

fig = plt.figure(figsize=(16, 15))
ax = fig.add_subplot(3, 2, 1)
ax.imshow(Image.open('pdfimg/plan_z.png'), extent=[-20/131, (1418-20)/131, -(818-15)/131, 15/131])
for u, v in d['edges']:
    ax.plot(*zip(xy[u], xy[v]), color='crimson', lw=1)
ax.set_title('Form diagram (red) over as-built plan, Fig. 6c'); ax.set_aspect('equal'); ax.axis('off')

ax = fig.add_subplot(3, 2, 2)
for u, v in d['edges']:
    ax.plot(*zip(xy[u], xy[v]), color='0.2', lw=1)
for u, v in d['support_closing_edges']:
    ax.plot(*zip(xy[u], xy[v]), color='0.7', lw=1, ls=':')
cols = {0.0: 'tab:blue', 1.8: 'tab:red', 0.92: 'tab:orange'}
for i, s in sup.items():
    ax.plot(*xy[i], 'o', color=cols[s['z']], ms=6)
for z, c in cols.items():
    ax.plot([], [], 'o', color=c, label=f'support z = {z:.2f} m')
ax.axvline(0, color='g', lw=3, alpha=.4); ax.axhline(0, color='g', lw=3, alpha=.4)
ax.legend(loc='lower right'); ax.set_aspect('equal'); ax.grid(alpha=.3)
ax.set_title('Form diagram with supports (m). Green = wall faces')

def elev(ax, i, title):
    for u, v in E:
        ax.plot([X[u][i], X[v][i]], [X[u][2], X[v][2]], color='crimson', lw=0.8)
    ax.axhline(0, color='k', lw=1); ax.set_aspect('equal'); ax.grid(alpha=.3); ax.set_title(title)
ax = fig.add_subplot(3, 2, 3); elev(ax, 0, 'Thrust network, front elevation (x-z), zmax = 2.25 m')
ax.axvline(0, color='g', lw=3, alpha=.4)
ax = fig.add_subplot(3, 2, 4)
ax.imshow(Image.open('pdfimg/front.png')); ax.axis('off'); ax.set_title('Paper Fig. 6a, front')
ax = fig.add_subplot(3, 2, 5)
for u, v in E:
    ax.plot([-X[u][1], -X[v][1]], [X[u][2], X[v][2]], color='crimson', lw=0.8)
ax.axhline(0, color='k', lw=1); ax.set_aspect('equal'); ax.grid(alpha=.3); ax.invert_xaxis()
ax.axvline(0, color='g', lw=3, alpha=.4)
ax.set_title('Thrust network, side elevation (y-z), facade on the right')
ax = fig.add_subplot(3, 2, 6)
ax.imshow(Image.open('pdfimg/side.png')); ax.axis('off'); ax.set_title('Paper Fig. 6b, side')
fig.tight_layout()
fig.savefig(OUT + 'mada_check_sheet.png', dpi=110)
print('ok')
