"""DXF of the result: plan (form diagram Gamma), supports with heights, the 3D thrust network and the force diagram."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
import ezdxf
from compas_tna.diagrams import FormDiagram, ForceDiagram
P = '/mnt/project-files/mada_form_diagram/'
D = json.load(open(P + 'mada_form_diagram.json'))
form = FormDiagram.from_json(P + 'mada_thrust_network.json'); force = ForceDiagram.from_json(P + 'mada_force_diagram.json')
vk = list(form.vertices()); vxy = np.array([form.vertex_coordinates(v)[:2] for v in vk])
node_v = [vk[int(np.argmin(np.linalg.norm(vxy - np.array(p), axis=1)))] for p in D['nodes']]
XYZ = np.array([form.vertex_coordinates(v) for v in node_v])               # data node order
xy = XYZ[:, :2]; tr = np.array(D['nodes_traced'])
doc = ezdxf.new(units=6); msp = doc.modelspace()
for name, col in [('FORM_EDGES', 7), ('SUPPORT_CLOSING', 8), ('SUPPORTS', 1), ('LABELS', 5), ('TRACED_RAW', 9),
                  ('THRUST_NETWORK_3D', 4), ('FORCE_DIAGRAM', 3), ('TITLES', 7)]:
    doc.layers.add(name, color=col)
for u, v in D['edges']:
    msp.add_line(tuple(xy[u]), tuple(xy[v]), dxfattribs={'layer': 'FORM_EDGES'})
    msp.add_line(tuple(tr[u]), tuple(tr[v]), dxfattribs={'layer': 'TRACED_RAW'})
    msp.add_line(tuple(XYZ[u]), tuple(XYZ[v]), dxfattribs={'layer': 'THRUST_NETWORK_3D'})
for u, v in D['support_closing_edges']:
    msp.add_line(tuple(xy[u]), tuple(xy[v]), dxfattribs={'layer': 'SUPPORT_CLOSING'})
for i, (x, y) in enumerate(xy):
    msp.add_text(str(i), height=0.06, dxfattribs={'layer': 'LABELS'}).set_placement((x + 0.03, y + 0.03))
for i, s in D['supports'].items():
    x, y = xy[int(i)]
    msp.add_circle((x, y), 0.05, dxfattribs={'layer': 'SUPPORTS'})
    msp.add_circle(tuple(XYZ[int(i)]), 0.05, dxfattribs={'layer': 'SUPPORTS'})
    msp.add_text(f"{i}: z={s['z']:.2f}", height=0.07, dxfattribs={'layer': 'SUPPORTS'}).set_placement((x + 0.06, y - 0.12))
fk = list(force.vertices()); fxy = np.array([force.vertex_coordinates(f)[:2] for f in fk]); fi = {f: r for r, f in enumerate(fk)}
sc = np.ptp(xy[:, 1]) / np.ptp(fxy[:, 1])
fp = (fxy - fxy.min(0)) * sc + [xy[:, 0].max() + 1.5, xy[:, 1].min()]
for a, b in force.edges():
    msp.add_line(tuple(fp[fi[a]]), tuple(fp[fi[b]]), dxfattribs={'layer': 'FORCE_DIAGRAM'})
top = xy[:, 1].max() + 0.4
msp.add_text('Gamma: form diagram in plan (m); THRUST_NETWORK_3D: the same network with z (m)', height=0.12,
             dxfattribs={'layer': 'TITLES'}).set_placement((xy[:, 0].min(), top))
msp.add_text(f'Gamma*: force diagram (compas_tna, drawn x{sc:.4g} to fit next to Gamma)', height=0.12,
             dxfattribs={'layer': 'TITLES'}).set_placement((fp[:, 0].min(), top))
doc.saveas(P + 'mada_form_diagram.dxf')
d2 = ezdxf.readfile(P + 'mada_form_diagram.dxf')
from collections import Counter
print(Counter((e.dxftype(), e.dxf.layer) for e in d2.modelspace()))
print('z range of 3D network: %.3f .. %.3f' % (XYZ[:, 2].min(), XYZ[:, 2].max()))
