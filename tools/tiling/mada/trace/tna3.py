"""TNA with compas_tna on the corrected Gamma, starting from BOTH published diagrams:
form = traced Gamma, force = traced Gamma*. Horizontal equilibrium (horizontal_nodal) makes them
reciprocal, with lmin on every form edge and hmin on every force so that nothing can collapse."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
from compas_tna.diagrams import FormDiagram, ForceDiagram
from compas_tna.equilibrium import horizontal_nodal
from model3 import *
ALPHA = float(sys.argv[1]) if len(sys.argv) > 1 else 50
LMIN_F, HMIN_F = 0.8, 0.5
# ---- form diagram from the traced lines (+ the closing lines between neighbouring supports)
P3 = lambda k: [float(XYtr[ki[k]][0]), float(XYtr[ki[k]][1]), 0.0]
form = FormDiagram.from_lines([[P3(u), P3(v)] for u, v in E_ids + CLOSING])
ckey = {tuple(np.round(form.vertex_coordinates(v)[:2], 6)): v for v in form.vertices()}
V = {k: ckey[tuple(np.round(XYtr[ki[k]], 6))] for k in keys}          # my node id -> compas key
Vi = {v: k for k, v in V.items()}
for k in SUP_IDS: form.vertex_attribute(V[k], 'is_support', True)
openings = [set(f) for f in OPEN_FACES]
for f in list(form.faces()):
    if {Vi[v] for v in form.face_vertices(f)} in openings: form.face_attribute(f, '_is_loaded', False)
form.update_boundaries()
force = ForceDiagram.from_formdiagram(form)
# ---- published Gamma* -> force diagram vertices (force vertex key = form face key)
Ppub = np.array(json.load(open('fstar_pub.json'))['Pt'])
fidx = {frozenset(f): i for i, f in enumerate(ALLF)}
F2I = {}
for fk in force.vertices():
    F2I[fk] = fidx[frozenset(Vi[v] for v in form.face_vertices(fk))]
edges = list(form.edges_where(_is_edge=True))
# rotation that makes the published Gamma* parallel to Gamma (compression: same direction)
fe = np.array([Ppub[F2I[form.halfedge[v][u]]] - Ppub[F2I[form.halfedge[u][v]]] for u, v in edges])
ue = np.array([np.subtract(form.vertex_coordinates(v)[:2], form.vertex_coordinates(u)[:2]) for u, v in edges])
phi = np.angle(np.sum((ue[:, 0] + 1j * ue[:, 1]) * np.conj(fe[:, 0] + 1j * fe[:, 1])))
def par(P):   # published picture px -> parallel frame (rotated by phi), scaled to metres per px
    z = (P[..., 0] + 1j * P[..., 1]) * np.exp(1j * phi) * MPX
    return np.stack([z.real, z.imag], -1)
dev0 = np.degrees(np.abs(np.angle((par(fe)[:, 0] + 1j * par(fe)[:, 1]) / (ue[:, 0] + 1j * ue[:, 1]))))
print('published Gamma* vs traced Gamma, before any equilibrium: angle deviation mean %.2f, p95 %.2f, max %.2f deg' % (dev0.mean(), np.percentile(dev0, 95), dev0.max()))
print('the flip check (force edge pointing against its form edge):', int((dev0 > 90).sum()), 'edges')
# compas stores the force diagram turned 90 deg CW from the parallel frame
for fk in force.vertices():
    x, y = par(Ppub[F2I[fk]])
    force.vertex_attributes(fk, ['x', 'y'], [y, -x])
force.attributes['scale'] = 1.0
# ---- bounds: no form edge below 80 % of its traced length, no force below 50 % of its published value
L_tr = {}
for (u, v), uvec, fvec in zip(edges, ue, par(fe)):
    L_tr[(u, v)] = np.linalg.norm(uvec)
    form.edge_attributes((u, v), ['lmin', 'hmin'], [LMIN_F * np.linalg.norm(uvec), HMIN_F * np.linalg.norm(fvec)])
XY0 = {v: np.array(form.vertex_coordinates(v)[:2]) for v in form.vertices()}
FXY0 = {v: np.array(force.vertex_coordinates(v)[:2]) for v in force.vertices()}
for it in range(1, 201):
    horizontal_nodal(form, force, alpha=ALPHA, kmax=200)
    a = np.array(form.edges_attribute('_a', keys=edges))
    if it % 10 == 0 or a.max() < 0.05: print('iteration %3d  max angle deviation %.3f deg' % (it, a.max()))
    if a.max() < 0.05: break
# ---- checks
q = np.array(form.edges_attribute('q', keys=edges))
L = np.array([form.edge_length(e) for e in edges]); H = q * L
dform = np.array([np.linalg.norm(np.array(form.vertex_coordinates(v)[:2]) - XY0[v]) for v in form.vertices()]) / MPX
# the force diagram may float as a whole: compare after removing the mean shift
FX = np.array([force.vertex_coordinates(v)[:2] for v in force.vertices()]); FX0 = np.array([FXY0[v] for v in force.vertices()])
dforce = np.linalg.norm((FX - FX.mean(0)) - (FX0 - FX0.mean(0)), axis=1) / MPX
print('alpha', ALPHA, '| Gamma moved from your picture: mean %.2f max %.2f px | Gamma* moved: mean %.2f max %.2f px' % (dform.mean(), dform.max(), dforce.mean(), dforce.max()))
print('all forces compressive:', bool((q > 0).all()), '| H min/median %.3f' % (H.min() / np.median(H)))
ratio = np.array([form.edge_length(e) / L_tr[e] for e in edges])
print('form edge length / traced length: min %.3f (lmin 0.8) | shortest edge %.3f m = %.2f px' % (ratio.min(), L.min(), L.min() / MPX))
form.to_json(f'tna3_form_{int(ALPHA)}.json'); force.to_json(f'tna3_force_{int(ALPHA)}.json')
json.dump({'V': {str(k): v for k, v in V.items()}, 'F2I': {str(k): v for k, v in F2I.items()}, 'phi': float(phi)}, open('tna3_maps.json', 'w'))
