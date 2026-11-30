"""Write mada_form_diagram.json for the corrected Gamma (new trace + reciprocal fit)."""
import json, sys, numpy as np
from model3 import *
OUT = '/mnt/project-files/mada_form_diagram/mada_form_diagram.json'
X = np.load('fit4_final_X.npy'); q = np.load('fit4_final_q.npy')
Ppub = np.array(json.load(open('fstar_pub.json'))['Pt'])
EFa = np.array([a for a, b in EF]); EFb = np.array([b for a, b in EF])
f_pub = np.linalg.norm(Ppub[EFb] - Ppub[EFa], axis=1)
L_tr = np.linalg.norm(C @ XYtr, axis=1)
Z = json.load(open('support_z4.json')) if len(sys.argv) > 1 else None
order = sorted(keys, key=lambda k: (round(float(Npx[k][0]), 2), round(float(Npx[k][1]), 2)))
new = {k: i for i, k in enumerate(order)}
json.dump({str(k): v for k, v in new.items()}, open('ids_trace_to_data.json', 'w'))
Z0 = {'left wall': 1.71, 'left lobe north arm': 0.65, 'left lobe south arm': 0.0, 'neck between the lobes': 0.73,
      'right lobe north arm (facade)': 2.27, 'right lobe east arm': 1.07, 'right lobe south arm': 0.25}
zmax = 2.46
if Z: Z0 = Z['groups']; zmax = Z['zmax']
supports = {}
for g, ks in GROUPS.items():
    for k in ks: supports[str(new[k])] = {'z': round(float(Z0[g]), 3), 'group': g}
Hpub = q * np.linalg.norm(C @ X, axis=1)
scale_h = np.median(Hpub) / np.median(f_pub)          # force-diagram px -> same units as q*L
out = {
    'description': ('MADA ribbed tile vault (Block et al. 2014, figure b). Form diagram Gamma traced from the screenshot, '
                    'every edge a straight drawn line (fit residual < 0.2 px). Units m; x to the right, y up as in the '
                    'image; x = 0 on the wall line, y = 0 at the topmost node.'),
    'units': 'm', 'm_per_image_px': MPX,
    'image_frame': 'nodes_image_px are pixel centres in the screenshot, relative to its pixel (1330, 20)',
    'nodes': [[round(float(v), 5) for v in X[ki[k]]] for k in order],
    'nodes_traced': [[round(float(v), 5) for v in XYtr[ki[k]]] for k in order],
    'nodes_image_px': [[round(float(v), 3) for v in Npx[k]] for k in order],
    'edges': [[new[u], new[v]] for u, v in E_ids],
    'support_closing_edges': [[new[u], new[v]] for u, v in CLOSING],
    'openings': [[new[k] for k in f] for f in OPEN_FACES],
    'supports': supports,
    'q': [round(float(v), 6) for v in q],
    'lmin': [round(float(0.8 * l), 5) for l in L_tr],
    'hmin': [round(float(0.5 * f * scale_h), 6) for f in f_pub],
    'edge_colour_t': [None if np.isnan(t) else round(float(t), 3) for t in TCOL],
    'zmax': zmax,
    'notes': {
        'q': 'force densities of the reciprocal pair (relative; vertical_from_zmax sets the absolute scale)',
        'lmin': 'per edge: 80 % of the traced length, so no form edge (no boundary strip) can collapse in horizontal equilibrium',
        'hmin': 'per edge: 50 % of the horizontal force read from the published Gamma*, in the same units as q * length',
        'openings': 'the two unloaded octagonal faces (one per lobe)',
        'support_closing_edges': 'lines between neighbouring supports; compas_tna update_boundaries turns them into _is_edge=False',
    },
}
json.dump(out, open(OUT, 'w'), indent=1)
print('written', len(out['nodes']), 'nodes', len(out['edges']), 'edges', len(supports), 'supports to', OUT)
