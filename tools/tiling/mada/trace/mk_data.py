"""Write the traced MADA form diagram as a clean JSON data file (metres, plan orientation)."""
import json, numpy as np

D = json.load(open('gamma1.json')); F = json.load(open('fit.json'))
s, R, t = F['s'], np.array(F['R']), np.array(F['t'])
PXM = 131.0                     # plan px per metre in Fig. 6c rendered at 600 dpi (from 1.75 m figures)
X0, Y0 = 20.0, 15.0             # plan px of left wall face (x) and street facade face (y)

def W(p):
    x, y = s * R @ np.array(p) + t
    return [(x - X0) / PXM, -(y - Y0) / PXM]

raw = {int(k): W(v) for k, v in D['nodes'].items()}
# renumber nodes in a stable order (left to right, top to bottom)
order = sorted(raw, key=lambda k: (round(raw[k][0], 1), -raw[k][1]))
new = {old: i for i, old in enumerate(order)}
xy = [raw[o] for o in order]

WALL = (70, 28, 74, 85, 76)          # left party wall, raised
FACADE = (59, 75)                    # street facade wall, raised
FLOOR = (82, 83, 77, 86, 80, 84, 71, 72, 36, 38, 88)
for k in WALL:
    xy[new[k]][0] = 0.0              # snap onto the wall face
Z_WALL, Z_FACADE = 1.80, 0.92

supports = {}
for k in WALL: supports[new[k]] = {'z': Z_WALL, 'group': 'left wall (raised)'}
for k in FACADE: supports[new[k]] = {'z': Z_FACADE, 'group': 'street facade wall (raised)'}
groups = {(82, 83): 'left lobe, north arm', (77, 86): 'left lobe, south arm', (80, 84): 'right lobe, south arm',
          (71, 72): 'right lobe, east arm', (36, 38, 88): 'neck between lobes (leg hidden under the shell, next to the column)'}
for ks, g in groups.items():
    for k in ks: supports[new[k]] = {'z': 0.0, 'group': 'floor: ' + g}

edges = [[new[u], new[v]] for u, v in D['edges']]
closing = [(82, 83), (77, 86), (59, 75), (71, 72), (80, 84), (70, 28), (28, 74), (74, 85), (85, 76), (38, 36), (36, 88)]
closing = [[new[u], new[v]] for u, v in closing]

out = {
    'description': 'MADA ribbed tile vault (Block et al. 2014), form diagram Gamma traced from the published figure and scaled to the as-built plan (Fig. 6c). Units: metres. Origin: inside corner of the left party wall (x=0) and the street facade (y=0); y is negative into the room; z up.',
    'units': 'm',
    'nodes': [[round(a, 4), round(b, 4)] for a, b in xy],
    'edges': edges,
    'support_closing_edges': closing,
    'supports': {str(k): v for k, v in sorted(supports.items())},
    'openings_note': 'Two faces are openings (unloaded): the two 8-sided faces, one in each lobe. They are detected automatically in formfind_mada.py.',
    'zmax_target': 2.25,
    'accuracy': 'Plan positions +-0.1 to 0.25 m against Fig. 6c after a similarity fit; absolute scale +-10% (taken from 1.75 m human figures in Fig. 6).',
}
json.dump(out, open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json', 'w'), indent=1)
print(len(xy), 'nodes', len(edges), 'edges', len(supports), 'supports')
