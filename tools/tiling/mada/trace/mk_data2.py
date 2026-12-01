import json, sys
F = json.load(open('fitq.json'))
keys = F['keys']; idx = {k: i for i, k in enumerate(keys)}
xyT, xyE = F['xy_traced'], F['xy_eq']
order = sorted(keys, key=lambda k: (round(xyT[idx[k]][0], 1), -xyT[idx[k]][1]))
new = {old: i for i, old in enumerate(order)}
Z = json.load(open('support_z.json')) if len(sys.argv) > 1 else None
groups = {
    'left wall': ((70, 28, 74, 85, 76), 1.80),
    'right lobe north arm (facade)': ((59, 75), 0.92),
    'left lobe north arm': ((82, 83), 0.0), 'left lobe south arm': ((77, 86), 0.0),
    'right lobe south arm': ((80, 84), 0.0), 'right lobe east arm': ((71, 72), 0.0),
    'neck between the lobes': ((36, 38, 88), 0.0),
}
supports = {}
for g, (ks, z) in groups.items():
    if Z: z = Z[g]
    for k in ks: supports[str(new[k])] = {'z': round(z, 3), 'group': g}
closing = [(82, 83), (77, 86), (59, 75), (71, 72), (80, 84), (70, 28), (28, 74), (74, 85), (85, 76), (38, 36), (36, 88)]
out = {
    'description': 'MADA ribbed tile vault, form diagram Gamma traced from the screenshot of figure b (Block et al. 2014). Units m. x to the right, y up as in the image, origin at the wall line (x=0) and the topmost node (y=0).',
    'units': 'm', 'm_per_image_px': F['m_per_px'],
    'nodes': [[round(v, 4) for v in xyE[idx[o]]] for o in order],
    'nodes_traced': [[round(v, 4) for v in xyT[idx[o]]] for o in order],
    'edges': [[new[u], new[v]] for u, v in F['edges']],
    'q_init': [round(q, 5) for q in F['q']],
    'edge_colour_t': [round(t, 3) for t in F['t_colour']],
    'support_closing_edges': [[new[u], new[v]] for u, v in closing],
    'supports': supports,
    'zmax': 2.25,
}
json.dump(out, open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json', 'w'), indent=1)
print('written', len(out['nodes']), len(out['edges']))
