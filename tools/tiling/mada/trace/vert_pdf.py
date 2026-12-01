"""Vertical equilibrium of our network with the support heights read from page 25; load factor fitted
to the page-25 node heights (least squares), loads updated to the shape (tributary areas, openings unloaded)."""
import sys, json, numpy as np
exec(open('fit_G5.py').read().split('# ---- 1. global camera search')[0])
H = json.load(open('pdf/page25_heights.json'))
zp = np.array(H['z_page25']); zsd = {int(k): v for k, v in H['support_z'].items()}
dn = np.array([k_i[node_v[i]] for i in range(len(D['nodes']))])     # data id -> network index
zp_net = np.zeros(n); zp_net[dn] = zp
zf = np.array([zsd[[i for i in range(len(dn)) if dn[i] == s][0]] for s in sup])
Xyz = X.copy(); Xyz[sup, 2] = zf
pz = loads(Xyz)
for it in range(6):
    a = spsolve(K, pz[free]); c = spsolve(K, -Kf @ zf)
    w = float(a @ (zp_net[free] - c) / (a @ a))
    Xyz[free, 2] = w * a + c; pz = loads(Xyz)
dz = Xyz[free, 2] - zp_net[free]
print('our network (q of horizontal equilibrium, page-25 support heights, load factor fitted):')
print('  vs page-25 node heights: rms %.3f m, mean %.3f, max |dz| %.3f m | crown ours %.3f vs page 25 %.3f m' % (np.sqrt((dz ** 2).mean()), dz.mean(), np.abs(dz).max(), Xyz[free, 2].max(), zp_net[free].max()))
inv = {int(v): i for i, v in enumerate(dn)}
o = np.argsort(-np.abs(dz))[:12]
print('  largest differences (data id: ours - page 25):', [(inv[free[i]], round(float(dz[i]), 3)) for i in o])
np.save('vert_pdf_Xyz.npy', Xyz); json.dump({'w': w, 'zmax': float(Xyz[free, 2].max())}, open('vert_pdf.json', 'w'))
