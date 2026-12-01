import json, numpy as np
from model3 import *
Ppub = np.array(json.load(open('fstar_pub.json'))['Pt']); phi = json.load(open('tna3_maps.json'))['phi']
EFa = np.array([a for a, b in EF]); EFb = np.array([b for a, b in EF])
ue = (C @ XYtr) / MPX                              # form edges in px
fe = Ppub[EFb] - Ppub[EFa]                        # force edges in px (picture)
# in my convention fb - fa = q * rot90ccw(u); the published Gamma* is parallel, so compare fe with u rotated by a global angle
zf = fe[:, 0] + 1j * fe[:, 1]; zu = ue[:, 0] + 1j * ue[:, 1]
rot = np.angle(np.sum(zf * np.conj(zu) * np.abs(zu)))
dev = np.degrees(np.angle(zf / (zu * np.exp(1j * rot))))
Lf, Lu = np.abs(zf), np.abs(zu)
off_form = np.abs(np.sin(np.radians(dev))) * Lu; off_force = np.abs(np.sin(np.radians(dev))) * Lf
print('global angle between published Gamma* and traced Gamma: %.2f deg' % np.degrees(rot))
order = np.argsort(-np.minimum(off_form, off_force * 1.0))
print('edge            dev(deg)  form len px  force len px  offset if form wrong / if force wrong (px)')
for i in order[:16]:
    print('%-14s %7.2f %10.1f %12.1f %10.2f %8.2f' % (E_ids[i], dev[i], Lu[i], Lf[i], off_form[i], off_force[i]))
