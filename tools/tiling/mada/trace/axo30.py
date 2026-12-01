"""Heights read from the vector thrust network of FABRICATE Fig. 2b (page 25).
The building in the same drawing fixes the parallel view exactly: azimuth 30 deg, elevation 30 deg
(its two horizontal edge families have page slopes -0.2887 and 0.8658, verticals stay vertical).
page u = s (cos a X + sin a Y) + tu ;  page v(up) = s (sin b (-sin a X + cos a Y) + cos b z) + tv"""
import sys, json, numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, '/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/pdf')
from pdfnet import NP, NE
A_, B_ = np.radians(30.0), np.radians(30.0)
D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
XY = np.array(D['nodes'])
mp = {int(k): v for k, v in json.load(open('/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/pdf/map_ours_to_pdf.json')).items()}
UV = NP[[mp[i] for i in range(len(XY))]].copy(); UV[:, 1] = -UV[:, 1]
def plan(th):                               # our plan, turned by th about the origin
    c, s_ = np.cos(th), np.sin(th); return XY @ np.array([[c, s_], [-s_, c]])
def ures(p, idx):
    s, th, tu = p; P = plan(th)
    return s * (np.cos(A_) * P[idx, 0] + np.sin(A_) * P[idx, 1]) + tu - UV[idx, 0]
def heights(p, tv=0.0):
    s, th, tu = p; P = plan(th)
    return (UV[:, 1] - tv - s * np.sin(B_) * (-np.sin(A_) * P[:, 0] + np.cos(A_) * P[:, 1])) / (s * np.cos(B_))
if __name__ == '__main__':
    sup = sorted(int(i) for i in D['supports'])
    for name, idx in [('all nodes', np.arange(len(XY))), ('supports only', np.array(sup))]:
        r = least_squares(ures, [19.6, 0.0, 427.0], args=(idx,))
        rr = ures(r.x, np.arange(len(XY)))
        print(f'{name}: scale {r.x[0]:.3f} pt/m, our plan turned {np.degrees(r.x[1]):.2f} deg | u misfit all nodes rms {np.sqrt((rr**2).mean()):.2f} pt, supports rms {np.sqrt((rr[sup]**2).mean()):.2f} pt')
        z = heights(r.x); z = z - z[sup].min()
        groups = {}
        for i in sup: groups.setdefault(D['supports'][str(i)]['group'], []).append(i)
        for g, ii in groups.items():
            print('   %-32s' % g, ' '.join('%d: %.2f' % (i, z[i]) for i in ii))
        print('   crown (highest free node) %.2f m' % np.delete(z, sup).max())
        json.dump({'p': r.x.tolist(), 'z': z.tolist()}, open(f'/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/pdf/axo30_{name.split()[0]}.json', 'w'))
