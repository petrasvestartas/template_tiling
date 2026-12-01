"""Orthographic camera + free z per node fitted to the vector thrust network of Fig. 2b.
[u, v] = s * R[:2] @ [x, y, z] + t  (plan x, y from our Gamma; z unknown)."""
import sys, json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
sys.path.insert(0, '/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/pdf')
from pdfnet import NP
D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
XY = np.array(D['nodes'])
mp = {int(k): v for k, v in json.load(open('/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/pdf/map_ours_to_pdf.json')).items()}
ids = np.arange(len(XY))
UV = NP[[mp[i] for i in ids]].copy(); UV[:, 1] = -UV[:, 1]      # page points, y up
def model(p, z):
    R = Rotation.from_rotvec(p[:3]).as_matrix()
    X3 = np.c_[XY, z]
    return np.exp(p[3]) * (X3 @ R.T)[:, :2] + p[4:6]
def res(th):
    p, z = th[:6], th[6:]
    return (model(p, z) - UV).ravel()
if __name__ == '__main__':
    best = None
    for az in range(0, 360, 30):
        for el in (-60, -45, -30, 30, 45, 60):
            rv = Rotation.from_euler('zx', [az, el], degrees=True).as_rotvec()
            th0 = np.r_[rv, np.log(19.0), 0, 0, np.zeros(len(XY))]
            th0[4:6] = UV.mean(0) - model(th0[:6], th0[6:]).mean(0)
            r = least_squares(res, th0, max_nfev=300)
            if best is None or r.cost < best.cost: best = r
    p, z = best.x[:6], best.x[6:]
    r = (model(p, z) - UV); d = np.linalg.norm(r, axis=1)
    R = Rotation.from_rotvec(p[:3]).as_matrix()
    print('rms %.4f pt, max %.4f pt, scale %.3f pt/m' % (np.sqrt((d ** 2).mean()), d.max(), np.exp(p[3])))
    print('camera rows (world dirs of page u and v):', np.round(R[0], 4), np.round(R[1], 4), ' view dir', np.round(R[2], 4))
    print('page direction of world z: (%.4f, %.4f)' % tuple(R[:2, 2]))
    worst = np.argsort(-d)[:10]; print('largest misfits (our id, pt):', [(int(i), round(float(d[i]), 3)) for i in worst])
    json.dump({'p': p.tolist(), 'z': z.tolist()}, open('/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/pdf/axo_fit.json', 'w'))
