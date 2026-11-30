import sys, json, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'pdf')
import model3 as M
from pdfnet import NP, NE, FP, FE
from scipy.optimize import least_squares
D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
XY = np.array(D['nodes'])
ids = {int(k): v for k, v in json.load(open('ids_trace_to_data.json')).items()}; d2t = {v: k for k, v in ids.items()}
fmap = {int(k): v for k, v in json.load(open('pdf/fmap_ours_to_pdf.json')).items()}
e916 = M.E_ids.index(tuple(sorted((d2t[9], d2t[16])))); fa0, fb0 = M.EF[e916]
vmap = lambda f: fa0 if f == fb0 else f
FV = FP.copy(); FV[:, 1] = -FV[:, 1]
E2, G = [], []
for e, (tu, tv) in enumerate(M.E_ids):
    if e == e916: continue
    i, j = ids[tu], ids[tv]; pa, pb = fmap[vmap(M.EF[e][0])], fmap[vmap(M.EF[e][1])]
    E2.append((i, j)); G.append(FV[pb] - FV[pa])
E2 = np.array(E2); G = np.array(G); d = XY[E2[:, 1]] - XY[E2[:, 0]]
dn = d / np.linalg.norm(d, axis=1)[:, None]
a, b = np.radians(30), np.radians(30)
Mv = np.array([[np.cos(a), np.sin(a)], [-np.sin(b) * np.sin(a), np.sin(b) * np.cos(a)]])
def angles(K):
    f = G @ K.T; fn = f / np.linalg.norm(f, axis=1)[:, None]
    return np.degrees(np.arctan2(dn[:, 0] * fn[:, 1] - dn[:, 1] * fn[:, 0], np.sum(dn * fn, 1)))
ang = angles(np.linalg.inv(Mv)) % 180
print('signed angle force edge vs form edge with the 30/30 un-projection: median %.2f, IQR %.2f..%.2f' % (np.median(ang), *np.percentile(ang, [25, 75])))
# free linear map K = [[1, k1], [k2, k3]] (scale irrelevant): make K g perpendicular to d
def res(k):
    K = np.array([[1.0, k[0]], [k[1], k[2]]]); f = G @ K.T
    return np.sum(f * dn, 1) / np.linalg.norm(f, axis=1)
r = least_squares(res, np.r_[np.linalg.inv(Mv)[0, 1] / np.linalg.inv(Mv)[0, 0], np.linalg.inv(Mv)[1, 0] / np.linalg.inv(Mv)[0, 0], np.linalg.inv(Mv)[1, 1] / np.linalg.inv(Mv)[0, 0]])
K = np.array([[1.0, r.x[0]], [r.x[1], r.x[2]]])
ang2 = angles(K) % 180
print('best free linear un-projection: residual angle rms %.2f deg, median angle %.2f' % (np.degrees(np.sqrt(np.mean(np.arcsin(np.clip(res(r.x), -1, 1)) ** 2))), np.median(ang2)))
Kp = np.linalg.inv(K); Kp = Kp / np.linalg.norm(Kp[0])
U, S, Vt = np.linalg.svd(np.linalg.inv(K)); print('implied projection singular value ratio %.4f -> elevation %.2f deg' % (S[1] / S[0], np.degrees(np.arcsin(S[1] / S[0]))))
base = np.degrees(np.sqrt(np.mean(np.arcsin(np.clip(res(np.r_[np.linalg.inv(Mv)[0, 1] / np.linalg.inv(Mv)[0, 0], np.linalg.inv(Mv)[1, 0] / np.linalg.inv(Mv)[0, 0], np.linalg.inv(Mv)[1, 1] / np.linalg.inv(Mv)[0, 0]]), -1, 1)) ** 2)))
print('30/30 un-projection: perpendicularity misfit rms %.2f deg' % base)
