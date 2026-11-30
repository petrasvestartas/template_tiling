"""Page-25 network rebuilt exactly: plan from page u + every form edge perpendicular (after a constant turn delta)
to its force-diagram edge (force layer un-projected with azimuth af, elevation bf); z from page v.
The three force-layer parameters are chosen so that the 11 floor supports come out level."""
import sys, json, numpy as np
from scipy.optimize import least_squares, minimize
SP = '/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/'
sys.path.insert(0, SP); sys.path.insert(0, SP + 'pdf')
import model3 as M
from pdfnet import NP, NE, FP, FE
D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
XY = np.array(D['nodes']); nN = len(XY)
ids = {int(k): v for k, v in json.load(open(SP + 'ids_trace_to_data.json')).items()}; d2t = {v: k for k, v in ids.items()}
nmap = {int(k): v for k, v in json.load(open(SP + 'pdf/map_ours_to_pdf.json')).items()}
fmap = {int(k): v for k, v in json.load(open(SP + 'pdf/fmap_ours_to_pdf.json')).items()}
e916 = M.E_ids.index(tuple(sorted((d2t[9], d2t[16])))); fa0, fb0 = M.EF[e916]
vmap = lambda f: fa0 if f == fb0 else f
UV = NP[[nmap[i] for i in range(nN)]].copy(); UV[:, 1] = -UV[:, 1]
FV = FP.copy(); FV[:, 1] = -FV[:, 1]
edges, G = [], []
for e, (tu_, tv_) in enumerate(M.E_ids):
    if e == e916: continue
    edges.append((ids[tu_], ids[tv_])); G.append(FV[fmap[vmap(M.EF[e][1])]] - FV[fmap[vmap(M.EF[e][0])]])
edges = np.array(edges); G = np.array(G)
a = b = np.radians(30.0)
r1 = np.array([np.cos(a), np.sin(a)]); dh = np.array([-np.sin(a), np.cos(a)])
floor = [15, 18, 43, 46, 53, 54, 55, 77, 79, 99, 100]
H = json.load(open(SP + 'pdf/page25_heights.json')); s = H['view']['scale_pt_per_m']; tu = H['view']['tu']
def build(par):
    af, bf, dl = np.radians(par[0]), np.radians(par[1]), np.radians(par[2])
    Mf = np.array([[np.cos(af), np.sin(af)], [-np.sin(bf) * np.sin(af), np.sin(bf) * np.cos(af)]])
    F = G @ np.linalg.inv(Mf).T
    c, s_ = np.cos(dl), np.sin(dl); F = F @ np.array([[c, s_], [-s_, c]])
    rows = []; rhs = []
    for i in range(nN):
        row = np.zeros(2 * nN); row[2 * i:2 * i + 2] = r1; rows.append(row); rhs.append((UV[i, 0] - tu) / s)
    for (i, j), f in zip(edges, F):
        nrm = f / np.linalg.norm(f); row = np.zeros(2 * nN); row[2 * j:2 * j + 2] = nrm; row[2 * i:2 * i + 2] = -nrm
        rows.append(row); rhs.append(0.0)
    row = np.zeros(2 * nN); row[0::2] = dh[0] / nN; row[1::2] = dh[1] / nN; rows.append(row); rhs.append(float(np.mean(XY @ dh)))
    A = np.array(rows); sol, *_ = np.linalg.lstsq(A, np.array(rhs), rcond=None); P = sol.reshape(-1, 2)
    z = (UV[:, 1] - s * np.sin(b) * (P @ dh)) / (s * np.cos(b))
    return P, z - np.mean(z[floor]), A @ sol - np.array(rhs)
def spread(par):
    P, z, r = build(par); return np.std(z[floor])
for par in ([30, 30, 0],):
    P, z, r = build(par); print('force layer 30/30, no turn: floor spread (sd) %.3f m, range %.3f' % (np.std(z[floor]), np.ptp(z[floor])))
best = minimize(spread, [30, 30, 0], method='Nelder-Mead', options={'xatol': 1e-3, 'fatol': 1e-5, 'maxiter': 400})
P, z, r = build(best.x)
print('best force-layer view: azimuth %.2f, elevation %.2f, turn %.2f deg -> floor sd %.3f m, range %.3f m' % (*best.x, np.std(z[floor]), np.ptp(z[floor])))
print('  residuals: u %.4f m rms, directions %.4f m rms | plan vs ours mean %.3f max %.3f m' % (np.sqrt((r[:nN] ** 2).mean()), np.sqrt((r[nN:-1] ** 2).mean()), np.linalg.norm(P - XY, axis=1).mean(), np.linalg.norm(P - XY, axis=1).max()))
sup = sorted(int(i) for i in D['supports'])
print('  supports:', ' '.join('%d:%.2f' % (i, z[i]) for i in sup), '| crown %.2f' % np.delete(z, sup).max())
json.dump({'plan': P.tolist(), 'z': z.tolist(), 'force_layer_view': best.x.tolist()}, open(SP + 'pdf/page25_exact2.json', 'w'))
