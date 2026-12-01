"""Exact 3D thrust network of FABRICATE Fig. 2b (page 25) from its vector lines.
View fixed by the building in the same drawing: azimuth 30, elevation 30 (parallel projection).
1. force diagram (horizontal plane) un-projected -> force vectors in plan
2. plan of the network: page u of every node + every form edge perpendicular to its force-diagram edge
3. z of every node from page v"""
import sys, json, numpy as np
sys.path.insert(0, '/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad')
sys.path.insert(0, '/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/pdf')
import model3 as M
from pdfnet import NP, NE, FP, FE
SP = '/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/'
a, b = np.radians(30.0), np.radians(30.0)
Mv = np.array([[np.cos(a), np.sin(a)], [-np.sin(b) * np.sin(a), np.sin(b) * np.cos(a)]])   # plan -> page (u, v_up), per unit scale
D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
XY = np.array(D['nodes']); nN = len(XY)
ids = {int(k): v for k, v in json.load(open(SP + 'ids_trace_to_data.json')).items()}; d2t = {v: k for k, v in ids.items()}
nmap = {int(k): v for k, v in json.load(open(SP + 'pdf/map_ours_to_pdf.json')).items()}
fmap = {int(k): v for k, v in json.load(open(SP + 'pdf/fmap_ours_to_pdf.json')).items()}
e916 = M.E_ids.index(tuple(sorted((d2t[9], d2t[16])))); fa0, fb0 = M.EF[e916]
vmap = lambda f: fa0 if f == fb0 else f
UV = NP.copy(); UV[:, 1] = -UV[:, 1]; FV = FP.copy(); FV[:, 1] = -FV[:, 1]
Minv = np.linalg.inv(Mv)
# form edges (data ids), their force vectors in plan (arbitrary scale)
edges, fvec = [], []
for e, (tu, tv) in enumerate(M.E_ids):
    if e == e916: continue
    i, j = ids[tu], ids[tv]
    pa, pb = fmap[vmap(M.EF[e][0])], fmap[vmap(M.EF[e][1])]
    edges.append((i, j)); fvec.append(Minv @ (FV[pb] - FV[pa]))
edges = np.array(edges); fvec = np.array(fvec)
# check against our plan: angle between our form edges and the force vectors
d_our = XY[edges[:, 1]] - XY[edges[:, 0]]
cosang = np.abs(np.sum(d_our * fvec, 1)) / np.linalg.norm(d_our, axis=1) / np.maximum(np.linalg.norm(fvec, axis=1), 1e-12)
ang = np.degrees(np.arccos(np.clip(cosang, 0, 1)))
print('angle between our form edges and the page-25 force edges: median %.2f deg (90 = perpendicular), 5%% %.2f, 95%% %.2f' % (np.median(ang), *np.percentile(ang, [5, 95])))
flen = np.linalg.norm(fvec, axis=1)
print('force lengths: min %.4f median %.4f (zero-ish: %d)' % (flen.min(), np.median(flen), (flen < 1e-3 * np.median(flen)).sum()))
# scale + offset of the network layer from our plan (u only)
A = np.c_[XY @ Mv[0], np.ones(nN)]
(s, tu), *_ = np.linalg.lstsq(A, UV[[nmap[i] for i in range(nN)], 0], rcond=None)
print('network layer scale %.4f pt per m (from our plan)' % s)
# linear least squares for the page-25 plan
rows, rhs, w = [], [], []
def add(coef, val, wt):
    rows.append(coef); rhs.append(val); w.append(wt)
for i in range(nN):                          # u
    c = np.zeros(2 * nN); c[2 * i:2 * i + 2] = s * Mv[0]; add(c, UV[nmap[i], 0] - tu, 1.0 / s)
for (i, j), f in zip(edges, fvec):           # form edge perpendicular to its force edge: f . (Pj - Pi) = 0
    if np.linalg.norm(f) < 1e-9: continue
    nrm = f / np.linalg.norm(f)
    c = np.zeros(2 * nN); c[2 * j:2 * j + 2] = nrm; c[2 * i:2 * i + 2] = -nrm; add(c, 0.0, 1.0)
dh = np.array([-np.sin(a), np.cos(a)])        # gauge: mean depth equal to our plan's
c = np.zeros(2 * nN); c[0::2] = dh[0] / nN; c[1::2] = dh[1] / nN; add(c, float(np.mean(XY @ dh)), 1.0)
Am = np.array(rows) * np.array(w)[:, None]; bm = np.array(rhs) * np.array(w)
sol, *_ = np.linalg.lstsq(Am, bm, rcond=None); P = sol.reshape(-1, 2)
r = Am @ sol - bm
print('fit residuals: u rms %.4f m, edge directions rms %.4f m' % (np.sqrt((r[:nN] ** 2).mean()), np.sqrt((r[nN:-1] ** 2).mean())))
dP = np.linalg.norm(P - XY, axis=1)
print('page-25 plan vs our plan: mean %.3f m, max %.3f m (node %d)' % (dP.mean(), dP.max(), int(np.argmax(dP))))
z = (UV[[nmap[i] for i in range(nN)], 1] - s * (P @ Mv[1])) / (s * np.cos(b))
sup = sorted(int(i) for i in D['supports'])
z = z - np.median(z[[43, 46, 77, 79, 99, 100, 53, 54, 55]])
groups = {}
for i in sup: groups.setdefault(D['supports'][str(i)]['group'], []).append(i)
for g, ii in groups.items(): print('  %-32s' % g, ' '.join('%d: %.3f' % (i, z[i]) for i in ii))
print('  crown %.3f m' % np.delete(z, sup).max())
json.dump({'plan': P.tolist(), 'z': z.tolist(), 'scale_pt_per_m': s, 'edges': edges.tolist(), 'force_vectors_plan': fvec.tolist()}, open(SP + 'pdf/page25_network3d.json', 'w'))
