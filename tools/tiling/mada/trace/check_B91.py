"""Is the page-25 network (plan + z rebuilt from the vectors) in vertical equilibrium with its own force diagram?"""
import sys, json, numpy as np
SP = '/tmp/claude-0/-home-claude/73abb44f-3601-5e6b-94dc-d22d41084e6e/scratchpad/'
sys.path.insert(0, SP)
exec(open(SP + 'pdf/recon_exact2.py').read().split('def spread')[0])
exec(open(SP + 'fit_G5.py').read().split('# ---- 1. global camera search')[0].replace("P_ = '/mnt", "P__ = '/mnt").replace('P_ +', "'/mnt/project-files/mada_form_diagram/' +"))
B = json.load(open(SP + 'pdf/page25_exact2.json')); PB = np.array(B['plan']); zB = np.array(B['z']); par = B['force_layer_view']
af, bf, dl = np.radians(par[0]), np.radians(par[1]), np.radians(par[2])
Mf = np.array([[np.cos(af), np.sin(af)], [-np.sin(bf) * np.sin(af), np.sin(bf) * np.cos(af)]])
F = G @ np.linalg.inv(Mf).T
dn = np.array([k_i[node_v[i]] for i in range(nN)]); inv = {int(v): i for i, v in enumerate(dn)}
XB = np.zeros((n, 3)); XB[dn, :2] = PB; XB[dn, 2] = zB
# q of every network edge from the page-25 force diagram (edge 9-16: absent -> q = 0)
qB = np.zeros(len(E)); netidx = {frozenset((int(a_), int(b_))): k for k, (a_, b_) in enumerate(zip(I, J))}
for (i, j), f in zip(edges, F):
    k = netidx[frozenset((int(dn[i]), int(dn[j])))]; qB[k] = np.linalg.norm(f) / np.linalg.norm(PB[j] - PB[i])
sup = sorted(sup + [int(dn[91])]); free = [i for i in range(n) if i not in set(sup)]; Ci, Cf = C[:, free], C[:, sup]
CB = C; KB = (Ci.T @ diags(qB) @ Ci).tocsc(); KfB = Ci.T @ diags(qB) @ Cf
zs = XB[sup, 2]
# horizontal equilibrium check of the rebuilt page-25 plan with its own q
Rh = (C.T @ diags(qB) @ C) @ XB[:, :2]
print('horizontal residual at free nodes / typical force: %.4f' % (np.abs(Rh[free]).max() / np.median(qB[qB > 0] * np.linalg.norm(C @ XB[:, :2], axis=1)[qB > 0])))
def fitw(L):
    Xyz = XB.copy(); pz = L(Xyz)
    for it in range(8):
        a_ = spsolve(KB, pz[free]); c_ = spsolve(KB, -KfB @ zs)
        w = float(a_ @ (XB[free, 2] - c_) / (a_ @ a_)); Xyz[free, 2] = w * a_ + c_; pz = L(Xyz)
    return Xyz, w
def mk_area(load_oct):
    f2 = FormDiagram.from_json('/mnt/project-files/mada_form_diagram/mada_thrust_network.json')
    for f in f2.faces():
        vs = f2.face_vertices(f)
        if not f2.face_attribute(f, '_is_loaded') and len(vs) == 8:
            cx = np.mean([f2.vertex_coordinates(v)[0] for v in vs])
            if ('left' if cx < 4.0 else 'right') in load_oct: f2.face_attribute(f, '_is_loaded', True)
    u2 = LoadUpdater(f2, np.zeros((n, 3)), thickness=thick, density=1.0)
    def L(Xyz):
        p = np.zeros((n, 3)); u2(p, Xyz); return p[:, 2]
    return L
def rib(Xyz):
    L3 = np.linalg.norm(Xyz[J] - Xyz[I], axis=1) * (qB > 0); p = np.zeros(n)
    np.add.at(p, I, -0.5 * L3); np.add.at(p, J, -0.5 * L3); return p
for name, L in [('area, octagons open', mk_area(())), ('area, octagons loaded', mk_area(('left', 'right'))),
                ('area, left loaded', mk_area(('left',))), ('area, right loaded', mk_area(('right',))), ('rib self-weight', rib)]:
    Xyz, w = fitw(L); dz = Xyz[free, 2] - XB[free, 2]
    o = np.argsort(-np.abs(dz))[:6]
    print('%-22s z vs page 25: rms %.3f m, max %.3f m | worst %s' % (name, np.sqrt((dz ** 2).mean()), np.abs(dz).max(), [(inv[free[i]], round(float(dz[i]), 3)) for i in o]))
