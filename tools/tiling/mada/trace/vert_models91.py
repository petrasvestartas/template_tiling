"""Which load model reproduces the page-25 node heights with our q and the page-25 support heights?"""
import sys, json, numpy as np
exec(open('fit_G5.py').read().split('# ---- 1. global camera search')[0])
H = json.load(open('pdf/page25_heights.json'))
zp = np.array(H['z_page25']); zsd = {int(k): v for k, v in H['support_z'].items()}
dn = np.array([k_i[node_v[i]] for i in range(len(D['nodes']))]); inv = {int(v): i for i, v in enumerate(dn)}
zp_net = np.zeros(n); zp_net[dn] = zp
sup = sorted(sup + [int(dn[91])]); free = [i for i in range(n) if i not in set(sup)]; Ci, Cf = C[:, free], C[:, sup]; K = (Ci.T @ diags(q) @ Ci).tocsc(); Kf = Ci.T @ diags(q) @ Cf
zf = np.array([zsd[inv[s]] for s in sup])
def mk_area(load_oct):
    f2 = FormDiagram.from_json(P_ + 'mada_thrust_network.json')
    for f in f2.faces():
        vs = f2.face_vertices(f)
        if not f2.face_attribute(f, '_is_loaded') and len(vs) == 8:
            cx = np.mean([f2.vertex_coordinates(v)[0] for v in vs])
            side = 'left' if cx < 4.0 else 'right'
            if side in load_oct: f2.face_attribute(f, '_is_loaded', True)
    u2 = LoadUpdater(f2, np.zeros((n, 3)), thickness=thick, density=1.0)
    def L(Xyz):
        p = np.zeros((n, 3)); u2(p, Xyz); return p[:, 2]
    return L
def rib(Xyz):
    L3 = np.linalg.norm(Xyz[J] - Xyz[I], axis=1); p = np.zeros(n)
    np.add.at(p, I, -0.5 * L3); np.add.at(p, J, -0.5 * L3); return p
def plan_area_loads(base):
    def L(Xyz):
        X2 = Xyz.copy(); X2[:, 2] = 0.0; return base(X2)
    return L
models = {'area, both octagons open': mk_area(()), 'area, both octagons loaded': mk_area(('left', 'right')),
          'area, left octagon loaded': mk_area(('left',)), 'area, right octagon loaded': mk_area(('right',)),
          'rib self-weight': rib, 'plan area, both open': plan_area_loads(mk_area(()))}
out = {}
for name, L in models.items():
    Xyz = X.copy(); Xyz[sup, 2] = zf; pz = L(Xyz)
    for it in range(8):
        a = spsolve(K, pz[free]); c = spsolve(K, -Kf @ zf)
        w = float(a @ (zp_net[free] - c) / (a @ a)); Xyz[free, 2] = w * a + c; pz = L(Xyz)
    dz = Xyz[free, 2] - zp_net[free]
    o = np.argsort(-np.abs(dz))[:6]
    print('%-28s rms %.3f m, max %.3f | crown %.2f (page 25: %.2f) | worst %s' % (name, np.sqrt((dz ** 2).mean()), np.abs(dz).max(), Xyz[free, 2].max(), zp_net[free].max(), [(inv[free[i]], round(float(dz[i]), 2)) for i in o]))
    out[name] = Xyz
np.save('vert_models91_area_open.npy', out['area, both octagons open'])
