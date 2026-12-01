"""G fit for several load models, all starting from the camera/heights of the first fit (fit_G4).
Loads: 'area' = compas_tna tributary areas with both octagons unloaded (current),
       'area_all' = every face loaded, 'area_leftload' = left octagon loaded,
       'rib' = self-weight of the ribs only (half of every incident edge length per node)."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src')
exec(open('fit_G5.py').read().split('# ---- 1. global camera search')[0])
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'area'
if MODEL in ('area_all', 'area_leftload'):
    from compas_tna.diagrams import FormDiagram as FD
    f2 = FormDiagram.from_json(P_ + 'mada_thrust_network.json')
    for f in f2.faces():
        if not f2.face_attribute(f, '_is_loaded'):
            vs = f2.face_vertices(f)
            if len(vs) == 8:
                cx = np.mean([f2.vertex_coordinates(v)[0] for v in vs])
                if MODEL == 'area_all' or cx < 4.0: f2.face_attribute(f, '_is_loaded', True)
    upd = LoadUpdater(f2, np.zeros((n, 3)), thickness=thick, density=1.0)
    def loads(Xyz):
        p = np.zeros((n, 3)); upd(p, Xyz); return p[:, 2]
elif MODEL == 'rib':
    def loads(Xyz):
        L3 = np.linalg.norm(Xyz[J] - Xyz[I], axis=1); p = np.zeros(n)
        np.add.at(p, I, -0.5 * L3); np.add.at(p, J, -0.5 * L3); return p
W_LM = 2.0
def build(p):
    rv, ls, tx, ty, lw = p[:3], p[3], p[4], p[5], p[6]
    zg = np.r_[0.0, p[7:]]
    Xyz = network(zg, np.exp(lw), pz); return Xyz, project(Xyz, rv, ls, tx, ty)
def res(p):
    Xyz, P2 = build(p); S = sample(P2)
    r1 = np.minimum(tree.query(S)[0], 8); r2 = np.minimum(cKDTree(S).query(T)[0], 8)
    lm = (np.array([P2[groups[g]].mean(0) for g in LMg]) - LMt).ravel()
    return np.r_[r1 / np.sqrt(len(r1)), r2 / np.sqrt(len(r2)), W_LM * lm / np.sqrt(lm.size)]
pz = loads(X)
p_old = json.load(open('support_z4.json'))['p'] if False else None
G4 = json.load(open('fitG4_start.json'))
gn4 = G4['gnames']; z4 = dict(zip(gn4, G4['p'][7:]))
zg_start = np.array([z4[g] for g in gnames]); zg_start = zg_start - zg_start[0]
# scale the load factor so that the crown matches the first fit
p0 = np.r_[G4['p'][:6], G4['p'][6], zg_start[1:]]
lw_best = None
for lw in np.linspace(-2.0, 2.0, 41):
    p0[6] = lw
    Xyz, P2 = build(p0); c = chamfer(P2)
    if lw_best is None or c < lw_best[0]: lw_best = (c, lw)
p0[6] = lw_best[1]
best = None
for it in range(4):
    rr = least_squares(res, p0, max_nfev=300, diff_step=1e-4)
    Xyz, _ = build(rr.x); pz = loads(Xyz); p0 = rr.x
Xyz, P2 = build(rr.x); S = sample(P2)
lme = np.linalg.norm(np.array([P2[groups[g]].mean(0) for g in LMg]) - LMt, axis=1)
d1 = tree.query(S)[0]; d2 = cKDTree(S).query(T)[0]
print('%-14s G vs your picture: mine->paper %.2f px (p95 %.2f), paper->mine %.2f px (p95 %.2f) | landmarks %s' % (MODEL, d1.mean(), np.percentile(d1, 95), d2.mean(), np.percentile(d2, 95), np.round(lme, 1)))
zg = np.r_[0.0, rr.x[7:]]; zmin = zg.min()
print('   heights:', {g.split(' (')[0]: round(float(z - zmin), 2) for g, z in zip(gnames, zg)}, 'crown %.2f' % (Xyz[free, 2].max() - zmin),
      '| view', np.round(Rotation.from_rotvec(rr.x[:3]).as_euler('zxz', degrees=True), 1))
json.dump({'groups': {g: float(z - zmin) for g, z in zip(gnames, zg)}, 'zmax': float(Xyz[free, 2].max() - zmin), 'p': rr.x.tolist(), 'model': MODEL}, open(f'fitG6_{MODEL}.json', 'w'))
np.save(f'fitG6_{MODEL}_P2.npy', P2)
