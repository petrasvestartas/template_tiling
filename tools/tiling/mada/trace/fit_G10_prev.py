"""Facade pair (71, 74) height from the G screenshot: all other supports fixed at the page-25 heights,
facade offset dh added to both (page-25 values 0.90 / 0.87). For each dh: fit the parallel view (6) and the
load factor (1); report the chamfer both ways and the facade line end. Then fit dh free (with and without landmarks)."""
import sys, json, numpy as np
exec(open('fit_G9_prev.py').read().split('best = None')[0].replace("FREEH = len(sys.argv) > 2 and sys.argv[2] == '1'", 'FREEH = False'))
fac = [sup.index(int(dn[i])) for i in (71, 74)]
iF = [k for k, (st, _) in enumerate(LMS) if st == [71, 74]][0]
def build_dh(p, dh):
    zf = zf0.copy(); zf[fac] += dh
    Xyz = X.copy(); Xyz[sup, 2] = zf; Xyz[free, 2] = spsolve(K, np.exp(p[6]) * pz[free] - Kf @ zf)
    R = (Rotation.from_rotvec(p[:3]) * R0).as_matrix()
    return Xyz, np.exp(p[3]) * (Xyz @ R.T)[:, :2] + p[4:6]
def res_dh(p, dh, wlm=1.0):
    Xyz, P2 = build_dh(p, dh)
    a, b = P2[I], P2[J]; S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    r1 = np.minimum(tree.query(S)[0], 8.0); r2 = np.minimum(cKDTree(dense(P2)).query(T)[0], 8.0)
    lm = (np.array([P2[s].mean(0) for s in LMi]) - LMt).ravel()
    return np.concatenate([r1 / np.sqrt(len(r1)), r2 / np.sqrt(len(r2)), wlm * 0.5 * lm / np.sqrt(len(LMS))])
def stats(p, dh):
    Xyz, P2 = build_dh(p, dh)
    a, b = P2[I], P2[J]; S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]).reshape(-1, 2)
    d1 = tree.query(S)[0]; d2 = cKDTree(dense(P2)).query(T)[0]
    lme = np.array([P2[s].mean(0) for s in LMi]) - LMt
    # local: the facade arm edges only (edges touching 71/74 and their neighbours)
    loc = [e for e, (u, v) in enumerate(zip(I, J)) if inv[int(u)] in ARM or inv[int(v)] in ARM]
    Sl = (a[loc][:, None] + samp12[None, :, None] * (b[loc] - a[loc])[:, None]).reshape(-1, 2)
    return d1.mean(), d2.mean(), lme[iF], tree.query(Sl)[0].mean(), Xyz[free, 2].max()
# the arm: 71, 74 and the nodes one and two steps in
adj = {}
for u, v in D['edges']: adj.setdefault(u, set()).add(v); adj.setdefault(v, set()).add(u)
ARM = {71, 74}
for _ in range(2): ARM |= set().union(*[adj[i] for i in ARM])
F9 = json.load(open('fitG9_area.json')); pstart = np.array(F9['p'])
pz = loads(build_dh(pstart, 0.0)[0])
def fit(dh, p0, wlm=1.0):
    global pz
    for it in range(2):
        rr = least_squares(lambda p: res_dh(p, dh, wlm), p0, x_scale='jac', diff_step=1e-4, max_nfev=200)
        p0 = rr.x; pz = loads(build_dh(p0, dh)[0])
    return rr.x, float(rr.cost)
print('arm nodes', sorted(ARM))
rows = []; p0 = pstart.copy()
for dh in np.arange(-0.10, 0.401, 0.05):
    p0, c = fit(dh, p0)
    d1, d2, le, dloc, crown = stats(p0, dh)
    rows.append((dh, c, d1, d2, le, dloc, crown))
    print(f'facade {0.90 + dh:.2f} / {0.87 + dh:.2f} m: cost {c:.4f} | G network->picture {d1:.3f} px, picture->network {d2:.3f} px | '
          f'facade line end off by ({le[0]:+.1f}, {le[1]:+.1f}) px | facade arm edges -> picture {dloc:.2f} px | crown {crown:.3f}')
json.dump({'rows': [list(map(lambda x: x.tolist() if hasattr(x, 'tolist') else x, r)) for r in rows]}, open('fitG10_scan.json', 'w'))
