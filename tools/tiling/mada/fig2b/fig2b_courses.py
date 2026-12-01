"""Course direction per patch in the patch layer of Fig. 2b, relative to the patch's ribs (network B)."""
import sys, json, numpy as np
from matplotlib.path import Path
from scipy.spatial import cKDTree
sys.path.insert(0, '.'); sys.path.insert(0, '../fab'); sys.dont_write_bytecode = True
from fig2b_layers import XYB, ZB, D
import develop_geometry as dg
XY = np.array(D['nodes'], float)
G, cls = dg.classify(D, XY)
polys = dg.patch_polygons(D, G, cls, XYB)
E = np.load(sys.argv[1] if len(sys.argv) > 1 else 'patch_E.npy')
mid = E.mean(1); v = E[:, 1] - E[:, 0]; L = np.linalg.norm(v, axis=1); u = v / L[:, None]
ok = L > 0.03
# continuation test: another segment that starts (or ends) at this segment's end and continues in the same direction
ends = np.vstack([E[:, 0], E[:, 1]]); tree = cKDTree(ends)
def continued(i):
    c = 0
    for p in (E[i, 0], E[i, 1]):
        for j in tree.query_ball_point(p, 0.012):
            jj = j % len(E)
            if jj == i or not ok[jj]: continue
            if abs(u[i] @ u[jj]) > 0.97: c += 1
    return c
cont = np.array([continued(i) if ok[i] else 0 for i in range(len(E))])
res = {}
for f, poly in polys.items():
    path = Path(XYB[poly])
    inside = ok & path.contains_points(mid[:, :2])
    if inside.sum() < 10: continue
    bed = inside & (cont >= 1); head = inside & (cont == 0)
    # bed direction: principal direction of bed segments (sign-free) in plan
    U = u[bed][:, :2]; U = U / np.linalg.norm(U, axis=1)[:, None]
    ang = np.arctan2(U[:, 1], U[:, 0]) % np.pi
    c2, s2 = np.cos(2 * ang).mean(), np.sin(2 * ang).mean(); th = 0.5 * np.arctan2(s2, c2); R = np.hypot(c2, s2)
    dbed = np.array([np.cos(th), np.sin(th)])
    # the patch sides: rib segments V-E-V between corner anchors -> direction per side (corner to corner)
    corners = [n for n in poly if cls[n] in 'VS']
    sides = []
    for p_, q_ in zip(corners, corners[1:] + corners[:1]):
        dv = XYB[q_] - XYB[p_]; sides.append((p_, q_, np.linalg.norm(dv), np.degrees(np.arccos(min(1, abs(dv @ dbed) / np.linalg.norm(dv))))))
    res[f] = dict(n_bed=int(bed.sum()), n_head=int(head.sum()), coherence=float(R), bed_dir=dbed.tolist(), sides=sides,
                  head_len=float(np.median(L[head])), bed_len=float(np.median(L[bed])))
    print(f'patch F{f:3d}: {inside.sum():4d} segs ({bed.sum()} bed, {head.sum()} head), coherence {R:.2f}, '
          f'head {1000 * np.median(L[head]):.0f} mm, bed pieces {1000 * np.median(L[bed]):.0f} mm | sides (len m, angle to courses deg): '
          + ', '.join(f'{p_}-{q_} {l_:.2f} {an:.0f}' for p_, q_, l_, an in sides))
json.dump(res, open(sys.argv[1].replace('_E.npy', '_courses.json') if len(sys.argv) > 1 else 'patch_courses.json', 'w'), indent=1)
