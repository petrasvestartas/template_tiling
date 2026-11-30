exec(open('sheet5.py').read().split('# ---------------------------------------------------------------- G ---')[0])
# angle between each published Gamma* edge and its form edge (in the picture frame of the similarity)
Rot = best(np.array([[1.0, 0.0], [0.0, 0.0]])); Rot = Rot[0] - Rot[1]; th = np.arctan2(Rot[1], Rot[0])
m2c = {v: k for k, v in c2m.items()}
dev = []
for (u, v), (a, b) in zip(E, fE):
    n_ = eid[frozenset((v2d[u], v2d[v]))]
    pa, pb = Ppub[c2m[a]], Ppub[c2m[b]]
    if c2m[a] == 64 or c2m[b] == 64: continue
    fv = pb - pa; ov = fpos[b] - fpos[a]
    ang = np.degrees(np.arccos(np.clip(abs(fv @ ov) / np.linalg.norm(fv) / np.linalg.norm(ov), -1, 1)))
    dev.append((round(float(ang), 1), v2d[u], v2d[v], round(float(np.linalg.norm(fv)), 1)))
dev.sort(reverse=True); print('published Gamma* edge vs our Gamma* edge, largest angle (deg, data u, data v, length px):', dev[:8])
w = np.argsort(-np.linalg.norm(Fp - Tg, axis=1))[:5]
for r in w: print('vertex', fk[r], 'dist %.2f px' % np.linalg.norm(Fp[r] - Tg[r]), 'incident data edges', sorted(D['edges'][e] for e in inc_c[fk[r]])[:6])
print('groups', {g: [i for i, s in SUP.items() if s['group'] == g] for g in dict.fromkeys(s['group'] for s in SUP.values())})
print('our Gamma edge vs traced Gamma edge (deg):')
for u, v in [(44, 41), (44, 50), (40, 41), (40, 46), (50, 58)]:
    a = XYZ[v, :2] - XYZ[u, :2]; b = Nt[v] - Nt[u]
    print((u, v), round(float(np.degrees(np.arccos(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b)))), 2), 'length m %.2f' % np.linalg.norm(a))
