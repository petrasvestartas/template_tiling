exec(open('sheet5.py').read().split('# ---------------------------------------------------------------- G ---')[0])
pin = np.array([205.0, -142.0])
near = sorted(fk, key=lambda f: min(np.linalg.norm(fpos[f] - pin), np.linalg.norm(Ppub[c2m[f]] - pin)))[:4]
for f in near:
    r = fk.index(f)
    print('force vertex', f, 'model3 face', c2m[f], 'ours', np.round(fpos[f], 1), 'published', np.round(Ppub[c2m[f]], 1),
          'miss %.2f px' % np.linalg.norm(fpos[f] - Ppub[c2m[f]]), 'degree', len(inc_c[f]))
    print('   form edges around it (data ids):', sorted(tuple(D['edges'][e]) for e in inc_c[f]))
# rank all vertices by miss
miss = sorted(((np.linalg.norm(fpos[f] - Ppub[c2m[f]]), f) for f in fk if c2m[f] != 64), reverse=True)[:6]
print('largest misses:', [(round(float(d), 2), f, c2m[f]) for d, f in miss])
# the published diagrams' own parallelism: published Gamma (trace) edge vs published Gamma* edge
def ang(v): return np.arctan2(v[1], v[0])
rows = []
for (u, v), (a, b) in zip(E, fE):
    du, dv = v2d[u], v2d[v]
    g_our = XYZ[dv, :2] - XYZ[du, :2]; f_our = fpos[b] - fpos[a]
    rows.append((du, dv, a, b, g_our, f_our))
th = np.array([ang(f) - ang(g) for *_, g, f in rows])
th0 = np.angle(np.mean(np.exp(2j * th))) / 2                    # common turn between our Gamma and our Gamma* (mod 180)
dev = []
for du, dv, a, b, g, f in rows:
    if c2m[a] == 64 or c2m[b] == 64: continue
    gt = Nt[dv] - Nt[du]; fp = Ppub[c2m[b]] - Ppub[c2m[a]]
    d = (ang(fp) - ang(gt) - th0 + np.pi / 2) % np.pi - np.pi / 2
    dour = (ang(f) - ang(g) - th0 + np.pi / 2) % np.pi - np.pi / 2
    dev.append((abs(np.degrees(d)), du, dv, np.degrees(dour), np.linalg.norm(fp)))
dev.sort(reverse=True)
print('our Gamma vs our Gamma*: max %.4f deg' % max(abs(x[3]) for x in dev))
print('published Gamma vs published Gamma*, largest angles (deg, edge, force length px):')
for d, du, dv, do, L in dev[:10]: print('   %.1f  %d-%d  %.0f px' % (d, du, dv, L))
print('published: median %.2f deg, edges over 3 deg: %d of %d' % (np.median([x[0] for x in dev]), sum(x[0] > 3 for x in dev), len(dev)))
