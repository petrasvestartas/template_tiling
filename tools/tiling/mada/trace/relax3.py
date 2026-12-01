exec(open('relax2.py').read().split('# ---- 1. straight')[0])
# extra groups: the first inner line along each opening, and the short cross edges of the boundary strips
G2 = G.copy(); nxt = ng
inner_g = {}; cross = set()
for f in net.faces():
    if not net.face_attribute(f, '_is_loaded'): continue
    vs = [v2i.get(v) for v in net.face_vertices(f)]
    if None in vs or len(vs) != 4: continue
    ed = [(vs[i], vs[(i + 1) % 4]) for i in range(4)]
    ks = [eset.get(frozenset(e)) for e in ed]
    for i, k in enumerate(ks):
        if k is not None and G[k] > 0:
            opp = ks[(i + 2) % 4]
            if opp is not None and G[opp] == 0:
                g = G[k]
                if g not in inner_g: inner_g[g] = nxt; nxt += 1
                G2[opp] = inner_g[g]
                for c in (ks[(i + 1) % 4], ks[(i + 3) % 4]):
                    if c is not None and G[c] == 0: cross.add(c)
cg = nxt; nxt += 1
for c in cross:
    if G2[c] == 0: G2[c] = cg
print('groups', nxt, 'inner-line groups', len(inner_g), 'cross edges', len(cross))
def res(lg):
    q = np.exp(np.r_[0.0, lg])[G2]
    X = fd(q, sup, TR)
    return (X[free] - TR[free]).ravel() / M
r = least_squares(res, np.zeros(nxt - 1))
qg = np.exp(np.r_[0.0, r.x]); q = qg[G2]; X = fd(q, sup, TR)
d = np.linalg.norm(X - TR, axis=1)[free] / M
print('error mean %.1f px max %.1f px' % (d.mean(), d.max()))
print('q boundary per opening', np.round(qg[1:ng], 2)); print('q first inner line', np.round([qg[inner_g[g]] for g in sorted(inner_g)], 2)); print('q strip cross edges', round(qg[cg], 3))
np.save('relax3_X.npy', X); np.save('relax3_q.npy', q); json.dump({'G2': G2.tolist(), 'qg': qg.tolist(), 'ng': ng, 'inner': {int(k): int(v) for k, v in inner_g.items()}, 'cg': cg}, open('relax3.json', 'w'))
