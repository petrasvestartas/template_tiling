"""Best G fit (view + load factor) for the network now in mada_thrust_network.json, facade at +0.20 m."""
exec(open('fit_G10_prev.py').read().split("print('arm nodes'")[0])
p, c = fit(0.20, pstart)
d1, d2, le, dloc, crown = stats(p, 0.20)
Xyz, P2 = build_dh(p, 0.20)
a, b = P2[I], P2[J]
# per-edge misfit, worst edges (data ids)
S = (a[:, None] + samp12[None, :, None] * (b - a)[:, None]); de = tree.query(S.reshape(-1, 2))[0].reshape(len(I), -1).mean(1)
w = np.argsort(-de)[:8]
print('G with load factor refit: %.3f / %.3f px, crown %.3f | worst edges:' % (d1, d2, crown), [((inv[int(I[e])], inv[int(J[e])]), round(float(de[e]), 2)) for e in w])
