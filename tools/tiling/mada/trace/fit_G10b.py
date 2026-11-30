"""Facade offset dh as a free parameter (with and without the line-end marks), from the best scan point."""
import sys, json, numpy as np
exec(open('fit_G10.py').read().split('print(\'arm nodes\'')[0])
WLM = float(sys.argv[1])
sc = json.load(open('fitG10_scan.json'))['rows']
# start from the scan's best view at dh = 0.20
F9 = json.load(open('fitG9_area.json')); p0 = np.array(F9['p'])
p0, _ = fit(0.20, p0, WLM)
th = np.r_[p0, 0.20]
for it in range(3):
    rr = least_squares(lambda t: res_dh(t[:7], t[7], WLM), th, x_scale='jac', diff_step=1e-4, max_nfev=300)
    th = rr.x; pz = loads(build_dh(th[:7], th[7])[0])
J_ = rr.jac; cov = np.linalg.pinv(J_.T @ J_) * (2 * rr.cost / max(1, len(rr.fun) - len(th)))
d1, d2, le, dloc, crown = stats(th[:7], th[7])
print(f'landmark weight {WLM}: facade {0.90 + th[7]:.3f} / {0.87 + th[7]:.3f} m (dh {th[7]:+.3f}, formal sd {np.sqrt(cov[7, 7]):.3f} m) | '
      f'G {d1:.3f} / {d2:.3f} px | facade line end ({le[0]:+.1f}, {le[1]:+.1f}) px | arm edges {dloc:.2f} px | crown {crown:.3f} m')
json.dump({'th': th.tolist(), 'dh': float(th[7]), 'crown': float(crown)}, open(f'fitG10b_w{WLM:g}.json', 'w'))
