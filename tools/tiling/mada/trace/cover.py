"""Two-way check of a trace against the picture.
 a) every traced edge must lie on a drawn line (strength sampled along it)
 b) every drawn line pixel must be near a traced edge"""
import json, sys, numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize, remove_small_objects
S = 8
src = sys.argv[1]
D = json.load(open(src)); N = {int(k): np.array(v, float) for k, v in D['nodes'].items()}
E = [tuple(e) for e in D['edges']]
st = np.load('strength8.npy')
# a) along-edge strength (orig px coords -> 8x px: (x*S + S/2 - .5)?) use x*S+3.5 as pixel centre mapping
def to8(p): return p * S + (S - 1) / 2
bad = []
for u, v in E:
    a, b = to8(N[u]), to8(N[v])
    L = np.linalg.norm(b - a); n = max(int(L / 2), 3)
    t = np.linspace(0.15, 0.85, n) if L > 5 * S else np.linspace(0.3, 0.7, 3)
    P = a[None] + t[:, None] * (b - a)[None]
    val = ndi.map_coordinates(st, [P[:, 1], P[:, 0]], order=1)
    if np.percentile(val, 10) < 60: bad.append((u, v, round(L / S, 1), int(val.min()), int(np.percentile(val, 10))))
print('edges with weak support (u, v, length px, min, p10):', bad)
# b) ridge pixels far from every traced edge
mask = st > 70
mask[int(255 * S):, :int(75 * S)] = False
mask = remove_small_objects(mask, max_size=400)
sk = skeletonize(mask)
ys, xs = np.nonzero(sk); P = (np.c_[xs, ys] - (S - 1) / 2) / S
A = np.array([N[u] for u, v in E]); B = np.array([N[v] for u, v in E])
AB = B - A; L2 = (AB ** 2).sum(1)
best = np.full(len(P), 1e9)
for i in range(len(E)):
    t = np.clip(((P - A[i]) @ AB[i]) / L2[i], 0, 1)
    d = np.linalg.norm(P - (A[i] + t[:, None] * AB[i]), axis=1)
    best = np.minimum(best, d)
far = P[best > 1.5]
print('ridge pixels > 1.5 px from any edge:', len(far), 'of', len(P))
if len(far):
    lab = {}
    from scipy.cluster.hierarchy import fcluster, linkage
    if len(far) > 1:
        Z = linkage(far, 'single'); cl = fcluster(Z, 2.0, 'distance')
    else: cl = np.array([1])
    for c in np.unique(cl):
        q = far[cl == c]
        print('  cluster at', np.round(q.mean(0), 1), 'n', len(q), 'extent', np.round(q.min(0), 1), np.round(q.max(0), 1), 'max dist', round(best[best > 1.5][cl == c].max(), 2))
print('ridge distance stats: median %.2f  p95 %.2f px' % (np.median(best), np.percentile(best, 95)))
