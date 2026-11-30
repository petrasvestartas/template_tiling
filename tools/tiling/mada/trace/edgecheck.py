import json, sys, numpy as np
from PIL import Image
from scipy.spatial import cKDTree
from model3 import EF, E_ids
P = np.array(json.load(open(sys.argv[1]))['Pt'])
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(int)
crop = im[0:330, 1780:2074]; mask = (crop.max(2) - crop.min(2)) > 45; mask[260:, :70] = False
py, px = np.nonzero(mask); tree = cKDTree(np.c_[px, -py].astype(float))
bad = []
for e, (a, b) in enumerate(EF):
    t = np.linspace(0.1, 0.9, 30); S = P[a] + t[:, None] * (P[b] - P[a])
    d = tree.query(S)[0]
    if np.percentile(d, 80) > 1.2: bad.append((E_ids[e], (a, b), round(float(np.linalg.norm(P[b] - P[a])), 1), round(float(np.percentile(d, 80)), 2)))
print('Gamma* edges not lying on a published line (80th pct distance > 1.2 px):', bad)
