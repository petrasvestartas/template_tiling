import json, sys, numpy as np
from PIL import Image, ImageDraw
from scipy.spatial import cKDTree
from model3 import EF
F = json.load(open(sys.argv[1])); Pt = np.array(F['Pt'])
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(int)
crop = im[0:330, 1780:2074]; mask = (crop.max(2) - crop.min(2)) > 45; mask[260:, :70] = False
py, px = np.nonzero(mask); TP = np.c_[px, -py].astype(float)
EFa = np.array([a for a, b in EF]); EFb = np.array([b for a, b in EF]); samp = np.linspace(0, 1, 60)
a, b = Pt[EFa], Pt[EFb]; S = (a[:, None, :] + samp[None, :, None] * (b - a)[:, None, :]).reshape(-1, 2)
d = cKDTree(S).query(TP)[0]
S4 = 4
out = Image.new('RGB', (294 * S4, 330 * S4), 'white'); dr = ImageDraw.Draw(out)
for (x, y), dd in zip(TP, d):
    col = (200, 200, 200) if dd < 1.5 else ((255, 160, 0) if dd < 3 else (255, 0, 0))
    dr.rectangle([x * S4, -y * S4, x * S4 + S4 - 1, -y * S4 + S4 - 1], fill=col)
for e, (i, j) in enumerate(EF):
    dr.line([((Pt[i][0] + .5) * S4, (-Pt[i][1] + .5) * S4), ((Pt[j][0] + .5) * S4, (-Pt[j][1] + .5) * S4)], fill=(0, 0, 0), width=1)
out.save(sys.argv[2])
print('published pixels farther than 1.5 px from my Gamma*: %.1f %%, farther than 3 px: %.1f %%' % (100 * (d > 1.5).mean(), 100 * (d > 3).mean()))
