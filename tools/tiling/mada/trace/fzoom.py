import json, sys, numpy as np
from PIL import Image, ImageDraw
from model3 import EF, E_ids, ALLF, faces
P = np.array(json.load(open(sys.argv[1]))['Pt'])
x0, y0, x1, y1, S = map(int, sys.argv[2:7]); out = sys.argv[7]
im = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')
c = im.crop((1780 + x0, y0, 1780 + x1, y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.NEAREST)
d = ImageDraw.Draw(c)
def Q(i): return ((P[i][0] - x0 + .5) * S, (-P[i][1] - y0 + .5) * S)
for e, (a, b) in enumerate(EF):
    d.line([Q(a), Q(b)], fill=(0, 0, 0), width=1)
    (xa, ya), (xb, yb) = Q(a), Q(b); xm, ym = (xa + xb) / 2, (ya + yb) / 2
    if 0 < xm < c.width and 0 < ym < c.height: d.text((xm + 2, ym + 2), '%d-%d' % E_ids[e], fill=(120, 0, 120))
for i in range(len(P)):
    X, Y = Q(i)
    if 0 < X < c.width and 0 < Y < c.height:
        d.ellipse([X - 4, Y - 4, X + 4, Y + 4], outline=(255, 0, 0)); d.text((X + 5, Y - 14), str(i), fill=(220, 0, 0))
for gx in range(x0, x1, 5): d.text(((gx - x0) * S + 1, 1), str(gx), fill=(0, 0, 0))
for gy in range(y0, y1, 5): d.text((1, (gy - y0) * S + 1), str(gy), fill=(0, 0, 0))
c.save(out)
