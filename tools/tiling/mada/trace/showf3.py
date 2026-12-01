import json, sys, numpy as np
from PIL import Image, ImageDraw
from model3 import EF, E_ids
F = json.load(open(sys.argv[1] if len(sys.argv) > 1 else 'fit3_out.json'))
Pt = np.array(F['Pt'])
im = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')
S = 4
c = im.crop((1780, 0, 2074, 330)).resize((294 * S, 330 * S), Image.BICUBIC)
c = Image.blend(c, Image.new('RGB', c.size, 'white'), 0.3)
d = ImageDraw.Draw(c)
for e, (a, b) in enumerate(EF):
    (x1, y1), (x2, y2) = Pt[a], Pt[b]
    d.line([((x1 + .5) * S, (-y1 + .5) * S), ((x2 + .5) * S, (-y2 + .5) * S)], fill=(0, 0, 0), width=1)
for i, (x, y) in enumerate(Pt):
    d.text(((x + .5) * S + 3, (-y + .5) * S - 10), str(i), fill=(200, 0, 0))
c.save(sys.argv[2] if len(sys.argv) > 2 else 'zoom/force3.png')
