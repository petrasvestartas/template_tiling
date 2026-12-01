"""New trace of Gamma (black) on the screenshot (colour), with close-ups of the three strips petras marked."""
import json, numpy as np
from PIL import Image, ImageDraw, ImageFont
from model3 import Npx, E_ids, SUP_IDS
im = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')
OX, OY = 1330, 20
try:
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 22); small = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
except Exception:
    font = small = ImageFont.load_default()
def panel(x0, y0, x1, y1, S, title, lw):
    c = im.crop((OX + x0, OY + y0, OX + x1, OY + y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.BICUBIC)
    c = Image.blend(c, Image.new('RGB', c.size, 'white'), 0.25)
    d = ImageDraw.Draw(c)
    P = lambda k: ((Npx[k][0] - x0 + .5) * S, (Npx[k][1] - y0 + .5) * S)
    for u, v in E_ids: d.line([P(u), P(v)], fill=(0, 0, 0), width=lw)
    for k in SUP_IDS:
        X, Y = P(k); r = max(3, S // 2); d.ellipse([X - r, Y - r, X + r, Y + r], fill=(220, 0, 0))
    d.text((10, 8), title, fill=(0, 0, 0), font=font)
    return c
A = panel(25, 10, 425, 292, 3, 'Gamma, new trace (black) on your screenshot (colour)', 1)
B = panel(245, 55, 320, 125, 8, 'NW strip', 2)
C = panel(300, 50, 400, 120, 8, 'NE strip', 2)
D = panel(325, 110, 400, 205, 8, 'E / SE strip', 2)
W = max(A.width, B.width + C.width + D.width + 40)
H = A.height + max(B.height, C.height, D.height) + 30
out = Image.new('RGB', (W, H), 'white')
out.paste(A, (0, 0)); x = 0
for p in (B, C, D): out.paste(p, (x, A.height + 20)); x += p.width + 20
out.save('/mnt/project-files/mada_form_diagram/gamma_new_trace_strips.png')
print(out.size)
