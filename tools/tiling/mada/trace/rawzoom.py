import sys, json
from PIL import Image, ImageDraw
im = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')
OX, OY = 1330, 20
x0, y0, x1, y1, S = map(int, sys.argv[1:6]); name = sys.argv[6]
src = sys.argv[7] if len(sys.argv) > 7 else None
c = im.crop((OX + x0, OY + y0, OX + x1, OY + y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.NEAREST)
d = ImageDraw.Draw(c)
for gx in range(x0, x1, 5):
    d.line([((gx - x0) * S, 0), ((gx - x0) * S, 6)], fill=(0, 0, 0)); d.text(((gx - x0) * S + 2, 8), str(gx), fill=(0, 0, 0))
for gy in range(y0, y1, 5):
    d.line([(0, (gy - y0) * S), (6, (gy - y0) * S)], fill=(0, 0, 0)); d.text((8, (gy - y0) * S + 2), str(gy), fill=(0, 0, 0))
if src:
    D = json.load(open(src)); N = {int(k): v for k, v in D['nodes'].items()}
    for u, v in D['edges']:
        (ax, ay), (bx, by) = N[u], N[v]
        d.line([((ax - x0 + .5) * S, (ay - y0 + .5) * S), ((bx - x0 + .5) * S, (by - y0 + .5) * S)], fill=(255, 0, 0), width=1)
    for k, (x, y) in N.items():
        X, Y = (x - x0 + .5) * S, (y - y0 + .5) * S
        if 0 < X < c.width and 0 < Y < c.height:
            d.ellipse([X - 4, Y - 4, X + 4, Y + 4], outline=(255, 0, 0)); d.text((X + 5, Y - 12), str(k), fill=(200, 0, 0))
c.save('zoom/raw_' + name + '.png')
