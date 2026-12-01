import json, sys
from PIL import Image, ImageDraw
im = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')
src = sys.argv[1] if len(sys.argv) > 1 else 'gamma2.json'
tag = sys.argv[2] if len(sys.argv) > 2 else 'v2'
D = json.load(open(src))
N = {int(k): v for k, v in D['nodes'].items()}
OX, OY = 1330, 20
R = {'A_left_top': (25, 55, 145, 145), 'B_left_bottom': (25, 120, 145, 215), 'C_left_mid_top': (100, 90, 240, 175),
     'D_left_mid_bottom': (100, 150, 240, 290), 'E_neck': (195, 100, 285, 195), 'F_right_top': (270, 10, 400, 125),
     'G_right_east': (330, 90, 420, 200), 'H_right_bottom': (250, 140, 390, 280), 'ALL': (25, 10, 425, 290)}
for name, (x0, y0, x1, y1) in R.items():
    S = 8 if name != 'ALL' else 4
    c = im.crop((OX + x0, OY + y0, OX + x1, OY + y1)).resize(((x1 - x0) * S, (y1 - y0) * S), Image.NEAREST if S == 8 else Image.BICUBIC)
    c = Image.blend(c, Image.new('RGB', c.size, 'white'), 0.25)
    d = ImageDraw.Draw(c)
    for u, v in D['edges']:
        (ax, ay), (bx, by) = N[u], N[v]
        d.line([((ax - x0 + .5) * S, (ay - y0 + .5) * S), ((bx - x0 + .5) * S, (by - y0 + .5) * S)], fill=(255, 0, 0), width=2 if S == 8 else 1)
    for k, (x, y) in N.items():
        X, Y = (x - x0 + .5) * S, (y - y0 + .5) * S
        if -20 < X < c.width + 20 and -20 < Y < c.height + 20:
            r = 5 if S == 8 else 3
            d.ellipse([X - r, Y - r, X + r, Y + r], outline=(255, 0, 0), width=2)
            d.text((X + 6, Y - 13), str(k), fill=(0, 0, 0))
    if S == 8:
        for gx in range(x0 - x0 % 10, x1, 10):
            d.text(((gx - x0) * S + 2, 2), str(gx), fill=(120, 120, 120))
        for gy in range(y0 - y0 % 10, y1, 10):
            d.text((2, (gy - y0) * S + 2), str(gy), fill=(120, 120, 120))
    c.save(f'zoom/{name}_{tag}.png')
print('ok')
