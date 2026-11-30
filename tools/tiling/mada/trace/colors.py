import json, numpy as np, colorsys
from PIL import Image, ImageDraw
D = json.load(open('gamma1.json'))
N = {int(k): np.array(v) for k, v in D['nodes'].items()}
im = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(float)/255
OX, OY = 1330, 20
res = {}
for u, v in D['edges']:
    a, b = N[u], N[v]; hs = []
    for t in np.linspace(0.25, 0.75, 25):
        x, y = a + t*(b-a)
        X, Y = int(round(x+OX)), int(round(y+OY))
        best = None
        for dy in range(-2, 3):
            for dx in range(-2, 3):
                r, g, bb = im[Y+dy, X+dx]
                h, l, s = colorsys.rgb_to_hls(r, g, bb)
                sat = max(r,g,bb)-min(r,g,bb)
                if best is None or sat > best[0]: best = (sat, h)
        if best[0] > 0.25: hs.append(best[1]*360)
    res[f'{u}-{v}'] = float(np.median(hs)) if hs else None
json.dump(res, open('edge_hue.json','w'))
vals = [h for h in res.values() if h is not None]
print(len(res), 'edges', sum(h is None for h in res.values()), 'no colour', 'hue range', min(vals), max(vals))
print(np.histogram(vals, bins=[0,20,45,75,105,150,190,215,260,360]))
