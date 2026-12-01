import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy import ndimage as ndi
A = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(float)
B = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/8b960288-5804-Imagen-10039-1-17-20161209__1_.jpg').convert('RGB')).astype(float)
OX, OY = 1330, 20
a = 255 - A[OY:OY + 300, OX:OX + 450].min(2)
b = 255 - B.min(2)
b[230:, :120] = 0   # Gamma label in B
a = ndi.gaussian_filter(a, 1.2); b = ndi.gaussian_filter(b, 1.2)
yy, xx = np.mgrid[0:b.shape[0], 0:b.shape[1]]
m = b > 30
U, V, W = xx[m].astype(float), yy[m].astype(float), b[m]
def cost(p):
    sx, sy, sh, tx, ty = p
    X = sx * U + sh * V + tx; Y = sy * V + ty
    val = ndi.map_coordinates(a, [Y, X], order=1, mode='constant')
    return -np.sum(val * W) / np.sqrt(np.sum(W ** 2) * np.sum(val ** 2) + 1e-9)
best = None
for sx in np.linspace(0.88, 1.0, 13):
    for sy in np.linspace(0.92, 1.06, 15):
        for tx in np.arange(-30, -10, 2.0):
            for ty in np.arange(8, 26, 2.0):
                c = cost((sx, sy, 0, tx, ty))
                if best is None or c < best[0]: best = (c, sx, sy, tx, ty)
print('grid', best)
r = minimize(cost, [best[1], best[2], 0, best[3], best[4]], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-9, maxiter=10000))
print('refined sx sy shear tx ty', np.round(r.x, 4), 'corr', -r.fun)
np.save('reg_crop3.npy', r.x)
