"""Register the Gamma crop screenshot (8b960288) onto the full-figure screenshot (fb33d030)."""
import numpy as np
from PIL import Image
from scipy.optimize import minimize
from scipy import ndimage as ndi
A = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB')).astype(float)
B = np.asarray(Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/8b960288-5804-Imagen-10039-1-17-20161209__1_.jpg').convert('RGB')).astype(float)
OX, OY = 1330, 20
a = 255 - A[OY:OY + 300, OX:OX + 450].min(2)
b = 255 - B.min(2)
a = ndi.gaussian_filter(a, 1.0); b = ndi.gaussian_filter(b, 1.0)
# model: point in B (u,v) -> point in A-crop (x,y) = s*(u,v) + t
yy, xx = np.mgrid[0:b.shape[0], 0:b.shape[1]]
m = b > 40
U, V, W = xx[m], yy[m], b[m]
def cost(p):
    s, tx, ty = p
    X = s * U + tx; Y = s * V + ty
    val = ndi.map_coordinates(a, [Y, X], order=1, mode='constant')
    return -np.sum(val * W) / np.sqrt(np.sum(W ** 2) * np.sum(val ** 2) + 1e-9)
best = None
for s in np.linspace(0.90, 1.0, 21):
    for tx in np.arange(-15, 16, 3):
        for ty in np.arange(-15, 16, 3):
            c = cost((s, tx, ty))
            if best is None or c < best[0]: best = (c, s, tx, ty)
print('grid best', best)
r = minimize(cost, best[1:], method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-7, maxiter=4000))
print('refined', r.x, r.fun)
np.save('reg_crop.npy', r.x)
def cost2(p):
    sx, sy, th, tx, ty = p
    c, s_ = np.cos(th), np.sin(th)
    X = sx * (c * U - s_ * V) + tx; Y = sy * (s_ * U + c * V) + ty
    val = ndi.map_coordinates(a, [Y, X], order=1, mode='constant')
    return -np.sum(val * W) / np.sqrt(np.sum(W ** 2) * np.sum(val ** 2) + 1e-9)
r2 = minimize(cost2, [r.x[0], r.x[0], 0.0, r.x[1], r.x[2]], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-8, maxiter=8000))
print('affine', r2.x, r2.fun)
np.save('reg_crop2.npy', r2.x)
