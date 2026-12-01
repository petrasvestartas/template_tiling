"""Line endpoints (skeleton leaves) of the published G panel: candidate support positions."""
import numpy as np
from PIL import Image
from skimage.morphology import skeletonize, remove_small_objects
from scipy import ndimage as ndi
S = 4
im = Image.open('/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg').convert('RGB').crop((1330, 330, 1780, 599))
a = np.asarray(im.resize((450 * S, 269 * S), Image.BICUBIC)).astype(float)
st = 255 - a.min(2); st[int(215 * S):, :int(60 * S)] = 0
m = remove_small_objects(st > 60, max_size=200)
sk = skeletonize(m)
nb = ndi.convolve(sk.astype(int), np.ones((3, 3), int), mode='constant') - 1
ys, xs = np.nonzero(sk & (nb == 1))
pts = np.c_[xs, ys] / S
for p in sorted(pts.tolist()): print(np.round(p, 1))
