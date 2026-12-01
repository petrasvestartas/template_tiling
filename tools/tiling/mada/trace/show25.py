"""Overlay: our 3D network projected in the page-25 view (azimuth 30, elevation 30) on the page-25 vector network.
usage: show25.py <Xyz data-order .npy or json key> <out.png> [label]"""
import sys, json, numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, 'pdf')
from pdfnet import NP, NE, NCOL
D = json.load(open('/mnt/project-files/mada_form_diagram/mada_form_diagram.json'))
H = json.load(open('pdf/page25_heights.json'))
mp = {int(k): v for k, v in json.load(open('pdf/map_ours_to_pdf.json')).items()}
XYZ = np.load(sys.argv[1]); out = sys.argv[2]; label = sys.argv[3] if len(sys.argv) > 3 else ''
a = b = np.radians(30.0); s = H['view']['scale_pt_per_m']; tu = H['view']['tu']
floor = [15, 18, 43, 46, 53, 54, 55, 77, 79, 99, 100]
UV = NP.copy(); UV[:, 1] = -UV[:, 1]
def proj(P):
    u = s * (np.cos(a) * P[:, 0] + np.sin(a) * P[:, 1]) + tu
    v = s * (np.sin(b) * (-np.sin(a) * P[:, 0] + np.cos(a) * P[:, 1]) + np.cos(b) * P[:, 2])
    return np.c_[u, v]
Q = proj(XYZ)
# vertical offset: floor supports of ours onto the page-25 floor supports
tv = np.mean([UV[mp[i], 1] - Q[i, 1] for i in floor]); Q[:, 1] += tv
x0, y0, S = 380, 145, 9
W, Hh = int((565 - 380) * S), int((245 - 145) * S)
im = Image.new('RGB', (W, Hh + 70), 'white'); dr = ImageDraw.Draw(im)
T = lambda p: ((p[0] - x0) * S, (-p[1] - y0) * S)
for (i, j), c in zip(NE, NCOL):
    col = tuple(int(255 * (0.55 + 0.45 * v)) for v in c[:3])
    dr.line([T(UV[i]), T(UV[j])], fill=col, width=7)
for i, j in D['edges']:
    dr.line([T(Q[i]), T(Q[j])], fill='black', width=2)
for i in [int(k) for k in D['supports']]:
    X_, Y_ = T(Q[i]); dr.ellipse([X_ - 6, Y_ - 6, X_ + 6, Y_ + 6], outline='red', width=2)
d = np.array([np.linalg.norm(Q[i] - UV[mp[i]]) for i in range(len(Q))])
dr.text((10, Hh + 8), 'Page 25 (FABRICATE Fig. 2b) thrust network as vectors (thick, light colours) and our thrust network in the same view (black). ' + label, fill='black')
dr.text((10, Hh + 28), 'Node distance on the page: mean %.2f pt, max %.2f pt  (1 m of height = %.1f pt)' % (d.mean(), d.max(), s * np.cos(b)), fill='black')
im.save(out); print('page distance mean %.2f max %.2f pt' % (d.mean(), d.max()))
