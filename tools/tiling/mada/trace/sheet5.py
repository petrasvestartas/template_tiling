"""Check sheet: the compas_tna result (black) over the published figure (colour).
Gamma: mada_thrust_network.json xy. Gamma*: mada_force_diagram.json, placed on the picture by one similarity.
G: the 3D thrust network, only the parallel view fitted (final_check.json). Page 25: the vector network with
the support heights read from it."""
import sys, json, numpy as np
sys.path.insert(0, '/mnt/project-files/compas_tna-main/src'); sys.path.insert(0, 'pdf')
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from compas_tna.diagrams import FormDiagram, ForceDiagram
import model3 as M3
from pdfnet import NP, NE, NCOL

P = '/mnt/project-files/mada_form_diagram/'
SRC = '/root/.claude/uploads/73abb44f-3601-5e6b-94dc-d22d41084e6e/fb33d030-5804-Imagen-10039-1-17-20161209.jpg'
D = json.load(open(P + 'mada_form_diagram.json'))
form = FormDiagram.from_json(P + 'mada_thrust_network.json')
force = ForceDiagram.from_json(P + 'mada_force_diagram.json')
k_i = form.vertex_index(); E = list(form.edges_where(_is_edge=True))
vk = list(form.vertices()); vxy = np.array([form.vertex_coordinates(v)[:2] for v in vk])
node_v = [vk[int(np.argmin(np.linalg.norm(vxy - np.array(p), axis=1)))] for p in D['nodes']]
v2d = {v: i for i, v in enumerate(node_v)}
XYZ = np.array([form.vertex_coordinates(v) for v in node_v])            # data order
SUP = {int(k): s for k, s in D['supports'].items()}
src = Image.open(SRC).convert('RGB')
F = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', s)
FB = lambda s: ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', s)
RED, BLK = (215, 0, 0), (0, 0, 0)
S = 3

def panel(box, margin=(0, 0, 0, 0)):
    c = src.crop(box); c = c.resize((c.width * S, c.height * S), Image.BICUBIC)
    c = Image.blend(c, Image.new('RGB', c.size, 'white'), 0.30)
    l, t, r, b = margin
    out = Image.new('RGB', (c.width + l + r, c.height + t + b), 'white'); out.paste(c, (l, t))
    return out

# ---------------------------------------------------------------- Gamma ------------------------------------------------
MPX = D['m_per_image_px']; px = np.array(D['nodes_image_px']); Nt = np.array(D['nodes_traced'])
off = (px - np.c_[Nt[:, 0] / MPX, -Nt[:, 1] / MPX]).mean(0)              # m -> screenshot px (exact on the trace)
gpx = np.c_[XYZ[:, 0] / MPX, -XYZ[:, 1] / MPX] + off
free = [i for i in range(len(gpx)) if i not in SUP]
dG = np.linalg.norm(gpx - px, axis=1)[free]
ML = 190
A = panel((1330, 20, 1780, 320), (ML, 0, 0, 0)); dr = ImageDraw.Draw(A)
TA = lambda p: (ML + (p[0] + 0.5) * S, (p[1] + 0.5) * S)
for i, j in D['edges']:
    dr.line([TA(gpx[i]), TA(gpx[j])], fill=BLK, width=2)
for i in SUP:
    x, y = TA(gpx[i]); dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=RED)
lab = {(3, 1): 'left', (2,): 'left', (4, 0): 'left', (15, 18): 'above', (43, 46): 'below', (53, 54, 55): 'right',
       (71, 74): 'above', (99, 100): 'right', (77, 79): 'below'}
f18 = F(19)
for ids, where in lab.items():
    txt = '  '.join(f'{i}: {SUP[i]["z"]:.2f}' for i in ids) if len(set(SUP[i]['z'] for i in ids)) > 1 or ids[0] in (0, 1, 2, 3, 4) \
        else f'{SUP[ids[0]]["z"]:.2f} m'
    if ids[0] in (0, 1, 2, 3, 4): txt = ' / '.join(f'{SUP[i]["z"]:.2f}' for i in ids) + ' m'
    if ids == (71, 74): txt = f'{SUP[71]["z"]:.2f} / {SUP[74]["z"]:.2f} m'
    c = np.mean([TA(gpx[i]) for i in ids], axis=0); w = dr.textlength(txt, font=f18)
    x, y = {'left': (c[0] - w - 14, c[1] - 11), 'below': (c[0] - w / 2, c[1] + 10), 'right': (c[0] + 14, c[1] - 11),
            'above': (c[0] - w / 2, c[1] - 34)}[where]
    if ids == (53, 54, 55): x, y = c[0] - w - 8, c[1] - 40
    dr.text((x, y), txt, fill=RED, font=f18)
x, y = TA(gpx[91]); dr.ellipse([x - 14, y - 14, x + 14, y + 14], outline=RED, width=3)
lx, ly = 1290, 640
dr.line([(x + 10, y + 10), (lx - 6, ly + 4)], fill=RED, width=2)
dr.text((lx, ly - 8), 'node 91: support inside', fill=RED, font=f18); dr.text((lx, ly + 16), 'the opening, 0.00 m', fill=RED, font=f18)
dr.text((8, 8), 'supports: height above', fill=RED, font=f18); dr.text((8, 30), 'the floor (m)', fill=RED, font=f18)

# ---------------------------------------------------------------- Gamma* -----------------------------------------------
eid = {frozenset(e): n for n, e in enumerate(D['edges'])}
ids_td = {int(k): v for k, v in json.load(open('ids_trace_to_data.json')).items()}
fE = force.ordered_edges(form)
inc_c, inc_m = {}, {}
for (u, v), (a, b) in zip(E, fE):
    n_ = eid[frozenset((v2d[u], v2d[v]))]; inc_c.setdefault(a, set()).add(n_); inc_c.setdefault(b, set()).add(n_)
for (tu, tv), (a, b) in zip(M3.E_ids, M3.EF):
    n_ = eid[frozenset((ids_td[tu], ids_td[tv]))]; inc_m.setdefault(a, set()).add(n_); inc_m.setdefault(b, set()).add(n_)
key_m = {frozenset(s): a for a, s in inc_m.items()}
c2m = {f: key_m[frozenset(s)] for f, s in inc_c.items()}
assert len(set(c2m.values())) == len(c2m) == M3.nF
Ppub = np.array(json.load(open('fstar_pub.json'))['Pt'])                  # published Gamma* vertices, crop px, y up
fk = list(c2m); Fc = np.array([force.vertex_coordinates(f)[:2] for f in fk]); Tg = Ppub[[c2m[f] for f in fk]]
use = np.array([c2m[f] != 64 for f in fk])                                # 64 sits on top of 63 in the picture
def simil(Aa, Bb, refl=False):
    ma, mb = Aa.mean(0), Bb.mean(0); A0, B0 = Aa - ma, Bb - mb
    U, s, Vt = np.linalg.svd(A0.T @ B0); dd = np.sign(np.linalg.det(U @ Vt)) * (-1 if refl else 1)
    Dm = np.diag([1, dd]); R = (U @ Dm @ Vt).T; sc = (s * np.diag(Dm)).sum() / (A0 ** 2).sum()
    return lambda X: sc * (X - ma) @ R.T + mb
best = min((simil(Fc[use], Tg[use], r) for r in (False, True)), key=lambda f: np.linalg.norm(f(Fc[use]) - Tg[use], axis=1).mean())
Fp = best(Fc); dF = np.linalg.norm(Fp - Tg, axis=1)[use]
Bp = panel((1780, 0, 2074, 330)); dr = ImageDraw.Draw(Bp)
fpos = {f: Fp[r] for r, f in enumerate(fk)}
TB = lambda p: ((p[0] + 0.5) * S, (-p[1] + 0.5) * S)
for a, b in fE:
    dr.line([TB(fpos[a]), TB(fpos[b])], fill=BLK, width=2)

# ---------------------------------------------------------------- G ----------------------------------------------------
FC = json.load(open('final_check.json')); pv = np.array(FC['G_view'])
R0 = Rotation.from_rotvec(json.load(open('fitG4_start.json'))['p'][:3])
Xn = np.array(form.vertices_attributes('xyz'))                             # network index order
Rm = (Rotation.from_rotvec(pv[:3]) * R0).as_matrix(); P2 = np.exp(pv[3]) * (Xn @ Rm.T)[:, :2] + pv[4:6]
im = np.asarray(src).astype(int)[330:599, 1330:1780]; mask = (im.max(2) - im.min(2)) > 45; mask[215:, :60] = False
py, pxx = np.nonzero(mask); Tpx = np.c_[pxx, -py].astype(float); tree = cKDTree(Tpx)
I = np.array([k_i[u] for u, v in E]); J = np.array([k_i[v] for u, v in E])
s12 = np.linspace(0.03, 0.97, 12)
Sm = (P2[I][:, None] + s12[None, :, None] * (P2[J] - P2[I])[:, None]).reshape(-1, 2)
dense = np.vstack([P2[a] + np.linspace(0, 1, max(2, int(np.ceil(np.linalg.norm(P2[b] - P2[a]) / 0.5)) + 1))[:, None] * (P2[b] - P2[a]) for a, b in zip(I, J)])
d1 = tree.query(Sm)[0]; d2 = cKDTree(dense).query(Tpx)[0]
C3 = panel((1330, 330, 1780, 599)); dr = ImageDraw.Draw(C3)
TC = lambda p: ((p[0] + 0.5) * S, (-p[1] + 0.5) * S)
for a, b in zip(I, J):
    dr.line([TC(P2[a]), TC(P2[b])], fill=BLK, width=2)
for i in SUP:
    x, y = TC(P2[k_i[node_v[i]]]); dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=RED)
x, y = TC(P2[k_i[node_v[91]]]); dr.ellipse([x - 14, y - 14, x + 14, y + 14], outline=RED, width=3)

# ---------------------------------------------------------------- page 25 ----------------------------------------------
mp = {int(k): v for k, v in json.load(open('pdf/map_ours_to_pdf.json')).items()}
x0, y0, x1, y1, S25 = 378, 140, 568, 246, 12
Pg = Image.new('RGB', ((x1 - x0) * S25, (y1 - y0) * S25), 'white'); dr = ImageDraw.Draw(Pg)
T25 = lambda p: ((p[0] - x0) * S25, (p[1] - y0) * S25)
for (i, j), c in zip(NE, NCOL):
    dr.line([T25(NP[i]), T25(NP[j])], fill=tuple(int(255 * v) for v in c[:3]), width=4)
f22 = F(22)
pl = {3: (-150, -34), 1: (14, -32), 2: (-120, -8), 4: (14, -26), 0: (-120, 4), 15: (-150, -8), 18: (16, -6), 43: (-150, -8), 46: (16, -4),
      53: (-150, -4), 55: (14, 6), 54: (14, -26), 71: (-170, -24), 74: (16, -4), 99: (16, -26), 100: (16, 2), 77: (-150, -8), 79: (16, -2),
      91: (-70, 18)}
z25 = {int(k): v for k, v in json.load(open('pdf/page25_heights.json'))['support_z'].items()}
for i, s in SUP.items():
    x, y = T25(NP[mp[i]]); dr.ellipse([x - 8, y - 8, x + 8, y + 8], outline=RED, width=3)
    t = f'{i}: {z25[i]:.2f}' + (f'  (G: {s["z"]:.2f})' if abs(z25[i] - s['z']) > 0.005 else '')
    dx, dy = pl[i]; x_ = x - dr.textlength(t, font=f22) - 12 if (dx < 0 and '(G' in t) else x + dx
    dr.text((x_, y + dy), t, fill=RED, font=f22)

# ---------------------------------------------------------------- assemble ---------------------------------------------
def titled(img, title, sub, w=None):
    w = w or img.width
    out = Image.new('RGB', (w, img.height + 92), 'white'); d = ImageDraw.Draw(out)
    d.text((6, 8), title, fill=BLK, font=FB(28)); d.text((6, 48), sub, fill=(60, 60, 60), font=F(21))
    out.paste(img, (0, 92)); return out
a_ = [max(form.edge_attribute(e, '_a') for e in E)]
L = np.array([np.linalg.norm(np.subtract(form.vertex_coordinates(v)[:2], form.vertex_coordinates(u)[:2])) for u, v in E])
H = np.array([np.linalg.norm(np.subtract(force.vertex_coordinates(b)[:2], force.vertex_coordinates(a)[:2])) for a, b in fE])
nE = [eid[frozenset((v2d[u], v2d[v]))] for u, v in E]
rl = np.min(L / np.array(D['lmin'])[nE]); rh = np.min(H / np.array(D['hmin'])[nE])
zfree = XYZ[free, 2]
A2 = titled(A, 'Γ  form diagram (horizontal equilibrium)', f'free nodes vs your screenshot: mean {dG.mean():.2f} px, max {dG.max():.2f} px')
B2 = titled(Bp, 'Γ*  force diagram', f'vertices vs your screenshot: mean {dF.mean():.2f} px')
C2 = titled(C3, 'G  thrust network (vertical equilibrium)', f'only the view fitted: network → picture {d1.mean():.2f} px, picture → network {d2.mean():.2f} px')
P2t = titled(Pg, 'Where the support heights come from: FABRICATE 2014 p. 25 (Fig. 2b), vector drawing',
             'colours = the network as drawn there; red = support heights read from it (m), view azimuth 30°, elevation 30°. Facade pair: G puts it higher, used in brackets')
gap = 40
W = A2.width + gap + B2.width
info = [('Horizontal equilibrium', True),
        (f'every Γ edge parallel to its Γ* edge (max {a_[0]:.3f}°)', False),
        (f'shortest form edge / lmin = {rl:.2f}', False), (f'smallest force / hmin = {rh:.2f}', False),
        ('nothing collapses', False), ('', False),
        ('Vertical equilibrium', True),
        ('19 supports: 12 on the floor incl. node 91,', False), ('wall 1.52–1.89 m (page 25),', False),
        (f'facade {SUP[74]["z"]:.2f}–{SUP[71]["z"]:.2f} m (from G)', False),
        ('loads: tributary areas, both octagons open', False),
        (f'crown {zfree.max():.2f} m (vertical_from_zmax)', False), ('', False),
        ('Black = compas_tna (formfind_mada.py)', True), ('Colour = your screenshot / page 25', True)]
Hh = max(A2.height, B2.height) + gap + C2.height + gap + P2t.height + 70
sheet = Image.new('RGB', (W, Hh), 'white'); d = ImageDraw.Draw(sheet)
d.text((10, 14), 'MADA tile vault: compas_tna result (black) over the published diagrams (colour)', fill=BLK, font=FB(34))
y = 70
sheet.paste(A2, (0, y)); sheet.paste(B2, (A2.width + gap, y))
y2 = y + max(A2.height, B2.height) + gap
sheet.paste(C2, (0, y2))
ty = y2 + 100
for t, bold in info:
    d.text((A2.width + gap + 10, ty), t, fill=BLK, font=FB(25) if bold else F(24)); ty += 36
y3 = y2 + C2.height + gap
Pt_ = P2t if P2t.width <= W else P2t.resize((W, int(P2t.height * W / P2t.width)), Image.LANCZOS)
sheet.paste(Pt_, ((W - Pt_.width) // 2, y3))
sheet.save(P + 'mada_check_sheet.png')
print('sheet', sheet.size)
print(f'Gamma free nodes: mean {dG.mean():.3f} max {dG.max():.3f} px | Gamma*: mean {dF.mean():.3f} max {dF.max():.3f} px (n={use.sum()}) '
      f'| G: {d1.mean():.3f} / {d2.mean():.3f} px | max angle {a_[0]:.4f} deg | L/lmin {rl:.3f} H/hmin {rh:.3f} | crown {zfree.max():.3f}')
