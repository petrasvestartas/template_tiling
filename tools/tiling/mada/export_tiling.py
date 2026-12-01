"""Exports for tiling.py: the faired shell as a NURBS surface (IGES), the tiles as 3D DXF and OBJ, a tile list (CSV)
with every cut outline, a summary (JSON) and pictures (exploded view with the falsework and the three tile layers as in
FABRICATE Fig. 2b, one plan per layer, the bed under every tile)."""
import csv
import json
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import BSpline
import ezdxf
from ezdxf.render import MeshBuilder
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

import develop_geometry as dg
import tiling as tg
from iges import IgesWriter
from pictures import Layer, proj
from export_fabrication import stud_box, profile_mesh

LAYER_COLOUR = {1: (0.80, 0.45, 0.33), 2: (0.88, 0.66, 0.46), 3: (0.93, 0.80, 0.62)}
FILL_COLOUR = (0.91, 0.63, 0.48)     # the fills in layer 1, between the ribs


KNOT_COLOUR = {1: (0.55, 0.27, 0.20), 2: (0.66, 0.42, 0.27)}   # the knots: a few tiles mortared together at a node


def colour(t):
    if t.region.startswith('K'):
        return KNOT_COLOUR.get(t.layer, LAYER_COLOUR[t.layer])
    return FILL_COLOUR if t.layer == 1 and t.region.startswith('F') else LAYER_COLOUR[t.layer]
NURBS_KNOT_STEP = 0.10      # knot spacing (m) of the bicubic NURBS fitted to the faired surface


# ---------------------------------------------------------------------------------------------- NURBS surface
def nurbs_fit(V, h=NURBS_KNOT_STEP, smooth=1e-4):
    """Bicubic B-spline height field z(x, y) over the plan bounding box, least squares to the faired mesh vertices,
    with a small second-difference term on the control net so the knot spans outside the shell (openings, the corners
    of the box) stay smooth. The control points sit at the Greville abscissae, so x(u) = u and y(v) = v exactly."""
    def knots(lo, hi):
        n = max(1, int(np.ceil((hi - lo) / h)))
        return np.r_[[lo] * 3, np.linspace(lo, hi, n + 1), [hi] * 3]
    ku = knots(V[:, 0].min() - 1e-6, V[:, 0].max() + 1e-6); kv = knots(V[:, 1].min() - 1e-6, V[:, 1].max() + 1e-6)
    Bu = BSpline.design_matrix(V[:, 0], ku, 3).tocsr(); Bv = BSpline.design_matrix(V[:, 1], kv, 3).tocsr()
    nu, nv = Bu.shape[1], Bv.shape[1]
    rows, cols, vals = [], [], []
    for k in range(len(V)):
        iu, wu = Bu.indices[Bu.indptr[k]:Bu.indptr[k + 1]], Bu.data[Bu.indptr[k]:Bu.indptr[k + 1]]
        iv, wv = Bv.indices[Bv.indptr[k]:Bv.indptr[k + 1]], Bv.data[Bv.indptr[k]:Bv.indptr[k + 1]]
        rows += [k] * (len(iu) * len(iv)); cols += (iu[:, None] * nv + iv[None]).ravel().tolist()
        vals += (wu[:, None] * wv[None]).ravel().tolist()
    B = sp.csr_matrix((vals, (rows, cols)), shape=(len(V), nu * nv))
    D1 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(nu - 2, nu)); D2 = sp.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(nv - 2, nv))
    Rg = sp.vstack([sp.kron(D1, sp.eye(nv)), sp.kron(sp.eye(nu), D2)])
    c = spla.spsolve((B.T @ B + smooth * Rg.T @ Rg).tocsc(), B.T @ V[:, 2])
    err = B @ c - V[:, 2]
    gu = np.array([ku[i + 1:i + 4].mean() for i in range(nu)]); gv = np.array([kv[j + 1:j + 4].mean() for j in range(nv)])
    C = c.reshape(nu, nv)
    P = [[(gu[i], gv[j], C[i, j]) for j in range(nv)] for i in range(nu)]
    return dict(ku=ku, kv=kv, P=P, nu=nu, nv=nv, err=err)


def boundary_loops(V, T):
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    key = np.sort(E, axis=1); _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    nxt = {int(a): int(b) for a, b in E[cnt[inv.ravel()] == 1]}
    loops, seen = [], set()
    for a0 in list(nxt):
        if a0 in seen:
            continue
        loop, a = [], a0
        while a not in seen:
            seen.add(a); loop.append(a); a = nxt[a]
        loops.append(V[loop + loop[:1]])
    return loops


def nurbs_iges(M, path, network=None):
    fair = M['fair']
    fit = nurbs_fit(fair['V'])
    w = IgesWriter()
    w.surface(fit['nu'], fit['nv'], 3, 3, fit['ku'], fit['kv'], fit['P'])
    for L in boundary_loops(fair['V'], fair['T']):
        w.polyline(L)
    for curves in (network or {}).values():               # the rib band borders around every fill zone
        for C in curves:
            w.polyline(C)
    w.write(path)
    e = np.abs(fit['err'])
    return dict(control_points=[fit['nu'], fit['nv']], knot_step=NURBS_KNOT_STEP, fit_rms_mm=float(np.sqrt(np.mean(e ** 2)) * 1000),
                fit_p99_mm=float(np.percentile(e, 99) * 1000), fit_max_mm=float(e.max() * 1000))


# ---------------------------------------------------------------------------------------------- tiles
def prism(t):
    """Vertices and faces of a tile prism (bottom face, top face, sides); an L-cut tile by its whole outline."""
    O = t.outline(); k = len(O)
    P = t.centre + np.outer(O[:, 0], t.t) + np.outer(O[:, 1], t.g)
    V = np.vstack([P - 0.5 * tg.TILE_T * t.n, P + 0.5 * tg.TILE_T * t.n])
    F = [list(range(k))[::-1], list(range(k, 2 * k))] + [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
    return V, F


def dxf_tiles(tiles, path, network=None):
    doc = ezdxf.new('R2018'); msp = doc.modelspace()
    doc.layers.add('RIB_NETWORK', color=1)
    for curves in (network or {}).values():
        for C in curves:
            msp.add_polyline3d([tuple(map(float, p)) for p in C], dxfattribs={'layer': 'RIB_NETWORK'})
    for L, name in tg.LAYER_NAME.items():
        doc.layers.add(f'TILES_{name.upper()}', color={1: 1, 2: 30, 3: 40}[L])
        doc.layers.add(f'TILES_{name.upper()}_CUT', color=5)
    for t in tiles:
        V, F = prism(t)
        mb = MeshBuilder(); mb.add_mesh(vertices=[tuple(v) for v in V], faces=F)
        layer = f'TILES_{tg.LAYER_NAME[t.layer].upper()}' + ('_CUT' if t.cut else '')
        mb.render_mesh(msp, dxfattribs={'layer': layer})
    doc.saveas(path)


def obj_tiles(tiles, path):
    with open(path, 'w') as f:
        f.write('# MADA tile layers: one object per tile, metres\n')
        n = 1
        for t in tiles:
            V, F = prism(t)
            f.write(f'o L{t.layer}_{t.region}_c{t.course}_{t.index}_id{t.id}\n')
            for v in V:
                f.write(f'v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n')
            for fc in F:
                f.write('f ' + ' '.join(str(n + i) for i in fc) + '\n')
            n += len(V)


def csv_tiles(tiles, beds, path):
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['id', 'layer', 'region', 'course', 'index', 'cx', 'cy', 'cz', 'tx', 'ty', 'tz', 'nx', 'ny', 'nz', 'cut',
                    'area_fraction', 'lift_mm', 'bed_spread_mm', 'notes', 'outline_mm (x;y along the long and short axis)'])
        for t in tiles:
            c = t.centre
            w.writerow([t.id, t.layer, t.region, t.course, t.index, *np.round(c, 4), *np.round(t.t, 4), *np.round(t.n, 4),
                        int(t.cut), round(t.area() / (tg.TILE_L * tg.TILE_W), 3), round(t.lift * 1000, 1),
                        round(beds.get(t.id, 0.0) * 1000, 1), ' '.join(t.notes),
                        ' '.join(f'{x * 1000:.0f};{y * 1000:.0f}' for x, y in t.outline())])


# ---------------------------------------------------------------------------------------------- pictures
def offset_lines(R, every=1):
    """The course lines of the top layer: the offsets of the start line at the course pitch (the level sets of its
    distance field at the course centres), on the top face of the layer. Returns [(points, is_start)]."""
    if getattr(R, 'd', None) is None:
        return []
    d = R.d; dmax, dmin = d.max(), d.min()
    out = []
    k = 0
    while R.o0 + k * tg.PITCH < dmax:
        if k % every == 0:
            v = R.o0 + k * tg.PITCH + tg.TILE_W / 2
            if v > dmin:
                for P, Nn in tg.isolines(R.V, R.T, R.N, d, v):
                    out += [(Q, False, Nq) for Q, Nq in _off_holes(R, P + (0.5 * tg.TILE_T + 0.004) * Nn, Nn)]
        k += 1
    src = float(np.mean(d[R.src])) if len(getattr(R, 'src', [])) else None   # the start line itself
    if src is not None:
        for P, Nn in tg.isolines(R.V, R.T, R.N, d, src):
            out += [(Q, True, Nq) for Q, Nq in _off_holes(R, P + (0.5 * tg.TILE_T + 0.004) * Nn, Nn)]
    return out


def _runs(P, Nn, keep):
    """The runs of consecutive kept points of a polyline (at least two points each)."""
    out, cur = [], []
    for i in range(len(P)):
        if keep[i]:
            cur.append(i)
        elif cur:
            out.append(cur); cur = []
    if cur:
        out.append(cur)
    return [(P[c], Nn[c]) for c in out if len(c) >= 2]


def _off_holes(R, P, Nn):
    """A course line without its parts over the openings and outside the outline (the field spans them)."""
    foot = (P - (tg.OFFSET[R.layer] + 0.5 * tg.TILE_T + 0.004) * Nn)[:, :2]
    keep = R.outer_path.contains_points(foot)
    for hp in getattr(R, 'hole_paths', []):
        keep &= ~hp.contains_points(foot)
    return _runs(P, Nn, keep)


def picture_exploded(F, path):
    M, tiles = F['M'], F['tiles']
    step = 3.4
    lay = {name: Layer(i * step) for i, name in enumerate(('falsework', 'rib', 'patch', 'top'))}
    for w in M['walls']:
        for nm in ('L', 'R'):
            V, Fc = profile_mesh(w, nm)
            if V is not None:
                lay['falsework'].faces(V, Fc, (0.86, 0.78, 0.62))
        for st in w['studs']:
            V, Fc = stud_box(w, st); lay['falsework'].faces(V, Fc, (0.62, 0.45, 0.28))
    for L, name in tg.LAYER_NAME.items():
        for t in tiles[L]:
            V, Fc = prism(t)
            lay[name].faces(V, Fc, colour(t), edge=0.55, jitter=0.03, seed=t.id)
    from pictures import V_
    for P0, start, N0 in offset_lines(F['top']):             # the course lines on the faces seen from the eye
        for P, _ in _runs(P0, N0, N0 @ V_ > 0.15):
            lay['top'].line(P, (0.70, 0.08, 0.08), lw=1.4 if start else 0.3)
    fig, ax = plt.subplots(figsize=(13, 20))
    for name in ('falsework', 'rib', 'patch', 'top'):
        lay[name].draw(ax)
    labels = {'falsework': 'falsework: planar stud walls\nunder the ribs',
              'rib': f'layer 1, ribs: {len(tiles[1])} tiles\none tile across the rib,\na knot at every node (dark)',
              'patch': f'layer 2: {len(tiles[2])} tiles\nevery patch filled between the rib bands,\ntwo rows along every rib, knots turned 90 deg',
              'top': f'layer 3, top: {len(tiles[3])} tiles\none running bond on one fitted surface,\ncourses = offsets of the line through the middle (red),\nevery tile cut on the edge line'}
    P3 = np.vstack([t.C for t in tiles[3]])
    xs = proj(P3, 0)[:, 0].min() - 0.5
    for name, L in lay.items():
        y = proj([[0, -3, 1.0]], L.dz)[0, 1]
        ax.text(xs, y, labels[name], ha='right', va='center', fontsize=13, color='0.15')
    ax.set_aspect('equal'); ax.autoscale_view(); ax.axis('off')
    x0, x1 = ax.get_xlim(); ax.set_xlim(x0 - 3.0, x1)
    plt.savefig(path, dpi=100, bbox_inches='tight'); plt.close(fig)


def picture_plans(F, beds, path):
    tiles = F['tiles']
    fig, axs = plt.subplots(2, 2, figsize=(26, 20))
    for ax, L in zip(axs.ravel()[:3], (1, 2, 3)):
        polys, fc = [], []
        for t in tiles[L]:
            O = t.outline(); P = t.centre + np.outer(O[:, 0], t.t) + np.outer(O[:, 1], t.g) + 0.5 * tg.TILE_T * t.n
            polys.append(P[:, :2]); fc.append((0.55, 0.72, 0.85) if t.cut else colour(t))
        ax.add_collection(PolyCollection(polys, facecolors=fc, edgecolors='0.2', linewidths=0.2))
        if L == 3:                                    # the offset lines the courses are laid on, the start line bold
            for P, start, _ in offset_lines(F['top']):
                ax.plot(P[:, 0], P[:, 1], color=(0.75, 0.1, 0.1), lw=1.6 if start else 0.45)
        if L == 2:
            for curves in F.get('network', {}).values():  # the rib network: rib band borders around each fill zone
                for C in curves:
                    ax.plot(C[:, 0], C[:, 1], color=(0.75, 0.1, 0.1), lw=0.8)
        ax.autoscale(); ax.set_aspect('equal')
        ax.set_title(f'layer {L} ({tg.LAYER_NAME[L]}): {len(tiles[L])} tiles, {sum(t.cut for t in tiles[L])} cut (blue)', fontsize=15)
    ax = axs[1, 1]
    polys, val = [], []
    for L in (2, 3):
        pass
    for t in tiles[3]:
        O = t.outline(); P = t.centre + np.outer(O[:, 0], t.t) + np.outer(O[:, 1], t.g)
        polys.append(P[:, :2]); val.append(beds.get(t.id, 0.0) * 1000)
    pc = PolyCollection(polys, array=np.array(val), cmap='magma_r', edgecolors='0.3', linewidths=0.15)
    pc.set_clim(0, 10); ax.add_collection(pc); plt.colorbar(pc, ax=ax, shrink=0.7, label='mm')
    ax.autoscale(); ax.set_aspect('equal')
    ax.set_title('layer 3: how far the surface under a tile departs from the flat tile (taken up by the 10 mm bed)', fontsize=13)
    plt.tight_layout(); plt.savefig(path, dpi=55); plt.close(fig)


# ---------------------------------------------------------------------------------------------- falsework
def falsework_exports(M, out):
    """The falsework as it stands under this tiling run's layer 1 (tiling.falsework_under_tiles): the profile tops on
    the tile undersides. Same files as develop_geometry's export (3D OBJ, 1:1 plan and profile sheets, stud and wall
    lists), so the viewer and the cutting sheets never lag the tiles."""
    import export_fabrication as ef
    os.makedirs(out, exist_ok=True)
    ef.obj(M, os.path.join(out, 'mada_fabrication.obj'))
    ef.dxf_plan(M, os.path.join(out, 'falsework_plan_1to1.dxf'))
    ef.dxf_profiles(M, os.path.join(out, 'falsework_profiles_1to1.dxf'))
    ef.tables(M, out)
    return out


# ---------------------------------------------------------------------------------------------- all
def export_all(F, out):
    os.makedirs(out, exist_ok=True)
    tiles = [t for L in (1, 2, 3) for t in F['tiles'][L]]
    byname = {f'F{f}': R for f, R in F['regions'].items()}; byname['top'] = F['top']
    beds = {t.id: tg.bed_spread(byname[t.region], t) for t in tiles if t.region in byname}
    network = tg.rib_network(F['M'], tg.Surface(F['M'], F['strips'])) if (tg.FILL_LAYER == 1 or tg.RIB_ALONG == 'all') else {}
    F['network'] = network
    nurbs = nurbs_iges(F['M'], os.path.join(out, 'mada_surface_nurbs.igs'), network)
    top = F['top']
    if getattr(top, 'fit_surf', None) is not None:     # the fitted top surface (S level) and its course lines
        w = IgesWriter()
        fs = top.fit_surf
        w.surface(fs.C.shape[0], fs.C.shape[1], 3, 3, fs.ku, fs.kv, fs.control_points())
        for P, _, _ in offset_lines(top):
            w.polyline(P)
        w.write(os.path.join(out, 'mada_top_surface.igs'))
        nurbs['top_surface'] = top.fit_dev
    dxf_tiles(tiles, os.path.join(out, 'mada_tiles_3d.dxf'), network)
    obj_tiles(tiles, os.path.join(out, 'mada_tiles.obj'))
    csv_tiles(tiles, beds, os.path.join(out, 'mada_tiles.csv'))
    picture_exploded(F, os.path.join(out, 'tiling_exploded.png'))
    picture_plans(F, beds, os.path.join(out, 'tiling_plans.png'))
    summary = dict(tile=dict(L=tg.TILE_L, W=tg.TILE_W, T=tg.TILE_T), joint=tg.JOINT, bed=tg.BED, joint_min=tg.JOINT_MIN,
                   bed_min=tg.BED_MIN, nurbs=nurbs, stats=F['tiling_stats'], surface=F['M']['stats'])
    with open(os.path.join(out, 'mada_tiling.json'), 'w') as f:
        json.dump(summary, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))
    print(f'exports in {out}: NURBS fit rms {nurbs["fit_rms_mm"]:.2f} mm, max {nurbs["fit_max_mm"]:.1f} mm')
    fw = falsework_exports(F['M'], os.path.join(out, 'falsework'))
    try:                                              # the laika web viewer's scene, rewritten with every tiling run
        from export_viewer import export_viewer
        export_viewer(out, fabrication_out=fw)
    except Exception as error:
        print(f'viewer scene not written: {error!r}')
    return summary
