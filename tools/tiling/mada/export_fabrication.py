"""Exports for develop_geometry.py: 3D DXF, 1:1 plan sheet, 1:1 profile sheets, OBJ, CSV, JSON and pictures."""
import csv
import json
import os

import numpy as np
import ezdxf
from ezdxf.enums import TextEntityAlignment
from ezdxf.render import MeshBuilder

import develop_geometry as g

MC = TextEntityAlignment.MIDDLE_CENTER
ML = TextEntityAlignment.MIDDLE_LEFT


def free_edges(r):
    """Shell edge along a rib with a patch on one side only (outer boundary or opening): the strip edge on the free side."""
    if r['sides'] == [True, False]: return r['right']
    if r['sides'] == [False, True]: return r['left']
    return None


def strip_mesh(Lp, Rp):
    V = np.vstack([Lp, Rp]); n = len(Lp)
    F = [[i, i + 1, n + i + 1, n + i] for i in range(n - 1)]
    return V, F


def stud_box(w, st):
    """Corners of a stud: STUD_T along the wall, STUD_D across, from the floor to its length."""
    c = np.array([st['x'], st['y']]); d, n = w['d'], w['n']
    pts = []
    for z in (0.0, st['length']):
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            p = c + a * g.STUD_T / 2 * d + b * g.STUD_D / 2 * n; pts.append([p[0], p[1], z])
    V = np.array(pts)
    F = [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    return V, F


def profile_outline(w, name):
    """Closed outline of a masonite profile in 3D (in its vertical plane) and in its own 2D frame (u, z)."""
    p = w['profiles'][name]
    if p is None: return None, None
    sgn = 1 if name == 'L' else -1
    u2 = np.concatenate([p['u'], p['u'][::-1]]); z2 = np.concatenate([p['z'], p['zb'][::-1]])
    xy = w['A'] + np.outer(u2, w['d']) + sgn * g.E_PROFILE * w['n']
    return np.column_stack([xy, z2]), np.column_stack([u2, z2])


def profile_mesh(w, name):
    """The profile board as a thin solid (MASONITE thick) for the OBJ / DXF model."""
    p = w['profiles'][name]
    if p is None: return None, None
    sgn = 1 if name == 'L' else -1; n = len(p['u']); V = []; F = []
    for off in (-g.MASONITE / 2, g.MASONITE / 2):
        xy = w['A'] + np.outer(p['u'], w['d']) + (sgn * g.E_PROFILE + off) * w['n']
        V += [np.column_stack([xy, p['z']]), np.column_stack([xy, p['zb']])]
    V = np.vstack(V)                       # blocks: front top, front bottom, back top, back bottom
    ft, fb, bt, bb = 0, n, 2 * n, 3 * n
    for i in range(n - 1):
        F += [[ft + i, ft + i + 1, fb + i + 1, fb + i], [bt + i, bb + i, bb + i + 1, bt + i + 1],
              [ft + i, bt + i, bt + i + 1, ft + i + 1], [fb + i, fb + i + 1, bb + i + 1, bb + i]]
    F += [[ft, fb, bb, bt], [ft + n - 1, bt + n - 1, bb + n - 1, fb + n - 1]]
    return V, F


def add_mesh(msp, V, F, layer):
    mb = MeshBuilder(); mb.vertices = [tuple(map(float, v)) for v in V]; mb.faces = [list(map(int, f)) for f in F]
    mb.render_polyface(msp, dxfattribs={'layer': layer})


def text(msp, s, pos, h, layer, align=MC, rot=0.0):
    t = msp.add_text(s, height=h, rotation=rot, dxfattribs={'layer': layer}); t.set_placement(tuple(map(float, pos)), align=align)


# ------------------------------------------------------------------------------------------------ 3D model
def dxf_3d(M, path):
    D, XY, Z, X, segs, ribs, patches, walls = (M[k] for k in ('D', 'XY', 'Z', 'X', 'segs', 'ribs', 'patches', 'walls'))
    doc = ezdxf.new('R2010', units=6, setup=True); msp = doc.modelspace()
    layers = [('THRUST_NETWORK', 5), ('RIB_CENTRE', 1), ('RIB_STRIP', 30), ('RIB_UNDERSIDE', 32), ('PATCH_CURVES', 3),
              ('SHELL_PATCHES', 9), ('SHELL_EDGE', 7), ('FALSEWORK_PROFILES', 40), ('FALSEWORK_STUDS', 42), ('LABELS', 7)]
    for name, col in layers: doc.layers.add(name, color=col)
    P3 = np.column_stack([XY, Z])
    for u, v in D['edges']: msp.add_line(tuple(P3[u]), tuple(P3[v]), dxfattribs={'layer': 'THRUST_NETWORK'})
    for k, r in enumerate(ribs):
        msp.add_polyline3d([tuple(p) for p in r['P']], dxfattribs={'layer': 'RIB_CENTRE'})
        V, F = strip_mesh(r['left'], r['right']); add_mesh(msp, V, F, 'RIB_STRIP')
        V, F = strip_mesh(r['left_in'], r['right_in']); add_mesh(msp, V, F, 'RIB_UNDERSIDE')
        e = free_edges(r)
        if e is not None: msp.add_polyline3d([tuple(p) for p in e], dxfattribs={'layer': 'SHELL_EDGE'})
        m = len(r['u']) // 2
        text(msp, f'R{k + 1:02d}', r['P'][m] + [0, 0, 0.08], 0.06, 'LABELS')
    for f, p in patches.items():
        add_mesh(msp, p['V'], p['T'], 'SHELL_PATCHES')
        for C in p['curves']: msp.add_polyline3d([tuple(q) for q in C], dxfattribs={'layer': 'PATCH_CURVES'})
    for w in walls:
        for nm in ('L', 'R'):
            O3, _ = profile_outline(w, nm)
            if O3 is not None: msp.add_polyline3d([tuple(p) for p in O3], close=True, dxfattribs={'layer': 'FALSEWORK_PROFILES'})
        for st in w['studs']:
            V, F = stud_box(w, st); add_mesh(msp, V, F, 'FALSEWORK_STUDS')
    doc.saveas(path)


# ------------------------------------------------------------------------------------------------ 1:1 floor plan
def dxf_plan(M, path):
    D, XY, Z, X, segs, ribs, walls, cls = (M[k] for k in ('D', 'XY', 'Z', 'X', 'segs', 'ribs', 'walls', 'cls'))
    doc = ezdxf.new('R2010', units=6, setup=True); msp = doc.modelspace()
    for name, col in [('GRID', 8), ('EXISTING_WALL', 7), ('RIB_CENTRE', 1), ('SHELL_OUTLINE', 5), ('WALL_FOOTPRINT', 40),
                      ('STUDS', 42), ('STUD_LENGTHS', 7), ('WALL_IDS', 1), ('REFERENCE_MARKS', 3)]:
        doc.layers.add(name, color=col)
    x0, y0 = np.floor(X.min(0) - 0.5); x1, y1 = np.ceil(X.max(0) + 0.5)
    for x in np.arange(x0, x1 + 1e-9, 0.5):
        msp.add_line((x, y0), (x, y1), dxfattribs={'layer': 'GRID'}); text(msp, f'x {x:.1f}', (x, y1 + 0.08), 0.05, 'GRID')
    for y in np.arange(y0, y1 + 1e-9, 0.5):
        msp.add_line((x0, y), (x1, y), dxfattribs={'layer': 'GRID'}); text(msp, f'y {y:.1f}', (x0 - 0.2, y), 0.05, 'GRID')
    msp.add_line((g.WALL_X, y0), (g.WALL_X, y1), dxfattribs={'layer': 'EXISTING_WALL'})
    for k, r in enumerate(ribs):
        msp.add_line(tuple(r['A']), tuple(r['A'] + r['L'] * r['d']), dxfattribs={'layer': 'RIB_CENTRE', 'linetype': 'DASHED'})
        e = free_edges(r)
        if e is not None: msp.add_lwpolyline([tuple(p[:2]) for p in e], dxfattribs={'layer': 'SHELL_OUTLINE'})
    h = g.STUD_D / 2 + g.MASONITE
    for w in walls:
        if w['u1'] <= w['u0']: continue
        A, d, n = w['A'], w['d'], w['n']
        c = [A + w['u0'] * d + h * n, A + w['u1'] * d + h * n, A + w['u1'] * d - h * n, A + w['u0'] * d - h * n]
        msp.add_lwpolyline([tuple(p) for p in c], close=True, dxfattribs={'layer': 'WALL_FOOTPRINT'})
        ang = np.degrees(np.arctan2(d[1], d[0]))
        um = 0.5 * (w['u0'] + w['u1']); rot = ang if -90 < ang <= 90 else ang - 180
        text(msp, f"{w['id']}  {w['seg'][0]} > {w['seg'][2]}", A + um * d + (h + 0.07) * n, 0.05, 'WALL_IDS', rot=rot)
        for i, st in enumerate(w['studs']):
            c0 = np.array([st['x'], st['y']])
            q = [c0 + a * g.STUD_T / 2 * d + b * g.STUD_D / 2 * n for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            msp.add_lwpolyline([tuple(p) for p in q], close=True, dxfattribs={'layer': 'STUDS'})
            text(msp, f"{i + 1}: {st['length'] * 1000:.0f}", c0 - (h + 0.06) * n, 0.03, 'STUD_LENGTHS', rot=rot)
    for v in sorted(i for i in M['cls'] if M['cls'][i] in 'VS'):
        p = X[v]; s = 0.05
        msp.add_line(tuple(p - [s, 0]), tuple(p + [s, 0]), dxfattribs={'layer': 'REFERENCE_MARKS'})
        msp.add_line(tuple(p - [0, s]), tuple(p + [0, s]), dxfattribs={'layer': 'REFERENCE_MARKS'})
        lab = f'node {v}  ({p[0]:.3f}, {p[1]:.3f})' + (f'  support z {Z[v]:.2f}' if M['cls'][v] == 'S' else f'  z {Z[v]:.2f}')
        text(msp, lab, p + [0.06, 0.06], 0.03, 'REFERENCE_MARKS', align=ML)
    doc.saveas(path)


# ------------------------------------------------------------------------------------------------ 1:1 profiles
def dxf_profiles(M, path, cols=6, cell=(2.2, 5.4)):
    walls = M['walls']
    doc = ezdxf.new('R2010', units=6, setup=True); msp = doc.modelspace()
    for name, col in [('PROFILE_CUT', 40), ('STUD_POSITIONS', 42), ('FLOOR_LINE', 8), ('LABELS', 7), ('HEIGHTS', 3)]:
        doc.layers.add(name, color=col)
    for k, w in enumerate(walls):
        ox, oy = (k % cols) * cell[0], -(k // cols) * cell[1]
        for j, nm in enumerate(('L', 'R')):
            _, O2 = profile_outline(w, nm)
            base = np.array([ox, oy + (1 - j) * cell[1] / 2])
            side = 'left' if nm == 'L' else 'right'
            text(msp, f"{w['id']}-{nm}  ({side} face, node {w['seg'][0]} at u = 0, node {w['seg'][2]} at u = {M['ribs'][k]['L']:.3f})",
                 base + [0, -0.12], 0.04, 'LABELS', align=ML)
            msp.add_line(tuple(base), tuple(base + [M['ribs'][k]['L'], 0]), dxfattribs={'layer': 'FLOOR_LINE'})
            if O2 is None:
                text(msp, 'no profile (rib on the floor)', base + [0.1, 0.1], 0.04, 'LABELS', align=ML); continue
            msp.add_lwpolyline([tuple(base + p) for p in O2], close=True, dxfattribs={'layer': 'PROFILE_CUT'})
            p = w['profiles'][nm]
            for i, st in enumerate(w['studs']):
                for du in (-g.STUD_T / 2, g.STUD_T / 2):
                    msp.add_line(tuple(base + [st['u'] + du, 0]), tuple(base + [st['u'] + du, st['length']]),
                                 dxfattribs={'layer': 'STUD_POSITIONS'})
                ztop = float(np.interp(st['u'], p['u'], p['z']))
                text(msp, f"{i + 1}: top {ztop * 1000:.0f}", base + [st['u'], ztop + 0.05], 0.025, 'HEIGHTS', rot=90.0)
    doc.saveas(path)


# ------------------------------------------------------------------------------------------------ OBJ
def obj(M, path):
    ribs, patches, walls = M['ribs'], M['patches'], M['walls']
    lines, off = [], 1
    def put(name, V, F):
        nonlocal off
        lines.append(f'g {name}')
        lines.extend('v %.5f %.5f %.5f' % tuple(v) for v in V)
        lines.extend('f ' + ' '.join(str(off + i) for i in f) for f in F)
        off += len(V)
    for f, p in patches.items(): put(f'patch_{f}', p['V'], p['T'])
    for k, r in enumerate(ribs):
        put(f'rib_strip_R{k + 1:02d}', *strip_mesh(r['left'], r['right']))
        put(f'rib_underside_R{k + 1:02d}', *strip_mesh(r['left_in'], r['right_in']))
    for w in walls:
        for nm in ('L', 'R'):
            V, F = profile_mesh(w, nm)
            if V is not None: put(f"profile_{w['id']}-{nm}", V, F)
        for i, st in enumerate(w['studs']): put(f"stud_{w['id']}-{i + 1}", *stud_box(w, st))
    open(path, 'w').write('# MADA ribbed tile vault: shell patches, rib strips, rib undersides, falsework (metres, z up)\n' + '\n'.join(lines) + '\n')


# ------------------------------------------------------------------------------------------------ CSV / JSON
def tables(M, out):
    walls, ribs, Z = M['walls'], M['ribs'], M['Z']
    with open(os.path.join(out, 'falsework_studs.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh); wr.writerow(['wall', 'stud', 'x_m', 'y_m', 'u_m', 'length_mm'])
        for w in walls:
            for i, st in enumerate(w['studs']):
                wr.writerow([w['id'], i + 1, f"{st['x']:.3f}", f"{st['y']:.3f}", f"{st['u']:.3f}", f"{st['length'] * 1000:.0f}"])
    with open(os.path.join(out, 'falsework_walls.csv'), 'w', newline='') as fh:
        wr = csv.writer(fh)
        wr.writerow(['wall', 'from_node', 'mid_node', 'to_node', 'x_from', 'y_from', 'x_to', 'y_to', 'rib_length_m',
                     'wall_from_u_m', 'wall_to_u_m', 'studs', 'left_top_min_m', 'left_top_max_m', 'right_top_min_m',
                     'right_top_max_m', 'rib_twist_deg'])
        for w, r in zip(walls, ribs):
            a, e, b = w['seg']; B = r['A'] + r['L'] * r['d']
            pl, pr = w['profiles']['L'], w['profiles']['R']
            mm = lambda p, f: f'{f(p["z"]):.3f}' if p is not None else ''
            wr.writerow([w['id'], a, '' if e is None else e, b, f"{r['A'][0]:.3f}", f"{r['A'][1]:.3f}", f'{B[0]:.3f}', f'{B[1]:.3f}',
                         f"{r['L']:.3f}", f"{w['u0']:.3f}", f"{w['u1']:.3f}", len(w['studs']), mm(pl, np.min), mm(pl, np.max),
                         mm(pr, np.min), mm(pr, np.max), f"{np.degrees(np.ptp(np.arctan(r['sigma']))):.1f}"])
    J = dict(units='m', parameters={k: getattr(g, k) for k in ('RIB_WIDTH', 'TILE_L', 'TILE_W', 'TILE_T', 'JOINT', 'BED', 'FILL_LAYERS', 'RIB_LAYERS', 'STUD_T', 'STUD_D',
                                                               'MASONITE', 'STUD_SPACING', 'PROFILE_DEPTH', 'TOP_CLEAR', 'MIN_STUD',
                                                               'END_MARGIN', 'H_RIB', 'H_PATCH', 'CURVE_FREE', 'SLOPE_STEP', 'SLOPE_SMOOTH')},
             stats=M['stats'], node_class={str(k): v for k, v in sorted(M['cls'].items())},
             nodes_straightened=np.column_stack([M['X'], Z]).round(5).tolist(),
             ribs=[dict(id=f'R{k + 1:02d}', nodes=[a, e, b], u=r['u'].round(5).tolist(), centre=r['P'].round(5).tolist(),
                        left=r['left'].round(5).tolist(), right=r['right'].round(5).tolist(),
                        underside_left=r['left_in'].round(5).tolist(), underside_right=r['right_in'].round(5).tolist(),
                        cross_slope=r['sigma'].round(5).tolist()) for k, ((a, e, b), r) in enumerate(zip(M['segs'], ribs))],
             continuous_ribs=[[f'R{k + 1:02d}' + ('<' if rev else '') for k, rev in ch] for ch in M['lines']],
             patches=[dict(centre=int(f), boundary=list(map(int, p['poly'])), vertices=p['V'].round(5).tolist(), triangles=p['T'].tolist())
                      for f, p in M['patches'].items()],
             walls=[dict(id=w['id'], nodes=list(w['seg']), u0=w['u0'], u1=w['u1'], origin=list(map(float, w.get('A', [0, 0]))),
                         direction=list(map(float, w.get('d', [0, 0]))), left_normal=list(map(float, w.get('n', [0, 0]))),
                         profiles={nm: (None if p is None else dict(u=p['u'].round(5).tolist(), top=p['z'].round(5).tolist(),
                                                                    bottom=p['zb'].round(5).tolist())) for nm, p in w['profiles'].items()},
                         studs=w['studs']) for w in walls])
    json.dump(J, open(os.path.join(out, 'mada_fabrication.json'), 'w'))


def export_all(M, out):
    os.makedirs(out, exist_ok=True)
    dxf_3d(M, os.path.join(out, 'mada_fabrication_3d.dxf'))
    dxf_plan(M, os.path.join(out, 'falsework_plan_1to1.dxf'))
    dxf_profiles(M, os.path.join(out, 'falsework_profiles_1to1.dxf'))
    obj(M, os.path.join(out, 'mada_fabrication.obj'))
    tables(M, out)
    import pictures
    pictures.all_pictures(M, out)
    print('7. export: written to', out)
