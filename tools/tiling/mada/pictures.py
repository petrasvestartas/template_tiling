"""Pictures for develop_geometry.py: exploded view as in FABRICATE Fig. 2b, falsework plan, profile elevations."""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection, LineCollection

import develop_geometry as g
from export_fabrication import free_edges, strip_mesh, stud_box, profile_mesh

# parallel view of FABRICATE p. 25: azimuth 30 deg, elevation 30 deg
A_, B_ = np.radians(30), np.radians(30)
R_ = np.array([np.cos(A_), np.sin(A_), 0.0])
U_ = np.array([-np.sin(A_) * np.sin(B_), np.cos(A_) * np.sin(B_), np.cos(B_)])
V_ = np.cross(R_, U_)                                     # towards the viewer
LIGHT = np.array([-0.4, -0.6, 1.0]); LIGHT /= np.linalg.norm(LIGHT)


def proj(P, dz=0.0):
    P = np.asarray(P, float) + [0, 0, dz]
    return np.column_stack([P @ R_, P @ U_])


class Layer:
    def __init__(self, dz):
        self.dz, self.polys, self.cols, self.ecols, self.depth, self.lines, self.under = dz, [], [], [], [], [], []

    def faces(self, V, F, base, bias=0.0, edge=None, jitter=0.0, seed=0):
        rng = np.random.default_rng(seed)
        V = np.asarray(V, float)
        for f in F:
            P = V[list(f)]
            n = np.cross(P[1] - P[0], P[-1] - P[0]) if len(P) == 3 else np.cross(P[2] - P[0], P[3] - P[1])
            nn = np.linalg.norm(n)
            if nn < 1e-14: continue
            n /= nn
            if n @ V_ < 0: n = -n
            lam = 0.50 + 0.50 * max(0.0, n @ LIGHT) + (jitter * rng.uniform(-1, 1) if jitter else 0.0)
            c = tuple(np.clip(np.array(base) * lam, 0, 1))
            self.polys.append(proj(P, self.dz)); self.cols.append(c)
            self.ecols.append(c if edge is None else tuple(np.clip(np.array(c) * edge, 0, 1)))
            self.depth.append(P.mean(0) @ V_ + bias)

    def line(self, P, color, lw=0.5, ls='-', under=False):
        (self.under if under else self.lines).append((proj(P, self.dz), color, lw, ls))

    def draw(self, ax):
        for P, c, lw, ls in self.under:
            ax.plot(P[:, 0], P[:, 1], color=c, lw=lw, ls=ls, solid_capstyle='round')
        o = np.argsort(self.depth)
        ax.add_collection(PolyCollection([self.polys[i] for i in o], facecolors=[self.cols[i] for i in o],
                                         edgecolors=[self.ecols[i] for i in o], linewidths=0.3))
        for P, c, lw, ls in self.lines:
            ax.plot(P[:, 0], P[:, 1], color=c, lw=lw, ls=ls, solid_capstyle='round')


def tiles(r, pitch=0.06):
    """The first rib layer as tiles: one quad every `pitch` along the rib (tiles laid long side to long side)."""
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(r['P'], axis=0), axis=1))])
    cut = np.append(np.arange(0, s[-1], pitch), s[-1])
    L = np.column_stack([np.interp(cut, s, r['left'][:, j]) for j in range(3)])
    Rr = np.column_stack([np.interp(cut, s, r['right'][:, j]) for j in range(3)])
    return strip_mesh(L, Rr)


def exploded(M, path):
    D, XY, Z, ribs, patches, walls = (M[k] for k in ('D', 'XY', 'Z', 'ribs', 'patches', 'walls'))
    step = 4.6
    lay = {name: Layer(i * step) for i, name in enumerate(('falsework', 'ribs', 'shell', 'network'))}
    # falsework: profiles and studs
    for w in walls:
        for nm in ('L', 'R'):
            V, F = profile_mesh(w, nm)
            if V is not None: lay['falsework'].faces(V, F, (0.86, 0.78, 0.62))
        for st in w['studs']:
            V, F = stud_box(w, st); lay['falsework'].faces(V, F, (0.62, 0.45, 0.28))
    for r in ribs:
        e = free_edges(r)
        if e is not None: lay['falsework'].line(np.column_stack([e[:, :2], 0 * e[:, 2]]), (0.6, 0.6, 0.6), 0.5, under=True)
    # ribs: the strip with its tile joints
    for k, r in enumerate(ribs):
        V, F = tiles(r); lay['ribs'].faces(V, F, (0.86, 0.52, 0.40), edge=0.55, jitter=0.04, seed=k)
    # shell: patches and rib strips
    for f, p in patches.items(): lay['shell'].faces(p['V'], p['T'], (0.95, 0.92, 0.86))
    for r in ribs:
        V, F = strip_mesh(r['left'] + 0.01 * r['N'], r['right'] + 0.01 * r['N']); lay['shell'].faces(V, F, (0.86, 0.52, 0.40), bias=0.05)
    # thrust network
    P3 = np.column_stack([XY, Z]); cls = M['cls']
    for u, v in D['edges']:
        rib = cls[u] != 'F' and cls[v] != 'F'
        lay['network'].line(P3[[u, v]], (0.75, 0.15, 0.10) if rib else (0.25, 0.40, 0.80), 1.1 if rib else 0.6)
    fig, ax = plt.subplots(figsize=(13, 22))
    for name in ('falsework', 'ribs', 'shell', 'network'): lay[name].draw(ax)
    # dashed lines through the supports, as in the paper
    for i in map(int, D['supports']):
        a, b = proj([P3[i]], 0)[0], proj([P3[i]], 3 * step)[0]
        ax.plot([a[0], b[0]], [a[1], b[1]], color='0.55', lw=0.5, ls=(0, (4, 3)), zorder=0)
    labels = {'network': 'thrust network (compas_tna)', 'shell': 'tiled shell: patches + rib strips',
              'ribs': 'ribs: first tile layer, 14 cm tiles\nlaid long side to long side', 'falsework': 'falsework: one planar stud wall\nper rib segment, two masonite profiles'}
    xs = proj(P3, 0)[:, 0].min() - 0.6
    for name, L in lay.items():
        y = proj([[0, -3, 1.2]], L.dz)[0, 1]
        ax.text(xs, y, labels[name], ha='right', va='center', fontsize=13, color='0.15')
    ax.set_aspect('equal'); ax.autoscale_view(); ax.axis('off')
    x0, x1 = ax.get_xlim(); ax.set_xlim(x0 - 3.2, x1)
    plt.savefig(path, dpi=110, bbox_inches='tight'); plt.close(fig)


def assembled(M, path):
    """Ribs on the falsework before the patches are built (assembled, not exploded)."""
    ribs, walls = M['ribs'], M['walls']
    L = Layer(0.0)
    for w in walls:
        for nm in ('L', 'R'):
            V, F = profile_mesh(w, nm)
            if V is not None: L.faces(V, F, (0.86, 0.78, 0.62))
        for st in w['studs']:
            V, F = stud_box(w, st); L.faces(V, F, (0.62, 0.45, 0.28))
    for r in ribs:
        V, F = strip_mesh(r['left_in'], r['right_in']); L.faces(V, F, (0.86, 0.52, 0.40), bias=0.02)
    fig, ax = plt.subplots(figsize=(16, 10)); L.draw(ax)
    ax.set_aspect('equal'); ax.autoscale_view(); ax.axis('off')
    plt.savefig(path, dpi=110, bbox_inches='tight'); plt.close(fig)


def plan(M, path):
    X, ribs, walls, Z, cls = M['X'], M['ribs'], M['walls'], M['Z'], M['cls']
    fig, ax = plt.subplots(figsize=(24, 17))
    x0, y0 = np.floor(X.min(0) - 0.5); x1, y1 = np.ceil(X.max(0) + 0.5)
    for x in np.arange(x0, x1 + 1e-9, 0.5): ax.axvline(x, color='0.88', lw=0.6, zorder=0)
    for y in np.arange(y0, y1 + 1e-9, 0.5): ax.axhline(y, color='0.88', lw=0.6, zorder=0)
    ax.axvline(g.WALL_X, color='0.3', lw=3)
    for r in ribs:
        B = r['A'] + r['L'] * r['d']; ax.plot([r['A'][0], B[0]], [r['A'][1], B[1]], color=(0.8, 0.2, 0.1), lw=0.8, ls=(0, (6, 3)))
        e = free_edges(r)
        if e is not None: ax.plot(e[:, 0], e[:, 1], color=(0.2, 0.35, 0.8), lw=1.2)
    h = g.STUD_D / 2 + g.MASONITE
    for w in walls:
        if w['u1'] <= w['u0']: continue
        A, d, n = w['A'], w['d'], w['n']
        c = np.array([A + w['u0'] * d + h * n, A + w['u1'] * d + h * n, A + w['u1'] * d - h * n, A + w['u0'] * d - h * n])
        ax.fill(c[:, 0], c[:, 1], color=(0.86, 0.78, 0.62), ec=(0.5, 0.4, 0.25), lw=0.8)
        for st in w['studs']:
            c0 = np.array([st['x'], st['y']])
            q = np.array([c0 + a * g.STUD_T / 2 * d + b * g.STUD_D / 2 * n for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
            ax.fill(q[:, 0], q[:, 1], color=(0.55, 0.38, 0.22))
        ang = np.degrees(np.arctan2(d[1], d[0])); rot = ang if -90 < ang <= 90 else ang - 180
        um = 0.5 * (w['u0'] + w['u1']); p = A + um * d + (h + 0.09) * n
        ax.text(p[0], p[1], w['id'], rotation=rot, ha='center', va='center', fontsize=9, color=(0.7, 0.1, 0.05), fontweight='bold')
    for v in sorted(i for i in cls if cls[i] in 'VS'):
        ax.plot(*X[v], marker='+', color='g', ms=9, mew=1.2)
        ax.text(X[v][0] + 0.05, X[v][1] + 0.05, str(v) + (f'\nz {Z[v]:.2f}' if cls[v] == 'S' else ''), fontsize=7, color='g')
    ax.set_aspect('equal'); ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    ax.set_title('Falsework set-out plan (print the DXF at 1:1): stud walls R01-R46 under the straightened ribs (dashed), '
                 'studs dark, shell edge blue, existing wall at x = 0, grid 0.5 m', fontsize=13)
    plt.savefig(path, dpi=80, bbox_inches='tight'); plt.close(fig)


def profiles(M, path):
    walls, ribs = M['walls'], M['ribs']
    n = len(walls); cols = 6; rows = int(np.ceil(n / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 3.2)); axs = axs.ravel()
    for ax, w, r in zip(axs, walls, ribs):
        ax.plot(r['u'], r['P'][:, 2], color='0.6', lw=0.8, ls='--')
        for nm, c in (('L', (0.2, 0.4, 0.8)), ('R', (0.8, 0.25, 0.2))):
            p = w['profiles'][nm]
            if p is None: continue
            ax.fill(np.concatenate([p['u'], p['u'][::-1]]), np.concatenate([p['z'], p['zb'][::-1]]), color=c, alpha=0.22)
            ax.plot(p['u'], p['z'], color=c, lw=1.0, label=f"{nm}: {p['z'].min():.2f}-{p['z'].max():.2f} m")
        for st in w['studs']:
            ax.add_patch(plt.Rectangle((st['u'] - g.STUD_T / 2, 0), g.STUD_T, st['length'], color=(0.55, 0.38, 0.22), alpha=0.85))
        a, e, b = w['seg']
        ax.set_title(f"{w['id']}   node {a} > {b}   {len(w['studs'])} studs", fontsize=10)
        ax.axhline(0, color='k', lw=0.6); ax.set_aspect('equal'); ax.set_xlim(-0.05, 1.85); ax.set_ylim(-0.05, 2.45)
        ax.tick_params(labelsize=7); ax.legend(fontsize=7, loc='upper right', frameon=False)
    for ax in axs[n:]: ax.axis('off')
    fig.suptitle('Falsework walls in elevation (u along the rib from the first node, z up, metres). Dashed: rib centreline on the '
                 'reference surface. Blue / red: left / right masonite profile; their top edges differ by the rib twist. Brown: studs.',
                 fontsize=12)
    plt.tight_layout(rect=(0, 0, 1, 0.985)); plt.savefig(path, dpi=60); plt.close(fig)


def all_pictures(M, out):
    exploded(M, os.path.join(out, 'fabrication_exploded.png'))
    assembled(M, os.path.join(out, 'ribs_on_falsework.png'))
    plan(M, os.path.join(out, 'falsework_plan.png'))
    profiles(M, os.path.join(out, 'falsework_profiles.png'))
