"""Two ways to tile one shell patch with flat tiles in running bond, measured the same way.

sdf_tiles   the course field: the geodesic distance d from the patch's lowest side, its level sets
            d = (k + 1/2) pitch as course lines; each course laid from its own start with whole tiles, every second
            course started half a tile on. place='curve' puts a tile's centre on its course line, its long axis
            along the line's tangent there; place='band' fits it between the two neighbouring level sets
            d = k pitch and (k + 1) pitch (the bed joint lines), centred in that band.
bff_tiles   Boundary First Flattening (bff.py): the patch flattened conformally, its lowest side straight (or every
            boundary edge at its length), a regular running bond grid laid in the plane parallel to that side and its
            tile centres and directions mapped back onto the surface.

A tile is a rigid 140 x 65 mm rectangle at mid thickness: centre c, long axis x, normal n (the surface normal at c).
measure() reads the same numbers off either layout: joint widths between neighbours (bed and head), collisions,
straight joints (a head joint within 20 mm of one in the course above), tiles cut by the patch outline, corner lift
off the surface (bed thickness change) and the kink between neighbouring tiles.
"""
import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from matplotlib.path import Path
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

import bff
import geodesic

TILE_L, TILE_W, JOINT = 0.140, 0.065, 0.006
PITCH_ALONG, PITCH_ACROSS = TILE_L + JOINT, TILE_W + JOINT


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def vertex_normals(V, T):
    N = np.zeros_like(V)
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    for i in range(3):
        np.add.at(N, T[:, i], fn)
    N = unit(N)
    return N * np.sign(N[:, 2:3] + 1e-12)


def lowest_side(sides, V):
    """The source of the courses, as built (petras's photo study): the lowest long side of the patch."""
    lmax = max(sd['length'] for sd in sides)
    long_sides = [sd for sd in sides if sd['length'] >= max(0.15, 0.5 * lmax)]
    return min(long_sides, key=lambda sd: V[sd['idx'], 2].mean())


class Patch:
    """One shell patch: its mesh (a height field over the plan), the plan outline and an evaluator of the surface."""

    def __init__(self, V, T, nb, source_idx):
        self.V, self.T, self.nb = np.asarray(V, float), np.asarray(T, int), nb
        self.N = vertex_normals(self.V, self.T)
        self.source = np.asarray(source_idx)
        self.outline = Polygon(self.V[:nb, :2])
        self.plan = Triangulation(self.V[:, 0], self.V[:, 1], self.T)
        self.z = LinearTriInterpolator(self.plan, self.V[:, 2])
        self.nrm = [LinearTriInterpolator(self.plan, self.N[:, i]) for i in range(3)]
        self.tree = cKDTree(self.V[:, :2])

    def lift(self, xy):
        """Points on the surface above plan points xy, with their normals; outside the patch on the tangent plane of
        the nearest vertex (a tile that runs over the outline before it is cut)."""
        xy = np.atleast_2d(xy)
        z = np.asarray(self.z(xy[:, 0], xy[:, 1]).filled(np.nan))
        n = np.column_stack([np.asarray(f(xy[:, 0], xy[:, 1]).filled(np.nan)) for f in self.nrm])
        out = np.isnan(z)
        if out.any():
            near = self.tree.query(xy[out])[1]
            Nn, Vn = self.N[near], self.V[near]
            z[out] = Vn[:, 2] - ((xy[out] - Vn[:, :2]) * Nn[:, :2]).sum(1) / Nn[:, 2]
            n[out] = Nn
        return np.column_stack([xy, z]), unit(n)


def frame(c, x, n):
    """A tile's frame: centre c, long axis x made perpendicular to the normal n."""
    x = unit(x - (x @ n) * n)
    return dict(c=c, x=x, y=np.cross(n, x), n=n)


def corners(t):
    a, b = 0.5 * TILE_L, 0.5 * TILE_W
    return np.array([t['c'] + sa * a * t['x'] + sb * b * t['y'] for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


# ---------------------------------------------------------------------------------------------- course field (SDF)
def level_lines(patch, d, level):
    """Level set d = level as plan polylines (marching triangles on the plan triangulation), lifted onto the surface."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig = plt.figure()
    cs = plt.tricontour(patch.plan, d, levels=[level])
    segs = cs.allsegs[0]
    plt.close(fig)
    lines = []
    for s in segs:
        if len(s) < 3:
            continue
        P, _ = patch.lift(s)
        P = P[~np.isnan(P[:, 2])]
        if len(P) >= 3:
            lines.append(P)
    return lines


def extend(P, e=TILE_L):
    """A course line carried on straight past both ends by e (its tiles run over the outline, then are cut)."""
    a = unit(P[0] - P[1]); b = unit(P[-1] - P[-2])
    return np.vstack([P[0] + e * a, P, P[-1] + e * b])


def arclength(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def at(P, s, x):
    return np.column_stack([np.interp(x, s, P[:, i]) for i in range(3)])


def extended_distance(patch, S, run_on, h=0.02):
    """Geodesic distance from the lowest side carried on straight (in plan) for run_on past both its ends, on the
    shell surface S around the patch: a mesh of S over the patch outline grown by run_on, Steiner-point shortest paths
    on it (the heat method lost 7 % of the distance on this plan-Delaunay mesh), read back at the patch vertices.
    Without the run-on the level sets wrap round the side's two ends in circles."""
    from scipy.spatial import Delaunay
    region = patch.outline.buffer(run_on)
    x0, y0, x1, y1 = region.bounds
    X, Y = np.meshgrid(np.arange(x0, x1 + h, h), np.arange(y0, y1 + h, h))
    G = np.column_stack([X.ravel(), Y.ravel()])
    G = G[Path(np.array(region.exterior.coords)).contains_points(G)]
    src = patch.V[patch.source, :2]
    a, b = unit(src[0] - src[1]), unit(src[-1] - src[-2])
    ext = np.vstack([src[0] + np.outer(np.arange(run_on, 0, -h), a), src, src[-1] + np.outer(np.arange(h, run_on + h, h), b)])
    G = np.vstack([ext, G[cKDTree(ext).query(G)[0] > 0.5 * h]])
    Tg = Delaunay(G).simplices
    Tg = Tg[Path(np.array(region.exterior.coords)).contains_points(G[Tg].mean(1))]
    Vg = S.point(G)
    d = geodesic.steiner(Vg, Tg, np.arange(len(ext)), m=4)
    used = np.unique(Tg)
    return LinearNDInterpolator(G[used], d[used])(patch.V[:, :2])


def sdf_tiles(patch, place='curve', S=None, run_on=0.0, phase='own'):
    """Tiles along the level sets of the geodesic distance from the lowest side (run_on > 0: the side carried on
    past its ends on S, see extended_distance). phase='own': every course starts at its own end; 'transversal': the
    head joints are measured from where each course passes closest to the middle of the lowest side (a line across
    the courses), so every course is half a tile off the one below there."""
    if run_on > 0:
        d = extended_distance(patch, S, run_on)
    else:
        d = geodesic.heat_idt(patch.V, patch.T, patch.source)
    tiles, courses = [], []
    k = 0
    while True:
        mids = level_lines(patch, d, (k + 0.5) * PITCH_ACROSS)
        if not mids:
            break
        lower = level_lines(patch, d, k * PITCH_ACROSS) if k > 0 else [patch.V[patch.source]]
        upper = level_lines(patch, d, (k + 1) * PITCH_ACROSS)
        for P in mids:
            if (P[-1] - P[0]) @ (patch.V[patch.source[-1]] - patch.V[patch.source[0]]) < 0:
                P = P[::-1]                                # every course runs the same way as the lowest side
            courses.append(P)
            P = extend(P)
            s = arclength(P) - TILE_L
            if phase == 'own':
                # whole tiles from the course's start, every second course half a tile on (running bond)
                start = -0.5 * TILE_L if k % 2 else 0.0
                centres = np.arange(start + 0.5 * TILE_L, s[-1] - TILE_L + 0.5 * TILE_L, PITCH_ALONG)
            else:
                mid = patch.V[patch.source[len(patch.source) // 2]]
                s0 = s[np.argmin(np.linalg.norm(P - mid, axis=1))] + (0.5 * PITCH_ALONG if k % 2 else 0.0)
                centres = s0 + PITCH_ALONG * np.arange(-int((s0 - s[0]) / PITCH_ALONG) - 1, int((s[-1] - s0) / PITCH_ALONG) + 2)
                centres = centres[(centres > s[0] + 0.5 * TILE_L) & (centres < s[-1] - 0.5 * TILE_L)]
            for sc in centres:
                c = at(P, s, [sc])[0]
                ends = at(P, s, [sc - 0.5 * TILE_L, sc + 0.5 * TILE_L])
                _, n = patch.lift(c[:2])
                if place == 'curve':
                    tan = at(P, s, [sc + 0.005])[0] - at(P, s, [sc - 0.005])[0]
                    tiles.append(dict(frame(c, tan, n[0]), course=k))
                else:
                    band = []
                    for E in ends:
                        near = []
                        for L in (lower, upper):
                            if L:
                                Q = np.vstack([extend(R, 0.5 * TILE_L) for R in L])
                                near.append(Q[np.argmin(np.linalg.norm(Q - E, axis=1))])
                            else:
                                near.append(None)              # the last course: no line above, mirror the one below
                        if near[1] is None:
                            near[1] = 2 * E - near[0]
                        band += near
                    band = np.array(band)
                    cb = band.mean(0)
                    xb = (band[2] - band[0]) + (band[3] - band[1])
                    cb, nb = patch.lift(cb[:2])
                    tiles.append(dict(frame(cb[0], xb, nb[0]), course=k))
        k += 1
    return tiles, dict(d=d, courses=courses)


# ---------------------------------------------------------------------------------------------- BFF
def bff_tiles(patch, straight=True):
    """A running bond grid in the BFF plane, parallel to the lowest side, mapped back onto the surface."""
    uv, u = bff.flatten(patch.V, patch.T, straight=patch.source if straight else None)
    # turn the plane so the lowest side runs along +x at y = 0, the patch above it
    a, b = uv[patch.source[0]], uv[patch.source[-1]]
    ex = unit(b - a)
    R = np.array([ex, [-ex[1], ex[0]]])
    uv = (uv - a) @ R.T
    if uv[:, 1].mean() < 0:
        uv[:, 1] *= -1
        uv[:, 0] *= -1
    y0 = uv[patch.source, 1].min()
    tri = Triangulation(uv[:, 0], uv[:, 1], patch.T)
    find = tri.get_trifinder()
    tree = cKDTree(uv)
    tri_of = np.zeros(len(uv), int)
    tri_of[patch.T.ravel()] = np.repeat(np.arange(len(patch.T)), 3)

    def lift(q):
        """Plane points to the surface: the affine map of the triangle they fall in (outside: of the triangle at the
        nearest vertex, so a tile over the outline is carried on before it is cut)."""
        q = np.atleast_2d(q)
        f = find(q[:, 0], q[:, 1])
        out = f < 0
        if out.any():
            f[out] = tri_of[tree.query(q[out])[1]]
        P = np.zeros((len(q), 3))
        for r, (pt, fi) in enumerate(zip(q, f)):
            a, b, c = patch.T[fi]
            Muv = np.column_stack([uv[b] - uv[a], uv[c] - uv[a]])
            w = np.linalg.solve(Muv, pt - uv[a])
            P[r] = patch.V[a] + w[0] * (patch.V[b] - patch.V[a]) + w[1] * (patch.V[c] - patch.V[a])
        return P

    tiles = []
    xmin, xmax = uv[:, 0].min() - TILE_L, uv[:, 0].max() + TILE_L
    k = 0
    while y0 + k * PITCH_ACROSS < uv[:, 1].max():
        y = y0 + (k + 0.5) * PITCH_ACROSS
        start = xmin - (0.5 * PITCH_ALONG if k % 2 else 0.0)
        for x in np.arange(start, xmax, PITCH_ALONG):
            q = np.array([[x, y], [x - 0.5 * TILE_L, y], [x + 0.5 * TILE_L, y]])
            if find(q[:, 0], q[:, 1]).max() < 0 and tree.query(q[0])[0] > TILE_L:
                continue                                   # wholly off the patch
            P = lift(q)
            c, n = patch.lift(P[0, :2])
            tiles.append(dict(frame(c[0], P[2] - P[1], n[0]), course=k))
        k += 1
    return tiles, dict(uv=uv, u=u)


# ---------------------------------------------------------------------------------------------- measuring
def measure(patch, tiles, near=0.020):
    """The same numbers for any layout; one record per tile (cut, lift) and per neighbouring pair (gap, kind, kink)."""
    C = np.array([t['c'] for t in tiles])
    Q = [corners(t) for t in tiles]

    # cut by the outline: the plan footprint of a tile against the patch outline
    cut, kept = np.zeros(len(tiles), bool), np.ones(len(tiles), bool)
    for i, q in enumerate(Q):
        fp = Polygon(q[:, :2])
        inside = fp.intersection(patch.outline).area / fp.area
        cut[i] = inside < 0.999
        kept[i] = inside > 0.02
    # lift: how far the tile corners stand off the surface (the mortar bed under them changes by this much)
    lift = np.zeros(len(tiles))
    for i, (t, q) in enumerate(zip(tiles, Q)):
        S, _ = patch.lift(q[:, :2])
        off = (q - S) @ t['n']
        off = off[~np.isnan(off)]
        lift[i] = np.ptp(off) if len(off) else 0.0

    # pairs: gap in the plane between the two tiles, measured on the outline-cut pieces
    tree = cKDTree(C)
    pairs = []
    for i, j in tree.query_pairs(TILE_L + 0.03):
        if not (kept[i] and kept[j]):
            continue
        A, B = tiles[i], tiles[j]
        n = unit(A['n'] + B['n'])
        o = 0.5 * (A['c'] + B['c'])
        ex = unit(A['x'] - (A['x'] @ n) * n); ey = np.cross(n, ex)
        pa = Polygon([((p - o) @ ex, (p - o) @ ey) for p in Q[i]])
        pb = Polygon([((p - o) @ ex, (p - o) @ ey) for p in Q[j]])
        overlap = pa.intersection(pb).area
        gap = -np.sqrt(overlap) if overlap > 1e-8 else pa.distance(pb)
        if gap > near:
            continue
        v = B['c'] - A['c']
        kind = 'head' if abs(v @ A['x']) / PITCH_ALONG > abs(v @ A['y']) / PITCH_ACROSS else 'bed'
        kink = np.degrees(np.arccos(np.clip(A['n'] @ B['n'], -1, 1)))
        pairs.append((i, j, gap, kind, kink))

    # straight joints: a head joint of a tile closer than 20 mm (along the course) to a head joint of the course above
    straight = 0
    heads = 0
    for i, j, gap, kind, _ in pairs:
        if kind != 'bed':
            continue
        A, B = tiles[i], tiles[j]
        xa = np.array([-0.5, 0.5]) * TILE_L
        xb = np.array([((q - A['c']) @ A['x']) for q in (B['c'] - 0.5 * TILE_L * B['x'], B['c'] + 0.5 * TILE_L * B['x'])])
        for e in xa:
            if abs(e) < 0.5 * TILE_L + 1e-9 and cut[i]:
                continue
            heads += 1
            if np.min(np.abs(xb - e)) < 0.020:
                straight += 1
    bed = np.array([p[2] for p in pairs if p[3] == 'bed'])
    head = np.array([p[2] for p in pairs if p[3] == 'head'])
    kinks = np.array([p[4] for p in pairs])
    return dict(tiles=int(kept.sum()), whole=int((kept & ~cut).sum()), cut=int((kept & cut).sum()),
                bed=bed, head=head, collisions=int(sum(p[2] < 0 for p in pairs)),
                tight=int(sum(0 <= p[2] < 0.005 for p in pairs)), straight=straight, lift=lift[kept], kink=kinks,
                kept=kept, cutmask=cut)


def open_bed(patch, tiles, kept, reach=0.10):
    """Open bed joints: per tile, the gap to the nearest tile above it in its course direction (over 15 mm: a hole a
    mason fills with mortar or a cut tile)."""
    C = np.array([t['c'] for t in tiles])
    tree = cKDTree(C)
    gaps = []
    for i, t in enumerate(tiles):
        if not kept[i]:
            continue
        probe = t['c'] + (0.5 * TILE_W + 0.5 * reach) * t['y']
        if not Path(patch.V[:patch.nb, :2]).contains_point(probe[:2]):
            continue
        idx = [j for j in tree.query_ball_point(t['c'], TILE_L + reach) if j != i and kept[j]]
        best = reach
        for j in idx:
            v = C[j] - t['c']
            if v @ t['y'] <= 0 or abs(v @ t['x']) > 0.5 * TILE_L + 0.5 * TILE_L:
                continue
            best = min(best, abs(v @ t['y']) - TILE_W)
        gaps.append(best)
    return np.array(gaps)
