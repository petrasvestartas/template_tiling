"""Flat tiles laid past the outline of a surface, then cut exactly at it.

A tile is a rigid flat box (length x width x thickness, 140 x 65 x 20 mm in the MADA vault), laid on the tangent
plane of the surface at its centre. The bond is drawn in a chart of the surface: ``a`` is the arc length along
a course, ``b`` the arc length across the courses from a reference line, so a course of width ``pitch`` is the
band ``k * pitch <= b < (k + 1) * pitch`` everywhere. The chart covers the surface grown past its outline, so
the bond runs over the edge. Every tile that crosses the outline is cut through its whole thickness by the
outline (a plan polygon, cut plumb, and planes such as the floor or a groin mitre); every piece is kept,
tiles inside are never cut, tiles outside are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
from shapely.geometry import MultiPolygon, Polygon, box
from shapely.geometry.polygon import orient


# ============================================================================
# Surface and chart
# ============================================================================
class GridSurface:
    """A surface given by a dense (nu, nv, 3) grid of points on uniform parameters in [0, 1]^2."""

    def __init__(self, samples: np.ndarray):
        self.p = np.asarray(samples, dtype=float)
        self.nu, self.nv = self.p.shape[:2]
        n = np.cross(np.gradient(self.p, axis=0), np.gradient(self.p, axis=1))
        self.n = n / np.linalg.norm(n, axis=2, keepdims=True)

    @classmethod
    def from_function(cls, fn: Callable[[np.ndarray, np.ndarray], np.ndarray], nu: int = 361, nv: int = 361):
        u, v = np.meshgrid(np.linspace(0.0, 1.0, nu), np.linspace(0.0, 1.0, nv), indexing="ij")
        return cls(fn(u, v))

    def bilinear(self, field: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        fu = np.clip(u, 0.0, 1.0) * (self.nu - 1)
        fv = np.clip(v, 0.0, 1.0) * (self.nv - 1)
        i0 = np.clip(np.floor(fu).astype(int), 0, self.nu - 2)
        j0 = np.clip(np.floor(fv).astype(int), 0, self.nv - 2)
        a = (fu - i0)[..., None]
        b = (fv - j0)[..., None]
        return (
            field[i0, j0] * (1 - a) * (1 - b)
            + field[i0 + 1, j0] * a * (1 - b)
            + field[i0 + 1, j0 + 1] * a * b
            + field[i0, j0 + 1] * (1 - a) * b
        )


class CourseChart:
    """Arc-length chart (a, b) of a grid surface: b across the v-lines from v_ref, a along each course from u_ref."""

    def __init__(self, srf: GridSurface, v_ref: float = 0.5, u_ref: float = 0.5, db: float = 0.004, n_u: int = 481):
        self.srf = srf
        arc = np.concatenate([np.zeros((srf.nu, 1)), np.cumsum(np.linalg.norm(np.diff(srf.p, axis=1), axis=2), axis=1)], axis=1)
        vs = np.linspace(0.0, 1.0, srf.nv)
        ref = np.array([np.interp(v_ref, vs, row) for row in arc])
        self.bs = np.arange(-arc.max(), arc.max() + db, db)
        self.db = db
        self.u = np.linspace(0.0, 1.0, n_u)
        iu = np.round(self.u * (srf.nu - 1)).astype(int)
        v = np.full((len(self.bs), n_u), np.nan)
        for k, i in enumerate(iu):
            v[:, k] = np.interp(ref[i] + self.bs, arc[i], vs, left=np.nan, right=np.nan)
        self.v = v
        uu = np.broadcast_to(self.u, v.shape)
        pts = srf.bilinear(srf.p, uu, np.nan_to_num(v))
        seg = np.linalg.norm(np.diff(pts, axis=1), axis=2)
        seg[np.isnan(v[:, 1:]) | np.isnan(v[:, :-1])] = np.nan
        s = np.concatenate([np.zeros((len(self.bs), 1)), np.nancumsum(seg, axis=1)], axis=1)
        s[np.isnan(v)] = np.nan
        i_ref = int(round(u_ref * (n_u - 1)))
        self.s = s - s[:, [i_ref]]

    def _row(self, b: float):
        k = (b - self.bs[0]) / self.db
        k0 = int(np.clip(np.floor(k), 0, len(self.bs) - 2))
        return k0, k - k0

    def frame(self, a: float, b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Point, course tangent and normal at chart (a, b); None off the surface."""
        k0, t = self._row(b)
        uv = []
        for k in (k0, k0 + 1):
            s, v = self.s[k], self.v[k]
            ok = ~np.isnan(s)
            if ok.sum() < 2 or not (s[ok][0] <= a <= s[ok][-1]):
                return None
            uv.append((np.interp(a, s[ok], self.u[ok]), np.interp(a, s[ok], v[ok])))
        u = (1 - t) * uv[0][0] + t * uv[1][0]
        v = (1 - t) * uv[0][1] + t * uv[1][1]
        srf = self.srf
        p = srf.bilinear(srf.p, np.array(u), np.array(v))
        n = srf.bilinear(srf.n, np.array(u), np.array(v))
        n = n / np.linalg.norm(n)
        q = self._point_on_row(a + 0.01, b)
        tangent = (q - p) if q is not None else self._tangent_back(a, b, p)
        tangent = tangent - np.dot(tangent, n) * n
        return p, tangent / np.linalg.norm(tangent), n

    def _point_on_row(self, a: float, b: float):
        k0, t = self._row(b)
        pts = []
        for k in (k0, k0 + 1):
            s, v = self.s[k], self.v[k]
            ok = ~np.isnan(s)
            if ok.sum() < 2 or not (s[ok][0] <= a <= s[ok][-1]):
                return None
            pts.append((np.interp(a, s[ok], self.u[ok]), np.interp(a, s[ok], v[ok])))
        u = (1 - t) * pts[0][0] + t * pts[1][0]
        v = (1 - t) * pts[0][1] + t * pts[1][1]
        return self.srf.bilinear(self.srf.p, np.array(u), np.array(v))

    def _tangent_back(self, a: float, b: float, p: np.ndarray) -> np.ndarray:
        q = self._point_on_row(a - 0.01, b)
        return p - q if q is not None else np.array([1.0, 0.0, 0.0])

    def extent(self) -> tuple[float, float, float, float]:
        return float(np.nanmin(self.s)), float(np.nanmax(self.s)), float(self.bs[0]), float(self.bs[-1])


class OffsetChart:
    """Chart (a, b) of a height field z = height(x, y) made of rows: the base curve (plan points) offset on the surface
    by b, each point stepped square to its row in the tangent plane, and a the arc length along each row from the
    transversal through the base curve's middle. The rows keep the exact pitch and a is exact along each row, so a
    bond laid in the chart keeps its joints on a doubly curved surface: only the angle between the two drifts."""

    def __init__(self, height: Callable, base_xy: np.ndarray, reach: float, db: float = 0.004):
        self.height, self.db = height, db
        n_b = int(np.ceil(reach / db))
        rows = {0: np.asarray(base_xy, float)}
        for sign in (1, -1):
            xy = rows[0]
            for k in range(1, n_b + 1):
                P, N = self._lift(xy), self._normal(xy)
                T = np.gradient(P, axis=0)
                T /= np.linalg.norm(T, axis=1)[:, None]
                xy = xy + db * sign * np.cross(N, T)[:, :2]
                rows[sign * k] = xy
        self.bs = db * np.arange(-n_b, n_b + 1)
        self.P = [self._lift(rows[k]) for k in range(-n_b, n_b + 1)]
        i_ref = len(base_xy) // 2
        self.s = []
        for P in self.P:
            sl = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
            self.s.append(sl - sl[i_ref])

    def _lift(self, xy: np.ndarray) -> np.ndarray:
        return np.column_stack([xy, self.height(xy[..., 0], xy[..., 1])])

    def _normal(self, xy: np.ndarray) -> np.ndarray:
        e = 1e-5
        x, y = xy[..., 0], xy[..., 1]
        hx = (self.height(x + e, y) - self.height(x - e, y)) / (2 * e)
        hy = (self.height(x, y + e) - self.height(x, y - e)) / (2 * e)
        N = np.stack([-hx, -hy, np.ones_like(hx)], axis=-1)
        return N / np.linalg.norm(N, axis=-1, keepdims=True)

    def _point(self, a: float, b: float) -> np.ndarray | None:
        k = (b - self.bs[0]) / self.db
        k0 = int(np.clip(np.floor(k), 0, len(self.bs) - 2))
        t = k - k0
        pts = []
        for P, s in ((self.P[k0], self.s[k0]), (self.P[k0 + 1], self.s[k0 + 1])):
            if not s[0] <= a <= s[-1]:
                return None
            pts.append(np.array([np.interp(a, s, P[:, i]) for i in range(2)]))
        return (1 - t) * pts[0] + t * pts[1]

    def frame(self, a: float, b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Point, course tangent and normal at chart (a, b); None off the rows."""
        xy, q = self._point(a, b), self._point(a + 0.01, b)
        if xy is None or q is None:
            return None
        p, n = self._lift(xy[None])[0], self._normal(xy[None])[0]
        t = self._lift(q[None])[0] - p
        t = t - np.dot(t, n) * n
        return p, t / np.linalg.norm(t), n

    def extent(self) -> tuple[float, float, float, float]:
        return min(s[0] for s in self.s), max(s[-1] for s in self.s), float(self.bs[0]), float(self.bs[-1])


class ConformalChart:
    """A conformal flattening (Boundary First Flattening, free boundary) of a grid surface used as the chart (a, b):
    angles are kept and the plane is scaled so that no distance in it is longer than on the surface, so a bond laid
    without overlaps in the chart maps back without overlaps; its joints open where the map shrinks. The chart's a
    axis runs along the surface's u lines at the reference point. With ``plan``, only the part of the surface over it
    sets the scale (the outline grown by a tile), so the joints stay tight where the tiles are kept."""

    def __init__(self, srf: GridSurface, step: int = 3, u_ref: float = 0.5, v_ref: float = 0.5, plan: Polygon | None = None):
        import os
        import sys

        import matplotlib.tri as mtri

        here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mada")
        if here not in sys.path:
            sys.path.insert(0, here)
        import bff

        self.srf = srf
        iu, iv = np.arange(0, srf.nu, step), np.arange(0, srf.nv, step)
        P = srf.p[np.ix_(iu, iv)]
        N = srf.n[np.ix_(iu, iv)]
        m, n = len(iu), len(iv)
        idx = np.arange(m * n).reshape(m, n)
        quads = np.stack([idx[:-1, :-1], idx[1:, :-1], idx[1:, 1:], idx[:-1, 1:]], axis=-1).reshape(-1, 4)
        F = np.vstack([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]])
        V = P.reshape(-1, 3)
        uv, _ = bff.flatten(V, F)

        # scale: the most stretched triangle, away from the grid's border, keeps its size
        a3 = 0.5 * np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
        d1, d2 = uv[F[:, 1]] - uv[F[:, 0]], uv[F[:, 2]] - uv[F[:, 0]]
        a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        ij = np.column_stack(np.unravel_index(F[:, 0], (m, n)))
        inner = (ij[:, 0] > 2) & (ij[:, 0] < m - 4) & (ij[:, 1] > 2) & (ij[:, 1] < n - 4)
        if plan is not None:
            from shapely import contains_xy

            mid = V[F].mean(axis=1)
            inner &= contains_xy(plan, mid[:, 0], mid[:, 1])
        uv = uv / float(np.max(np.sqrt(a2[inner] / a3[inner])))

        # origin at the reference point, the a axis along the u line there
        r0 = idx[int(round(u_ref * (m - 1))), int(round(v_ref * (n - 1)))]
        r1 = idx[min(int(round(u_ref * (m - 1))) + 1, m - 1), int(round(v_ref * (n - 1)))]
        d = uv[r1] - uv[r0]
        th = -np.arctan2(d[1], d[0])
        rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        self.uv = (uv - uv[r0]) @ rot.T
        self.V, self.N, self.F = V, N.reshape(-1, 3), F
        self.tri = mtri.Triangulation(self.uv[:, 0], self.uv[:, 1], F)
        self.finder = self.tri.get_trifinder()

    def frame(self, a: float, b: float) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """Point, course tangent (the image of the a axis) and normal at chart (a, b); None off the surface."""
        f = int(self.finder(a, b))
        if f < 0:
            return None
        i, j, k = self.F[f]
        M = np.column_stack([self.uv[j] - self.uv[i], self.uv[k] - self.uv[i]])
        w = np.linalg.solve(M, np.array([a, b]) - self.uv[i])
        p = self.V[i] + w[0] * (self.V[j] - self.V[i]) + w[1] * (self.V[k] - self.V[i])
        n = (1.0 - w.sum()) * self.N[i] + w[0] * self.N[j] + w[1] * self.N[k]
        n = n / np.linalg.norm(n)
        da = np.linalg.solve(M, np.array([1.0, 0.0]))
        t = da[0] * (self.V[j] - self.V[i]) + da[1] * (self.V[k] - self.V[i])
        t = t - np.dot(t, n) * n
        return p, t / np.linalg.norm(t), n

    def extent(self) -> tuple[float, float, float, float]:
        return float(self.uv[:, 0].min()), float(self.uv[:, 0].max()), float(self.uv[:, 1].min()), float(self.uv[:, 1].max())


# ============================================================================
# Tiles
# ============================================================================
@dataclass
class Tile:
    centre: np.ndarray          # centre of the bottom face, on the surface
    ex: np.ndarray              # along the tile length
    ey: np.ndarray
    ez: np.ndarray              # surface normal
    length: float
    width: float
    thickness: float
    kind: str = "A"
    course: int = 0
    layer: int = 0
    lift: float = 0.0           # bottom face above the surface


def lay(chart: CourseChart, units: Iterable[tuple[float, float, float, float, float, str, int]], thickness: float,
        layer: int = 0, lift: float = 0.0) -> list[Tile]:
    """Tiles from chart units (a, b, angle, length, width, kind, course): each a flat tile on the tangent plane at
    its centre, its length turned ``angle`` from the course direction."""
    tiles = []
    for a, b, angle, length, width, kind, course in units:
        f = chart.frame(a, b)
        if f is None:
            continue
        p, t, n = f
        ex = np.cos(angle) * t + np.sin(angle) * np.cross(n, t)
        tiles.append(Tile(p, ex, np.cross(n, ex), n, length, width, thickness, kind, course, layer, lift))
    return tiles


def along_courses(courses: Iterable[tuple[int, np.ndarray]], normal_at: Callable[[np.ndarray], np.ndarray],
                  length: float, width: float, joint: float, thickness: float, anchor: Sequence[float],
                  shift: float = 0.0, layer: int = 0) -> list[Tile]:
    """Running bond along course polylines (course index, points on the surface): a tile every ``length + joint``
    of arc length, past both ends of an open polyline, the head joints of course k measured from its point
    nearest ``anchor`` (plan) and moved half a tile on odd courses (plus ``shift`` tiles); a closed ring takes a
    whole number of tiles. A tile takes its direction from its chord along the course and its normal from
    ``normal_at``. Where a course bends in the surface the head joints open on the outer side so the inner one
    keeps ``joint``, and the tile moves half its sag inwards, so no two tiles of a ring or of two rings meet. Where a
    stretcher's half sag would pass three quarters of the joint, courses 2m and 2m + 1 are laid together as one
    header course: whole tiles turned across both (kind "D"), so no tile is cut to turn a tight bend."""
    from scipy.spatial import cKDTree

    def frames(pl):
        # centre, chord direction, normal and bend (curvature in the surface, towards its inside) at arc length s_t
        sl = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])
        closed = sl[-1] > 3.0 * (length + joint) and np.linalg.norm(pl[-1] - pl[0]) < 0.5 * (length + joint)

        def point(s_t):
            if closed:
                s_t = s_t % sl[-1]
            s_c = float(np.clip(s_t, 0.0, sl[-1]))
            i = min(int(np.searchsorted(sl, s_c, side="right")) - 1, len(pl) - 2)
            tg = pl[i + 1] - pl[i]
            tg = tg / max(np.linalg.norm(tg), 1e-12)
            return pl[i] + tg * (s_c - sl[i]) + tg * (s_t - s_c)

        def frame(s_t, along, across):
            c = point(s_t)
            n = np.asarray(normal_at(c), float)
            a, m, b = point(s_t - 0.5 * along), c, point(s_t + 0.5 * along)
            tg = b - a if np.linalg.norm(b - a) > 0.5 * along else point(s_t + 1e-3) - point(s_t - 1e-3)
            t1, t2 = m - a, b - m
            t1, t2 = t1 - (t1 @ n) * n, t2 - (t2 @ n) * n
            if min(np.linalg.norm(t1), np.linalg.norm(t2)) < 1e-9:
                return c, tg, n, 0.0, np.zeros(3)
            t1, t2 = t1 / np.linalg.norm(t1), t2 / np.linalg.norm(t2)
            turn = t2 - t1
            kappa = min(2.0 * np.arcsin(min(np.linalg.norm(turn) / 2.0, 1.0)) / (0.5 * along), 1.0 / across)
            return c, tg, n, kappa, turn / max(np.linalg.norm(turn), 1e-12)

        return sl, closed, frame

    def bend(pl):
        # its sharpest bend, away from the ends of an open branch (where a traced course turns into the patch border)
        sl, closed, frame = frames(pl)
        s0, s1 = (0.0, sl[-1]) if closed or sl[-1] < 2.0 * length else (0.5 * length, sl[-1] - 0.5 * length)
        return max(frame(x, length, width)[3] for x in np.linspace(s0, s1, max(int((s1 - s0) / (0.5 * length)), 2)))

    def lay_course(pl, course, stagger, along, across, kind, turned):
        sl, closed, frame = frames(pl)
        step = along + joint

        def heading(s_t):
            c, tg, n, _, _ = frame(s_t, along, across)
            ex = tg - (tg @ n) * n
            return ex / max(np.linalg.norm(ex), 1e-12)

        def local_step(s_t, d=1.0):
            # the sharpest bend between this tile and the next, so a kink between two tiles still opens their joint,
            # and at least the turn of the next tile against this one, so their far corners keep the joint
            kappa = max(frame(s_t + d * f * step, along, across)[3] for f in (0.0, 0.5, 1.0))
            s_n = step / (1.0 - 0.5 * across * kappa)
            for _ in range(3):
                s_n = max(s_n, step + 0.5 * across * float(np.linalg.norm(np.cross(heading(s_t), heading(s_t + d * s_n)))))
            return s_n

        s0 = sl[int(np.argmin(np.linalg.norm(pl[:, :2] - np.asarray(anchor)[:2], axis=1)))] + (0.5 * (stagger % 2) + shift) * step
        if closed:
            n_t = max(int(sum(1.0 / local_step(x) for x in np.arange(0.0, sl[-1], 0.02)) * 0.02), 3)
            places = list(s0 + sl[-1] / n_t * np.arange(n_t))
        else:
            places = [s0]
            while places[-1] < sl[-1] + 0.5 * along:
                places.append(places[-1] + local_step(places[-1]))
            while places[0] > -0.5 * along:
                places.insert(0, places[0] - local_step(places[0], -1.0))
            places = [x for x in places if -0.5 * along <= x <= sl[-1] + 0.5 * along]
        out = []
        for s_t in places:
            c, tg, n, kappa, inward = frame(s_t, along, across)
            ex = tg - (tg @ n) * n
            if np.linalg.norm(ex) < 1e-9:
                continue
            ex /= np.linalg.norm(ex)
            c = c + 0.0625 * along * along * kappa * inward
            if turned:
                ex = np.cross(n, ex)
            out.append(Tile(c, ex, np.cross(n, ex), n, length, width, thickness, kind, course, layer))
        return out

    branches = [(int(k), np.asarray(pl, float)) for k, pl in courses if len(pl) >= 2]
    tight = [0.0625 * length * length * bend(pl) > 0.75 * joint for _, pl in branches]
    trees = [cKDTree(pl) for _, pl in branches]
    tiles = []
    covered = set()
    for e, (k, pl) in enumerate(branches):
        if k % 2:
            continue
        # its partner: the branch of course k + 1 that runs beside it
        near = [(float(np.median(trees[o].query(pl)[0])), o) for o, (q, _) in enumerate(branches) if q == k + 1]
        d, o = min(near) if near else (np.inf, -1)
        if d < 1.5 * (width + joint) and (tight[e] or tight[o]):
            # the header course runs on the line halfway between the pair
            mid = 0.5 * (pl + branches[o][1][trees[o].query(pl)[1]])
            tiles += lay_course(mid, k, k // 2, width, length, "D", True)
            covered |= {e, o}
    for e, (k, pl) in enumerate(branches):
        if e not in covered:
            tiles += lay_course(pl, k, k, length, width, "A", False)
    return tiles


def running_bond(chart: CourseChart, length: float, width: float, joint: float,
                 pattern: Sequence[Sequence[tuple[float, str]]] = (((None, "A"),),),
                 stagger: Sequence[float] | None = None, angle: float = 0.0) -> list[tuple]:
    """Chart units of courses of tiles laid lengthwise; ``pattern[k]`` the (length, kind) cycle of course k.
    With ``angle`` the courses run at that angle to the chart's courses."""
    a0, a1, b0, b1 = chart.extent()
    reach = np.hypot(max(abs(a0), abs(a1)), max(abs(b0), abs(b1))) if angle else 0.0
    ra0, ra1, rb0, rb1 = (-reach, reach, -reach, reach) if angle else (a0, a1, b0, b1)
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    pitch = width + joint
    if stagger is None:
        stagger = (0.0, 0.5 * (length + joint))
    units = []
    for k in range(int(np.floor(rb0 / pitch)), int(np.ceil(rb1 / pitch)) + 1):
        cyc = [(length if ln is None else ln, kind) for ln, kind in pattern[k % len(pattern)]]
        period = sum(ln + joint for ln, _ in cyc)
        a = stagger[k % len(stagger)] - np.ceil((stagger[k % len(stagger)] - ra0) / period + 1) * period
        while a < ra1 + period:
            for ln, kind in cyc:
                c = rot @ np.array([a + 0.5 * ln, (k + 0.5) * pitch])
                if a0 <= c[0] <= a1 and b0 <= c[1] <= b1:
                    units.append((c[0], c[1], angle, ln, width, kind, k))
                a += ln + joint
    return units


def herringbone(chart: CourseChart, length: float, width: float, joint: float, angle: float = np.pi / 4) -> list[tuple]:
    """Chart units of a herringbone of length x width tiles (any ratio), turned ``angle`` from the courses."""
    a0, a1, b0, b1 = chart.extent()
    L, W, j = length + joint, width + joint, joint
    va, vb = np.array([W, W]), np.array([L, -L])
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    reach = np.hypot(max(abs(a0), abs(a1)), max(abs(b0), abs(b1)))
    n = int(reach / (W / np.sqrt(2))) + 4
    m = int(reach / L) + 4
    units = []
    for i in range(-n, n + 1):
        for k in range(-m, m + 1):
            o = i * va + k * vb
            for centre, along, kind in (((o[0] + 0.5 * L, o[1] + 0.5 * W), 0.0, "A"),
                                        ((o[0] + L + 0.5 * W, o[1] + W - 0.5 * L), 0.5 * np.pi, "B")):
                c = rot @ np.array(centre)
                if a0 <= c[0] <= a1 and b0 <= c[1] <= b1:
                    units.append((c[0], c[1], angle + along, length, width, kind, i))
    del j
    return units


# ============================================================================
# Cut at the outline
# ============================================================================
def local_polygon(tile: Tile, mid: np.ndarray, plan: Polygon | MultiPolygon) -> Polygon | MultiPolygon | None:
    """The plumb prism over a plan outline, met by the tile's middle plane, in tile coordinates."""
    ez = tile.ez
    if abs(ez[2]) < 0.08:
        return None

    def to_local(xy):
        xy = np.asarray(xy, dtype=float)
        z = mid[2] - ((xy[:, 0] - mid[0]) * ez[0] + (xy[:, 1] - mid[1]) * ez[1]) / ez[2]
        d = np.column_stack([xy[:, 0] - mid[0], xy[:, 1] - mid[1], z - mid[2]])
        return np.column_stack([d @ tile.ex, d @ tile.ey])

    polys = plan.geoms if isinstance(plan, MultiPolygon) else [plan]
    out = [Polygon(to_local(p.exterior.coords), [to_local(h.coords) for h in p.interiors]) for p in polys]
    return out[0] if len(out) == 1 else MultiPolygon(out)


def cut_tile(tile: Tile, plan: Polygon | MultiPolygon | None = None,
             planes: Sequence[tuple[Sequence[float], Sequence[float]]] = (),
             local: Polygon | MultiPolygon | None = None) -> tuple[list[Polygon], bool]:
    """Pieces of a tile inside the outline, in tile coordinates, and whether it was cut. The outline is a plan
    polygon cut plumb, or ``local``: the outline already in the tile's coordinates."""
    mid = tile.centre + (tile.lift + 0.5 * tile.thickness) * tile.ez
    hl, hw = 0.5 * tile.length, 0.5 * tile.width
    rect = box(-hl, -hw, hl, hw)
    region = rect
    if plan is not None:
        loc = local_polygon(tile, mid, plan)
        if loc is not None:
            region = region.intersection(loc.buffer(0))
    if local is not None:
        region = region.intersection(local)
    for origin, normal in planes:
        nrm = np.asarray(normal, float)
        a, b = float(np.dot(nrm, tile.ex)), float(np.dot(nrm, tile.ey))
        c = float(np.dot(nrm, mid - np.asarray(origin, float)))
        reach = np.hypot(hl, hw) + 1e-6
        if abs(c) >= reach * np.hypot(a, b):
            if c > 0:
                region = Polygon()
            continue
        # half-plane a x + b y + c <= 0, as a big polygon
        g = np.array([a, b]) / np.hypot(a, b)
        p0 = -c / np.hypot(a, b) * g
        t = np.array([-g[1], g[0]])
        big = 10.0
        half = Polygon([p0 + big * t, p0 + big * t - big * g, p0 - big * t - big * g, p0 - big * t])
        region = region.intersection(half)
    if region.is_empty:
        return [], True
    pieces = [g for g in getattr(region, "geoms", [region]) if isinstance(g, Polygon) and g.area > 1e-10]
    cut = abs(sum(p.area for p in pieces) - rect.area) > 1e-9
    return pieces, cut


def solid(tile: Tile, piece: Polygon) -> dict:
    """A tile piece as a closed prism through the tile's thickness (vertices, faces)."""
    ring = np.asarray(orient(piece, 1.0).exterior.coords)[:-1]
    base = tile.centre + tile.lift * tile.ez
    bot = base + ring[:, :1] * tile.ex + ring[:, 1:2] * tile.ey
    top = bot + tile.thickness * tile.ez
    m = len(ring)
    faces = [list(range(m))[::-1], [m + i for i in range(m)]]
    faces += [[i, (i + 1) % m, m + (i + 1) % m, m + i] for i in range(m)]
    return {"vertices": np.vstack([bot, top]).tolist(), "faces": faces}


def clip_solid(vertices: np.ndarray, faces: Sequence[Sequence[int]], origin: Sequence[float],
               normal: Sequence[float]) -> tuple[np.ndarray, list[list[int]]]:
    """A closed polyhedron cut by a plane, keeping ``normal . (p - origin) <= 0``, its cut closed by cap faces."""
    V = [np.asarray(v, float) for v in vertices]
    nrm = np.asarray(normal, float)
    d = [float(nrm @ (v - np.asarray(origin, float))) for v in V]
    if max(d) <= 1e-12:
        return np.asarray(V), [list(f) for f in faces]
    if min(d) >= -1e-12:
        return np.zeros((0, 3)), []
    on_edge: dict[tuple[int, int], int] = {}

    def crossing(i, j):
        key = (min(i, j), max(i, j))
        if key not in on_edge:
            t = d[i] / (d[i] - d[j])
            V.append(V[i] + t * (V[j] - V[i]))
            d.append(0.0)
            on_edge[key] = len(V) - 1
        return on_edge[key]

    out, cap_next = [], {}
    for f in faces:
        ring = []
        for k, i in enumerate(f):
            j = f[(k + 1) % len(f)]
            if d[i] <= 1e-12:
                ring.append(i)
            if (d[i] < -1e-12 < d[j]) or (d[j] < -1e-12 < d[i]):
                ring.append(crossing(i, j))
        if len(ring) >= 3:
            out.append(ring)
            # the face's edge along the cut runs from where it leaves the kept side to where it comes back
            for k, i in enumerate(ring):
                j = ring[(k + 1) % len(ring)]
                if abs(d[i]) <= 1e-12 and abs(d[j]) <= 1e-12 and not any(set(e) == {i, j} for e in zip(f, list(f[1:]) + [f[0]])):
                    cap_next[j] = i
    while cap_next:
        start, loop = next(iter(cap_next)), []
        i = start
        while i in cap_next and (not loop or i != start):
            loop.append(i)
            i = cap_next.pop(i)
        if len(loop) >= 3:
            out.append(loop)
    used = sorted({i for f in out for i in f})
    remap = {i: k for k, i in enumerate(used)}
    return np.asarray([V[i] for i in used]), [[remap[i] for i in f] for f in out]


def _plumb_sides(tile: Tile, plan: Polygon | MultiPolygon) -> list[tuple[np.ndarray, np.ndarray]] | None:
    """The plumb planes of the outline's edges that cross the tile, as (origin, outward normal), when the outline is
    convex there, so the inside is their intersection; None where it turns inwards across the tile."""
    from shapely.geometry import LineString, Point

    base = tile.centre + tile.lift * tile.ez
    hl, hw = 0.5 * tile.length, 0.5 * tile.width
    corners = np.array([base + sx * hl * tile.ex + sy * hw * tile.ey + sz * tile.thickness * tile.ez
                        for sx in (-1, 1) for sy in (-1, 1) for sz in (0, 1)])
    foot = Polygon(corners[:, :2]).convex_hull.buffer(1e-4)
    segs = []
    for poly in (plan.geoms if isinstance(plan, MultiPolygon) else [plan]):
        poly = orient(poly, 1.0)
        for ring in [poly.exterior] + list(poly.interiors):
            xy = np.asarray(ring.coords)
            segs += [(p, q) for p, q in zip(xy[:-1], xy[1:]) if foot.intersects(LineString([p, q]))]
    for p, q in segs:
        t = q - p
        for p2, q2 in segs:
            for r in (p2, q2):
                if foot.contains(Point(r)) and t[0] * (r[1] - p[1]) - t[1] * (r[0] - p[0]) < -1e-9 * np.linalg.norm(t):
                    return None
    return [(np.array([p[0], p[1], 0.0]), np.array([(q - p)[1], -(q - p)[0], 0.0]) / np.linalg.norm(q - p)) for p, q in segs]


def cut_solids(tile: Tile, plan: Polygon | MultiPolygon | None = None, planes: Sequence[tuple] = (),
               local: Polygon | MultiPolygon | None = None) -> tuple[list[dict], bool]:
    """A tile cut exactly at the outline, as closed solids {vertices, faces}, and whether it was cut. The planes
    and the plan outline (plumb) cut it through its whole thickness, so the cut face lies in the plane or the
    outline's curtain, also on a steep tile. Where the outline turns inwards across the tile, and for ``local``
    (an outline in the tile's coordinates), the cut is square to the tile at its middle."""
    sides = _plumb_sides(tile, plan) if plan is not None and abs(tile.ez[2]) >= 0.08 else None
    in_2d = plan if sides is None or not sides else None
    pieces, was_cut = cut_tile(tile, in_2d, (), local)
    cutters = [(np.asarray(o, float), np.asarray(n, float)) for o, n in planes] + (sides or [])
    out = []
    for piece in pieces:
        sd = solid(tile, piece)
        V, F = np.asarray(sd["vertices"]), sd["faces"]
        vol0 = volume(V, F)
        for o, n in cutters:
            V, F = clip_solid(V, F, o, n)
            if not F:
                break
        vol = volume(V, F) if F else 0.0
        if vol > 1e-12:
            out.append({"vertices": V.tolist(), "faces": F})
        was_cut = was_cut or vol0 - vol > 1e-12
    return out, was_cut


def volume(V: np.ndarray, F: Sequence[Sequence[int]]) -> float:
    """The volume of a closed polyhedron with outward faces."""
    vol = 0.0
    for f in F:
        for k in range(1, len(f) - 1):
            vol += np.dot(V[f[0]], np.cross(V[f[k]], V[f[k + 1]])) / 6.0
    return vol


def cut_at_outline(tiles: Sequence[Tile], plan: Polygon | MultiPolygon | None = None,
                   planes: Sequence[tuple] = ()) -> list[dict]:
    """Every tile cut at the outline: one solid per kept piece, with its tile's kind, course, layer and cut flag."""
    out = []
    for t in tiles:
        solids, was_cut = cut_solids(t, plan, planes)
        for s in solids:
            s.update({"kind": t.kind, "course": t.course, "layer": t.layer, "cut": was_cut})
            out.append(s)
    return out
