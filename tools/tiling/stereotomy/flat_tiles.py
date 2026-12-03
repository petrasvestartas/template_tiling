"""Flat tiles laid past the outline of a surface, then cut exactly at it.

A tile is a rigid flat box (length x width x thickness, 140 x 65 x 20 mm in the MADA vault), laid on the tangent
plane of the surface at its centre. The bond is drawn in a chart of the surface: ``a`` is the arc length along
a course, ``b`` the arc length across the courses from a reference line, so a course of width ``pitch`` is the
band ``k * pitch <= b < (k + 1) * pitch`` everywhere. The chart covers the surface grown past its outline, so
the bond runs over the edge. Every tile that crosses the outline is cut square through its thickness by the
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
             planes: Sequence[tuple[Sequence[float], Sequence[float]]] = ()) -> tuple[list[Polygon], bool]:
    """Pieces of a tile inside the outline, in tile coordinates, and whether it was cut."""
    mid = tile.centre + (tile.lift + 0.5 * tile.thickness) * tile.ez
    hl, hw = 0.5 * tile.length, 0.5 * tile.width
    rect = box(-hl, -hw, hl, hw)
    region = rect
    if plan is not None:
        loc = local_polygon(tile, mid, plan)
        if loc is not None:
            region = region.intersection(loc.buffer(0))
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


def cut_at_outline(tiles: Sequence[Tile], plan: Polygon | MultiPolygon | None = None,
                   planes: Sequence[tuple] = ()) -> list[dict]:
    """Every tile cut at the outline: one solid per kept piece, with its tile's kind, course, layer and cut flag."""
    out = []
    for t in tiles:
        pieces, was_cut = cut_tile(t, plan, planes)
        for piece in pieces:
            s = solid(t, piece)
            s.update({"kind": t.kind, "course": t.course, "layer": t.layer, "cut": was_cut})
            out.append(s)
    return out
