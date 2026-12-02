"""PoliBrick parametric stereotomy algorithm (Pourfouladi, Pingaro & Valente, 2025).

Faithful, standalone Python implementation of all six PoliBrick components from:
    M. Pourfouladi, N. Pingaro, M. Valente, "PoliBrick plugin as a parametric
    tool for digital stereotomy modelling", Computers and Structures 311 (2025)
    107722.

Six components:
    1. CrvOnSrf         — Base curves on NURBS (linear UV Eq. 7, true arc-length
                          parallel courses, 45-deg diagonal rhombus courses,
                          planar sections, and helicoidal twin curves).
    2. PattGenerator    — Alphabetic pattern grammar parser & expander supporting
                          nested shorthand like "((A*2+B)*5+AA)*2", "AB2+S2+A",
                          herringbone rows ("BCA", "SAB", "ABS"), and gap token 'S'.
    3. BrickData        — Parametric brick type dictionary with (u, v, w, mortar),
                          5-DOF transforms (alpha, beta, gamma, delta, epsilon),
                          and repeating T/F boolean masks (Fig. 10).
    4. Solver           — Arc-length curve segmentation, tangent + surface-normal
                          alignment (Eqs. 16-17), 4x4 homogeneous transforms
                          (Eqs. 18-26), and multi-layer placement.
    5. Cutter           — Spatial-tree border trimming against surface boundary
                          planes / trim curves with minimum-volume sliver culling.
    6. CullIntersection — AABB/R-tree broad-phase (O(log n), Eqs. 8-10) + exact
                          3D SAT narrow-phase + both cutting modes:
                            * mode="bisect"   (Fig. 2a, Figs. 3-7, Eqs. 11-15)
                            * mode="priority" (Fig. 2b-e, cut along clashing face)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import math
import re
import numpy as np

from .nurbs import NURBSSurface
from .polyhedron import (
    AABBTree,
    ConvexBrick,
    clip_brick_halfspace,
    make_box_brick,
    sat_penetration,
)


# ---------------------------------------------------------------------------
# 1. SurfaceCurve & CrvOnSrf Component (Section 2.1.1, Eqs. 5-7, Figs. 1, 9, 21, 27)
# ---------------------------------------------------------------------------


@dataclass
class SurfaceCurve:
    """A sampled 3D curve lying on a NURBSSurface with cached (u, v) and arc length."""

    surface: NURBSSurface
    uv: np.ndarray  # (M, 2)
    points: np.ndarray  # (M, 3)
    arc_lengths: np.ndarray  # (M,)
    course_idx: int = 0
    closed: bool = False

    @property
    def total_length(self) -> float:
        return float(self.arc_lengths[-1]) if len(self.arc_lengths) else 0.0

    def sample_at_s(self, s: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
        """Return (point, unit_tangent, surface_normal, (u, v)) at arc-length s."""
        if len(self.points) < 2:
            uv = (float(self.uv[0, 0]), float(self.uv[0, 1]))
            p, eu, _, n = self.surface.frame(uv[0], uv[1])
            return p, eu, n, uv

        s_clamped = float(np.clip(s, 0.0, self.total_length))
        idx = int(np.searchsorted(self.arc_lengths, s_clamped, side="right")) - 1
        idx = max(0, min(idx, len(self.points) - 2))
        s0 = float(self.arc_lengths[idx])
        s1 = float(self.arc_lengths[idx + 1])
        t = (s_clamped - s0) / max(s1 - s0, 1e-12)
        t = float(np.clip(t, 0.0, 1.0))

        u = float(self.uv[idx, 0] + t * (self.uv[idx + 1, 0] - self.uv[idx, 0]))
        v = float(self.uv[idx, 1] + t * (self.uv[idx + 1, 1] - self.uv[idx, 1]))
        p = self.surface.eval(u, v)
        n = self.surface.normal(u, v)

        # Tangent from polyline segment projected onto local tangent plane
        seg = self.points[idx + 1] - self.points[idx]
        tang = seg - float(np.dot(seg, n)) * n
        lt = np.linalg.norm(tang)
        if lt < 1e-12:
            _, tang, _, _ = self.surface.frame(u, v)
        else:
            tang /= lt
        return p, tang, n, (u, v)


def _build_surface_curve(
    surface: NURBSSurface, uv_list: Sequence[Tuple[float, float]], course_idx: int = 0, closed: bool = False
) -> Optional[SurfaceCurve]:
    if len(uv_list) < 2:
        return None
    uv = np.asarray(uv_list, dtype=float)
    pts = np.asarray([surface.eval(float(u), float(v)) for u, v in uv], dtype=float)
    diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    arc = np.concatenate(([0.0], np.cumsum(diffs)))
    if arc[-1] < 1e-6:
        return None
    return SurfaceCurve(surface=surface, uv=uv, points=pts, arc_lengths=arc, course_idx=course_idx, closed=closed)


class CrvOnSrf:
    """Component 1: Generate base curves on a NURBS surface (Section 2.1.1)."""

    @staticmethod
    def linear_uv(
        surface: NURBSSurface,
        slope: float,
        intercept: float,
        n_samples: int = 120,
        course_idx: int = 0,
    ) -> List[SurfaceCurve]:
        """PoliBrick Eq. (7): curve along v = slope * u + intercept clipped to domain & trim."""
        u0, u1 = surface.domain_u
        v0, v1 = surface.domain_v
        us = np.linspace(u0, u1, n_samples)
        segs: List[List[Tuple[float, float]]] = []
        cur: List[Tuple[float, float]] = []
        for u in us:
            v = slope * float(u) + intercept
            if v0 - 1e-6 <= v <= v1 + 1e-6 and surface.is_inside(float(u), float(np.clip(v, v0, v1))):
                cur.append((float(u), float(np.clip(v, v0, v1))))
            else:
                if len(cur) >= 2:
                    segs.append(cur)
                cur = []
        if len(cur) >= 2:
            segs.append(cur)
        out = []
        for seg in segs:
            c = _build_surface_curve(surface, seg, course_idx=course_idx)
            if c is not None:
                out.append(c)
        return out

    @staticmethod
    def parallel_courses(
        surface: NURBSSurface,
        direction: str = "u",
        spacing: float = 0.13,
        offset_mode: str = "arclength",
        start_margin: float = 0.5,
        n_samples: int = 140,
        closed: bool = False,
    ) -> List[SurfaceCurve]:
        """Generate parallel base courses along 'u' or 'v'.

        Unlike raw UV stepping, ``offset_mode='arclength'`` measures true 3D arc
        length along the transverse centerline so courses maintain uniform brick
        row spacing even on strongly curved or non-uniform NURBS patches.
        """
        u0, u1 = surface.domain_u
        v0, v1 = surface.domain_v
        if direction not in ("u", "v"):
            raise ValueError("direction must be 'u' or 'v'")

        if direction == "u":
            # Courses run along u, stepped along v
            t_dense = np.linspace(v0, v1, 400)
            mid_u = 0.5 * (u0 + u1)
            spine_pts = np.asarray([surface.eval(mid_u, float(v)) for v in t_dense])
        else:
            # Courses run along v, stepped along u
            t_dense = np.linspace(u0, u1, 400)
            mid_v = 0.5 * (v0 + v1)
            spine_pts = np.asarray([surface.eval(float(u), mid_v) for u in t_dense])

        arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(spine_pts, axis=0), axis=1))))
        total_span = float(arc[-1])
        if total_span < 1e-6:
            return []

        if offset_mode == "arclength":
            s_start = start_margin * spacing
            n_courses = max(1, int(math.floor((total_span - 2.0 * s_start) / spacing)) + 1)
            if n_courses == 1:
                s_vals = np.array([0.5 * total_span])
            else:
                # Fit integer courses cleanly across the surface
                s_vals = np.linspace(s_start, total_span - s_start, n_courses)
            t_vals = np.interp(s_vals, arc, t_dense)
        else:
            n_courses = max(1, int(round(total_span / spacing)))
            t_vals = np.linspace(t_dense[0], t_dense[-1], n_courses + 2)[1:-1]

        curves: List[SurfaceCurve] = []
        for idx, tv in enumerate(t_vals):
            if direction == "u":
                seq = [(float(u), float(tv)) for u in np.linspace(u0, u1, n_samples)]
            else:
                seq = [(float(tv), float(v)) for v in np.linspace(v0, v1, n_samples)]

            # Split into inside segments for trimmed surfaces (e.g. cross vault webs)
            cur: List[Tuple[float, float]] = []
            for uv_pt in seq:
                if surface.is_inside(uv_pt[0], uv_pt[1], tol=1e-4):
                    cur.append(uv_pt)
                else:
                    if len(cur) >= 2:
                        c = _build_surface_curve(surface, cur, course_idx=idx, closed=closed)
                        if c is not None:
                            curves.append(c)
                    cur = []
            if len(cur) >= 2:
                c = _build_surface_curve(surface, cur, course_idx=idx, closed=closed)
                if c is not None:
                    curves.append(c)
        return curves

    @staticmethod
    def diagonal_courses(
        surface: NURBSSurface,
        angle_deg: float = 45.0,
        spacing: float = 0.13,
        rhombus: bool = False,
        n_samples: int = 160,
    ) -> List[SurfaceCurve]:
        """Generate oblique / 45-degree courses (PoliBrick Fig. 1b & Fig. 21).

        When ``rhombus=True`` (Fig. 21c), generates symmetric chevron/rhombus
        contours mirrored across the vault midlines to avoid seam overlaps.
        """
        u0, u1 = surface.domain_u
        v0, v1 = surface.domain_v
        # Estimate true physical lengths along u and v at surface center
        um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        lu = float(
            np.sum(
                np.linalg.norm(
                    np.diff([surface.eval(float(u), vm) for u in np.linspace(u0, u1, 80)], axis=0),
                    axis=1,
                )
            )
        )
        lv = float(
            np.sum(
                np.linalg.norm(
                    np.diff([surface.eval(um, float(v)) for v in np.linspace(v0, v1, 80)], axis=0),
                    axis=1,
                )
            )
        )
        # Physical coordinates (X, Y) = (u * lu, v * lv) -> line cos(th)*X - sin(th)*Y = d
        th = math.radians(angle_deg)
        ct, st = math.cos(th), math.sin(th)

        if rhombus:
            # Connected concentric rhombus loops |X - lu/2| + |Y - lv/2| = r (Fig. 21c)
            cx, cy = 0.5 * lu, 0.5 * lv
            max_r = cx + cy
            r_step = spacing * math.sqrt(2.0)
            curves: List[SurfaceCurve] = []
            r = 0.5 * r_step
            idx = 0
            while r < max_r:
                # 4 diagonal edges of the rhombus in (X, Y)
                corners = [
                    (cx + r, cy),
                    (cx, cy + r),
                    (cx - r, cy),
                    (cx, cy - r),
                ]
                for e in range(4):
                    x0, y0 = corners[e]
                    x1, y1 = corners[(e + 1) % 4]
                    ts = np.linspace(0.0, 1.0, max(16, n_samples // 2))
                    seg = []
                    for t in ts:
                        u = (x0 + t * (x1 - x0)) / max(lu, 1e-9)
                        v = (y0 + t * (y1 - y0)) / max(lv, 1e-9)
                        if u0 <= u <= u1 and v0 <= v <= v1 and surface.is_inside(u, v):
                            seg.append((u, v))
                        else:
                            if len(seg) >= 2:
                                c = _build_surface_curve(surface, seg, course_idx=idx)
                                if c is not None:
                                    curves.append(c)
                                    idx += 1
                            seg = []
                    if len(seg) >= 2:
                        c = _build_surface_curve(surface, seg, course_idx=idx)
                        if c is not None:
                            curves.append(c)
                            idx += 1
                r += r_step
            return curves

        # Single-family oblique parallel lines (Fig. 1b)
        corners_xy = [(0.0, 0.0), (lu, 0.0), (lu, lv), (0.0, lv)]
        ds = [ct * x - st * y for x, y in corners_xy]
        d_min, d_max = min(ds), max(ds)
        n_lines = max(1, int(math.floor((d_max - d_min) / spacing)))
        d_vals = np.linspace(d_min + 0.5 * spacing, d_max - 0.5 * spacing, n_lines)

        curves = []
        idx = 0
        for d in d_vals:
            # Parametric line X(t) = d*ct + t*st, Y(t) = -d*st + t*ct
            t_span = math.hypot(lu, lv)
            ts = np.linspace(-t_span, t_span, n_samples)
            seg = []
            for t in ts:
                x = d * ct + t * st
                y = -d * st + t * ct
                u = x / max(lu, 1e-9)
                v = y / max(lv, 1e-9)
                if u0 <= u <= u1 and v0 <= v <= v1 and surface.is_inside(u, v):
                    seg.append((u, v))
                else:
                    if len(seg) >= 2:
                        c = _build_surface_curve(surface, seg, course_idx=idx)
                        if c is not None:
                            curves.append(c)
                            idx += 1
                    seg = []
            if len(seg) >= 2:
                c = _build_surface_curve(surface, seg, course_idx=idx)
                if c is not None:
                    curves.append(c)
                    idx += 1
        return curves

    @staticmethod
    def helicoidal_twin_curves(
        surface: NURBSSurface,
        spacing: float = 0.13,
        skew_deg: float = 32.0,
        n_samples: int = 120,
    ) -> List[SurfaceCurve]:
        """PoliBrick Fig. 27: Helicoidal skew-arch spiral base curves perpendicular to skew."""
        # Courses run perpendicular to the skewed springing line in the developed
        # cylinder (u_arc, v_arc) so the bed joints are orthogonal to the thrust line!
        u0, u1 = surface.domain_u
        v0, v1 = surface.domain_v
        um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        lu = float(
            np.sum(
                np.linalg.norm(
                    np.diff([surface.eval(float(u), vm) for u in np.linspace(u0, u1, 80)], axis=0),
                    axis=1,
                )
            )
        )
        lv = float(
            np.sum(
                np.linalg.norm(
                    np.diff([surface.eval(um, float(v)) for v in np.linspace(v0, v1, 80)], axis=0),
                    axis=1,
                )
            )
        )
        # In the developed barrel, v-direction is along the vault axis and the arch
        # face is tilted by skew_deg. Helicoidal courses run along angle -skew_deg
        # relative to the arch span (i.e. normal to the skew thrust direction).
        slope_phys = -math.tan(math.radians(skew_deg))
        # Line in physical developed coords: Y = slope_phys * X + c
        corners = [(0.0, 0.0), (lu, 0.0), (lu, lv), (0.0, lv)]
        cs = [y - slope_phys * x for x, y in corners]
        c_min, c_max = min(cs), max(cs)
        # Spacing perpendicular to the line
        c_step = spacing / math.cos(math.radians(skew_deg))
        n_lines = max(1, int(math.floor((c_max - c_min) / c_step)))
        c_vals = np.linspace(c_min + 0.5 * c_step, c_max - 0.5 * c_step, n_lines)

        curves: List[SurfaceCurve] = []
        idx = 0
        for c_off in c_vals:
            xs = np.linspace(0.0, lu, n_samples)
            seg = []
            for x in xs:
                y = slope_phys * x + c_off
                u = x / max(lu, 1e-9)
                v = y / max(lv, 1e-9)
                if u0 <= u <= u1 and v0 <= v <= v1 and surface.is_inside(u, v):
                    seg.append((u, v))
            if len(seg) >= 2:
                c = _build_surface_curve(surface, seg, course_idx=idx)
                if c is not None:
                    curves.append(c)
                    idx += 1
        return curves


# ---------------------------------------------------------------------------
# 2. PattGenerator Component (Section 2.2, Fig. 12, Figs. 19-20, 23, 26)
# ---------------------------------------------------------------------------


class PattGenerator:
    """Component 2: Alphabetic pattern grammar parser & expander.

    Supports all PoliBrick shorthand syntax:
      - Literal strings:        "ABABSSA"
      - Concatenation (+):      "AB*2 + S*2 + A"
      - Trailing multipliers:   "AB2 + S2 + A"   -> "ABABSSA"
      - Nested parentheses:     "((A*2 + B)*5 + AA)*2"
    """

    _TOKEN_RE = re.compile(r"\s*(\(|\)|\+|\*|[A-Za-z]+|\d+)\s*")

    @classmethod
    def expand(cls, expr: str, repeat: int = 1, plus: str = "") -> str:
        """Expand a PoliBrick pattern expression into an explicit character string."""
        tokens = cls._TOKEN_RE.findall(expr)
        pos = [0]

        def parse_expr() -> str:
            parts = [parse_term()]
            while pos[0] < len(tokens) and tokens[pos[0]] == "+":
                pos[0] += 1
                parts.append(parse_term())
            return "".join(parts)

        def parse_term() -> str:
            val = parse_atom()
            while pos[0] < len(tokens):
                tok = tokens[pos[0]]
                if tok == "*":
                    pos[0] += 1
                    count = int(tokens[pos[0]])
                    pos[0] += 1
                    val = val * count
                elif tok.isdigit():
                    count = int(tok)
                    pos[0] += 1
                    val = val * count
                else:
                    break
            return val

        def parse_atom() -> str:
            if pos[0] >= len(tokens):
                return ""
            tok = tokens[pos[0]]
            if tok == "(":
                pos[0] += 1
                inner = parse_expr()
                if pos[0] < len(tokens) and tokens[pos[0]] == ")":
                    pos[0] += 1
                return inner
            pos[0] += 1
            return tok

        base = parse_expr() * max(1, int(repeat))
        if plus:
            base += cls.expand(plus)
        return base


# ---------------------------------------------------------------------------
# 3. BrickData Component (Section 2.2, Fig. 10, Eqs. 16-26)
# ---------------------------------------------------------------------------


@dataclass
class BrickData:
    """Component 3: Parametric brick specification & T/F transform masks.

    Parameters
    ----------
    name : str
        Single uppercase letter ('A', 'B', 'C', ..., or 'S' for gap/spacer).
    u, v, w : float
        Brick dimensions along curve (u), transverse tangent (v), surface normal (w).
    mortar : float
        Mortar gap along the curve after this brick.
    alpha : float
        Yaw rotation (degrees) around the surface normal N_s.
    beta : float
        Pitch/tilt rotation (degrees) around tangent axis perpendicular to curve.
    gamma : float
        Extra roll rotation (degrees) around curve tangent.
    delta : float
        Transverse displacement normal to curve (in tangent plane).
    epsilon : float
        Longitudinal displacement parallel to curve.
    z_offset : float
        Radial offset along surface normal (useful for multi-layer arches).
    alpha_pattern, beta_pattern, delta_pattern, epsilon_pattern : str
        Cyclic 'T'/'F' boolean masks (Fig. 10, e.g. 'TF' applies rotation to
        odd-indexed bricks only).
    is_gap : bool
        If True (default when name == 'S'), advances cursor without emitting a box.
    """

    name: str
    u: float
    v: float
    w: float
    mortar: float = 0.010
    alpha: float = 0.0
    beta: float = 0.0
    gamma: float = 0.0
    delta: float = 0.0
    epsilon: float = 0.0
    z_offset: float = 0.0
    alpha_pattern: str = "T"
    beta_pattern: str = "T"
    delta_pattern: str = "T"
    epsilon_pattern: str = "T"
    is_gap: Optional[bool] = None
    curve_step: Optional[float] = None

    def __post_init__(self) -> None:
        if self.is_gap is None:
            self.is_gap = self.name.upper() == "S"

    @staticmethod
    def _mask_active(mask: str, index: int) -> bool:
        if not mask:
            return True
        return mask[index % len(mask)].upper() == "T"


# ---------------------------------------------------------------------------
# 4. Solver Component (Section 2.2, Figs. 13-14, Eqs. 16-26)
# ---------------------------------------------------------------------------


def _rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]], dtype=float)


def _rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]], dtype=float)


def _rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], dtype=float)


def _trans(dx: float, dy: float, dz: float) -> np.ndarray:
    return np.array([[1, 0, 0, dx], [0, 1, 0, dy], [0, 0, 1, dz], [0, 0, 0, 1]], dtype=float)


class Solver:
    """Component 4: Map alphabetic patterns onto base curves & generate 3D bricks."""

    @staticmethod
    def solve(
        curves: Sequence[SurfaceCurve],
        patterns: Sequence[str],
        brick_library: Dict[str, BrickData],
        layer: int = 0,
        layer_z_offset: float = 0.0,
        stagger_shifts: Optional[Sequence[float]] = None,
        tile_to_curve_end: bool = True,
        z_centered: bool = False,
    ) -> List[ConvexBrick]:
        """Place 3D bricks along each curve according to its alphabetic pattern.

        Parameters
        ----------
        curves : list[SurfaceCurve]
            Base curves from CrvOnSrf.
        patterns : list[str]
            Pattern strings (expanded via PattGenerator if needed); cycled if
            fewer patterns than curves.
        brick_library : dict[str, BrickData]
            Mapping from brick letter ('A', 'B', 'S', ...) to BrickData.
        layer : int
            Masonry layer index.
        layer_z_offset : float
            Global outward normal offset (for multi-layer vaults).
        stagger_shifts : sequence of float, optional
            Initial arc-length shift per course (e.g. [0, (u+m)/2] for stretcher bond).
        tile_to_curve_end : bool
            If True, repeats the course pattern automatically to fill the entire
            curve length; if False, stops once the explicit pattern string ends.
        """
        expanded = [PattGenerator.expand(p) for p in patterns]
        bricks: List[ConvexBrick] = []

        for c_idx, crv in enumerate(curves):
            pat = expanded[c_idx % len(expanded)]
            if not pat:
                continue
            L = crv.total_length
            if L < 1e-6:
                continue

            shift = 0.0
            if stagger_shifts:
                shift = float(stagger_shifts[c_idx % len(stagger_shifts)])

            # Walk cursor s along the curve (starting at -shift so partial border
            # bricks can overhang and later be trimmed cleanly by Cutter!)
            s = -shift if shift > 0.0 else 0.0
            char_idx = 0
            type_counts: Dict[str, int] = {}
            brick_seq_idx = 0

            while True:
                if not tile_to_curve_end and char_idx >= len(pat):
                    break
                ch = pat[char_idx % len(pat)]
                char_idx += 1
                if ch not in brick_library:
                    raise KeyError(f"Brick character '{ch}' missing from brick_library")
                bd = brick_library[ch]
                step = bd.curve_step if bd.curve_step is not None else (bd.u + bd.mortar)
                if step <= 1e-9:
                    break

                s_mid = s + 0.5 * step
                if crv.closed:
                    if s + 0.5 * step > L + 1e-6:
                        break
                elif s >= L + 0.25 * bd.u:
                    break

                occ = type_counts.get(ch, 0)
                type_counts[ch] = occ + 1

                if not bd.is_gap and s_mid >= -0.45 * bd.u and s_mid <= L + 0.45 * bd.u:
                    # Clamp evaluation point onto curve; extrapolate linearly if overhanging
                    if 0.0 <= s_mid <= L:
                        p, tang, nrm, _ = crv.sample_at_s(s_mid)
                    elif s_mid < 0.0:
                        p0, tang, nrm, _ = crv.sample_at_s(0.0)
                        p = p0 + tang * s_mid
                    else:
                        p1, tang, nrm, _ = crv.sample_at_s(L)
                        p = p1 + tang * (s_mid - L)

                    # Orthonormal base frame: ex = curve tangent, ez = surface normal, ey = ez x ex
                    ex = tang
                    ez = nrm
                    ey = np.cross(ez, ex)
                    ey /= max(np.linalg.norm(ey), 1e-12)
                    ex = np.cross(ey, ez)
                    ex /= max(np.linalg.norm(ex), 1e-12)

                    base_frame = np.eye(4, dtype=float)
                    base_frame[:3, 0] = ex
                    base_frame[:3, 1] = ey
                    base_frame[:3, 2] = ez
                    base_frame[:3, 3] = p

                    # 5-DOF local transforms gated by T/F masks (Eqs. 18-26, Fig. 10)
                    a_deg = bd.alpha if BrickData._mask_active(bd.alpha_pattern, occ) else 0.0
                    b_deg = bd.beta if BrickData._mask_active(bd.beta_pattern, occ) else 0.0
                    g_deg = bd.gamma
                    dy = bd.delta if BrickData._mask_active(bd.delta_pattern, occ) else 0.0
                    dx = bd.epsilon if BrickData._mask_active(bd.epsilon_pattern, occ) else 0.0
                    dz = layer_z_offset + bd.z_offset

                    local_T = (
                        _trans(dx, dy, dz)
                        @ _rot_z(math.radians(a_deg))
                        @ _rot_y(math.radians(b_deg))
                        @ _rot_x(math.radians(g_deg))
                    )
                    frame = base_frame @ local_T

                    bricks.append(
                        make_box_brick(
                            frame=frame,
                            dims=(bd.u, bd.v, bd.w),
                            mortar=bd.mortar,
                            brick_type=ch,
                            layer=layer,
                            course_idx=crv.course_idx,
                            brick_idx=brick_seq_idx,
                            surface_normal=ez,
                            z_centered=z_centered,
                        )
                    )
                    brick_seq_idx += 1

                s += step
                if tile_to_curve_end and char_idx > 20000:
                    break

        return bricks


# ---------------------------------------------------------------------------
# 5. Cutter Component (Section 2.2, Figs. 15-16)
# ---------------------------------------------------------------------------


class Cutter:
    """Component 5: Trim overhanging bricks against surface border planes."""

    @staticmethod
    def cut_borders(
        bricks: Sequence[ConvexBrick],
        boundary_planes: Sequence[Tuple[np.ndarray, np.ndarray]],
        border_inset: float = 0.0,
        min_volume_ratio: float = 0.08,
    ) -> List[ConvexBrick]:
        """Clip bricks against outward-facing boundary planes (keeping inside half).

        Parameters
        ----------
        boundary_planes : list of (point, outward_normal)
            Outward normals point OUTSIDE the kept domain.
        border_inset : float
            Optional inward mortar offset (e.g. mortar/2 along a shared seam).
        min_volume_ratio : float
            Discard tiny slivers smaller than ``min_volume_ratio * nominal_volume``.
        """
        if not boundary_planes:
            return [b.copy() for b in bricks]

        kept: List[ConvexBrick] = []
        for b in bricks:
            cur: Optional[ConvexBrick] = b.copy()
            nom_vol = max(b.dims[0] * b.dims[1] * b.dims[2], 1e-12)
            for pt, nrm in boundary_planes:
                if cur is None:
                    break
                n_unit = np.asarray(nrm, dtype=float)
                n_unit = n_unit / max(np.linalg.norm(n_unit), 1e-12)
                p_shift = np.asarray(pt, dtype=float) - border_inset * n_unit
                cur = clip_brick_halfspace(cur, p_shift, n_unit)
            if cur is not None and cur.volume() >= min_volume_ratio * nom_vol:
                kept.append(cur)
        return kept


# ---------------------------------------------------------------------------
# 6. CullIntersection Component (Section 2.1.2, Figs. 2-7, Eqs. 8-15)
# ---------------------------------------------------------------------------


@dataclass
class CullReport:
    initial_count: int
    final_count: int
    pairs_checked: int
    pairs_resolved: int
    remaining_collisions: int
    iterations: int


class CullIntersection:
    """Component 6: R-tree / AABB-tree collision detection & plane cutting.

    Supports both PoliBrick modes (Fig. 2):
      - ``mode='bisect'``   (Fig. 2a, Figs. 3-7): cuts BOTH bricks with opposing
        surface-normal planes offset by +/- mortar/2 toward each brick's center.
      - ``mode='priority'`` (Fig. 2b-e): keeps the earlier brick unchanged and
        cuts the second brick parallel to the clashing side face offset by mortar.
    """

    @staticmethod
    def _side_faces_of(brick: ConvexBrick) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Return (normal, center) of non-top/bottom faces (excluding surface_normal faces)."""
        normals, centers = brick.face_normals_and_centers()
        sn = brick.surface_normal
        out = []
        for n, c in zip(normals, centers):
            if abs(float(np.dot(n, sn))) < 0.72:
                out.append((n, c))
        return out

    @staticmethod
    def _bisect_plane(
        b1: ConvexBrick, b2: ConvexBrick, sat_axis: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute PoliBrick Figs. 4-7 cutting plane (origin, normal_1_to_2).

        Uses surface normal as the plane's y-axis so cut joints remain orthogonal
        to the masonry shell, and chooses the x-axis from the sum of farthest-face
        normals (falling back cleanly to the SAT separating direction projected
        into the tangent plane).
        """
        c1 = b1.centroid()
        c2 = b2.centroid()
        sn = b1.surface_normal + b2.surface_normal
        lsn = np.linalg.norm(sn)
        sn = sn / lsn if lsn > 1e-12 else b1.surface_normal

        # Project SAT contact normal into local tangent plane (orthogonal to shell normal)
        n_cut = sat_axis - float(np.dot(sat_axis, sn)) * sn
        if np.linalg.norm(n_cut) < 1e-6:
            d = c2 - c1
            n_cut = d - float(np.dot(d, sn)) * sn
        if np.linalg.norm(n_cut) < 1e-9:
            n_cut = sat_axis
        n_cut = n_cut / max(np.linalg.norm(n_cut), 1e-12)
        if float(np.dot(c2 - c1, n_cut)) < 0.0:
            n_cut = -n_cut

        # Midpoint of overlapping projections along n_cut (Eq. 11)
        p1_max = float((b1.vertices @ n_cut).max())
        p2_min = float((b2.vertices @ n_cut).min())
        mid_proj = 0.5 * (p1_max + p2_min)
        mid_pt = 0.5 * (c1 + c2)
        origin = mid_pt + (mid_proj - float(np.dot(mid_pt, n_cut))) * n_cut
        return origin, n_cut

    @staticmethod
    def _priority_face_plane(
        keeper: ConvexBrick, victim: ConvexBrick, sat_axis: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """PoliBrick Fig. 2b-e: find side face of ``keeper`` best opposing ``victim``."""
        c_keep = keeper.centroid()
        c_vic = victim.centroid()
        to_vic = c_vic - c_keep
        best_score = -1e9
        best_n = sat_axis
        best_pt = c_keep
        for n, fc in CullIntersection._side_faces_of(keeper):
            # Prefer faces pointing toward victim AND aligned with SAT axis
            score = float(np.dot(n, sat_axis)) + 0.35 * float(np.dot(n, to_vic / max(np.linalg.norm(to_vic), 1e-9)))
            if score > best_score:
                best_score = score
                best_n = n
                best_pt = fc
        return best_pt, best_n

    @classmethod
    def resolve(
        cls,
        bricks: Sequence[ConvexBrick],
        mode: str = "bisect",
        mortar_clearance: Optional[float] = None,
        same_layer_only: bool = True,
        min_volume_ratio: float = 0.10,
        max_iters: int = 4,
    ) -> Tuple[List[ConvexBrick], CullReport]:
        """Resolve all brick-to-brick overlaps via AABBTree + half-space clipping."""
        if mode not in ("bisect", "priority"):
            raise ValueError("mode must be 'bisect' or 'priority'")

        work: List[Optional[ConvexBrick]] = [b.copy() for b in bricks]
        init_n = len(work)
        pairs_checked = 0
        pairs_resolved = 0
        iters_used = 0

        for it in range(max_iters):
            iters_used = it + 1
            active_idx = [i for i, b in enumerate(work) if b is not None]
            aabbs = [work[i].aabb() for i in active_idx]
            tree = AABBTree(aabbs)
            changed = 0

            for local_i, i in enumerate(active_idx):
                bi = work[i]
                if bi is None:
                    continue
                lo_i, hi_i = bi.aabb()
                m_pad = bi.mortar if mortar_clearance is None else mortar_clearance
                neighs = tree.query(lo_i, hi_i, pad=max(m_pad, 0.002))
                for local_j in neighs:
                    j = active_idx[local_j]
                    if j <= i:
                        continue
                    bj = work[j]
                    if bj is None:
                        continue
                    if same_layer_only and bi.layer != bj.layer:
                        continue
                    pairs_checked += 1
                    gap_req = (
                        0.5 * (bi.mortar + bj.mortar)
                        if mortar_clearance is None
                        else float(mortar_clearance)
                    )
                    # Check actual overlap (or violation of required mortar gap)
                    hit, pen, axis = sat_penetration(bi, bj, clearance=0.5 * gap_req)
                    if not hit or pen < 1e-4:
                        continue

                    nom_i = max(bi.dims[0] * bi.dims[1] * bi.dims[2], 1e-12)
                    nom_j = max(bj.dims[0] * bj.dims[1] * bj.dims[2], 1e-12)

                    if mode == "bisect":
                        origin, n_12 = cls._bisect_plane(bi, bj, axis)
                        half_m = 0.5 * gap_req
                        # Cut bi with outward normal +n_12 shifted toward bi by half_m
                        bi_new = clip_brick_halfspace(bi, origin - half_m * n_12, n_12)
                        # Cut bj with outward normal -n_12 shifted toward bj by half_m
                        bj_new = clip_brick_halfspace(bj, origin + half_m * n_12, -n_12)
                        if bi_new is None or bi_new.volume() < min_volume_ratio * nom_i:
                            work[i] = None
                        else:
                            work[i] = bi_new
                            bi = bi_new
                        if bj_new is None or bj_new.volume() < min_volume_ratio * nom_j:
                            work[j] = None
                        else:
                            work[j] = bj_new
                    else:
                        # Priority mode: keep bi intact, cut bj parallel to bi's clashing face
                        face_pt, face_n = cls._priority_face_plane(bi, bj, axis)
                        # Keep side of bj with (x - (face_pt + gap*face_n)) . (-face_n) <= 0
                        bj_new = clip_brick_halfspace(bj, face_pt + gap_req * face_n, -face_n)
                        if bj_new is None or bj_new.volume() < min_volume_ratio * nom_j:
                            work[j] = None
                        else:
                            work[j] = bj_new

                    pairs_resolved += 1
                    changed += 1
                    if work[i] is None:
                        break

            if changed == 0:
                break

        final_bricks = [b for b in work if b is not None]
        rem = cls.count_collisions(final_bricks, same_layer_only=same_layer_only, tol=1e-4)
        report = CullReport(
            initial_count=init_n,
            final_count=len(final_bricks),
            pairs_checked=pairs_checked,
            pairs_resolved=pairs_resolved,
            remaining_collisions=rem,
            iterations=iters_used,
        )
        return final_bricks, report

    @staticmethod
    def count_collisions(
        bricks: Sequence[ConvexBrick], same_layer_only: bool = True, tol: float = 1e-4
    ) -> int:
        """Exact count of colliding brick pairs (strictly intersecting solids > tol)."""
        if not bricks:
            return 0
        tree = AABBTree([b.aabb() for b in bricks])
        count = 0
        for i, bi in enumerate(bricks):
            lo, hi = bi.aabb()
            for j in tree.query(lo, hi, pad=0.0):
                if j <= i:
                    continue
                bj = bricks[j]
                if same_layer_only and bi.layer != bj.layer:
                    continue
                hit, pen, _ = sat_penetration(bi, bj, clearance=0.0)
                if hit and pen > tol:
                    count += 1
        return count
