"""Parametric NURBS surface evaluator and benchmark vault geometries.

Implements exact Cox-de Boor rational B-spline (NURBS) surface evaluation
S(u, v) (Pourfouladi et al. 2025, Eqs. 3-5) with analytical partial derivatives,
closest-point projection (cKDTree seed + damped Gauss-Newton), optional
parametric trimming masks, and factories for every benchmark vault in:
  - Pourfouladi, Pingaro & Valente (2025), Computers and Structures 311, 107722
  - Rajabzadeh & Sassone (2017), Nexus Network Journal 19:5-25
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence, Tuple
import math
import numpy as np
from scipy.spatial import cKDTree


def _open_uniform_knots(n_ctrl: int, degree: int) -> np.ndarray:
    """Create a clamped uniform knot vector on [0, 1] for n_ctrl control points."""
    if n_ctrl <= degree:
        raise ValueError(f"Need n_ctrl > degree, got n_ctrl={n_ctrl}, degree={degree}")
    n_internal = n_ctrl - degree - 1
    knots = np.zeros(n_ctrl + degree + 1, dtype=float)
    knots[-(degree + 1) :] = 1.0
    if n_internal > 0:
        knots[degree + 1 : degree + 1 + n_internal] = np.linspace(
            0.0, 1.0, n_internal + 2, dtype=float
        )[1:-1]
    return knots


def _find_span(n_ctrl: int, degree: int, u: float, knots: np.ndarray) -> int:
    """Piegl & Tiller Algorithm A2.1: find knot span index."""
    n = n_ctrl - 1
    u = float(np.clip(u, knots[degree], knots[n + 1]))
    if u >= knots[n + 1]:
        return n
    low, high = degree, n + 1
    mid = (low + high) // 2
    while u < knots[mid] or u >= knots[mid + 1]:
        if u < knots[mid]:
            high = mid
        else:
            low = mid
        mid = (low + high) // 2
    return mid


def _basis_funs_and_derivs(
    span: int, u: float, degree: int, knots: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute B-spline basis values N[0..p] and 1st derivatives dN[0..p]."""
    p = degree
    ndu = np.zeros((p + 1, p + 1), dtype=float)
    left = np.zeros(p + 1, dtype=float)
    right = np.zeros(p + 1, dtype=float)
    ndu[0, 0] = 1.0
    for j in range(1, p + 1):
        left[j] = u - knots[span + 1 - j]
        right[j] = knots[span + j] - u
        saved = 0.0
        for r in range(j):
            ndu[j, r] = right[r + 1] + left[j - r]
            denom = ndu[j, r]
            temp = ndu[r, j - 1] / denom if abs(denom) > 1e-15 else 0.0
            ndu[r, j] = saved + right[r + 1] * temp
            saved = left[j - r] * temp
        ndu[j, j] = saved

    N = ndu[:, p].copy()
    dN = np.zeros(p + 1, dtype=float)
    if p >= 1:
        for r in range(p + 1):
            val = 0.0
            if r >= 1:
                denom = ndu[p, r - 1]
                if abs(denom) > 1e-15:
                    val += ndu[r - 1, p - 1] / denom
            if r <= p - 1:
                denom = ndu[p, r]
                if abs(denom) > 1e-15:
                    val -= ndu[r, p - 1] / denom
            dN[r] = p * val
    return N, dN


class NURBSSurface:
    """Rational B-spline (NURBS) surface S(u, v) on [0, 1] x [0, 1].

    Parameters
    ----------
    control_points : ndarray, shape (nu, nv, 3)
        Grid of 3D control points B_{i,j}.
    weights : ndarray, shape (nu, nv), optional
        Positive rational weights w_{i,j} (defaults to all ones = B-spline).
    degree_u, degree_v : int
        Polynomial degrees p, q in u and v.
    knots_u, knots_v : ndarray, optional
        Clamped knot vectors on [0, 1].
    trim_fn : callable(u, v) -> float, optional
        Signed trim function: <= 0 means inside the trimmed domain.
    boundary_planes : list of (point, outward_normal), optional
        Explicit 3D trimming planes used by PoliBrick's Cutter component.
    name : str
        Human-readable label for the surface/patch.
    """

    def __init__(
        self,
        control_points: np.ndarray,
        weights: Optional[np.ndarray] = None,
        degree_u: int = 3,
        degree_v: int = 3,
        knots_u: Optional[np.ndarray] = None,
        knots_v: Optional[np.ndarray] = None,
        trim_fn: Optional[Callable[[float, float], float]] = None,
        boundary_planes: Optional[Sequence[Tuple[np.ndarray, np.ndarray]]] = None,
        flip_normal: bool = False,
        name: str = "nurbs_surface",
    ) -> None:
        self.ctrl = np.asarray(control_points, dtype=float)
        if self.ctrl.ndim != 3 or self.ctrl.shape[2] != 3:
            raise ValueError(f"Expected (nu, nv, 3) control_points, got {self.ctrl.shape}")
        nu, nv, _ = self.ctrl.shape
        self.weights = (
            np.ones((nu, nv), dtype=float)
            if weights is None
            else np.asarray(weights, dtype=float)
        )
        self.degree_u = min(int(degree_u), nu - 1)
        self.degree_v = min(int(degree_v), nv - 1)
        self.knots_u = (
            _open_uniform_knots(nu, self.degree_u)
            if knots_u is None
            else np.asarray(knots_u, dtype=float)
        )
        self.knots_v = (
            _open_uniform_knots(nv, self.degree_v)
            if knots_v is None
            else np.asarray(knots_v, dtype=float)
        )
        self.trim_fn = trim_fn
        self.boundary_planes = (
            [(np.asarray(p, float), np.asarray(n, float) / np.linalg.norm(n)) for p, n in boundary_planes]
            if boundary_planes
            else []
        )
        self.flip_normal = bool(flip_normal)
        self.name = name
        # Homogeneous weighted control grid [w*x, w*y, w*z, w]
        self._ctrl_w = np.empty((nu, nv, 4), dtype=float)
        self._ctrl_w[:, :, :3] = self.ctrl * self.weights[:, :, None]
        self._ctrl_w[:, :, 3] = self.weights
        # Lazy KD-tree cache for fast closest-point queries
        self._kd_tree: Optional[cKDTree] = None
        self._kd_uv: Optional[np.ndarray] = None

    @property
    def domain_u(self) -> Tuple[float, float]:
        return float(self.knots_u[self.degree_u]), float(self.knots_u[-self.degree_u - 1])

    @property
    def domain_v(self) -> Tuple[float, float]:
        return float(self.knots_v[self.degree_v]), float(self.knots_v[-self.degree_v - 1])

    def eval_with_derivatives(
        self, u: float, v: float
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Evaluate S(u, v) and partial derivatives (Su, Sv) via quotient rule."""
        u0, u1 = self.domain_u
        v0, v1 = self.domain_v
        u = float(np.clip(u, u0, u1))
        v = float(np.clip(v, v0, v1))
        nu, nv = self.ctrl.shape[:2]
        pu, pv = self.degree_u, self.degree_v
        su = _find_span(nu, pu, u, self.knots_u)
        sv = _find_span(nv, pv, v, self.knots_v)
        Nu, dNu = _basis_funs_and_derivs(su, u, pu, self.knots_u)
        Nv, dNv = _basis_funs_and_derivs(sv, v, pv, self.knots_v)

        patch = self._ctrl_w[su - pu : su + 1, sv - pv : sv + 1, :]  # (pu+1, pv+1, 4)
        # Contract along v then u
        tmp_v = np.tensordot(patch, Nv, axes=([1], [0]))  # (pu+1, 4)
        tmp_dv = np.tensordot(patch, dNv, axes=([1], [0]))  # (pu+1, 4)
        H = Nu @ tmp_v
        Hu = dNu @ tmp_v
        Hv = Nu @ tmp_dv

        w = H[3]
        if abs(w) < 1e-14:
            w = 1e-14
        P = H[:3] / w
        Su = (Hu[:3] - Hu[3] * P) / w
        Sv = (Hv[:3] - Hv[3] * P) / w
        return P, Su, Sv

    def eval(self, u: float, v: float) -> np.ndarray:
        return self.eval_with_derivatives(u, v)[0]

    def normal(self, u: float, v: float) -> np.ndarray:
        _, Su, Sv = self.eval_with_derivatives(u, v)
        n = np.cross(Su, Sv)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            # Handle degenerate pole (e.g., dome apex) by small interior perturbation
            u0, u1 = self.domain_u
            v0, v1 = self.domain_v
            uu = u + (1e-4 if u < 0.5 * (u0 + u1) else -1e-4)
            vv = v + (1e-4 if v < 0.5 * (v0 + v1) else -1e-4)
            _, Su, Sv = self.eval_with_derivatives(uu, vv)
            n = np.cross(Su, Sv)
            ln = np.linalg.norm(n)
        n = n / max(ln, 1e-12)
        return -n if self.flip_normal else n

    def frame(self, u: float, v: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return orthonormal tangent frame (origin, eu, ev, n) at (u, v)."""
        P, Su, Sv = self.eval_with_derivatives(u, v)
        n = np.cross(Su, Sv)
        ln = np.linalg.norm(n)
        if ln < 1e-12:
            n = self.normal(u, v)
        else:
            n = n / ln
            if self.flip_normal:
                n = -n
        eu = Su - np.dot(Su, n) * n
        leu = np.linalg.norm(eu)
        if leu < 1e-12:
            alt = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            eu = alt - np.dot(alt, n) * n
            eu /= np.linalg.norm(eu)
        else:
            eu /= leu
        ev = np.cross(n, eu)
        ev /= np.linalg.norm(ev)
        return P, eu, ev, n

    def is_inside(self, u: float, v: float, tol: float = 1e-6) -> bool:
        u0, u1 = self.domain_u
        v0, v1 = self.domain_v
        if u < u0 - tol or u > u1 + tol or v < v0 - tol or v > v1 + tol:
            return False
        if self.trim_fn is not None:
            return float(self.trim_fn(u, v)) <= tol
        return True

    def _ensure_kdtree(self, res: int = 48) -> None:
        if self._kd_tree is not None:
            return
        u0, u1 = self.domain_u
        v0, v1 = self.domain_v
        us = np.linspace(u0, u1, res)
        vs = np.linspace(v0, v1, res)
        pts = []
        uvs = []
        for u in us:
            for v in vs:
                pts.append(self.eval(u, v))
                uvs.append((u, v))
        self._kd_uv = np.asarray(uvs, dtype=float)
        self._kd_tree = cKDTree(np.asarray(pts, dtype=float))

    def closest_uv(
        self, point: np.ndarray, uv_hint: Optional[Tuple[float, float]] = None, max_iter: int = 12
    ) -> Tuple[float, float, np.ndarray]:
        """Project a 3D point onto S(u, v) using KD-tree seed + damped Gauss-Newton."""
        q = np.asarray(point, dtype=float)
        u0, u1 = self.domain_u
        v0, v1 = self.domain_v
        if uv_hint is None:
            self._ensure_kdtree()
            _, idx = self._kd_tree.query(q)
            u, v = float(self._kd_uv[idx, 0]), float(self._kd_uv[idx, 1])
        else:
            u, v = float(np.clip(uv_hint[0], u0, u1)), float(np.clip(uv_hint[1], v0, v1))

        for _ in range(max_iter):
            P, Su, Sv = self.eval_with_derivatives(u, v)
            r = P - q
            g11 = float(np.dot(Su, Su)) + 1e-12
            g12 = float(np.dot(Su, Sv))
            g22 = float(np.dot(Sv, Sv)) + 1e-12
            det = g11 * g22 - g12 * g12
            if abs(det) < 1e-18:
                break
            rhs_u = -float(np.dot(r, Su))
            rhs_v = -float(np.dot(r, Sv))
            du = (g22 * rhs_u - g12 * rhs_v) / det
            dv = (-g12 * rhs_u + g11 * rhs_v) / det
            # Damped step to stay well-behaved near boundaries
            step = math.hypot(du, dv)
            if step > 0.15:
                scale = 0.15 / step
                du *= scale
                dv *= scale
            un = float(np.clip(u + du, u0, u1))
            vn = float(np.clip(v + dv, v0, v1))
            if abs(un - u) < 1e-9 and abs(vn - v) < 1e-9:
                u, v = un, vn
                break
            u, v = un, vn

        return u, v, self.eval(u, v)

    def sample_mesh(
        self, nu: int = 36, nv: int = 36
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Triangulate the (optionally trimmed) NURBS surface for rendering."""
        u0, u1 = self.domain_u
        v0, v1 = self.domain_v
        us = np.linspace(u0, u1, nu)
        vs = np.linspace(v0, v1, nv)
        verts = np.zeros((nu * nv, 3), dtype=float)
        inside = np.zeros((nu, nv), dtype=bool)
        for i, u in enumerate(us):
            for j, v in enumerate(vs):
                verts[i * nv + j] = self.eval(u, v)
                inside[i, j] = self.is_inside(u, v, tol=1e-4)
        tris = []
        for i in range(nu - 1):
            for j in range(nv - 1):
                u_mid = 0.5 * (us[i] + us[i + 1])
                v_mid = 0.5 * (vs[j] + vs[j + 1])
                if self.trim_fn is not None and not self.is_inside(u_mid, v_mid, tol=1e-3):
                    continue
                if not (inside[i, j] or inside[i + 1, j] or inside[i + 1, j + 1] or inside[i, j + 1]):
                    continue
                a = i * nv + j
                b = (i + 1) * nv + j
                c = (i + 1) * nv + (j + 1)
                d = i * nv + (j + 1)
                tris.append([a, b, c])
                tris.append([a, c, d])
        return verts, np.asarray(tris, dtype=int) if tris else np.zeros((0, 3), dtype=int)

    def isocurves(
        self, nu_lines: int = 11, nv_lines: int = 11, samples: int = 48
    ) -> list[np.ndarray]:
        """Return (u, v) isocurve polylines (clipped to trim domain if present)."""
        u0, u1 = self.domain_u
        v0, v1 = self.domain_v
        curves: list[np.ndarray] = []

        def _collect(uv_seq):
            seg = []
            for u, v in uv_seq:
                if self.is_inside(u, v, tol=1e-4):
                    seg.append(self.eval(u, v))
                else:
                    if len(seg) >= 2:
                        curves.append(np.asarray(seg))
                    seg = []
            if len(seg) >= 2:
                curves.append(np.asarray(seg))

        for u in np.linspace(u0, u1, nu_lines):
            _collect([(u, v) for v in np.linspace(v0, v1, samples)])
        for v in np.linspace(v0, v1, nv_lines):
            _collect([(u, v) for u in np.linspace(u0, u1, samples)])
        return curves


# ---------------------------------------------------------------------------
# Benchmark NURBS Surface Factories from Both Papers
# ---------------------------------------------------------------------------


def _fit_bicubic_nurbs(
    fn: Callable[[float, float], np.ndarray],
    nu: int = 9,
    nv: int = 9,
    **kwargs,
) -> NURBSSurface:
    """Create a smooth bicubic B-spline NURBS surface interpolating fn(u, v).

    Uses exact Greville-abscissa collocation (solving the 1D B-spline
    interpolation matrix along u and v) so the NURBS surface matches fn(u, v)
    to sub-millimeter precision while staying a true degree-(3, 3) NURBS patch.
    """
    pu = min(3, nu - 1)
    pv = min(3, nv - 1)
    ku = _open_uniform_knots(nu, pu)
    kv = _open_uniform_knots(nv, pv)
    # Greville abscissae
    gu = np.array([ku[i + 1 : i + pu + 1].mean() for i in range(nu)])
    gv = np.array([kv[j + 1 : j + pv + 1].mean() for j in range(nv)])

    # Collocation matrices Au, Av
    Au = np.zeros((nu, nu), dtype=float)
    for r, u in enumerate(gu):
        sp = _find_span(nu, pu, u, ku)
        N, _ = _basis_funs_and_derivs(sp, u, pu, ku)
        Au[r, sp - pu : sp + 1] = N

    Av = np.zeros((nv, nv), dtype=float)
    for r, v in enumerate(gv):
        sp = _find_span(nv, pv, v, kv)
        N, _ = _basis_funs_and_derivs(sp, v, pv, kv)
        Av[r, sp - pv : sp + 1] = N

    samples = np.zeros((nu, nv, 3), dtype=float)
    for i, u in enumerate(gu):
        for j, v in enumerate(gv):
            samples[i, j] = fn(float(u), float(v))

    # Solve Au @ tmp = samples along axis 0, then Av @ ctrl^T along axis 1
    tmp = np.linalg.solve(Au, samples.reshape(nu, nv * 3)).reshape(nu, nv, 3)
    ctrl = np.empty_like(tmp)
    for i in range(nu):
        ctrl[i] = np.linalg.solve(Av, tmp[i])

    return NURBSSurface(
        ctrl,
        degree_u=pu,
        degree_v=pv,
        knots_u=ku,
        knots_v=kv,
        **kwargs,
    )


def novi_ligure_barrel_vault(
    span: float = 2.555, rise: float = 0.830, depth: float = 2.860
) -> NURBSSurface:
    """PoliBrick Section 3 (Fig. 17): Novi Ligure segmental barrel vault.

    u runs along the arch span (0..1), v runs along the vault depth (0..1).
    """
    half = 0.5 * span
    R = (half * half + rise * rise) / (2.0 * rise)
    theta_max = math.asin(half / R)
    z_center = rise - R

    def fn(u: float, v: float) -> np.ndarray:
        th = -theta_max + 2.0 * theta_max * u
        x = R * math.sin(th)
        y = -0.5 * depth + depth * v
        z = z_center + R * math.cos(th)
        return np.array([x, y, z], dtype=float)

    planes = [
        (np.array([-half, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([half, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.array([0.0, -0.5 * depth, 0.0]), np.array([0.0, -1.0, 0.0])),
        (np.array([0.0, 0.5 * depth, 0.0]), np.array([0.0, 1.0, 0.0])),
    ]
    return _fit_bicubic_nurbs(
        fn,
        nu=11,
        nv=7,
        boundary_planes=planes,
        flip_normal=False,
        name="novi_ligure_barrel_vault",
    )


def barrel_vault(
    span: float = 3.2, rise: float = 1.1, depth: float = 4.2, name: str = "barrel_vault"
) -> NURBSSurface:
    """Circular segmental barrel vault (PoliBrick Figs. 21 & 22)."""
    srf = novi_ligure_barrel_vault(span=span, rise=rise, depth=depth)
    srf.name = name
    return srf


def cross_vault_webs(span: float = 4.0, rise: float = 1.6) -> list[NURBSSurface]:
    """PoliBrick Fig. 24: 4 intersecting groin-trimmed barrel webs of a cross vault.

    Each web is a circular barrel trimmed by the two 45-degree diagonal groin planes
    |x| <= y (rotated by 0, 90, 180, 270 deg).
    """
    half = 0.5 * span
    R = (half * half + rise * rise) / (2.0 * rise)
    theta_max = math.asin(half / R)
    z_center = rise - R
    webs: list[NURBSSurface] = []

    for k in range(4):
        ang = k * 0.5 * math.pi
        ca, sa = math.cos(ang), math.sin(ang)

        def make_fn(ca=ca, sa=sa):
            def fn(u: float, v: float) -> np.ndarray:
                # u across arch [-half, half], v from crown (0) to outer edge (+half)
                th = -theta_max + 2.0 * theta_max * u
                lx = R * math.sin(th)
                ly = half * v
                lz = z_center + R * math.cos(th)
                return np.array([ca * lx - sa * ly, sa * lx + ca * ly, lz], dtype=float)
            return fn

        def make_trim():
            def trim(u: float, v: float) -> float:
                th = -theta_max + 2.0 * theta_max * u
                lx = R * math.sin(th)
                ly = half * v
                return abs(lx) - ly  # inside when |lx| <= ly
            return trim

        # Outward normals of the 3 boundary planes in local frame:
        #   outer edge: ly <= half -> +y_loc
        #   groin right: lx - ly <= 0 -> (+1, -1, 0)/sqrt2
        #   groin left: -lx - ly <= 0 -> (-1, -1, 0)/sqrt2
        def rot(vec):
            return np.array([ca * vec[0] - sa * vec[1], sa * vec[0] + ca * vec[1], vec[2]])

        s2 = math.sqrt(0.5)
        planes = [
            (rot(np.array([0.0, half, 0.0])), rot(np.array([0.0, 1.0, 0.0]))),
            (np.zeros(3), rot(np.array([s2, -s2, 0.0]))),
            (np.zeros(3), rot(np.array([-s2, -s2, 0.0]))),
        ]
        webs.append(
            _fit_bicubic_nurbs(
                make_fn(),
                nu=11,
                nv=7,
                trim_fn=make_trim(),
                boundary_planes=planes,
                flip_normal=False,
                name=f"cross_vault_web_{k}",
            )
        )
    return webs


def hemispherical_dome(
    radius: float = 2.4,
    elev_min_deg: float = 12.0,
    elev_max_deg: float = 78.0,
    name: str = "arsalan_jadheb_dome",
) -> NURBSSurface:
    """PoliBrick Fig. 25: Masonry dome with oculus (Arsalan Jadheb Tomb style).

    u in [0, 1] is azimuth [0, 2*pi], v in [0, 1] is elevation [elev_min, elev_max].
    """
    e0 = math.radians(elev_min_deg)
    e1 = math.radians(elev_max_deg)

    def fn(u: float, v: float) -> np.ndarray:
        az = 2.0 * math.pi * u
        el = e0 + (e1 - e0) * v
        r_xy = radius * math.cos(el)
        return np.array(
            [r_xy * math.cos(az), r_xy * math.sin(az), radius * math.sin(el) - radius * math.sin(e0)],
            dtype=float,
        )

    return _fit_bicubic_nurbs(
        fn,
        nu=25,
        nv=11,
        flip_normal=False,
        name=name,
    )


def helicoidal_skew_arch(
    span: float = 3.2,
    rise: float = 1.15,
    depth: float = 2.6,
    skew_deg: float = 32.0,
    name: str = "helicoidal_skew_arch",
) -> NURBSSurface:
    """PoliBrick Fig. 27 & Forgacs et al. (2018): Helicoidal skew masonry arch.

    Each springing edge is skewed in plan by skew_deg (parallelogram footprint),
    so straight longitudinal edges shift by x * tan(skew_deg) along y.
    """
    half = 0.5 * span
    R = (half * half + rise * rise) / (2.0 * rise)
    theta_max = math.asin(half / R)
    z_center = rise - R
    tan_skew = math.tan(math.radians(skew_deg))

    def fn(u: float, v: float) -> np.ndarray:
        th = -theta_max + 2.0 * theta_max * u
        x = R * math.sin(th)
        y = (-0.5 * depth + depth * v) + x * tan_skew
        z = z_center + R * math.cos(th)
        return np.array([x, y, z], dtype=float)

    # Skewed front/back vertical planes: y - x*tan(skew) = +/- depth/2
    n_front = np.array([tan_skew, -1.0, 0.0])
    n_front /= np.linalg.norm(n_front)
    n_back = -n_front
    planes = [
        (np.array([-half, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
        (np.array([half, 0.0, 0.0]), np.array([1.0, 0.0, 0.0])),
        (np.array([0.0, -0.5 * depth, 0.0]), n_front),
        (np.array([0.0, 0.5 * depth, 0.0]), n_back),
    ]
    return _fit_bicubic_nurbs(
        fn,
        nu=11,
        nv=7,
        boundary_planes=planes,
        flip_normal=False,
        name=name,
    )


def freeform_catalan_shell(
    span_x: float = 4.2,
    span_y: float = 3.4,
    rise: float = 1.45,
    name: str = "freeform_catalan_shell",
) -> NURBSSurface:
    """Rajabzadeh & Sassone (2017) Figs. 14-18: Doubly-curved asymmetric free-form shell.

    Combines positive Gaussian curvature over the dome crown with gentle saddle
    inflection near the open arch fronts so both geodesic convergence and
    divergence occur naturally.
    """
    hx, hy = 0.5 * span_x, 0.5 * span_y

    def fn(u: float, v: float) -> np.ndarray:
        s = 2.0 * u - 1.0  # [-1, 1]
        t = 2.0 * v - 1.0  # [-1, 1]
        x = hx * s * (1.0 + 0.08 * t)
        y = hy * t * (1.0 - 0.06 * s * s)
        # Asymmetric funicular dome + slight undulating arch openings
        z = (
            rise * (1.0 - 0.62 * s * s - 0.42 * t * t + 0.14 * s * s * t * t)
            + 0.18 * math.sin(0.5 * math.pi * s) * (1.0 - t * t)
        )
        return np.array([x, y, max(z, 0.0)], dtype=float)

    planes = [
        (np.array([0.0, 0.0, -1e-4]), np.array([0.0, 0.0, -1.0])),
    ]
    return _fit_bicubic_nurbs(
        fn,
        nu=11,
        nv=11,
        boundary_planes=planes,
        flip_normal=False,
        name=name,
    )
