"""Brick Pattern incremental surface-marching algorithm (Rajabzadeh & Sassone, 2017).

Faithful, standalone Python implementation of:
    S. Rajabzadeh, M. Sassone, "Brick Patterning on Free-Form Surfaces",
    Nexus Network Journal (2017) 19:5-25, DOI 10.1007/s00004-016-0305-9.

Key geometric primitives implemented verbatim from the paper:
    1. Brick cuboid parametrization with half-dimensions (a, b, c) and mortar d (Fig. 3).
    2. Surface tangent alignment via {R} = {Nb} x {Ns}, cos(alpha) = {Nb} . {Ns} (Figs. 4-5).
    3. Full 16-neighbor relative offset lattice (Fig. 7 & Table 1).
    4. Curved-surface tangent-plane direction projection / parallel transport (Fig. 9).
    5. Automated marching commands:
         - ``brick_line``       (geodesic sequence of n bricks)
         - ``stretcher_bond``   (multi-course staggered surface marching, Fig. 14a)
         - ``herringbone_bond`` (90-deg interlocking herringbone marching, Fig. 14b)
    6. ``special_brick_cut`` (Fig. 10 & Fig. 13): cuts overlapping output brick
       with a plane parallel to N_out and the clashing face edge of the input
       brick, offset by mortar thickness d.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np

from .nurbs import NURBSSurface
from .polyhedron import (
    AABBTree,
    ConvexBrick,
    clip_brick_halfspace,
    make_box_brick,
    sat_penetration,
)


def neighbor_offset_table(a: float, b: float, d: float) -> Dict[int, Tuple[float, float, float]]:
    """Rajabzadeh & Sassone (2017) Table 1 & Fig. 7: all 16 neighbor offsets.

    Returns dict mapping point index 1..16 -> (dx_local, dy_local, rel_yaw_deg)
    where a = L/2, b = W/2, d = mortar gap.
    """
    return {
        1: (+2 * a + d, 0.0, 0.0),
        2: (+a + b + d, +a - b, 90.0),
        3: (+a + 0.5 * d, +2 * b + d, 0.0),
        4: (+a - b, +a + b + d, 90.0),
        5: (0.0, +2 * b + d, 0.0),
        6: (-a + b, +a + b + d, 90.0),
        7: (-a - 0.5 * d, +2 * b + d, 0.0),
        8: (-a - b - d, +a - b, 90.0),
        9: (-2 * a - d, 0.0, 0.0),
        10: (-a - b - d, -a + b, 90.0),
        11: (-a - 0.5 * d, -2 * b - d, 0.0),
        12: (-a + b, -a - b - d, 90.0),
        13: (0.0, -2 * b - d, 0.0),
        14: (+a - b, -a - b - d, 90.0),
        15: (+a + 0.5 * d, -2 * b - d, 0.0),
        16: (+a + b + d, -a + b, 90.0),
    }


def project_direction_to_tangent_plane(
    dir_in: np.ndarray, n_out: np.ndarray
) -> np.ndarray:
    """Rajabzadeh & Sassone (2017) Fig. 9: parallel transport onto output tangent plane.

    The projecting plane perpendicular to the output reference plane passing
    through (O_out, dir_in, n_out) intersects the output tangent plane along
    the orthogonal projection of ``dir_in`` onto ``n_out^perp``.
    """
    n = n_out / max(np.linalg.norm(n_out), 1e-12)
    proj = dir_in - float(np.dot(dir_in, n)) * n
    lp = np.linalg.norm(proj)
    if lp < 1e-12:
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        proj = ref - float(np.dot(ref, n)) * n
        lp = np.linalg.norm(proj)
    return proj / lp


def _rotate_in_plane(vec: np.ndarray, normal: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rodrigues yaw rotation of tangent vector ``vec`` around ``normal``."""
    rad = math.radians(angle_deg)
    c, s = math.cos(rad), math.sin(rad)
    return c * vec + s * np.cross(normal, vec)


def make_surface_brick_frame(
    surface: NURBSSurface,
    u: float,
    v: float,
    dir_hint: np.ndarray,
    yaw_deg: float = 0.0,
    z_offset: float = 0.0,
) -> np.ndarray:
    """Align brick normal to surface normal and orient yaw via tangent projection."""
    p, _, _, n = surface.frame(u, v)
    ex = project_direction_to_tangent_plane(dir_hint, n)
    if abs(yaw_deg) > 1e-9:
        ex = _rotate_in_plane(ex, n, yaw_deg)
        ex /= max(np.linalg.norm(ex), 1e-12)
    ey = np.cross(n, ex)
    ey /= max(np.linalg.norm(ey), 1e-12)
    frame = np.eye(4, dtype=float)
    frame[:3, 0] = ex
    frame[:3, 1] = ey
    frame[:3, 2] = n
    frame[:3, 3] = p + z_offset * n
    return frame


def step_to_neighbor(
    surface: NURBSSurface,
    prev_frame: np.ndarray,
    prev_uv: Tuple[float, float],
    dx_local: float,
    dy_local: float,
    rel_yaw_deg: float = 0.0,
    z_offset: float = 0.0,
) -> Optional[Tuple[np.ndarray, Tuple[float, float]]]:
    """March one neighbor step from ``prev_frame`` and project cleanly back onto S(u, v)."""
    ex = prev_frame[:3, 0]
    ey = prev_frame[:3, 1]
    origin = prev_frame[:3, 3] - z_offset * prev_frame[:3, 2]

    # Two-stage midpoint tangent-step + closest-point pull stays accurate on high curvature
    target_pt = origin + dx_local * ex + dy_local * ey
    u_new, v_new, p_new = surface.closest_uv(target_pt, uv_hint=prev_uv)

    u0, u1 = surface.domain_u
    v0, v1 = surface.domain_v
    # Reject if clamped hard onto the UV boundary (stepped off the surface)
    on_edge = (
        (u_new <= u0 + 1e-5 and prev_uv[0] <= u0 + 1e-4)
        or (u_new >= u1 - 1e-5 and prev_uv[0] >= u1 - 1e-4)
        or (v_new <= v0 + 1e-5 and prev_uv[1] <= v0 + 1e-4)
        or (v_new >= v1 - 1e-5 and prev_uv[1] >= v1 - 1e-4)
    )
    if not surface.is_inside(u_new, v_new, tol=1e-4):
        return None
    if on_edge and np.linalg.norm(p_new - origin) < 0.45 * math.hypot(dx_local, dy_local):
        return None

    # Correct geodesic step length slightly if surface curvature foreshortened it
    step_vec = p_new - origin
    step_len = float(np.linalg.norm(step_vec))
    target_len = math.hypot(dx_local, dy_local)
    if step_len > 1e-6 and abs(step_len - target_len) > 0.03 * target_len:
        refined_pt = origin + step_vec * (target_len / step_len)
        u_new, v_new, p_new = surface.closest_uv(refined_pt, uv_hint=(u_new, v_new))
        if not surface.is_inside(u_new, v_new, tol=1e-4):
            return None
        if np.linalg.norm(p_new - origin) < 0.55 * target_len:
            return None

    new_frame = make_surface_brick_frame(
        surface, u_new, v_new, dir_hint=ex, yaw_deg=rel_yaw_deg, z_offset=z_offset
    )
    return new_frame, (u_new, v_new)


def special_brick_cut(
    keeper: ConvexBrick, victim: ConvexBrick, mortar: float
) -> Optional[ConvexBrick]:
    """Rajabzadeh & Sassone (2017) Fig. 10 & Fig. 13: cut overlapping brick.

    Builds the cutting plane parallel to ``victim.surface_normal`` and the
    intersecting side face of ``keeper``, offset outward by ``mortar``.
    """
    hit, pen, axis = sat_penetration(keeper, victim, clearance=0.5 * mortar)
    if not hit or pen < 1e-4:
        return victim

    normals, centers = keeper.face_normals_and_centers()
    best_score = -1e9
    best_n = axis
    best_pt = keeper.centroid()
    for n, fc in zip(normals, centers):
        if abs(float(np.dot(n, keeper.surface_normal))) > 0.72:
            continue
        score = float(np.dot(n, axis))
        if score > best_score:
            best_score = score
            best_n = n
            best_pt = fc

    # Make cutting plane strictly parallel to victim's surface normal (Fig. 10)
    n_out = victim.surface_normal
    cut_n = best_n - float(np.dot(best_n, n_out)) * n_out
    if np.linalg.norm(cut_n) < 1e-8:
        cut_n = best_n
    cut_n /= np.linalg.norm(cut_n)
    if float(np.dot(cut_n, axis)) < 0.0:
        cut_n = -cut_n

    # Anchor plane at keeper's extremal vertex along cut_n so curved dihedral tilt
    # cannot leave residual top/bottom corner overlaps, then offset by mortar.
    k_max = float((keeper.vertices @ cut_n).max())
    anchor = best_pt + (k_max - float(np.dot(best_pt, cut_n))) * cut_n
    return clip_brick_halfspace(victim, anchor + mortar * cut_n, -cut_n)


@dataclass
class MarchingReport:
    placed: int
    special_cuts: int
    culled_overlaps: int
    remaining_collisions: int


class BrickPatternMarcher:
    """Interactive/automatic incremental bricklaying engine (Rajabzadeh & Sassone 2017)."""

    def __init__(
        self,
        surface: NURBSSurface,
        brick_dims: Tuple[float, float, float] = (0.24, 0.115, 0.025),
        mortar: float = 0.010,
        layer: int = 0,
        z_offset: float = 0.0,
    ) -> None:
        self.surface = surface
        self.dims = (float(brick_dims[0]), float(brick_dims[1]), float(brick_dims[2]))
        self.mortar = float(mortar)
        self.layer = int(layer)
        self.z_offset = float(z_offset)
        self.a = 0.5 * self.dims[0]
        self.b = 0.5 * self.dims[1]
        self.c = 0.5 * self.dims[2]
        self.table = neighbor_offset_table(self.a, self.b, self.mortar)

    def _initial_frame(self, start_uv: Tuple[float, float], yaw_deg: float) -> np.ndarray:
        _, eu, _, n = self.surface.frame(start_uv[0], start_uv[1])
        return make_surface_brick_frame(
            self.surface, start_uv[0], start_uv[1], dir_hint=eu, yaw_deg=yaw_deg, z_offset=self.z_offset
        )

    def _insert_with_auto_cut(
        self,
        existing: List[ConvexBrick],
        candidate: ConvexBrick,
        auto_cut: bool,
        min_vol_ratio: float = 0.18,
    ) -> Tuple[Optional[ConvexBrick], bool]:
        """Check candidate against already-laid bricks; apply Special Bricks cut if needed."""
        nom_vol = max(self.dims[0] * self.dims[1] * self.dims[2], 1e-12)
        cur: Optional[ConvexBrick] = candidate
        was_cut = False
        c_lo, c_hi = cur.aabb()
        pad = self.mortar + 0.002

        for prev in existing:
            p_lo, p_hi = prev.aabb()
            if (
                p_hi[0] < c_lo[0] - pad
                or p_lo[0] > c_hi[0] + pad
                or p_hi[1] < c_lo[1] - pad
                or p_lo[1] > c_hi[1] + pad
                or p_hi[2] < c_lo[2] - pad
                or p_lo[2] > c_hi[2] + pad
            ):
                continue
            hit, pen, _ = sat_penetration(prev, cur, clearance=0.45 * self.mortar)
            if not hit or pen < 1e-4:
                continue
            if not auto_cut:
                return None, False
            cur = special_brick_cut(prev, cur, self.mortar)
            was_cut = True
            if cur is None or cur.volume() < min_vol_ratio * nom_vol:
                return None, True
            c_lo, c_hi = cur.aabb()
        return cur, was_cut

    def brick_line(
        self,
        start_uv: Tuple[float, float],
        yaw_deg: float = 0.0,
        n_forward: int = 8,
        n_backward: int = 0,
        course_idx: int = 0,
        auto_cut: bool = True,
    ) -> List[ConvexBrick]:
        """Command ``Brick Line``: march a geodesic course of bricks from start_uv."""
        f0 = self._initial_frame(start_uv, yaw_deg)
        bricks: List[ConvexBrick] = [
            make_box_brick(f0, self.dims, self.mortar, "A", self.layer, course_idx, 0, f0[:3, 2])
        ]
        # Forward (neighbor 1: +2a+d, 0)
        dx_f, dy_f, _ = self.table[1]
        cur_f, cur_uv = f0, start_uv
        for k in range(1, n_forward):
            step = step_to_neighbor(self.surface, cur_f, cur_uv, dx_f, dy_f, 0.0, self.z_offset)
            if step is None:
                break
            cur_f, cur_uv = step
            cand = make_box_brick(cur_f, self.dims, self.mortar, "A", self.layer, course_idx, k, cur_f[:3, 2])
            ok, _ = self._insert_with_auto_cut(bricks, cand, auto_cut=auto_cut)
            if ok is not None:
                bricks.append(ok)
        # Backward (neighbor 9: -2a-d, 0)
        dx_b, dy_b, _ = self.table[9]
        cur_f, cur_uv = f0, start_uv
        for k in range(1, n_backward + 1):
            step = step_to_neighbor(self.surface, cur_f, cur_uv, dx_b, dy_b, 0.0, self.z_offset)
            if step is None:
                break
            cur_f, cur_uv = step
            cand = make_box_brick(cur_f, self.dims, self.mortar, "A", self.layer, course_idx, -k, cur_f[:3, 2])
            ok, _ = self._insert_with_auto_cut(bricks, cand, auto_cut=auto_cut)
            if ok is not None:
                bricks.append(ok)
        return bricks

    def stretcher_bond(
        self,
        start_uv: Tuple[float, float] = (0.5, 0.5),
        yaw_deg: float = 0.0,
        courses_pos: int = 6,
        courses_neg: int = 5,
        bricks_pos: int = 6,
        bricks_neg: int = 5,
        auto_cut: bool = True,
    ) -> Tuple[List[ConvexBrick], MarchingReport]:
        """Command ``Stretcher Bond`` (Fig. 14a): staggered multi-course geodesic marching."""
        bricks: List[ConvexBrick] = []
        special_cuts = 0
        culled = 0

        f0 = self._initial_frame(start_uv, yaw_deg)
        # Build spine seeds across courses using Table 1 neighbor #3 (+a+d/2, +2b+d)
        # and #7 (-a-d/2, +2b+d) alternating so adjacent courses stagger by half a brick!
        course_seeds: List[Tuple[int, np.ndarray, Tuple[float, float]]] = [(0, f0, start_uv)]

        # Positive transverse direction
        cf, cuv = f0, start_uv
        for r in range(1, courses_pos + 1):
            nbr = 3 if (r % 2 == 1) else 7
            dx, dy, _ = self.table[nbr]
            step = step_to_neighbor(self.surface, cf, cuv, dx, dy, 0.0, self.z_offset)
            if step is None:
                break
            cf, cuv = step
            course_seeds.append((r, cf, cuv))

        # Negative transverse direction (neighbors #15 and #11)
        cf, cuv = f0, start_uv
        for r in range(1, courses_neg + 1):
            nbr = 15 if (r % 2 == 1) else 11
            dx, dy, _ = self.table[nbr]
            step = step_to_neighbor(self.surface, cf, cuv, dx, dy, 0.0, self.z_offset)
            if step is None:
                break
            cf, cuv = step
            course_seeds.append((-r, cf, cuv))

        course_seeds.sort(key=lambda item: item[0])
        dx_f, dy_f, _ = self.table[1]
        dx_b, dy_b, _ = self.table[9]

        for c_idx, seed_f, seed_uv in course_seeds:
            b_type = "A" if (c_idx % 2 == 0) else "B"
            cand0 = make_box_brick(seed_f, self.dims, self.mortar, b_type, self.layer, c_idx, 0, seed_f[:3, 2])
            ok0, cut0 = self._insert_with_auto_cut(bricks, cand0, auto_cut=auto_cut)
            if ok0 is not None:
                bricks.append(ok0)
                if cut0:
                    special_cuts += 1
            else:
                culled += 1

            # March forward along course
            cf, cuv = seed_f, seed_uv
            for k in range(1, bricks_pos + 1):
                step = step_to_neighbor(self.surface, cf, cuv, dx_f, dy_f, 0.0, self.z_offset)
                if step is None:
                    break
                cf, cuv = step
                cand = make_box_brick(cf, self.dims, self.mortar, b_type, self.layer, c_idx, k, cf[:3, 2])
                ok, cut = self._insert_with_auto_cut(bricks, cand, auto_cut=auto_cut)
                if ok is not None:
                    bricks.append(ok)
                    if cut:
                        special_cuts += 1
                else:
                    culled += 1

            # March backward along course
            cf, cuv = seed_f, seed_uv
            for k in range(1, bricks_neg + 1):
                step = step_to_neighbor(self.surface, cf, cuv, dx_b, dy_b, 0.0, self.z_offset)
                if step is None:
                    break
                cf, cuv = step
                cand = make_box_brick(cf, self.dims, self.mortar, b_type, self.layer, c_idx, -k, cf[:3, 2])
                ok, cut = self._insert_with_auto_cut(bricks, cand, auto_cut=auto_cut)
                if ok is not None:
                    bricks.append(ok)
                    if cut:
                        special_cuts += 1
                else:
                    culled += 1

        rem = _count_strict_collisions(bricks)
        return bricks, MarchingReport(len(bricks), special_cuts, culled, rem)

    def herringbone_bond(
        self,
        start_uv: Tuple[float, float] = (0.5, 0.5),
        yaw_deg: float = 45.0,
        n_rows: int = 8,
        n_cols: int = 8,
        auto_cut: bool = True,
    ) -> Tuple[List[ConvexBrick], MarchingReport]:
        """Command ``Herringbone Bond`` (Fig. 8 & Fig. 14b): 90-deg interlocking marching.

        Uses exact Table 1 herringbone neighbors:
          - Neighbor #2 (+a+b+d, +a-b, yaw +90 deg) from horizontal -> vertical brick
          - Neighbor #16 (+a+b+d, -a+b, yaw -90 deg) from vertical -> horizontal brick
          - Stepping between diagonal bands via exact orthogonal shift (2b+d, 2b+d)
        """
        bricks: List[ConvexBrick] = []
        special_cuts = 0
        culled = 0

        f0 = self._initial_frame(start_uv, yaw_deg)
        pitch = 2.0 * self.b + self.mortar  # width + mortar

        # Generate diagonal band seeds in both + and - band directions
        band_seeds: List[Tuple[int, np.ndarray, Tuple[float, float]]] = [(0, f0, start_uv)]
        half_rows = n_rows // 2

        cf, cuv = f0, start_uv
        for r in range(1, half_rows + 1):
            step = step_to_neighbor(self.surface, cf, cuv, -pitch, +pitch, 0.0, self.z_offset)
            if step is None:
                break
            cf, cuv = step
            band_seeds.append((r, cf, cuv))

        cf, cuv = f0, start_uv
        for r in range(1, n_rows - half_rows):
            step = step_to_neighbor(self.surface, cf, cuv, +pitch, -pitch, 0.0, self.z_offset)
            if step is None:
                break
            cf, cuv = step
            band_seeds.append((-r, cf, cuv))

        band_seeds.sort(key=lambda item: item[0])

        # Exact Table 1 L-interlock jumps (matching a ≈ 2b + d/2):
        # From H-brick to next V-brick: neighbor #2 = (+a+b+d, +a-b, +90°)
        # From V-brick to next H-brick (in V's local frame): (+a-b, -a-b-d, -90°) -> Table #14!
        dx_hv, dy_hv, yaw_hv = self.table[2]
        dx_vh, dy_vh, _ = self.table[14]
        dx_hv_back, dy_hv_back, _ = self.table[12]  # backward H -> V
        dx_vh_back, dy_vh_back, _ = self.table[8]   # backward V -> H

        half_cols = n_cols // 2
        for b_idx, seed_f, seed_uv in band_seeds:
            # Place seed horizontal brick
            cand0 = make_box_brick(seed_f, self.dims, self.mortar, "A", self.layer, b_idx, 0, seed_f[:3, 2])
            ok0, cut0 = self._insert_with_auto_cut(bricks, cand0, auto_cut=auto_cut)
            if ok0 is not None:
                bricks.append(ok0)
                if cut0:
                    special_cuts += 1
            else:
                culled += 1

            # March forward zigzag: H -> V -> H -> V ...
            cf, cuv = seed_f, seed_uv
            is_h = True
            for k in range(1, half_cols + 1):
                if is_h:
                    step = step_to_neighbor(self.surface, cf, cuv, dx_hv, dy_hv, yaw_hv, self.z_offset)
                    b_type = "B"
                else:
                    step = step_to_neighbor(self.surface, cf, cuv, dx_vh, dy_vh, -90.0, self.z_offset)
                    b_type = "A"
                if step is None:
                    break
                cf, cuv = step
                is_h = not is_h
                cand = make_box_brick(cf, self.dims, self.mortar, b_type, self.layer, b_idx, k, cf[:3, 2])
                ok, cut = self._insert_with_auto_cut(bricks, cand, auto_cut=auto_cut)
                if ok is not None:
                    bricks.append(ok)
                    if cut:
                        special_cuts += 1
                else:
                    culled += 1

            # March backward zigzag from seed
            cf, cuv = seed_f, seed_uv
            is_h = True
            for k in range(1, n_cols - half_cols):
                if is_h:
                    step = step_to_neighbor(self.surface, cf, cuv, dx_hv_back, dy_hv_back, 90.0, self.z_offset)
                    b_type = "B"
                else:
                    step = step_to_neighbor(self.surface, cf, cuv, dx_vh_back, dy_vh_back, -90.0, self.z_offset)
                    b_type = "A"
                if step is None:
                    break
                cf, cuv = step
                is_h = not is_h
                cand = make_box_brick(cf, self.dims, self.mortar, b_type, self.layer, b_idx, -k, cf[:3, 2])
                ok, cut = self._insert_with_auto_cut(bricks, cand, auto_cut=auto_cut)
                if ok is not None:
                    bricks.append(ok)
                    if cut:
                        special_cuts += 1
                else:
                    culled += 1

        rem = _count_strict_collisions(bricks)
        return bricks, MarchingReport(len(bricks), special_cuts, culled, rem)


def _count_strict_collisions(bricks: Sequence[ConvexBrick], tol: float = 1e-4) -> int:
    if not bricks:
        return 0
    tree = AABBTree([b.aabb() for b in bricks])
    n_col = 0
    for i, bi in enumerate(bricks):
        lo, hi = bi.aabb()
        for j in tree.query(lo, hi, pad=0.0):
            if j <= i:
                continue
            hit, pen, _ = sat_penetration(bi, bricks[j], clearance=0.0)
            if hit and pen > tol:
                n_col += 1
    return n_col
