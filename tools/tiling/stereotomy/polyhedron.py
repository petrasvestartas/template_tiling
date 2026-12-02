"""Exact 3D convex polyhedron bricks, half-space clipping, SAT collision, and AABB tree.

Provides the geometric kernel shared by both:
  - PoliBrick (Cutter & CullIntersection, Pourfouladi et al. 2025, Section 2.1.2)
  - Brick Pattern (Special Bricks cutting, Rajabzadeh & Sassone 2017, Fig. 10)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple
import math
import numpy as np


@dataclass
class ConvexBrick:
    """A 3D convex masonry block (initially a cuboid, polyhedral after cutting).

    Attributes
    ----------
    vertices : ndarray, shape (N, 3)
        Unique 3D vertex coordinates.
    faces : list of list[int]
        Outward-oriented CCW polygonal faces indexing into ``vertices``.
    frame : ndarray, shape (4, 4)
        Rigid placement frame [ex, ey, ez, origin] on the reference surface.
    dims : tuple(float, float, float)
        Nominal (u, v, w) dimensions before trimming.
    mortar : float
        Nominal mortar joint thickness associated with this brick.
    brick_type : str
        Alphabetic label ('A', 'B', 'C', ...).
    layer : int
        Masonry layer index (0 = intrados/first layer, 1 = second layer, ...).
    course_idx : int
        Course / base-curve index.
    brick_idx : int
        Index of the brick along its course (defines construction order).
    surface_normal : ndarray, shape (3,)
        Reference surface unit normal at brick center.
    clipped : bool
        True if modified by Cutter or CullIntersection / Special Bricks.
    """

    vertices: np.ndarray
    faces: List[List[int]]
    frame: np.ndarray
    dims: Tuple[float, float, float]
    mortar: float
    brick_type: str = "A"
    layer: int = 0
    course_idx: int = 0
    brick_idx: int = 0
    surface_normal: np.ndarray = field(default_factory=lambda: np.array([0.0, 0.0, 1.0]))
    clipped: bool = False

    def aabb(self) -> Tuple[np.ndarray, np.ndarray]:
        return self.vertices.min(axis=0), self.vertices.max(axis=0)

    def centroid(self) -> np.ndarray:
        return self.vertices.mean(axis=0)

    def face_normals_and_centers(self) -> Tuple[np.ndarray, np.ndarray]:
        normals = []
        centers = []
        for f in self.faces:
            pts = self.vertices[f]
            c = pts.mean(axis=0)
            n = np.zeros(3, dtype=float)
            for k in range(1, len(pts) - 1):
                n += np.cross(pts[k] - pts[0], pts[k + 1] - pts[0])
            ln = np.linalg.norm(n)
            if ln > 1e-14:
                n /= ln
            normals.append(n)
            centers.append(c)
        return np.asarray(normals, dtype=float), np.asarray(centers, dtype=float)

    def volume(self) -> float:
        """Signed volume of a closed convex polyhedron via fan triangulation."""
        if len(self.vertices) < 4 or len(self.faces) < 4:
            return 0.0
        c = self.centroid()
        vol = 0.0
        for f in self.faces:
            p0 = self.vertices[f[0]] - c
            for k in range(1, len(f) - 1):
                p1 = self.vertices[f[k]] - c
                p2 = self.vertices[f[k + 1]] - c
                vol += float(np.dot(p0, np.cross(p1, p2))) / 6.0
        return abs(vol)

    def triangulated_faces(self) -> np.ndarray:
        """Return (M, 3) triangle indices for rendering or OBJ/STL export."""
        tris = []
        for f in self.faces:
            for k in range(1, len(f) - 1):
                tris.append([f[0], f[k], f[k + 1]])
        return np.asarray(tris, dtype=int) if tris else np.zeros((0, 3), dtype=int)

    def copy(self) -> "ConvexBrick":
        return ConvexBrick(
            vertices=self.vertices.copy(),
            faces=[list(f) for f in self.faces],
            frame=self.frame.copy(),
            dims=self.dims,
            mortar=self.mortar,
            brick_type=self.brick_type,
            layer=self.layer,
            course_idx=self.course_idx,
            brick_idx=self.brick_idx,
            surface_normal=self.surface_normal.copy(),
            clipped=self.clipped,
        )


def make_box_brick(
    frame: np.ndarray,
    dims: Tuple[float, float, float],
    mortar: float,
    brick_type: str = "A",
    layer: int = 0,
    course_idx: int = 0,
    brick_idx: int = 0,
    surface_normal: Optional[np.ndarray] = None,
    z_centered: bool = False,
) -> ConvexBrick:
    """Create an oriented 8-vertex cuboid brick in a 4x4 rigid frame.

    When z_centered=False (default), the brick sits on top of the reference
    surface spanning z in [0, w] along the surface normal (like real bricklaying
    on a formwork); when z_centered=True, z spans [-w/2, +w/2].
    """
    u, v, w = float(dims[0]), float(dims[1]), float(dims[2])
    hx, hy = 0.5 * u, 0.5 * v
    z0, z1 = (-0.5 * w, 0.5 * w) if z_centered else (0.0, w)

    local = np.array(
        [
            [-hx, -hy, z0],  # 0
            [+hx, -hy, z0],  # 1
            [+hx, +hy, z0],  # 2
            [-hx, +hy, z0],  # 3
            [-hx, -hy, z1],  # 4
            [+hx, -hy, z1],  # 5
            [+hx, +hy, z1],  # 6
            [-hx, +hy, z1],  # 7
        ],
        dtype=float,
    )
    R = frame[:3, :3]
    t = frame[:3, 3]
    verts = local @ R.T + t

    # Outward CCW faces
    faces = [
        [0, 3, 2, 1],  # bottom (-z)
        [4, 5, 6, 7],  # top (+z)
        [0, 1, 5, 4],  # -y
        [2, 3, 7, 6],  # +y
        [1, 2, 6, 5],  # +x
        [3, 0, 4, 7],  # -x
    ]
    sn = frame[:3, 2].copy() if surface_normal is None else np.asarray(surface_normal, float)
    sn /= max(np.linalg.norm(sn), 1e-12)
    return ConvexBrick(
        vertices=verts,
        faces=faces,
        frame=frame.copy(),
        dims=(u, v, w),
        mortar=float(mortar),
        brick_type=brick_type,
        layer=layer,
        course_idx=course_idx,
        brick_idx=brick_idx,
        surface_normal=sn,
        clipped=False,
    )


# ---------------------------------------------------------------------------
# Exact Half-Space Convex Polyhedron Clipping
# ---------------------------------------------------------------------------


def _weld_and_rebuild(
    face_polys: List[np.ndarray], tol: float = 1e-7
) -> Tuple[np.ndarray, List[List[int]]]:
    """Deduplicate vertices across clipped polygons and build clean index lists."""
    verts: List[np.ndarray] = []
    faces: List[List[int]] = []

    def add_vert(pt: np.ndarray) -> int:
        for idx, v in enumerate(verts):
            if np.linalg.norm(pt - v) < tol:
                return idx
        verts.append(pt.copy())
        return len(verts) - 1

    for poly in face_polys:
        if len(poly) < 3:
            continue
        idxs: List[int] = []
        for pt in poly:
            vi = add_vert(pt)
            if not idxs or idxs[-1] != vi:
                idxs.append(vi)
        if len(idxs) >= 2 and idxs[0] == idxs[-1]:
            idxs.pop()
        if len(idxs) >= 3:
            faces.append(idxs)

    if len(verts) < 4 or len(faces) < 4:
        return np.zeros((0, 3), dtype=float), []
    return np.asarray(verts, dtype=float), faces


def clip_brick_halfspace(
    brick: ConvexBrick, plane_pt: np.ndarray, plane_outward_n: np.ndarray, eps: float = 1e-9
) -> Optional[ConvexBrick]:
    """Clip a convex polyhedron against the half-space (x - plane_pt) . n <= 0.

    Returns a new ConvexBrick (or None if completely clipped away).
    """
    n = np.asarray(plane_outward_n, dtype=float)
    ln = np.linalg.norm(n)
    if ln < 1e-14:
        return brick.copy()
    n = n / ln
    p0 = np.asarray(plane_pt, dtype=float)

    dists = (brick.vertices - p0) @ n
    if np.all(dists <= eps):
        return brick.copy()
    if np.all(dists >= -eps):
        return None

    new_polys: List[np.ndarray] = []
    cap_pts: List[np.ndarray] = []

    for f in brick.faces:
        poly = brick.vertices[f]
        d = dists[f]
        out_poly: List[np.ndarray] = []
        m = len(poly)
        for i in range(m):
            j = (i + 1) % m
            pi, pj = poly[i], poly[j]
            di, dj = float(d[i]), float(d[j])
            in_i = di <= eps
            in_j = dj <= eps
            if in_i:
                out_poly.append(pi)
                if abs(di) <= eps:
                    cap_pts.append(pi)
            if in_i != in_j:
                t = di / (di - dj)
                inter = pi + t * (pj - pi)
                out_poly.append(inter)
                cap_pts.append(inter)
        if len(out_poly) >= 3:
            new_polys.append(np.asarray(out_poly, dtype=float))

    # Build the planar cap polygon from intersection points, ordered CCW around n
    if len(cap_pts) >= 3:
        uniq: List[np.ndarray] = []
        for pt in cap_pts:
            if not any(np.linalg.norm(pt - u) < 1e-7 for u in uniq):
                uniq.append(pt)
        if len(uniq) >= 3:
            pts = np.asarray(uniq, dtype=float)
            center = pts.mean(axis=0)
            ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            ex = np.cross(n, ref)
            ex /= np.linalg.norm(ex)
            ey = np.cross(n, ex)
            rel = pts - center
            angles = np.arctan2(rel @ ey, rel @ ex)
            order = np.argsort(angles)
            new_polys.append(pts[order])

    verts, faces = _weld_and_rebuild(new_polys)
    if len(verts) < 4 or len(faces) < 4:
        return None

    out = brick.copy()
    out.vertices = verts
    out.faces = faces
    out.clipped = True
    return out


# ---------------------------------------------------------------------------
# Exact 3D SAT Collision Detection & Penetration Info
# ---------------------------------------------------------------------------


def _unique_edge_dirs(brick: ConvexBrick) -> np.ndarray:
    dirs: List[np.ndarray] = []
    seen = set()
    for f in brick.faces:
        m = len(f)
        for i in range(m):
            a, b = f[i], f[(i + 1) % m]
            key = (min(a, b), max(a, b))
            if key in seen:
                continue
            seen.add(key)
            d = brick.vertices[b] - brick.vertices[a]
            ld = np.linalg.norm(d)
            if ld > 1e-12:
                dn = d / ld
                if not any(abs(float(np.dot(dn, u))) > 0.999 for u in dirs):
                    dirs.append(dn)
    return np.asarray(dirs, dtype=float) if dirs else np.zeros((0, 3), dtype=float)


def sat_penetration(
    b1: ConvexBrick, b2: ConvexBrick, clearance: float = 0.0
) -> Tuple[bool, float, np.ndarray]:
    """Exact 3D Separating Axis Theorem test between two convex polyhedra.

    Parameters
    ----------
    clearance : float
        Required gap between b1 and b2 (e.g. mortar thickness). Returns
        colliding=True whenever distance < clearance.

    Returns
    -------
    (colliding, penetration_depth, axis_from_1_to_2)
    """
    n1, _ = b1.face_normals_and_centers()
    n2, _ = b2.face_normals_and_centers()
    e1 = _unique_edge_dirs(b1)
    e2 = _unique_edge_dirs(b2)

    axes: List[np.ndarray] = []
    for n in n1:
        if np.linalg.norm(n) > 1e-12:
            axes.append(n)
    for n in n2:
        if np.linalg.norm(n) > 1e-12:
            axes.append(n)
    for u in e1:
        for v in e2:
            c = np.cross(u, v)
            lc = np.linalg.norm(c)
            if lc > 1e-7:
                axes.append(c / lc)

    v1 = b1.vertices
    v2 = b2.vertices
    c1 = b1.centroid()
    c2 = b2.centroid()

    min_overlap = float("inf")
    best_axis = np.array([1.0, 0.0, 0.0])

    for ax in axes:
        p1 = v1 @ ax
        p2 = v2 @ ax
        lo1, hi1 = float(p1.min()), float(p1.max())
        lo2, hi2 = float(p2.min()), float(p2.max())
        # Positive overlap means distance < clearance
        overlap = min(hi1 - lo2, hi2 - lo1) + clearance
        if overlap <= 1e-9:
            return False, 0.0, best_axis
        if overlap < min_overlap:
            min_overlap = overlap
            best_axis = ax if float(np.dot(c2 - c1, ax)) >= 0.0 else -ax

    return True, min_overlap, best_axis


# ---------------------------------------------------------------------------
# Hierarchical AABB Tree (R-tree / BVH Broad-Phase, O(log n) queries)
# ---------------------------------------------------------------------------


class _AABBNode:
    __slots__ = ("lo", "hi", "left", "right", "indices")

    def __init__(
        self,
        lo: np.ndarray,
        hi: np.ndarray,
        left: Optional["_AABBNode"] = None,
        right: Optional["_AABBNode"] = None,
        indices: Optional[List[int]] = None,
    ) -> None:
        self.lo = lo
        self.hi = hi
        self.left = left
        self.right = right
        self.indices = indices


class AABBTree:
    """Median-split BVH / R-tree over brick bounding boxes (PoliBrick Eqs. 8-10)."""

    def __init__(self, aabbs: Sequence[Tuple[np.ndarray, np.ndarray]], leaf_size: int = 8) -> None:
        self.leaf_size = leaf_size
        n = len(aabbs)
        if n == 0:
            self.root: Optional[_AABBNode] = None
            return
        self._los = np.asarray([a[0] for a in aabbs], dtype=float)
        self._his = np.asarray([a[1] for a in aabbs], dtype=float)
        self._centers = 0.5 * (self._los + self._his)
        self.root = self._build(np.arange(n, dtype=int))

    def _build(self, idxs: np.ndarray) -> _AABBNode:
        lo = self._los[idxs].min(axis=0)
        hi = self._his[idxs].max(axis=0)
        if len(idxs) <= self.leaf_size:
            return _AABBNode(lo, hi, indices=idxs.tolist())
        axis = int(np.argmax(hi - lo))
        order = idxs[np.argsort(self._centers[idxs, axis])]
        mid = len(order) // 2
        return _AABBNode(lo, hi, self._build(order[:mid]), self._build(order[mid:]))

    def query(self, lo: np.ndarray, hi: np.ndarray, pad: float = 0.0) -> List[int]:
        if self.root is None:
            return []
        qlo = lo - pad
        qhi = hi + pad
        hits: List[int] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            if (
                node.hi[0] < qlo[0]
                or node.lo[0] > qhi[0]
                or node.hi[1] < qlo[1]
                or node.lo[1] > qhi[1]
                or node.hi[2] < qlo[2]
                or node.lo[2] > qhi[2]
            ):
                continue
            if node.indices is not None:
                for i in node.indices:
                    if (
                        self._his[i, 0] >= qlo[0]
                        and self._los[i, 0] <= qhi[0]
                        and self._his[i, 1] >= qlo[1]
                        and self._los[i, 1] <= qhi[1]
                        and self._his[i, 2] >= qlo[2]
                        and self._los[i, 2] <= qhi[2]
                    ):
                        hits.append(i)
            else:
                if node.left is not None:
                    stack.append(node.left)
                if node.right is not None:
                    stack.append(node.right)
        return hits
