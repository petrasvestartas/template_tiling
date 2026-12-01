"""MADA ribbed tile vault: the three tile layers of FABRICATE 2014 Fig. 2b, with real tiles and mortar joints.

Layers, as in the paper ("three layers along the ribs, transitioning to two layers for the fills"), Fig. 2b and the
construction photos (Figs. 7, 9):
  1 rib layer    the ribs only, laid first on the planar stud walls: one tile across the rib, long sides next to
                 each other along the rib
  2 patch layer  one running bond per patch, over the fills and over the ribs up to the rib centreline (a seam)
  3 top layer    one running bond over the whole shell
so the ribs are 3 layers thick and the fills 2, and the rib layer shows below the fills.

Algorithm (details in README_tiling.md):
  - every layer has its own mid-surface, offset from the developed surface S along the normal
  - courses of layers 2 and 3 are parallel offsets on the curved surface: level sets of the geodesic distance from a
    source curve, computed with the heat method (geodesic.heat_idt, intrinsic Delaunay as in CGAL Heat_method_3)
  - tiles are flat prisms TILE_L x TILE_W x TILE_T laid along each course with JOINT head joints (running bond)
  - every cut is a straight cut square to the tile face, placed with the tile thickness so that the whole prism is
    on the kept side of the cut plane (half-plane clip of the tile outline)
  - every pair of tiles that could touch is measured exactly (GJK on the two convex prisms); a pair in one layer
    closer than JOINT_MIN is cut, a pair in two layers closer than BED_MIN is lifted, until no pair fails

Run:  python tiling.py           (after develop_geometry.py; needs compas_cgal, numpy, scipy, matplotlib, ezdxf)
"""
import os
import sys
import time
sys.dont_write_bytecode = True

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import cKDTree
from matplotlib.path import Path
import matplotlib.tri as mtri

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import develop_geometry as dg
import geodesic
from compas_cgal.triangulation import refined_delaunay_mesh
from compas_cgal.meshing import trimesh_remesh

OUT = os.environ.get('MADA_TILING_OUT', os.path.join(dg.ROOT, 'build', 'mada', 'tiling'))

# ---------------------------------------------------------------------------------------------- parameters (metres)
TILE_L, TILE_W, TILE_T = dg.TILE_L, dg.TILE_W, dg.TILE_T
JOINT, BED = dg.JOINT, dg.BED
JOINT_MIN = 0.005        # smallest joint accepted between two tiles of one layer (the mortar takes 5-15 mm)
BED_MIN = 0.005          # smallest mortar bed accepted between two layers
LIFT_MAX = 0.020         # a tile clashing with the layer below is lifted (thicker bed) up to this much, else cut
JOINT_MAX = 0.015        # widest joint used to share out a short leftover along a rib
PIECE_MIN_W = 0.002      # petras: every piece is kept, however small (only a sliver under 2 mm is dust)
PIECE_MIN_AREA = 0.001   # ... or smaller than this fraction of a full tile: the courses run on to the border and every
                         # tile is cut there, small pieces included, so the edge is one clean line
KINK_DEG = 8.0           # a course line that turns more than this (over KINK_WIN) is split there with a mitre
KINK_WIN = 0.04
KINK_EDGE = 0.12         # ... but not this close to a course line's end (the outline): there the line runs on and is cut
MITRE_DEG = 3.0          # a rib bending more than this at a crossing gets a mitre joint
H_RIB, H_PATCH = 0.0125, 0.02   # finer sampling than the surface delivery: 12.5 mm along ribs, 20 mm patch mesh
dg.H_RIB, dg.H_PATCH = H_RIB, H_PATCH
H_MESH, H_MESH_TOP = 0.015, 0.02   # edge length of the CGAL meshes of the patch regions and of the whole shell
CREASE_DEG = 3.0         # remeshing keeps edges with a larger dihedral angle (the creases at the ribs)
PITCH = TILE_W + JOINT   # course pitch (layers 2, 3) and tile pitch along a rib (layer 1)
T_FILL = dg.T_FILL
OFFSET = {1: -(T_FILL / 2 + BED + TILE_T / 2),   # layer mid-surfaces along the normal of S
          2: -(T_FILL / 2 - TILE_T / 2),
          3: +(T_FILL / 2 - TILE_T / 2)}
if dg.REF_INTRADOS:      # S is the inner face (rib underside, falsework top): layer 1 rests on it, the rest stack outward
    OFFSET = {k: v + dg.C_REF for k, v in OFFSET.items()}
LAYER_NAME = {1: 'rib', 2: 'patch', 3: 'top'}
# Course direction of the patch layer. Default: courses parallel to the longer pair of opposite sides, starting from
# the longer side; patches that spring from a support (floor or facade) get courses in rings around the support.
# Fig. 2b differs from the default in these patches (start side as a pair of corner nodes):
START_SIDE = {5: (0, 8), 39: (41, 50)}
TOP_SOURCE = 'cross'     # petras 2026-11-30: turned 90 deg against 'wall'. Was: layer 3, as built (construction video): courses run along the free edges (shell edge and openings),
                         # from the legs up over the crown, one field per edge chain; where two chains' courses meet (on
                         # the crown) the tiles are cut on the seam. 'wall': parallels of the wall springing only;
                         # 'outline': one field from the whole outline
SECTION_ITERS = 7
SECTION_SMOOTH = 0.3       # petras 2026-12-01 (kinks at the waist and foot 2): course direction smoothed over 0.3 m;
                          # course turn per tile p90 5-8 deg (was 21-28), spacing 90 % within 5 %
TOP_FIT = True           # petras 2026-12-01: the top layer on one fitted smooth surface (B-spline), plain offsets on it
TOP_FIT_KNOT = 0.10      # knot spacing of the fitted top surface (m)
TOP_FIT_SMOOTH = 1.0     # weight of its thin plate energy against the fit to the network
TOP_BAND = (0.004, 0.040)   # the fitted surface stays this far below / above the network (along the normal)
TOP_SIMPLE = True        # petras 2026-12-01: top courses joined, divided at the tile pitch, tiles on chord + normal, cut
TOP_EDGE_RAMP = 0.0     # ... the band closing to zero over this distance towards the outline (clean border cuts)
TOP_FANS = []                # petras 2026-12-01 "complete bad": no fan. Was [(7.10, -2.52)]: where the vault touches the floor inside the plan (node 91, the right
FAN_RADIUS = 0.9             # opening's corner) the courses run in rings round the foot (a fan), out to this geodesic
FAN_CAP = 0.3                # (inside FAN_CAP the rings are too tight for a tile: a cap of straight courses)
                             # radius, mitred to the main courses with a joint
STRIPE_GRAD = (0.95, 1.05)   # course spacing PITCH / |grad d| kept within 71-79 mm (joints 6-14 mm)
TOP_STRIPES = False       # petras 2026-12-01 (node 91, after the fan): the top course lines from a stripe pattern
                         # (Knoeppel et al. 2015) on the course field: the pitch kept, courses ending at forks
TOP_STACK = 'stack'   # petras 2026-12-01: each course laid on the one below with a JOINT bed joint (Guastavino), cut only at the outline; where it is pushed past half a course off its line it tapers out as a seam (STACK_SEAM). 'drop', 'push': before
TOP_GUIDES = [[7, 12, 20, 23], [27, 30], [45, 41, 37], [17, 9, 0]]
TOP_SPREAD_MAX = 0.03    # a top piece is left out where the surface under it departs more than this from its plane
TOP_BED_STACK = True     # each top course moved on by the p90 shortfall of its beds against the course before
TOP_BED_PUSH = 0.004     # a top tile moved off the course before by up to this to keep its bed joint at JOINT_MIN
TOP_SEAM = 'through'     # where two guide families meet, the one listed first runs through with whole tiles and the
                         # other is cut a joint off it (as the rib hierarchy at a node); 'stop': both stop short
                         # petras 2026-12-01 (from the photos, his colleague's advice, his pick "one edge per arm"):
                         # the top courses run along the arms as exact offsets (geodesic parallels, a constant joint)
                         # of one free edge chain per arm, cut only at the other edges; each chain's family holds the
                         # part of the shell nearest to it and where two families meet one seam course is cut to fit.
                         # Ribs by their form-diagram index; [] for the course field below.
TOP_COURSES = 'sections'   # petras 2026-12-01: on the fitted top surface, true offsets (geodesic parallels) of the line through
                         # the middle of the wall, both ways, at the course pitch; 'sections': least-squares section arc
                         # length on the network (petras 23:33 CET, before the fitted surface)
BUTT_MIN_W = 0.03         # (the last tile of a rib that butts against a through rib: narrower than this, mortar)
LINE_ROWS = True         # petras 2026-12-01: layer 2 along the ribs laid as continuous rib lines (RIB_HIERARCHY), one running
                         # bond from end to end straight across the nodes; a lower line is cut where it meets a higher one
NODE_THROUGH = True      # petras 2026-12-01: layer 1 runs on through every node along its through rib, whole tiles; the
                         # other ribs butt against it, one straight cut each (node_through). Replaces the knots there.
KNOTS = True             # petras: every node a knot, a few tiles mortared together, cut to the node polygon
EXT_END = 0.30           # courses run on this far past their ends at the outline (then cut to it)
REFLEX_CUT = 15.0        # an outline corner turning inward by more than this is cut around (the tile becomes an L)
REFLEX_DEG = 30.0        # layer 3: an edge chain that turns away from the shell by more than this (an opening corner, a notch
                         # of the outline) is split there; each side's courses run straight on past the corner and meet the
                         # other side's on a mitre (the polygon offset with mitre joins, the straight skeleton), not in a fan
EDGE_MIN = 0.50          # ... unless a side would be shorter than this
FILL_OPENINGS = True     # layer 3 laid in one direction ('wall'): its courses run on over the openings as if they were
                         # closed (as a mason carries a course past a window), and the tiles over an opening are cut away
SEAM_PARALLEL = 0.5      # a seam within 30 deg of the courses is closed the mason's way: the tiles of one side are laid
                         # whole, the other side's last course is cut lengthwise against them (no sliver gap on the seam)
EXT_LEN = 1.5            # ... and the courses are carried straight on for at most this far past the corner
RIB_ALONG = 'all'        # layer 2 on the ribs: two rows of tiles along the rib, turned 90 deg to layer 1, on 'all' ribs
                         # (ribs three layers, fills two, as in the paper), only on the 'border' ribs, or None
FILL_LAYER = 2           # as built: the fills are laid in the rib layer, flush between the ribs, each cut a joint short of
                         # the rib tiles' ends, so the ribs show as bands in that layer; 2 = fills one layer above the ribs
BORDER_ALONG = True      # as built: on the border ribs (shell edge, openings) layer 2 is two rows of tiles along the rib, and
                         # the patch fill stops at the rib's inner edge; on inner ribs the fills of the two patches meet on
                         # the rib centreline. So border ribs have 3 layers, inner ribs and fills 2 + the fill over them
FILL_SETBACK = 0.5 * (JOINT + JOINT_MIN)   # the fill cut this far off the rib tiles' edge; its first course a whole
                         # joint off (the course line bends a little under a straight tile)
FILL_FIELD = 'parallel'  # ... its courses parallels of the lowest side (see parallel_field), not geodesic offsets
STACK_REACH = PITCH + 0.02   # 'stack': a tile below nearer than this is the one this tile is bedded against,
STACK_PUSH = 0.5 * PITCH     # pushed off its line up to half a course (more: the course ends there), pulled down up
STACK_PULL = 1.0 * PITCH     # to a whole course (into the strip a course ended in)
STACK_SEAM = True            # petras 2026-12-01 (the South Africa vault): where a course runs out its last tiles are
STACK_SEAM_MIN = 0.02        # cut to the width left (a tapering seam course); narrower than this: mortar
SLIVER_EDGE = 0.005      # petras 2026-12-01 "small segments that make no sense": no tile outline edge shorter than this
TOP_EDGE_CORNER = 20.0   # (a free edge is split into separate heat sources where it turns more than this)
TOP_EDGE_SEAMS = False   # petras's colleague: top courses from every free edge, seams where they meet (top_edge_seams)
FILL_SEAM = True         # petras's colleague 2026-12-01: each fill from both long sides inwards, one seam course of
                         # varying width down the middle (fill_seam)
FILL_STACK = 'push'      # ... a fill course too close to the one below moved up (the courses are near parallels:
                         # it moves by a few mm; the last course, at the far side, takes it up in its cut)
FILL_DIRECTION = {5: 82, 9: 61, 17: 61, 22: 59, 27: 58, 35: 72, 39: 84, 45: 84, 52: 33, 61: 40, 62: 139, 75: 0, 76: 144,
                  87: 61, 88: 140, 96: 91}   # petras 2026-12-01: the course direction of every fill (deg in plan, from
                                             # his lines on the layer-2 plan); a patch not listed: the rule in zone_source
FILL_ITERS = 1           # ... rounds towards unit spacing (each lets the courses bend with the surface a little)
FILL_SIMPLE = True       # petras 2026-12-01 "the bottom layers have the same mistakes": the fills laid like the top
                         # layer (joined course lines run past the ends, divided at the pitch, each course laid on the one
                         # before, whole tiles inside, cut exactly to the zone: a 2D cut in the plan of the surface)
FOOT_GROUND = True       # petras 2026-12-01 ("tiles at the bottom are broken, they should be cut by the horizontal plane
FOOT_RUN = 0.35          # at the support that touches the ground"): at a closing line or leg foot on the floor every layer
GROUND_Z = 0.2           # runs on FOOT_RUN past it (plan) and is cut there by the floor plane only, not by the outline
FOOT_TIP = 0.22          # petras 2026-12-01 ("very bad tiling" at the leg feet): a top course ending within this of a foot
                         # on the floor is cut back to it and run on straight down to the floor (the isoline bends round
                         # the foot there, and its last tiles turned up to 35 deg off the course)
PATCH_COURSES = 'short'  # petras 2026-12-01 (markup on the fills): every patch tiled along its shortest edge, the courses
                         # parallel to it and stepping along the two long edges, the first course on it. Before:
                         # layer 2: 'low' = as built (construction video): every patch is filled from its lowest side up,
                         # each course spanning rib to rib, courses parallel to that side (rings around a support);
                         # 'cross' = along the side that crosses the top-layer courses most squarely;
                         # 'paper' = Fig. 2b directions (longer sides, rings at the floor supports, START_SIDE)
FACADE = (71, 74)        # supports on the window wall
TOL = 1e-9
WALL_TOL = 0.01         # the traced wall supports 0-4 lie within 4 mm of x = 0


# ============================================================================================== small geometry helpers
def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def net_surface(M):
    """The exact network surface of the 3-point scheme (scheme.NetSurf), built once and kept in M."""
    if M.get('net') is None:
        return None
    if M.get('NS') is None:
        import scheme as sch
        M['NS'] = sch.NetSurf(M['net'], M['skeleton']['faces'])
    return M['NS']


def seam_normal(NS, xy, out, e=0.02):
    """The joint direction on a seam between two surfaces of the network at plan points xy (out: plan direction
    across the seam): the bisector of the two surfaces' normals, so the layers on both sides are cut on one shared
    plane (a mitre); the surface's own normal where nothing lies beyond (a free edge)."""
    xy = np.atleast_2d(xy); out = np.broadcast_to(out, xy.shape)
    Ni = NS.normal(xy - e * out)
    _, _, on = NS._surf(xy + e * out)
    No = NS.normal(xy + e * out)
    return unit(np.where(on[:, None], Ni + No, Ni))


def clip_halfplane(P, a, b, c):
    """Sutherland-Hodgman: keep the part of convex polygon P (k x 2, CCW) with a x + b y >= c."""
    if len(P) == 0:
        return P
    f = P[:, 0] * a + P[:, 1] * b - c
    out = []
    for i in range(len(P)):
        p, q, fp, fq = P[i], P[(i + 1) % len(P)], f[i], f[(i + 1) % len(P)]
        if fp >= 0:
            out.append(p)
        if (fp >= 0) != (fq >= 0):
            out.append(p + (q - p) * (fp / (fp - fq)))
    return np.array(out).reshape(-1, 2)


def poly_area(P):
    if len(P) < 3:
        return 0.0
    return 0.5 * float(np.sum(P[:, 0] * np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1) * P[:, 1]))


def plan_triangles(outer, holes=()):
    """A plan polygon with holes as CCW triangles (CGAL constrained Delaunay, only the triangles inside) and their
    bounding boxes: the exact domain the top tiles are cut to, triangle by triangle."""
    from compas_cgal import _triangulation, _types_std
    outer = np.asarray(outer, float)[:, :2]; holes = [np.asarray(H, float)[:, :2] for H in holes]
    hv = _types_std.VectorRowMatrixXd()
    for H in holes:
        hv.append(np.ascontiguousarray(np.c_[H, np.zeros(len(H))]))
    V, T = _triangulation.constrained_delaunay_triangulation(np.ascontiguousarray(np.c_[outer, np.zeros(len(outer))]),
                                                            np.zeros((0, 3)), hv, _types_std.VectorRowMatrixXd(), False)
    tri = np.asarray(V, float)[:, :2][np.asarray(T, int)]
    a = 0.5 * ((tri[:, 1, 0] - tri[:, 0, 0]) * (tri[:, 2, 1] - tri[:, 0, 1]) - (tri[:, 2, 0] - tri[:, 0, 0]) * (tri[:, 1, 1] - tri[:, 0, 1]))
    tri[a < 0] = tri[a < 0][:, ::-1]
    c = tri.mean(1)
    keep = (np.abs(a) > 1e-14) & Path(np.vstack([outer, outer[:1]]), closed=True).contains_points(c)
    for H in holes:
        keep &= ~Path(np.vstack([H, H[:1]]), closed=True).contains_points(c)
    tri = tri[keep]
    want = abs(poly_area(outer)) - sum(abs(poly_area(H)) for H in holes)
    assert abs(np.abs(a[keep]).sum() - want) < 1e-6 * max(1.0, want), (np.abs(a[keep]).sum(), want)
    return tri, np.c_[tri.min(1), tri.max(1)]


def convex_hull_2d(P):
    """Andrew's monotone chain, counter-clockwise."""
    P = np.unique(np.round(np.asarray(P, float), 12), axis=0)
    if len(P) < 3:
        return P
    def half(Q):
        h = []
        for p in Q:
            while len(h) >= 2 and (h[-1][0] - h[-2][0]) * (p[1] - h[-2][1]) - (h[-1][1] - h[-2][1]) * (p[0] - h[-2][0]) <= 1e-15:
                h.pop()
            h.append(p)
        return h
    lo, up = half(P), half(P[::-1])
    return np.array(lo[:-1] + up[:-1])


def diff_convex(A, B):
    """A less B for convex polygons (CCW): convex pieces of A outside B, one per edge of B (exact)."""
    if poly_area(B) < 0:
        B = B[::-1]
    out, rest = [], A
    for i in range(len(B)):
        p, q = B[i], B[(i + 1) % len(B)]
        nrm = np.array([p[1] - q[1], q[0] - p[0]])        # inward
        o = clip_halfplane(rest, -nrm[0], -nrm[1], -(nrm @ p))
        if len(o) >= 3 and poly_area(o) > 1e-12:
            out.append(o)
        rest = clip_halfplane(rest, nrm[0], nrm[1], nrm @ p)
        if len(rest) < 3:
            break
    return out


def tile_plan_map(tile):
    """The affine map of a tile plane onto the plan: plan = C2 + A (x, y); None for a tile too steep (> 87 deg)."""
    A = np.array([tile.t[:2], tile.g[:2]]).T
    return (tile.C[:2], A) if abs(np.linalg.det(A)) >= 0.05 else None


def plan_polys(tl, e):
    """The plan outlines (convex, CCW) of a tile's parts, each enlarged by e (every edge moved out by e)."""
    out = []
    for part in tl.parts:
        if len(part) < 3:
            continue
        Q = part if poly_area(part) > 0 else part[::-1]
        Q = inset(Q, np.ones(len(Q), bool), -e) if e else Q
        W = (tl.C + np.outer(Q[:, 0], tl.t) + np.outer(Q[:, 1], tl.g))[:, :2]
        out.append(W if poly_area(W) > 0 else W[::-1])
    return out


def subtract_tiles(tile, others, e):
    """Cut away from a tile the shadow of every tile in others (each part as a prism of its thickness, projected along
    this tile's normal onto its plane, convex hull) enlarged by e. Exact and sufficient: the orthogonal projection onto
    the tile plane shortens every distance, so after the cut no point of the other tile comes closer than e (the
    joint) to this one, however the two are tilted. Returns True if anything was cut away."""
    a0 = tile.area()
    parts = [p for p in tile.parts if len(p) >= 3]
    c = tile.centre
    for o in others:
        for q in o.parts:
            if len(q) < 3:
                continue
            P = o.centre + np.outer(q[:, 0], o.t) + np.outer(q[:, 1], o.g)
            P = np.vstack([P - 0.5 * TILE_T * o.n, P + 0.5 * TILE_T * o.n]) - c
            H = convex_hull_2d(np.column_stack([P @ tile.t, P @ tile.g]))
            if len(H) < 3:
                continue
            H = inset(H, np.ones(len(H), bool), -e)
            lo, hi = H.min(0), H.max(0)
            new = []
            for p in parts:
                if (p.min(0) > hi).any() or (p.max(0) < lo).any():
                    new.append(p)
                else:
                    new += diff_convex(p if poly_area(p) > 0 else p[::-1], H)
            parts = new
    parts = merge_convex(parts) if parts else []
    tile.parts = [p if poly_area(p) > 0 else p[::-1] for p in parts] or [np.zeros((0, 2))]
    if tile.area() < a0 - 1e-10:
        tile.cut = True
        return True
    return False


def subtract_plan(tile, polys):
    """Cut away from a tile (in plan, vertically) every plan polygon in polys (convex, CCW); exact."""
    m = tile_plan_map(tile)
    if m is None:
        return
    C2, A = m; Ai = np.linalg.inv(A)
    parts = []
    for part in tile.parts:
        if len(part) < 3:
            continue
        W = C2 + part @ A.T
        if poly_area(W) < 0:
            W = W[::-1]
        pieces = [W]
        lo, hi = W.min(0), W.max(0)
        for B in polys:
            if (B.min(0) > hi).any() or (B.max(0) < lo).any():
                continue
            pieces = [q for P in pieces for q in diff_convex(P, B)]
            if not pieces:
                break
        for Q in merge_convex(pieces):
            P = (Q - C2) @ Ai.T
            parts.append(P if poly_area(P) > 0 else P[::-1])
    if sum(poly_area(p) for p in parts) < tile.area() - 1e-10:
        tile.cut = True
    tile.parts = parts or [np.zeros((0, 2))]


NEAR_CONVEX = 1.5e-4     # petras 2026-12-01 ("broken tile"): a tile cut into convex pieces whose hull is at most this much
                         # larger (m2, ~1.6 % of a tile: a border bent by a few degrees under it) is one tile, its hull


def join_near_convex(tile, tol=NEAR_CONVEX):
    """A tile cut into several convex pieces along a nearly straight border (a slightly concave outline under it)
    drawn with a line through it as if broken: the pieces replaced by their convex hull when that adds at most tol
    (the hull reaches a millimetre or two into the joint; the collision check runs after). True if joined."""
    parts = [p for p in tile.parts if len(p) >= 3]
    if len(parts) < 2:
        return False
    H = convex_hull_2d(np.vstack(parts))
    if abs(poly_area(H)) - sum(abs(poly_area(p)) for p in parts) > tol:
        return False
    tile.parts = [H if poly_area(H) > 0 else H[::-1]]
    return True


def merge_convex(pieces, tol=1e-9):
    """Merge convex pieces (a tile cut triangle by triangle) into few convex parts: two pieces are joined when their
    convex hull has no more area than the two together (Hertel-Mehlhorn style, greedy)."""
    P = [np.asarray(p, float) for p in pieces if len(p) >= 3]
    A = [poly_area(p) for p in P]
    merged = True
    while merged and len(P) > 1:
        merged = False
        for i in range(len(P)):
            for j in range(i + 1, len(P)):
                lo = np.maximum(P[i].min(0), P[j].min(0)); hi = np.minimum(P[i].max(0), P[j].max(0))
                if (lo > hi + 1e-9).any():
                    continue
                H = convex_hull_2d(np.vstack([P[i], P[j]]))
                if len(H) >= 3 and poly_area(H) <= A[i] + A[j] + tol:
                    P[i], A[i] = H, A[i] + A[j]
                    del P[j], A[j]
                    merged = True
                    break
            if merged:
                break
    return P


def poly_min_width(P):
    """Smallest width of a convex polygon (over its edge directions)."""
    if len(P) < 3:
        return 0.0
    best = np.inf
    for i in range(len(P)):
        e = P[(i + 1) % len(P)] - P[i]
        le = np.linalg.norm(e)
        if le < 1e-12:
            continue
        nrm = np.array([-e[1], e[0]]) / le
        h = P @ nrm
        best = min(best, h.max() - h.min())
    return float(best)


def vertex_normals(V, T):
    fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    N = np.zeros_like(V)
    for c in range(3):
        np.add.at(N, T[:, c], fn)
    return unit(N)


def orient_up(V, T):
    """Triangles counter-clockwise seen from above (all our surfaces are height fields)."""
    a = dg.cross2(V[T[:, 1], :2] - V[T[:, 0], :2], V[T[:, 2], :2] - V[T[:, 0], :2])
    T = T.copy()
    T[a < 0] = T[a < 0][:, [0, 2, 1]]
    return T


def weld(V, T, tol=1e-6):
    """Merge coincident vertices. Returns V, T and the old -> new index map."""
    tree = cKDTree(V)
    parent = np.arange(len(V))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i, j in tree.query_pairs(tol):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[max(ri, rj)] = min(ri, rj)
    root = np.array([find(i) for i in range(len(V))])
    keep, new = np.unique(root, return_inverse=True)
    T2 = new[T]
    good = (T2[:, 0] != T2[:, 1]) & (T2[:, 1] != T2[:, 2]) & (T2[:, 0] != T2[:, 2])
    return V[keep], T2[good], new


def ladder(ia, ie, sa, se):
    """Triangles between two polylines (vertex indices ia, ie with normalised parameters sa, se in [0, 1])."""
    tris, i, j = [], 0, 0
    while i < len(ia) - 1 or j < len(ie) - 1:
        if j == len(ie) - 1 or (i < len(ia) - 1 and sa[i + 1] <= se[j + 1]):
            tris.append((ia[i], ia[i + 1], ie[j])); i += 1
        else:
            tris.append((ia[i], ie[j + 1], ie[j])); j += 1
    return tris


def arclen(P):
    return np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])


def at_arc(P, s, x):
    """Points of polyline P (arc length s) at arc positions x; linear extrapolation beyond both ends."""
    x = np.atleast_1d(np.asarray(x, float))
    out = np.empty((len(x), P.shape[1]))
    for c in range(P.shape[1]):
        out[:, c] = np.interp(x, s, P[:, c])
    lo, hi = x < s[0], x > s[-1]
    if lo.any():
        d = (P[1] - P[0]) / max(s[1] - s[0], 1e-12)
        out[lo] = P[0] + np.outer(x[lo] - s[0], d)
    if hi.any():
        d = (P[-1] - P[-2]) / max(s[-1] - s[-2], 1e-12)
        out[hi] = P[-1] + np.outer(x[hi] - s[-1], d)
    return out


# ============================================================================================== tiles
class Tile:
    """A flat tile: outline in its own plane (centre C, long axis t, short axis g, normal n), extruded +-TILE_T / 2
    along n. The outline is one or more convex parts (`parts`, k x 2 each; two where a tile is cut around a reflex
    corner of the outline into an L); `poly` is their convex hull (the collision tests use it). `lift` moves the whole
    tile along n (a thicker mortar bed below it)."""
    __slots__ = ('layer', 'region', 'course', 'index', 'C', 't', 'g', 'n', 'parts', 'lift', 'cut', 'prio', 'id', 'notes', 'ends')

    def __init__(self, layer, region, course, index, C, t, g, n, poly, prio):
        self.layer, self.region, self.course, self.index = layer, region, course, index
        self.C, self.t, self.g, self.n = np.asarray(C, float), unit(t), unit(g), unit(n)
        self.parts = [np.asarray(poly, float)]
        self.lift, self.cut, self.prio, self.id, self.notes = 0.0, False, prio, None, []
        self.ends = None                                  # rib tiles: {face: (centre, rib direction)} for mitres

    @property
    def poly(self):
        P = [p for p in self.parts if len(p) >= 3]
        if not P:
            return np.zeros((0, 2))
        if len(P) == 1:
            return P[0]
        Q = np.vstack(P)
        try:
            from scipy.spatial import ConvexHull
            return Q[ConvexHull(Q).vertices]
        except Exception:
            return P[int(np.argmax([poly_area(p) for p in P]))]

    @poly.setter
    def poly(self, P):
        self.parts = [np.asarray(P, float).reshape(-1, 2)]

    @property
    def centre(self):
        return self.C + self.lift * self.n

    def clip(self, m, h, why=''):
        """Keep the part of the tile with m . x >= h for every point x of the prism (both faces)."""
        m = np.asarray(m, float)
        a, b = m @ self.t, m @ self.g
        c = h - m @ self.centre + 0.5 * TILE_T * abs(m @ self.n)
        hit = False
        out = []
        for P in self.parts:
            if len(P) == 0:
                continue
            f = P[:, 0] * a + P[:, 1] * b - c
            if f.min() >= -1e-12:
                out.append(P); continue
            hit = True
            Q = clip_halfplane(P, a, b, c)
            if len(Q) >= 3 and poly_area(Q) > 1e-10:
                out.append(Q)
        if not hit:
            return False
        self.parts = out if out else [np.zeros((0, 2))]
        self.cut = True
        if why and why not in self.notes:
            self.notes.append(why)
        return True

    def outline(self):
        """The outline of the tile (the union of its parts), counter-clockwise, in tile coordinates."""
        P = [p for p in self.parts if len(p) >= 3]
        if len(P) <= 1:
            return P[0] if P else np.zeros((0, 2))
        return union_convex(P)

    def vertices(self):
        P = self.centre + np.outer(self.poly[:, 0], self.t) + np.outer(self.poly[:, 1], self.g)
        return np.vstack([P - 0.5 * TILE_T * self.n, P + 0.5 * TILE_T * self.n])

    def part_vertices(self):
        """The prism of every part (a tile cut round a corner into several parts is not their convex hull)."""
        out = []
        for p in self.parts:
            if len(p) >= 3:
                P = self.centre + np.outer(p[:, 0], self.t) + np.outer(p[:, 1], self.g)
                out.append(np.vstack([P - 0.5 * TILE_T * self.n, P + 0.5 * TILE_T * self.n]))
        return out

    def area(self):
        return float(sum(poly_area(p) for p in self.parts if len(p) >= 3))

    def drop_slivers(self, e=SLIVER_EDGE):
        """Outline edges shorter than e (near-duplicate corners left by the cuts) taken out: of the two corners of
        the shortest such edge the one whose removal loses less area goes, until none is left. Each part is convex,
        so the piece only ever shrinks (no joint gets thinner)."""
        out = []
        for P in self.parts:
            P = np.asarray(P, float)
            while len(P) > 3:
                L = np.linalg.norm(np.roll(P, -1, 0) - P, axis=1)
                i = int(np.argmin(L))
                if L[i] >= e:
                    break
                j = (i + 1) % len(P)
                a_i, a_j = poly_area(np.delete(P, i, 0)), poly_area(np.delete(P, j, 0))
                P = np.delete(P, i if abs(a_i) >= abs(a_j) else j, 0)
            out.append(P)
        self.parts = out

    def ok_size(self):
        P = [p for p in self.parts if len(p) >= 3]
        return (len(P) > 0 and self.area() >= PIECE_MIN_AREA * TILE_L * TILE_W
                and max(poly_min_width(p) for p in P) >= PIECE_MIN_W)


def union_convex(parts, tol=1e-7):
    """Outline of the union of convex polygons that touch along shared lines (a tile cut into an L): every edge is
    split at the other polygons' vertices lying on it, opposite pieces cancel, the rest is chained."""
    parts = [p if poly_area(p) > 0 else p[::-1] for p in parts]
    V = np.vstack(parts)
    segs = []
    for P in parts:
        for i in range(len(P)):
            a, b = P[i], P[(i + 1) % len(P)]
            ab = b - a; L2 = ab @ ab
            if L2 < tol ** 2:
                continue
            t = ((V - a) @ ab) / L2
            d = np.abs(ab[0] * (V[:, 1] - a[1]) - ab[1] * (V[:, 0] - a[0])) / np.sqrt(L2)
            ts = np.unique(np.r_[0.0, t[(d < 1e-6) & (t > 1e-6) & (t < 1 - 1e-6)], 1.0])
            for t0, t1 in zip(ts[:-1], ts[1:]):
                segs.append((a + t0 * ab, a + t1 * ab))
    key = lambda p: (round(float(p[0]) / 1e-6), round(float(p[1]) / 1e-6))
    D = {}
    for a, b in segs:
        D[(key(a), key(b))] = (a, b)
    keep = {k: v for k, v in D.items() if (k[1], k[0]) not in D}
    nxt = {k[0]: (k[1], v[0]) for k, v in keep.items()}
    if not nxt:
        return parts[0]
    start = next(iter(nxt)); out = []; cur = start
    for _ in range(len(nxt) + 1):
        if cur not in nxt:
            break
        cur, p = nxt[cur][0], nxt[cur][1]
        out.append(p)
        if cur == start:
            break
    P = np.array(out)
    if len(P) < 3 or abs(poly_area(P)) < 0.5 * sum(poly_area(p) for p in parts):     # chaining failed: largest part
        return parts[int(np.argmax([poly_area(p) for p in parts]))]
    return P


def global_cuts(M):
    """Planes every tile must stay inside: the wall face, the window wall of the facade arm, the floor."""
    X = M['X']
    cuts = [(np.array([1.0, 0.0, 0.0]), dg.WALL_X + JOINT, 'wall'), (np.array([0.0, 0.0, 1.0]), 0.0, 'floor')]
    p, q = X[FACADE[0]], X[FACADE[1]]
    d = unit(q - p); m = np.array([-d[1], d[0], 0.0])
    cen = np.vstack([pt['V'][:, :2] for pt in M['patches'].values()]).mean(0)
    if m[:2] @ (cen - p) < 0:
        m = -m
    cuts.append((m, m[:2] @ p + JOINT, 'facade'))
    return cuts


def apply_global(tile, cuts):
    for m, h, why in cuts:
        tile.clip(m, h, why)


# ============================================================================================== geometry at tiling resolution
def build_geometry():
    dg.H_RIB, dg.H_PATCH = H_RIB, H_PATCH
    M = dg.main()
    if USE_SCHEME:                                         # the surface scheme: S, rib frames and falsework from S
        import scheme
        scheme.apply(M, log=None)
    M['chain_of'] = {}
    for c, chain in enumerate(M['lines']):
        for k, rev in chain:
            M['chain_of'][k] = c
    apply_hierarchy(M)
    return M


# petras 2026-12-01 (his markup of the plan): the masons lay the ribs as continuous lines in a hierarchy, so that a node
# is crossed by whole tiles of the higher rib and the lower ribs butt against it, never a knot of broken pieces.
# Rank 0: the free edges (his red and blue), each continuous between the sharp corners of the outline. Rank 1: the long
# inner ribs (yellow), continuous from edge to edge. Rank 2: the cross ribs (cyan), cut at every rib of a higher rank.
# Ribs by their index in the form diagram (M['segs']); each list is one continuous rib line, in order.
RIB_HIERARCHY = [
    (0, [[1, 4], [7, 12, 20, 23], [27, 30], [34, 40, 44], [45, 41, 37], [33, 25], [21, 19], [17, 9, 0]]),
    (1, [[5, 11, 18], [2, 10, 16], [26, 29, 36], [32, 38, 43]]),
    (2, [[3, 6, 8], [13, 14, 15], [22], [35, 28, 24], [31, 39], [42]]),
]


def apply_hierarchy(M):
    """M['chain_of'] (rib -> its continuous rib line) and M['rib_rank'] (rib -> rank, 0 the highest) from RIB_HIERARCHY;
    a rib not listed keeps its form-diagram line, ranked last."""
    if not RIB_HIERARCHY:
        return
    chain_of = {k: ('line', c) for k, c in M['chain_of'].items()}
    rank = {k: 9 for k in chain_of}
    for r, lines in RIB_HIERARCHY:
        for i, line in enumerate(lines):
            for k in line:
                chain_of[k] = ('hier', r, i); rank[k] = r
    M['chain_of'], M['rib_rank'] = chain_of, rank


def patch_sides(M, f):
    """Sides of patch f between its corner nodes (rib crossings and supports), in CCW order.
    Each side: dict(a, b, idx (boundary vertex indices a..b), kind 'rib' | 'closing', seg k, sgn (patch side of the rib),
    free (no patch on the other side of the rib), length (3D))."""
    pt = M['patches'][f]; poly = pt['poly']; X, Z, cls = M['X'], M['Z'], M['cls']
    start, node_at, piece_tags = 0, {}, []
    for p, q in zip(poly, poly[1:] + poly[:1]):
        P, tg = dg.boundary_piece(p, q, M['segs'], M['ribs'], Z, X)
        node_at[p] = start
        piece_tags.append((p, q, start, len(P) - 1, tg[:-1]))
        start += len(P) - 1
    assert start == pt['nb'], f'patch {f}: boundary mismatch'
    corners = [i for i, v in enumerate(poly) if cls[v] in 'VS']
    sides = []
    for ci, cj in zip(corners, corners[1:] + corners[:1]):
        a, b = poly[ci], poly[cj]
        span = range(ci, cj if cj > ci else cj + len(poly))
        idx, tags = [], []
        for j in span:
            p, q, s0, n, tg = piece_tags[j % len(poly)]
            idx += list(range(s0, s0 + n)); tags += tg
        idx.append(node_at[b])
        k = next((t[0] for t in tags if t is not None), None)
        side = dict(a=a, b=b, idx=np.array(idx), kind='rib' if k is not None else 'closing', seg=k)
        V = pt['V'][side['idx']]
        side['length'] = float(np.linalg.norm(np.diff(V, axis=0), axis=1).sum())
        if k is not None:
            r = M['ribs'][k]
            sgn = 1 if (X[f] - r['A']) @ r['n'] > 0 else -1
            side['sgn'] = sgn
            side['free'] = not r['sides'][1 if sgn > 0 else 0]
        sides.append(side)
    return sides


# ---------------------------------------------------------------------------------------------- free half strips
def free_strips(M):
    """The outer half of every rib that has a patch on one side only (shell edge and openings): centreline samples,
    edge samples (P + fs * TILE_L/2 * b), with the edges mitred at the outline corners and run to the wall planes."""
    ribs, segs, X, cls = M['ribs'], M['segs'], M['X'], M['cls']
    strips = {}
    for k, r in enumerate(ribs):
        if all(r['sides']) or not any(r['sides']):
            continue
        fs = -1 if r['sides'][0] else 1              # free side: -b if the patch is on the left
        E = r['P'] + fs * 0.5 * TILE_L * r['b'] if M.get('S') is None else (r['left'] if fs > 0 else r['right']).copy()
        strips[k] = dict(k=k, fs=fs, P=r['P'].copy(), E=E.copy(), b=r['b'].copy(), N=r['N'].copy(),
                         ends={0: None, 1: None})      # end 0 at anchor a (u = 0), end 1 at anchor b (u = L)
    # mitres at the outline / opening corners: neighbouring free strips that bound the same open sector
    at = {}
    for k, (a, e, b) in enumerate(segs):
        at.setdefault(a, []).append((k, 0)); at.setdefault(b, []).append((k, 1))
    rot = lambda v: np.array([-v[1], v[0]])
    for v, inc in at.items():
        def away(k, end):
            r = ribs[k]; return r['d'] if end == 0 else -r['d']
        order = sorted(inc, key=lambda ke: np.arctan2(away(*ke)[1], away(*ke)[0]))
        for i in range(len(order)):
            (kA, eA), (kB, eB) = order[i], order[(i + 1) % len(order)]
            if kA not in strips or kB not in strips or len(order) < 2:
                continue
            dA, dB = away(kA, eA), away(kB, eB)
            fA = strips[kA]['fs'] * ribs[kA]['n']; fB = strips[kB]['fs'] * ribs[kB]['n']
            if fA @ rot(dA) > 0 and fB @ rot(dB) < 0:      # both free sides face the sector from A (CCW) to B
                pA = strips[kA]['E'][0 if eA == 0 else -1, :2]; pB = strips[kB]['E'][0 if eB == 0 else -1, :2]
                Mx = np.array([dA, -dB]).T
                if abs(np.linalg.det(Mx)) < 1e-9:
                    continue
                sA, sB = np.linalg.solve(Mx, pB - pA)
                zA = edge_z(strips[kA], eA, sA); zB = edge_z(strips[kB], eB, sB)
                mp = np.array([*(pA + sA * dA), 0.5 * (zA + zB)])
                strips[kA]['ends'][eA] = dict(kind='mitre', point=mp, node=v, other=kB, along=sA)
                strips[kB]['ends'][eB] = dict(kind='mitre', point=mp, node=v, other=kA, along=sB)
    # ends at the wall and at the window wall: run the edge to that plane
    for k, s in strips.items():
        a, _, b = segs[k]
        for end, node in ((0, a), (1, b)):
            if s['ends'][end] is not None or cls[node] != 'S':
                continue
            plane = None
            if abs(X[node][0] - dg.WALL_X) < WALL_TOL:
                plane = (np.array([1.0, 0.0]), dg.WALL_X)
            elif node in FACADE:
                p, q = X[FACADE[0]], X[FACADE[1]]; dd = unit(q - p); m = np.array([-dd[1], dd[0]])
                plane = (m, m @ p)
            if plane is None:
                continue
            r = ribs[k]; d = r['d'] if end == 0 else -r['d']
            pE = s['E'][0 if end == 0 else -1, :2]
            den = plane[0] @ d
            if abs(den) < 1e-9:
                continue
            sx = (plane[1] - plane[0] @ pE) / den
            s['ends'][end] = dict(kind='wall', point=np.array([*(pE + sx * d), edge_z(s, end, sx)]), node=node, along=sx)
    for s in strips.values():
        s['Eend'] = trimmed_edge(s)
    return strips


def edge_z(s, end, along):
    """z of the strip edge extrapolated `along` metres (in plan) from its end into the segment direction."""
    E = s['E'] if end == 0 else s['E'][::-1]
    d2 = np.linalg.norm(E[1, :2] - E[0, :2])
    slope = (E[1, 2] - E[0, 2]) / max(d2, 1e-9)
    return float(E[0, 2] + slope * along)


def trimmed_edge(s):
    """Edge polyline from end 0 to end 1 with the mitre / wall points in place of the plain ends."""
    E = s['E']
    keep = np.ones(len(E), bool)
    pts_start, pts_end = [], []
    for end in (0, 1):
        info = s['ends'][end]
        if info is None:
            continue
        Ee = E if end == 0 else E[::-1]
        d = unit(Ee[1, :2] - Ee[0, :2])
        along = (Ee[:, :2] - Ee[0, :2]) @ d
        drop = along <= info['along'] + 1e-6
        if end == 0:
            keep &= ~drop; pts_start = [info['point']]
        else:
            keep &= ~drop[::-1]; pts_end = [info['point']]
    return np.vstack(pts_start + [E[keep]] + pts_end)


def strip_mesh(s):
    P, E = s['P'], s['Eend']
    V = np.vstack([P, E])
    ia = np.arange(len(P)); ie = len(P) + np.arange(len(E))
    sa, se = arclen(P) / arclen(P)[-1], arclen(E) / arclen(E)[-1]
    return V, np.array(ladder(ia, ie, sa, se))


# ---------------------------------------------------------------------------------------------- the developed surface S as z(x, y)
class Surface:
    """Height of S at plan points: the patch meshes inside the patches, the ruled half strips beyond the free ribs
    (z = z_rib(u) + sigma(u) w in the rib frame, inside the strip outline), and for points just outside both by
    round-off the nearest patch or strip outline."""

    def __init__(self, M, strips):
        self.M, self.strips = M, strips
        self.itp, self.ppoly, self.spoly = {}, {}, {}
        for f, p in M['patches'].items():
            self.itp[f] = mtri.LinearTriInterpolator(mtri.Triangulation(p['V'][:, 0], p['V'][:, 1], p['T']), p['V'][:, 2])
            self.ppoly[f] = p['V'][:p['nb']]
        for k, s in strips.items():
            self.spoly[k] = np.vstack([s['P'][:, :2], s['Eend'][::-1, :2]])
        self.spath = {k: Path(np.vstack([P, P[:1]]), closed=True) for k, P in self.spoly.items()}
        self.far = 0.0

    def strip_z(self, k, q):
        r = self.M['ribs'][k]
        u, w = (q - r['A']) @ r['d'], (q - r['A']) @ r['n']
        zc, sg = np.interp(u, r['u'], r['P'][:, 2]), np.interp(u, r['u'], r['sigma'])
        for i, j, sel in ((0, 1, u < r['u'][0]), (-1, -2, u > r['u'][-1])):
            if sel.any():
                slope = (r['P'][j, 2] - r['P'][i, 2]) / (r['u'][j] - r['u'][i])
                zc[sel] = r['P'][i, 2] + slope * (u[sel] - r['u'][i])
        return zc + sg * w

    def z(self, q, patches=None):
        q = np.atleast_2d(np.asarray(q, float))[:, :2]
        if self.M.get('S') is not None:                   # the NURBS shell of the surface scheme
            return self.M['S'].f(q)
        out = np.full(len(q), np.nan)
        for f in (list(patches) if patches is not None else []) + list(self.itp):
            m = np.where(np.isnan(out))[0]
            if len(m) == 0:
                break
            zz = self.itp[f](q[m, 0], q[m, 1])
            ok = ~np.ma.getmaskarray(zz)
            out[m[ok]] = np.ma.getdata(zz)[ok]
        for k, path in self.spath.items():
            m = np.where(np.isnan(out))[0]
            if len(m) == 0:
                break
            ins = path.contains_points(q[m])
            if ins.any():
                out[m[ins]] = self.strip_z(k, q[m[ins]])
        m = np.where(np.isnan(out))[0]
        if len(m):                                        # just outside by round-off: the nearest outline
            best = np.full(len(m), np.inf); val = np.full(len(m), np.nan)
            for key, P in list(self.ppoly.items()) + [(('s', k), P) for k, P in self.spoly.items()]:
                P2 = P[:, :2]; A, B = P2, np.roll(P2, -1, 0); AB = B - A
                t = np.clip(((q[m, None] - A[None]) * AB[None]).sum(2) / np.maximum((AB ** 2).sum(1), 1e-30)[None], 0, 1)
                C = A[None] + t[..., None] * AB[None]
                dist = np.linalg.norm(q[m, None] - C, axis=2)
                j = dist.argmin(1); dj = dist[np.arange(len(m)), j]
                better = dj < best
                if not better.any():
                    continue
                if isinstance(key, tuple):
                    val[better] = self.strip_z(key[1], q[m[better]])
                else:
                    zA, zB = P[j, 2], np.roll(P[:, 2], -1)[j]
                    tj = t[np.arange(len(m)), j]
                    val[better] = (zA + tj * (zB - zA))[better]
                best[better] = dj[better]
            out[m] = val
            self.far = max(self.far, float(best.max()))
        return out


# ---------------------------------------------------------------------------------------------- region outlines
def patch_outline(M, f, strips):
    """Outline of the layer-2 region of patch f, counter-clockwise in plan: the patch boundary with every free rib side
    replaced by its half strip (out to the strip edge). Returns the 2D points, the kind of each segment (point i to
    i + 1: 'seam' rib centreline to a neighbouring patch, 'edge' free strip edge, 'support' closing line, 'mseam' seam
    to the neighbour's strip at an outline corner, 'end' square end of a strip) and the rib segment it belongs to."""
    X, segs = M['X'], M['segs']
    pt = M['patches'][f]; sides = patch_sides(M, f)
    pts, kinds, owner = [], [], []

    def add(P2, kind, k):
        for p in np.atleast_2d(P2):
            if pts and np.linalg.norm(p - pts[-1]) < 1e-9:
                continue
            pts.append(np.array(p[:2], float)); kinds.append(kind); owner.append(k)

    def end_kind(e):
        if e is None:
            return 'end'
        return 'mseam' if e['kind'] == 'mitre' else 'support'

    n = len(sides)
    for i, sd in enumerate(sides):
        prev, nxt = sides[i - 1], sides[(i + 1) % n]
        sd['outline_start'] = len(pts)
        if sd['kind'] == 'rib' and sd['free'] and sd['seg'] in strips:
            k = sd['seg']; s = strips[k]
            fwd = sd['a'] == segs[k][0]
            E = s['Eend'][:, :2] if fwd else s['Eend'][::-1, :2]
            e0, e1 = (s['ends'][0], s['ends'][1]) if fwd else (s['ends'][1], s['ends'][0])
            shared0 = e0 is not None and e0['kind'] == 'mitre' and prev['kind'] == 'rib' and prev.get('free') and prev['seg'] == e0['other']
            shared1 = e1 is not None and e1['kind'] == 'mitre' and nxt['kind'] == 'rib' and nxt.get('free') and nxt['seg'] == e1['other']
            if not shared0:
                add(X[sd['a']], end_kind(e0), k)
            add(E[:-1], 'edge', k)
            if not shared1:
                add(E[-1], end_kind(e1), k)
            sd['source'] = E
        else:
            P = pt['V'][sd['idx'], :2]
            add(P[:-1], 'seam' if sd['kind'] == 'rib' else 'support', sd['seg'])
            sd['source'] = P
    P = np.array(pts)
    assert dg.area(P) > 0, f'patch {f}: outline is not counter-clockwise'
    return P, kinds, owner, sides


def union_outline(outlines):
    """Outline of the union of regions that share seams exactly: cancel every segment that appears in both directions,
    chain the rest. Returns loops [(points, kinds, owners)], the outer loop first."""
    key = lambda p: (round(float(p[0]), 7), round(float(p[1]), 7))
    seg = {}
    for P, kinds, owner in outlines:
        for i in range(len(P)):
            a, b = key(P[i]), key(P[(i + 1) % len(P)])
            seg[(a, b)] = (P[i], kinds[i], owner[i])
    keep = {ab: v for ab, v in seg.items() if (ab[1], ab[0]) not in seg}
    nxt = {}
    for (a, b) in keep:
        assert a not in nxt, 'union outline: a vertex with two outgoing segments'
        nxt[a] = b
    loops, seen = [], set()
    for a0 in list(nxt):
        if a0 in seen:
            continue
        pts, kinds, owner, a = [], [], [], a0
        while a not in seen:
            seen.add(a); p, kd, ow = keep[(a, nxt[a])]
            pts.append(p); kinds.append(kd); owner.append(ow); a = nxt[a]
        assert a == a0, 'union outline: open chain'
        loops.append((np.array(pts), kinds, owner))
    loops.sort(key=lambda L: -dg.area(L[0]))
    return loops


def scheme_outline(M, n=41):
    """The shell outline from the 3-point scheme: the union of its faces (edge quads between their parabola edges,
    patches, node faces and leg feet, all through the same corner points), shared segments cancelled. The free quad
    edges are parabolas ('edge', cut vertically), node chamfers 'edge', quad ends and feet on the ground 'support'.
    Returns loops [(points, kinds, owners)], the outer one first, counter-clockwise (openings clockwise)."""
    import scheme as scm
    net, sk, segs = M['net'], M['skeleton'], M['segs']
    X = net['X'][:, :2]
    t = np.linspace(0, 1, n)
    B = scm.bern2t(t)
    edge_pts = {key: B @ X[e] for key, e in net['edges'].items()}
    polys = []                                       # (points, kinds, owners) counter-clockwise
    def add(P, kinds, owners):
        P = np.asarray(P, float)
        keep = np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-9]
        P, kinds, owners = P[keep], [kd for kd, k_ in zip(kinds, keep) if k_], [o for o, k_ in zip(owners, keep) if k_]
        if np.linalg.norm(P[-1] - P[0]) < 1e-9:
            P, kinds, owners = P[:-1], kinds[:-1], owners[:-1]
        if len(P) < 3:
            return
        if dg.area(P) < 0:                          # reverse, keeping each kind on its segment
            P = P[::-1]; kinds = kinds[::-1][1:] + kinds[::-1][:1]; owners = owners[::-1][1:] + owners[::-1][:1]
        polys.append((P, kinds, owners))
    for k in sk['quads']:
        R, Lf = edge_pts[(k, 0)], edge_pts[(k, 1)]
        P = np.vstack([R[:-1], [R[-1]], Lf[::-1][:-1], [Lf[0]]])
        kinds = ['edge'] * (n - 1) + ['support'] + ['edge'] * (n - 1) + ['support']
        add(P, kinds, [k] * len(P))
    for f, sides in net['pinfo'].items():
        P, kinds, owners = [], [], []
        for sd in sides:
            Q = B @ X[sd[3]]
            P += list(Q[:-1]); kinds += (['edge'] if sd[0] == 'rib' else ['support']) * (n - 1)
            owners += [sd[1][0] if sd[0] == 'rib' else None] * (n - 1)
        add(P, kinds, owners)
    inc = {}
    for k, (a, e, b) in enumerate(segs):
        inc.setdefault(a, []).append((k, 0)); inc.setdefault(b, []).append((k, 1))
    away = lambda k, end: M['ribs'][k]['d'] * (1 if end == 0 else -1)
    corner = lambda k, row, end: X[net['edges'][(k, row)][0 if end == 0 else 2]]
    for v, ks in inc.items():                       # node faces: the quad-end chords around the node, in order
        if len(ks) < 2:
            continue
        ks = sorted(ks, key=lambda ke: np.arctan2(*away(*ke)[::-1]))
        P = []
        for k, e in ks:
            P += [corner(k, 0, 0), corner(k, 1, 0)] if e == 0 else [corner(k, 1, 1), corner(k, 0, 1)]
        add(P, ['edge'] * len(P), [None] * len(P))
    for ft_key, Pf in sk['faces'].items():           # leg feet: their polygon (on the corner points)
        if ft_key[0] != 'foot':
            continue
        Q = np.array(Pf)
        tree = cKDTree(X)
        dd, ii = tree.query(Q)
        Q[dd < 2e-3] = X[ii[dd < 2e-3]]
        add(Q, ['support'] * len(Q), [None] * len(Q))
    key = lambda p: (round(float(p[0]) * 1e6), round(float(p[1]) * 1e6))
    seg = {}
    for P, kinds, owners in polys:
        for i in range(len(P)):
            a, b = key(P[i]), key(P[(i + 1) % len(P)])
            if a == b:
                continue
            if (b, a) in seg:
                del seg[(b, a)]
            else:
                seg[(a, b)] = (P[i], kinds[i], owners[i])
    nxt = {}
    for (a, b) in seg:
        nxt.setdefault(a, []).append(b)
    loops, used = [], set()
    for a0 in list(nxt):
        for b0 in nxt[a0]:
            if (a0, b0) in used:
                continue
            pts, kinds, owners = [], [], []
            a, b = a0, b0
            while (a, b) not in used:
                used.add((a, b)); p, kd, ow = seg[(a, b)]
                pts.append(p); kinds.append(kd); owners.append(ow)
                cand = [c for c in nxt.get(b, []) if (b, c) not in used]
                if not cand:
                    break
                a, b = b, cand[0]
            if len(pts) >= 3:
                loops.append((np.array(pts), kinds, owners))
    loops.sort(key=lambda L: -abs(dg.area(L[0])))
    return loops


def mesh_region(outer, holes, curves, h):
    """CGAL 2D Delaunay refinement of the plan region (Mesh_2: boundary and curves kept as constraints, edges <= h)."""
    outer = np.asarray(outer, float); holes = [np.asarray(x, float) for x in holes]
    allb = np.vstack([outer] + holes); tree = cKDTree(allb)
    snapped = []
    for c in curves:                                      # CGAL needs constraint end points identical to the outline points
        c = np.array(c, float)
        d, i = tree.query(c)
        c[d < 1e-6] = allb[i[d < 1e-6]]
        keep = np.r_[True, np.linalg.norm(np.diff(c, axis=0), axis=1) > 1e-9]
        snapped.append(c[keep])
    V, F = refined_delaunay_mesh(outer, holes=holes, curves=snapped, maxlength=h)
    V2 = np.asarray(V, float)[:, :2]; F = np.asarray(F, np.int64)
    a = dg.cross2(V2[F[:, 1]] - V2[F[:, 0]], V2[F[:, 2]] - V2[F[:, 0]])
    F[a < 0] = F[a < 0][:, [0, 2, 1]]
    used = np.unique(F)                                  # drop isolated vertices
    remap = -np.ones(len(V2), int); remap[used] = np.arange(len(used))
    return V2[used], remap[F]


def on_polyline(Q, P, tol=1e-7):
    """Indices of the plan points Q that lie on polyline P (plan) within tol."""
    A, B = P[:-1], P[1:]
    AB = B - A; L2 = np.maximum((AB ** 2).sum(1), 1e-30)
    best = np.full(len(Q), np.inf)
    for c in range(0, len(A), 64):
        a, ab, l2 = A[c:c + 64], AB[c:c + 64], L2[c:c + 64]
        t = np.clip(((Q[:, None] - a[None]) * ab[None]).sum(2) / l2[None], 0, 1)
        d = np.linalg.norm(Q[:, None] - (a[None] + t[..., None] * ab[None]), axis=2).min(1)
        best = np.minimum(best, d)
    return np.where(best < tol)[0]


def resample_loop(P, kinds, owner, surf, h, patches=None):
    """The outline loop with extra points so that no segment is longer than h measured on S (3D)."""
    out_p, out_k, out_o = [], [], []
    n = len(P)
    for i in range(n):
        p, q = P[i], P[(i + 1) % n]
        m = max(2, int(np.ceil(np.linalg.norm(q - p) / 0.002)) + 1)
        tt = np.linspace(0, 1, m)
        Q = p + np.outer(tt, q - p)
        s3 = arclen(np.column_stack([Q, surf.z(Q, patches)]))
        npc = max(1, int(np.ceil(s3[-1] / h - 1e-9)))
        for t in np.interp(np.linspace(0, s3[-1], npc + 1)[:-1], s3, tt):
            out_p.append(p + t * (q - p)); out_k.append(kinds[i]); out_o.append(owner[i])
    return np.array(out_p), out_k, out_o


def remesh3d(VS, T, h, iters=6):
    """CGAL isotropic remeshing (PMP) on S with edge length h: the outline is kept as it is, interior vertices are
    re-placed on the surface so that the triangles are well shaped in 3D (the plan mesh is stretched on steep parts)."""
    V, F = trimesh_remesh((VS, T), h, number_of_iterations=iters, do_project=True, protect_boundary=True,
                          protect_sharp_edges_angle_deg=CREASE_DEG)
    return np.asarray(V, float), np.asarray(F, np.int64)


# ---------------------------------------------------------------------------------------------- regions
class Region:
    """A tiling region of one layer: its mesh on S (V, T, normals N), the same mesh on the layer mid-surface (VL),
    the source vertices of its course field and the first course offset, and its outline as cut planes sampled
    along it (point, inward normal, setback, kind)."""

    def __init__(self, name, layer, VS, T, src, o0, how):
        self.name, self.layer, self.how = name, layer, how
        self.S, self.T = VS, T
        NS = vertex_normals(VS, T)
        self.V = VS + OFFSET[layer] * NS                  # on the layer mid-surface
        self.N = vertex_normals(self.V, T)
        self.src, self.o0 = np.asarray(src), o0
        self.d = None
        self.groups, self.cell = None, None
        self.free_ribs = set()
        self.hole_paths = []
        self.plan_cuts = (layer == 3 and TOP_SIMPLE) or (layer != 3 and FILL_SIMPLE)   # petras: cut exactly by the borders

    def set_boundary(self, M, surf, loops, step=0.01):
        """Cut planes along the outline loops [(points, kinds, owners)]: rib seams and strip edges are cut square to the
        surface (normal +-b of the rib), closing lines, corner seams and strip ends vertically."""
        ribs = M['ribs']
        BP, BM, BH, BW, BL, BS = [], [], [], [], [], []
        self.reflex = []                                   # (loop, arc position, point 2D) of the reflex corners
        for li, (P, kinds, owner) in enumerate(loops):
            n = len(P)
            d = np.roll(P, -1, 0) - P; Ls = np.linalg.norm(d, axis=1)
            s0 = np.r_[0.0, np.cumsum(Ls)[:-1]]
            ok = Ls > 1e-9
            ang = np.arctan2(d[:, 1], d[:, 0])
            prev = np.array([np.where(ok[:i + 1])[0][-1] if ok[:i + 1].any() else np.where(ok)[0][-1] for i in range(n)])
            for i in range(n):                             # a right turn of the counter-clockwise outline (> 15 deg)
                j = prev[i - 1] if i > 0 else prev[-1]
                if not ok[i]:
                    continue
                turn = np.degrees((ang[i] - ang[j] + np.pi) % (2 * np.pi) - np.pi)
                if turn < -REFLEX_CUT:
                    self.reflex.append((li, s0[i], P[i].copy(), float(np.sum(Ls))))
            for i in range(n):
                p, q = P[i], P[(i + 1) % n]
                L = np.linalg.norm(q - p)
                if L < 1e-9:
                    continue
                m = max(2, int(np.ceil(L / step)) + 1)
                Q2 = p + np.outer(np.linspace(0, 1, m), q - p)
                left = np.array([-(q - p)[1], (q - p)[0]]) / L          # inward for a counter-clockwise loop
                kind, k = kinds[i], owner[i]
                if kind in ('seam', 'zone') and k is not None and M.get('net') is not None:
                    NSx = net_surface(M)                       # the 3-point scheme: the fill and the rib band meet on
                    t3 = np.tile(unit(NSx.point(q[None])[0] - NSx.point(p[None])[0]), (m, 1))   # one plane through
                    nm = unit(np.cross(seam_normal(NSx, Q2, -left), t3))   # the side and the bisector of the two
                    nm *= np.sign(nm[:, :2] @ left)[:, None]   # normals (a mitre at a kinked seam)
                elif kind in ('seam', 'zone') and k is not None:
                    r = ribs[k]
                    u = np.clip((Q2 - r['A']) @ r['d'], r['u'][0], r['u'][-1])
                    b = unit(np.column_stack([np.interp(u, r['u'], r['b'][:, c]) for c in range(3)]))
                    sgn = 1.0 if b[:, :2].mean(0) @ left > 0 else -1.0
                    nm = sgn * b
                elif kind == 'edge' and M.get('net') is not None and not (self.layer == 3 and TOP_SIMPLE):   # a free edge: cut square
                    Sx = net_surface(M)                             # to the network (the plane through the edge and the
                    g = Sx.grad(Q2); dxy = (q - p) / L              # normal of S), so every layer ends on the edge line
                    t3 = np.column_stack([np.tile(dxy, (m, 1)), g @ dxy])
                    nm = unit(np.cross(Sx.normal(Q2), t3))
                    nm *= np.sign(nm[:, :2] @ left)[:, None]
                else:
                    nm = np.tile([left[0], left[1], 0.0], (m, 1))
                Z = surf.z(Q2)
                if kind == 'seam' and k in self.free_ribs:
                    hset = 0.5 * TILE_L + JOINT                # the fill stops a joint short of the border rib's along tiles
                elif kind == 'zone' and M.get('S') is not None:
                    hset = JOINT                               # the scheme's patch edge is the rib tiles' edge
                elif kind in ('seam', 'mseam', 'zone'):
                    hset = 0.5 * JOINT
                elif kind == 'support':
                    hset = np.where(Z > 0.05, JOINT, 0.0)
                else:
                    hset = 0.0
                BP.append(np.column_stack([Q2, Z])); BM.append(nm); BH.append(np.broadcast_to(hset, (m,)).astype(float))
                BW += [kind] * m; BL += [li] * m; BS.append(s0[i] + np.linspace(0, 1, m) * L)
        self.BP, self.BM, self.BH, self.bwhy = np.vstack(BP), np.vstack(BM), np.concatenate(BH), BW
        self.BL, self.BS = np.array(BL), np.concatenate(BS)
        self.btree = cKDTree(self.BP)
        self.rtree = cKDTree(np.array([r[2] for r in self.reflex])) if self.reflex else None
        P0 = loops[0][0]
        self.outer_path = Path(np.vstack([P0, P0[:1]]), closed=True)
        self.loop_len = [float(np.sum(np.linalg.norm(np.roll(P, -1, 0) - P, axis=1))) for P, _, _ in loops]

    def clip(self, tile):
        """Cut a tile to the outline: the cut planes of the outline samples under its footprint (the plane through a
        sample: a tile is kept on the inner side, with its whole thickness, and the setback). Near a reflex corner of the
        outline the region is the union of the two sides' half-spaces, not their intersection: the tile is cut into two
        convex parts (an L), one on each side of the corner, so no corner is lost. Returns the tile (or None)."""
        if self.cell is not None:
            self.clip_seam(tile)
        if self.plan_cuts and self.clip_plan(tile):
            for fan in getattr(self, 'fans', []):         # the main courses stop a half joint short of a fan
                subtract_plan(tile, fan['out'])
            obs = getattr(self, 'obstacles', None)
            if obs is not None:                            # a fill: cut exactly off the rib tiles laid in its layer
                near = obs[1].query_ball_point(tile.C, 0.3)
                if near and subtract_tiles(tile, [obs[0][i] for i in near], FILL_SETBACK) and 'rib' not in tile.notes:
                    tile.notes.append('rib')
            return tile
        r = 0.5 * np.hypot(TILE_L, TILE_W) + 0.04
        c0 = tile.C - OFFSET[tile.layer] * tile.n          # the tile's foot on S: the outline samples are on S
        if self.plan_cuts:                                 # vertical cuts on the plan outline: found in plan
            if getattr(self, 'btree2', None) is None:
                self.btree2 = cKDTree(self.BP[:, :2])
            c0 = np.r_[tile.C[:2], c0[2]]
            idx = self.btree2.query_ball_point(tile.C[:2], r)
        else:
            idx = self.btree.query_ball_point(c0, r)
        if idx and FOOT_GROUND:                            # closing lines on the floor: the floor cuts there (gcuts)
            if getattr(self, 'bground', None) is None:
                self.bground = (np.array(self.bwhy, object) == 'support') & (self.BP[:, 2] < GROUND_Z + 0.1)
            idx = [i for i in idx if not self.bground[i]]
        if not idx:
            self.drop_over_opening(tile)
            return tile
        idx = np.array(idx)
        if not self.plan_cuts:
            D = self.BP[idx] - c0
            x, y, z = D @ tile.t, D @ tile.g, D @ tile.n
            near = (np.abs(x) <= TILE_L / 2 + 0.02) & (np.abs(y) <= TILE_W / 2 + 0.02) & (np.abs(z) <= 0.12)
            idx = idx[near]
        corner = None
        if self.rtree is not None and len(idx):
            jj = self.rtree.query_ball_point(c0[:2], 0.5 * np.hypot(TILE_L, TILE_W) + 0.01)
            if jj:
                jj = min(jj, key=lambda j: np.linalg.norm(self.reflex[j][2] - c0[:2]))
                corner = self.reflex[jj]
        if corner is None:
            for i in idx:
                m = self.BM[i]
                tile.clip(m, m @ self.BP[i] + self.BH[i], self.bwhy[i])
            self.drop_over_opening(tile)
            return tile
        li, sc, pc, Lloop = corner
        ds = self.BS[idx] - sc
        ds = (ds + 0.5 * Lloop) % Lloop - 0.5 * Lloop
        mine = self.BL[idx] == li
        before = mine & (ds < -1e-9) & (ds > -0.4)
        after = mine & (ds > 1e-9) & (ds < 0.4)
        other = ~(before | after) & ~(mine & (np.abs(ds) <= 1e-9))
        b_last = idx[before][np.argmax(ds[before])] if before.any() else None
        A = Tile(tile.layer, tile.region, tile.course, tile.index, tile.C, tile.t, tile.g, tile.n, tile.poly, tile.prio)
        A.parts = [p.copy() for p in tile.parts]; A.notes = list(tile.notes); A.cut = tile.cut; A.lift = tile.lift
        for i in idx[before | other]:
            m = self.BM[i]; A.clip(m, m @ self.BP[i] + self.BH[i], self.bwhy[i])
        for i in idx[after | other]:
            m = self.BM[i]; tile.clip(m, m @ self.BP[i] + self.BH[i], self.bwhy[i])
        if b_last is not None:                    # the after-part keeps clear of the before-part (the line A was cut on)
            m = self.BM[b_last]; h = m @ self.BP[b_last] + self.BH[b_last]
            a_, b_ = m @ tile.t, m @ tile.g
            c_ = h - m @ tile.centre + 0.5 * TILE_T * abs(m @ tile.n)
            tile.parts = [q for q in (clip_halfplane(p, -a_, -b_, -c_) for p in tile.parts if len(p)) if len(q) >= 3 and poly_area(q) > 1e-10] or [np.zeros((0, 2))]
        parts = [p for p in A.parts + tile.parts if len(p) >= 3 and poly_area(p) > 1e-10]
        tile.parts = parts or [np.zeros((0, 2))]
        tile.cut = True
        for w in A.notes:
            if w not in tile.notes:
                tile.notes.append(w)
        if 'corner' not in tile.notes:
            tile.notes.append('corner')
        self.drop_over_opening(tile)
        return tile

    def plan_domain(self):
        """The plan of the region (outer loop less the openings), triangulated: the exact domain of the top tiles."""
        loops = [np.asarray(L[0], float)[:, :2] for L in self.loops]
        if self.layer != 3:                                # a fill: the zone less the joint to the rib tiles, measured
            P, kinds = loops[0], list(self.loops[0][1])    # on the surface (in plan: shorter on a slope)
            if poly_area(P) < 0:
                P, kinds = P[::-1], list(np.roll(np.array(kinds[::-1], object), -1))
            n = len(P)
            mask = np.array([k in ('seam', 'zone', 'mseam') for k in kinds])
            mid = 0.5 * (P + np.roll(P, -1, 0)); e = np.roll(P, -1, 0) - P
            left = np.column_stack([-e[:, 1], e[:, 0]]) / np.maximum(np.linalg.norm(e, axis=1), 1e-12)[:, None]
            tree = cKDTree(self.S[:, :2])
            _, nb = tree.query(mid, 12)
            slope = np.empty(n)
            for i in range(n):                              # the surface slope across the edge (a plane fitted
                X = self.S[nb[i]]                           # to the nearest mesh vertices)
                A = np.column_stack([X[:, 0] - mid[i, 0], X[:, 1] - mid[i, 1], np.ones(len(X))])
                gx, gy, _ = np.linalg.lstsq(A, X[:, 2], rcond=None)[0]
                slope[i] = gx * left[i, 0] + gy * left[i, 1]
            loops[0] = inset_clean(P, mask, FILL_SETBACK / np.sqrt(1 + slope ** 2))
        self.ptri, self.pbox = plan_triangles(loops[0], loops[1:])
        ext = self.ground_ext()
        if ext:
            tri = np.array([[E[0], E[i], E[i + 1]] for E in ext for i in range(1, len(E) - 1)])
            self.ptri = np.vstack([self.ptri, tri]); self.pbox = np.vstack([self.pbox, np.c_[tri.min(1), tri.max(1)]])

    def ground_ext(self):
        """The plan strips outside the outline's closing lines on the floor (FOOT_GROUND), FOOT_RUN wide, with a wedge at
        each convex corner between two of them (CCW polygons). Tiles run on into them and only the floor cuts them."""
        if getattr(self, '_gext', None) is not None:
            return self._gext
        self._gext = []
        if not FOOT_GROUND:
            return self._gext
        P, kinds, _ = self.loops[0]
        P = np.asarray(P, float)[:, :2]; kinds = list(kinds)
        if poly_area(P) < 0:
            P, kinds = P[::-1], list(np.roll(np.array(kinds[::-1], object), -1))
        z = self.S[cKDTree(self.S[:, :2]).query(P)[1], 2]
        n = len(P); out = [None] * n
        for i in range(n):
            p, q = P[i], P[(i + 1) % n]; e = q - p; L = np.linalg.norm(e)
            if kinds[i] == 'support' and z[i] < GROUND_Z and z[(i + 1) % n] < GROUND_Z and L > 1e-9:
                out[i] = np.array([e[1], -e[0]]) / L          # outward: right of the CCW edge
                self._gext.append(np.array([p, p + FOOT_RUN * out[i], q + FOOT_RUN * out[i], q]))
        for i in range(n):                                 # convex corners between two floor lines: the wedge
            a, b = out[i - 1], out[i]
            if a is not None and b is not None and a[0] * b[1] - a[1] * b[0] > 1e-6:
                self._gext.append(np.array([P[i], P[i] + FOOT_RUN * a, P[i] + FOOT_RUN * b]))
        self.ext_paths = [Path(np.vstack([E, E[:1]]), closed=True) for E in self._gext]
        return self._gext

    def clip_plan(self, tile, dom=None):
        """petras 2026-12-01: cut a top tile vertically by the borders, exactly. The tile plane maps affinely onto the
        plan (vertical projection), so a vertical cut is a 2D cut: the tile's plan outline is intersected with the plan
        domain (Sutherland-Hodgman, tile against every domain triangle under it), the pieces merged into convex parts
        and mapped back into the tile plane. Every piece is kept. False for a tile too steep to project (> 87 deg)."""
        if getattr(self, 'ptri', None) is None:
            self.plan_domain()
        ptri, pbox = dom if dom is not None else (self.ptri, self.pbox)
        A = np.array([tile.t[:2], tile.g[:2]]).T           # plan = C2 + A @ (x, y)
        det = float(np.linalg.det(A))
        if abs(det) < 0.05:
            return False
        C2 = (tile.C - (0.0 if self.layer == 3 else OFFSET[self.layer]) * tile.n)[:2]   # (a fill: the foot on S
        Ai = np.linalg.inv(A)                              # along the tile normal, so the cut is square to the tile)
        out, cut = [], False
        for part in tile.parts:
            if len(part) < 3:
                continue
            W = C2 + part @ A.T
            if poly_area(W) < 0:
                W = W[::-1]
            lo, hi = W.min(0), W.max(0)
            j = np.where((pbox[:, 0] <= hi[0]) & (pbox[:, 2] >= lo[0]) & (pbox[:, 1] <= hi[1]) & (pbox[:, 3] >= lo[1]))[0]
            pieces = []
            for tri in ptri[j]:
                Q = tri
                for i in range(len(W)):
                    p, q = W[i], W[(i + 1) % len(W)]
                    nrm = np.array([p[1] - q[1], q[0] - p[0]])  # inward (left of a CCW edge)
                    Q = clip_halfplane(Q, nrm[0], nrm[1], nrm @ p)
                    if len(Q) < 3:
                        break
                if len(Q) >= 3 and poly_area(Q) > 1e-12:
                    pieces.append(Q)
            aw = poly_area(W)
            if sum(poly_area(Q) for Q in pieces) >= aw * (1 - 1e-7):
                out.append(part); continue
            cut = True
            for Q in merge_convex(pieces):
                P = (Q - C2) @ Ai.T
                out.append(P if poly_area(P) > 0 else P[::-1])
        tile.parts = out or [np.zeros((0, 2))]
        if cut:
            tile.cut = True
            if 'edge' not in tile.notes:
                tile.notes.append('edge')
        return True

    def drop_over_opening(self, tile):
        """Parts of a tile lying over an opening or outside the outline (a course run on past the border into the
        next zone) are left out."""
        paths = list(getattr(self, 'hole_paths', []) or [])
        outer = getattr(self, 'outer_path', None)
        keep = []
        for p in tile.parts:
            if len(p) < 3:
                continue
            c = (tile.C - (0.0 if self.plan_cuts else OFFSET[tile.layer]) * tile.n + p.mean(0) @ np.array([tile.t, tile.g]))[:2]
            if any(h.contains_point(c) for h in paths):
                continue
            if outer is not None and not outer.contains_point(c, radius=-1e-9) and not outer.contains_point(c, radius=1e-9) \
                    and not any(E.contains_point(c) for E in (self.ground_ext() and self.ext_paths)):
                continue
            keep.append(p)
        tile.parts = keep or [np.zeros((0, 2))]

    def clip_seam(self, tile):
        """Cut a tile of edge chain `cell` on the seam to every other chain whose courses reach under its footprint: the
        seam is where both distances are equal; fit f = d_other - d_own over the footprint (linear in the tile plane) and
        keep f >= JOINT / 2 (half a joint each side of the seam). On a corner's mitre f = d_own - d_other."""
        if getattr(self, 'vtree', None) is None:
            self.vtree = cKDTree(self.V)
        k = self.cell
        G = np.array([[a, b] for a in np.linspace(-0.6, 0.6, 9) for b in np.linspace(-0.6, 0.6, 5)]) * [TILE_L, TILE_W]
        P = tile.C + np.outer(G[:, 0], tile.t) + np.outer(G[:, 1], tile.g)
        dist, idx = self.vtree.query(P)
        for l in set(self.owner[idx].tolist()) - {k}:
            f = self.dk[l, idx] - self.dk[k, idx]
            for A, B, w in getattr(self, 'wedges', []):
                if {A, B} == {k, l}:                   # on a corner's mitre the edge with the larger distance keeps the point
                    f = np.where(w[idx], -f, f)
            ok = np.isfinite(f)
            if ok.sum() < 8:
                continue
            A_ = np.column_stack([np.ones(len(G)), G])[ok]
            a, b, c = np.linalg.lstsq(A_, f[ok], rcond=None)[0]
            gn = np.hypot(b, c)
            if gn < 0.2:
                continue
            if k < l and abs(b) < SEAM_PARALLEL * gn:
                continue                               # a seam along the courses: the lower edge's tile stays whole, and
                                                       # the other edge's last course is cut against it (a closing course)
            m = b * tile.t + c * tile.g
            tile.clip(m, m @ tile.C + 0.5 * JOINT * gn - a, 'seam')


def low_source(M, f, sides, top=None):
    """Layer-2 source of patch f as built: the lowest side (mean height of its boundary points; a closing line at a
    support wins), so the courses start there and climb course by course, each one spanning between the ribs either side."""
    pt = M['patches'][f]
    best = None
    lmax = max(sd['length'] for sd in sides)
    for sd in sides:
        if sd['length'] < max(0.15, 0.5 * lmax):         # a short side (a leg's tip, a corner) would fan the courses
            continue
        zm = float(pt['V'][sd['idx'], 2].mean())
        if best is None or zm < best[0]:
            best = (zm, sd)
    sd = best[1]
    how = f"from the lowest side up ({'rib' if sd['kind'] == 'rib' else 'support'} {sd['a']}-{sd['b']}, mean height {best[0]:.2f} m)"
    if top is not None:
        poly = pt['V'][:pt['nb'], :2]
        inside = Path(poly).contains_points(top.S[:, :2])
        A = np.column_stack([np.ones(inside.sum()), top.S[inside, :2]])
        g = unit(np.linalg.lstsq(A, top.d[inside], rcond=None)[0][1:])
        e = unit(sd['source'][-1, :2] - sd['source'][0, :2])
        how += f", crossing the top layer at {np.degrees(np.arcsin(min(1.0, abs(e @ g)))):.0f} deg"
    if sd.get('zone'):                                    # the rib band border: the first course a half joint off
        return [sd['source'][:, :2]], (0.5 * JOINT if sd['kind'] == 'rib' else 0.0), how
    if sd['kind'] == 'rib' and sd['free']:
        return [sd['source']], (0.5 * TILE_L + JOINT if BORDER_ALONG else 0.0), how + ' (from the shell edge)'
    if sd['kind'] == 'closing':
        return [sd['source']], 0.0, how
    return [sd['source']], 0.5 * JOINT, how


def cross_source(M, f, sides, top):
    """Layer-2 source of patch f in 'cross' mode: the rib or closing side (at least 0.3 m long) whose direction in plan is
    most parallel to the gradient of the top-layer field over the patch, so the patch courses (parallel to that side)
    cross the top courses (square to that gradient) as squarely as the patch allows."""
    poly = M['patches'][f]['V'][:M['patches'][f]['nb'], :2]
    inside = Path(poly).contains_points(top.S[:, :2])
    A = np.column_stack([np.ones(inside.sum()), top.S[inside, :2]])
    g = unit(np.linalg.lstsq(A, top.d[inside], rcond=None)[0][1:])
    best = None
    for sd in sides:
        if sd['length'] < 0.3:
            continue
        P = sd['source']
        e = unit(P[-1, :2] - P[0, :2])
        score = abs(e @ g)
        if best is None or score > best[0]:
            best = (score, sd)
    sd = best[1]
    how = f"crossing the top layer at {np.degrees(np.arcsin(min(1.0, best[0]))):.0f} deg, parallel to {'rib' if sd['kind'] == 'rib' else 'support'} {sd['a']}-{sd['b']}"
    if sd['kind'] == 'rib' and sd['free']:
        return [sd['source']], 0.0, how + ' (from the shell edge)'
    return [sd['source']], (0.5 * JOINT if sd['kind'] == 'rib' else JOINT), how


def course_source(M, f, sides):
    """Course source of the patch layer of patch f: a polyline (plan) and the first course offset.
    Default: parallel to the longer pair of opposite sides, starting from the longer side; patches that spring from
    the floor or the window wall get rings around that support; START_SIDE overrides (Fig. 2b)."""
    Z = M['Z']
    low = [sd for sd in sides if sd['kind'] == 'closing' and
           ((Z[sd['a']] < 0.05 and Z[sd['b']] < 0.05) or {sd['a'], sd['b']} == set(FACADE))]
    if f not in START_SIDE and low:
        sd = low[0]
        return [sd['source']], 0.0, f"rings around the support {sd['a']}-{sd['b']}"
    if f in START_SIDE:
        a, b = START_SIDE[f]
        sd = next(s for s in sides if {s['a'], s['b']} == {a, b})
        how = f'parallel to rib {a}-{b} (Fig. 2b)'
    else:
        groups = []                                       # consecutive closing sides (the wall) form one side
        for s in sides:
            if groups and s['kind'] == 'closing' and groups[-1][-1]['kind'] == 'closing':
                groups[-1].append(s)
            else:
                groups.append([s])
        if len(groups) > 1 and groups[0][0]['kind'] == 'closing' and groups[-1][-1]['kind'] == 'closing':
            groups[0] = groups.pop() + groups[0]
        glen = [sum(s['length'] for s in g) for g in groups]
        keep = [i for i, l in enumerate(glen) if l >= 0.3]
        if len(keep) == 4:
            pair = max(((keep[0], keep[2]), (keep[1], keep[3])), key=lambda p: glen[p[0]] + glen[p[1]])
            gi = max(pair, key=lambda i: glen[i])
        else:
            gi = max(keep, key=lambda i: glen[i])
        g = groups[gi]
        if len(g) > 1 or g[0]['kind'] == 'closing':
            return [s['source'] for s in g], JOINT, 'parallel to the wall'
        sd = g[0]
        how = f"parallel to rib {sd['a']}-{sd['b']}"
    if sd['kind'] == 'rib' and sd['free']:
        return [sd['source']], 0.0, how + ' (from the shell edge)'
    return [sd['source']], (0.5 * JOINT if sd['kind'] == 'rib' else JOINT), how


def _extend(Q, L=0.4):
    """Polyline Q (n x 3) carried straight on by L at both ends (plan direction of its end segments, height too)."""
    a = Q[0] - Q[min(3, len(Q) - 1)]; b = Q[-1] - Q[max(-4, -len(Q))]
    a = a / max(np.linalg.norm(a[:2]), 1e-12); b = b / max(np.linalg.norm(b[:2]), 1e-12)
    return np.vstack([Q[0] + L * a, Q, Q[-1] + L * b])


def _cross_polylines(A, B):
    """Plan intersections of polylines A and B: list of (arc position on A, arc position on B, point)."""
    sa, sb = arclen(A[:, :2]), arclen(B[:, :2])
    out = []
    for i in range(len(A) - 1):
        p, r = A[i, :2], A[i + 1, :2] - A[i, :2]
        q, sv = B[:-1, :2], B[1:, :2] - B[:-1, :2]
        den = dg.cross2(np.broadcast_to(r, sv.shape), sv)
        ok = np.abs(den) > 1e-14
        t = np.where(ok, dg.cross2(q - p, sv) / np.where(ok, den, 1), -1)
        u = np.where(ok, dg.cross2(q - p, np.broadcast_to(r, sv.shape)) / np.where(ok, den, 1), -1)
        for j in np.where(ok & (t >= 0) & (t <= 1) & (u >= 0) & (u <= 1))[0]:
            out.append((sa[i] + t[j] * (sa[i + 1] - sa[i]), sb[j] + u[j] * (sb[j + 1] - sb[j]), p + t[j] * r))
    return out


def _cut_polyline(Q, s0, s1):
    """The part of polyline Q between arc positions s0 < s1."""
    s = arclen(Q[:, :2])
    keep = (s > s0) & (s < s1)
    return np.vstack([at_arc(Q, s, [s0]), Q[keep], at_arc(Q, s, [s1])])


def rib_zone(M, f, surf):
    """The fill zone of patch f, bounded by the rib network: along every rib side of the patch the border curve of the rib
    band (the rib centreline moved across the rib, on S, by half a rib tile plus half a joint: the middle of the joint
    between the rib tiles and the fill), along closing lines the line itself; consecutive curves are trimmed where they
    cross (at the nodes). Returns the zone outline (plan, CCW) with the kind and rib of every segment, and the sides,
    each with its trimmed curve ('source') in 3D."""
    sides = patch_sides(M, f)
    pt = M['patches'][f]
    half = 0.5 * TILE_L + 0.5 * JOINT
    curves = []
    for sd in sides:
        if sd['kind'] == 'rib':
            r = M['ribs'][sd['seg']]
            nrm = np.array([r['n'][0], r['n'][1], 0.0]) * sd['sgn']
            b = r['b'] * np.sign(r['b'] @ nrm)[:, None]
            Q = r['P'] + half * b
            Q[:, 2] = surf.z(Q[:, :2], patches=[f])
            ends = pt['V'][sd['idx'][[0, -1]], :2]
            if np.linalg.norm(Q[0, :2] - ends[0]) > np.linalg.norm(Q[-1, :2] - ends[0]):
                Q = Q[::-1]
        else:
            Q = pt['V'][sd['idx']].copy()
        curves.append(_extend(Q))
    while True:                                           # trim at the crossings; a side squeezed out between its
        n = len(sides)                                    # neighbours (a short closing line at a leg's tip) drops out
        corner = []
        for i in range(n):
            A, B = curves[i], curves[(i + 1) % n]
            node = M['X'][sides[i]['b']]
            X = _cross_polylines(A, B)
            if X:
                sa, sb, p = min(X, key=lambda x: np.linalg.norm(x[2] - node))
            else:
                sa = arclen(A[:, :2])[np.argmin(np.linalg.norm(A[:, :2] - node, axis=1))]
                sb = arclen(B[:, :2])[np.argmin(np.linalg.norm(B[:, :2] - node, axis=1))]
            corner.append((sa, sb))
        gone = [i for i in range(n) if corner[i - 1][1] >= corner[i][0] - 1e-6]
        if not gone or n <= 3:
            break
        i = gone[0]
        sides.pop(i); curves.pop(i)
    pts, kinds, owner = [], [], []
    for i, sd in enumerate(sides):
        s0, s1 = corner[i - 1][1], corner[i][0]
        C = _cut_polyline(curves[i], s0, s1)
        sd['source'] = C
        sd['zone'] = True
        kd = 'zone' if sd['kind'] == 'rib' else 'support'
        for p in C[:-1, :2]:
            if pts and np.linalg.norm(p - pts[-1]) < 1e-9:
                continue
            pts.append(p); kinds.append(kd); owner.append(sd['seg'])
    P = np.array(pts)
    assert dg.area(P) > 0, f'patch {f}: zone outline is not counter-clockwise'
    return P, kinds, owner, sides


def rib_network(M, surf):
    """The curve network that divides the shell into rib bands and fill zones: every patch's zone outline in 3D on S."""
    out = {}
    for f in sorted(M['patches']):
        P, kinds, owner, sides = rib_zone(M, f, surf)
        out[f] = [sd['source'] for sd in sides]
    return out


USE_SCHEME = True        # heights from the NURBS shell S of scheme.py, fill zones = its patch surfaces (bounded by the rib edges)
NET_H = 0.015            # edge length of the mesh on which the rib band borders are offset (geodesic distance)
RIB_BAND = 0.5 * TILE_L + 0.5 * JOINT   # geodesic distance from a rib centreline to its band border (middle of the joint)


def geodesic_network(M, strips, surf, h=NET_H, log=print):
    """The rib network offset on the surface: a CGAL mesh of S (Mesh_2 in plan, isotropic remeshing in 3D, the openings
    as holes), its vertices next to the rib centrelines moved onto them, and the geodesic distance from all rib
    centrelines (heat method on the intrinsic Delaunay triangulation, as CGAL Heat_method_3). The band borders are the
    level set d = RIB_BAND: the true offset of the rib curves on the surface, trimmed at the nodes by construction."""
    if M.get('net') is not None:                          # the 3-point scheme: its own outline (parabola edges)
        loops = scheme_outline(M)
    else:
        outl = [patch_outline(M, f, strips)[:3] for f in sorted(M['patches'])]
        loops = union_outline(outl)
    dense = [resample_loop(*L, surf, h) for L in loops]
    curves = [r['P'][:, :2] for r in M['ribs']]
    V2, T = mesh_region(dense[0][0], [L[0] for L in dense[1:]], curves, h)
    VS, T = remesh3d(np.column_stack([V2, surf.z(V2)]), T, h)
    rays = []
    for r in M['ribs']:
        C = r['A'] + r['u'][0] * r['d']
        rays.append((C - 0.3 * h * r['d'], r['d'], r['u'][-1] - r['u'][0] + 0.6 * h))
    VS = snap_to_rays(VS, T, rays, h, surf)
    src = np.unique(np.concatenate([on_polyline(VS[:, :2], np.array([C, C + L * u]), tol=1e-6) for C, u, L in rays]))
    d, _ = geodesic.heat_idt_far(VS, T, src)
    if log:
        log(f'rib network: {len(VS)} vertices, {len(src)} on the rib centrelines; band border at geodesic distance {RIB_BAND * 1000:.0f} mm')
    return dict(V=VS, T=T, d=d, src=src, loops=loops)


def clip_levelset(V, T, d, c):
    """The part of the triangle mesh (V, T) where the piecewise linear field d >= c, cut exactly along d = c (marching
    triangles; new vertices on the cut edges). Returns V, T, d and a flag per vertex: on the cut."""
    V = list(V); d = list(d); on = [False] * len(V)
    cache = {}

    def cut(i, j):
        key = (min(i, j), max(i, j))
        if key not in cache:
            lam = (c - d[key[0]]) / (d[key[1]] - d[key[0]])
            V.append((1 - lam) * np.asarray(V[key[0]]) + lam * np.asarray(V[key[1]])); d.append(c); on.append(True)
            cache[key] = len(V) - 1
        return cache[key]
    out = []
    for tv in T:
        ins = [d[v] >= c for v in tv]
        k = sum(ins)
        if k == 3:
            out.append(list(tv)); continue
        if k == 0:
            continue
        r = ins.index(True) if k == 1 else ins.index(False)
        a, b, e = tv[r], tv[(r + 1) % 3], tv[(r + 2) % 3]
        p, q = cut(a, b), cut(a, e)
        if k == 1:
            out.append([a, p, q])
        else:
            out.append([p, b, e]); out.append([p, e, q])
    V = np.array(V); d = np.array(d); on = np.array(on)
    used = np.unique(np.array(out))
    remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    return V[used], remap[np.array(out)], d[used], on[used]


def boundary_loop_indices(T):
    """Boundary loops of a triangle mesh as vertex index lists, each following its triangles' orientation."""
    E = {}
    for tv in T:
        for a, b in ((tv[0], tv[1]), (tv[1], tv[2]), (tv[2], tv[0])):
            E[(a, b)] = True
    nxt = {a: b for (a, b) in E if (b, a) not in E}
    loops, seen = [], set()
    for a0 in list(nxt):
        if a0 in seen:
            continue
        L, a = [], a0
        while a not in seen:
            seen.add(a); L.append(a); a = nxt[a]
        loops.append(L)
    return loops


def network_zone(M, f, surf, net, h=None):
    """The fill zone of patch f cut out of the network mesh along the geodesic band borders. Returns the zone mesh on S
    (remeshed, its outline kept), its outline loop (plan, CCW) with the kind ('zone' on a band border, rib k; 'support'
    on the shell outline) of every segment, the outline in 3D, and its sides (runs of one kind and rib)."""
    h = h or H_MESH
    V, T, d = net['V'], net['T'], net['d']
    poly = M['patches'][f]['V'][:M['patches'][f]['nb'], :2]
    cen = V[T].mean(1)[:, :2]
    sub = T[Path(poly).contains_points(cen)]
    used = np.unique(sub); remap = -np.ones(len(V), int); remap[used] = np.arange(len(used))
    Vz, Tz, dz, on = clip_levelset(V[used], remap[sub], d[used], RIB_BAND)
    Vz[:, 2] = surf.z(Vz[:, :2], patches=[f])
    loops = boundary_loop_indices(Tz)
    L = max(loops, key=len)
    P = Vz[L]
    if dg.area(P[:, :2]) < 0:
        L = L[::-1]; P = P[::-1]
    ribs = M['ribs']
    def nearest_rib(q):
        best, kb = np.inf, None
        for k, r in enumerate(ribs):
            u = np.clip((q - r['A']) @ r['d'], r['u'][0], r['u'][-1])
            dd = np.linalg.norm(q - (r['A'] + u * r['d']))
            if dd < best:
                best, kb = dd, k
        return kb
    kinds, owner = [], []
    n = len(L)
    for i in range(n):
        a, b = L[i], L[(i + 1) % n]
        if on[a] and on[b]:
            kinds.append('zone'); owner.append(nearest_rib(0.5 * (Vz[a, :2] + Vz[b, :2])))
        else:
            kinds.append('support'); owner.append(None)
    sides, cur = [], None
    for i in range(n):
        key = (kinds[i], owner[i])
        if cur is None or key != cur['key']:
            cur = dict(key=key, idx=[i]); sides.append(cur)
        else:
            cur['idx'].append(i)
    if len(sides) > 1 and sides[0]['key'] == sides[-1]['key']:
        sides[0]['idx'] = sides[-1]['idx'] + sides[0]['idx']; sides.pop()
    for sd in sides:
        ii = sd['idx'] + [(sd['idx'][-1] + 1) % n]
        sd['source'] = P[ii]
        sd['kind'] = 'rib' if sd['key'][0] == 'zone' else 'closing'
        sd['seg'] = sd['key'][1]
        sd['length'] = float(arclen(P[ii])[-1])
        sd['z'] = float(P[ii, 2].mean())
        sd['zone'] = True
    VS, TS = remesh3d(Vz, Tz, h)
    return dict(V=VS, T=TS, P=P[:, :2], P3=P, kinds=kinds, owner=owner, sides=sides)


def scheme_zone(M, f, surf, h=None):
    """The fill zone of patch f: the scheme's patch (its outline: the inner rib edges, geodesic offsets of the ribs on S,
    and the support lines), meshed with CGAL in plan and remeshed on S. Same result as network_zone."""
    h = h or H_MESH
    S = M['S']
    P, kinds, owner, sides = [], [], [], []
    for kind, k, Q in M['scheme_pieces'][f]:
        s3 = arclen(S.point(Q)); n = max(1, int(np.ceil(s3[-1] / h)))
        R = np.column_stack([np.interp(np.linspace(0, s3[-1], n + 1), s3, Q[:, c]) for c in range(2)])
        P += list(R[:-1]); kinds += ['zone' if kind == 'rib' else 'support'] * n; owner += [k] * n
        Q3 = S.point(Q)
        sides.append(dict(source=Q3, kind='rib' if kind == 'rib' else 'closing', seg=k, length=float(s3[-1]),
                          z=float(Q3[:, 2].mean()), zone=True))
    P = np.array(P)
    V2, T = mesh_region(P, [], [], h)
    VS, T = remesh3d(S.point(V2), T, h)
    return dict(V=VS, T=T, P=P, P3=S.point(P), kinds=kinds, owner=owner, sides=sides)


def zone_source(sides, force=None, f=None):
    """The fill courses start at the lowest long side of the zone (a short side, a leg's tip, would fan them), or at
    side `force` (an index into sides)."""
    lmax = max(sd['length'] for sd in sides)
    cand = [sd for sd in sides if sd['length'] >= max(0.15, 0.5 * lmax)]
    sd = min(cand, key=lambda sd: sd['z']) if force is None else sides[force]
    if force is None and PATCH_COURSES == 'short':     # petras 2026-12-01: "tiling must always go along the shortest
        if f in FILL_DIRECTION:                         # edge, along the two long edges", the directions as petras
            a = np.radians(FILL_DIRECTION[f])           # drew them on the plan (one line per patch)
            u = np.array([np.cos(a), np.sin(a)])
        else:                                           # else: along the shorter pair of opposite sides (their mean)
            ch = [unit(np.r_[sd['source'][-1, :2] - sd['source'][0, :2], 0.0])[:2] for sd in sides]
            n = len(sides)
            i = min(range((n + 1) // 2), key=lambda i: sides[i]['length'] + sides[(i + n // 2) % n]['length'])
            a, b = ch[i], ch[(i + n // 2) % n]
            u = unit(np.r_[a + (b if a @ b > 0 else -b), 0.0])[:2]
        def par(sd):
            c = sd['source'][-1, :2] - sd['source'][0, :2]
            return abs(c @ u) / max(np.linalg.norm(c), 1e-12)
        sd = max(sides, key=par)                        # the first course on the side most nearly along them
        how = f"across the long sides from {'rib ' + str(sd['seg']) if sd['kind'] == 'rib' else 'the support'} (course direction {np.degrees(np.arctan2(u[1], u[0])):.0f} deg)"
        return [sd['source'][:, :2]], (FILL_SETBACK if sd['kind'] == 'rib' else 0.0), how, np.array([-u[1], u[0]])
    o0 = (FILL_SETBACK if FILL_SIMPLE else 0.5 * JOINT) if sd['kind'] == 'rib' else 0.0
    how = f"from the lowest side up ({'rib band of rib ' + str(sd['seg']) if sd['kind'] == 'rib' else 'support'}, mean height {sd['z']:.2f} m)"
    return [sd['source'][:, :2]], o0, how


def patch_region(M, f, strips, surf, h=None, layer=None, top=None, net=None, force=None):
    """Layer-2 region of patch f: the patch with its free half strips, meshed with CGAL in plan and lifted onto S."""
    h = h or H_MESH
    layer = layer or FILL_LAYER
    use = {} if BORDER_ALONG else strips
    if net is not None or M.get('scheme_pieces') is not None:   # the fill zone: the scheme's patch, or cut along the band borders
        z = scheme_zone(M, f, surf, h) if net is None else network_zone(M, f, surf, net, h)
        srcs, o0, how, *n2 = zone_source(z['sides'], force, f)
        src = np.unique(np.concatenate([on_polyline(z['V'][:, :2], q) for q in srcs]))
        R = Region(f'F{f}', layer, z['V'], z['T'], src, o0, how)
        R.n2 = n2[0] if n2 else None
        R.sides, R.loops, R.zone3d = z['sides'], [(z['P'], z['kinds'], z['owner'])], z['P3']
        R.set_boundary(M, surf, R.loops)
        return R
    if FILL_LAYER == 1 or RIB_ALONG == 'all':           # the fill zone between the rib bands (the curve network)
        P0, kinds0, owner0, sides = rib_zone(M, f, surf)
    else:
        P0, kinds0, owner0, sides = patch_outline(M, f, use)
    P, kinds, owner = resample_loop(P0, kinds0, owner0, surf, h, patches=[f])
    curves = [M['ribs'][sd['seg']]['P'][:, :2] for sd in sides if sd['kind'] == 'rib' and sd['free'] and sd['seg'] in use]
    V2, T = mesh_region(P, [], curves, h)
    VS, T = remesh3d(np.column_stack([V2, surf.z(V2, patches=[f])]), T, h)
    if PATCH_COURSES == 'low':
        srcs, o0, how = low_source(M, f, sides, top)
    elif PATCH_COURSES == 'cross' and top is not None:
        srcs, o0, how = cross_source(M, f, sides, top)
    else:
        srcs, o0, how = course_source(M, f, sides)
    src = np.unique(np.concatenate([on_polyline(VS[:, :2], s) for s in srcs]))
    R = Region(f'F{f}', layer, VS, T, src, o0, how)
    R.sides, R.loops = sides, [(P0, kinds0, owner0)]
    if FILL_LAYER == 1 or RIB_ALONG == 'all':           # the zone outline is already the rib band border
        R.free_ribs = set()
    elif BORDER_ALONG:                                    # ... or of the border ribs' along tiles
        R.free_ribs = {sd['seg'] for sd in sides if sd['kind'] == 'rib' and sd['free']}
    R.set_boundary(M, surf, R.loops)
    return R


def membrane_fill(V2, T, Z, holes):
    """Heights over the openings: a harmonic membrane (graph Laplacian) spanning each opening, held by the shell around it."""
    import scipy.sparse as sp, scipy.sparse.linalg as spla
    inside = np.zeros(len(V2), bool)
    for P in holes:
        inside |= Path(np.vstack([P, P[:1]]), closed=True).contains_points(V2, radius=-1e-4)
    if not inside.any():
        return Z
    E = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    E = np.unique(np.sort(E, axis=1), axis=0)
    n = len(V2)
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    L = sp.diags(np.asarray(A.sum(1)).ravel()) - A
    i, b = np.where(inside)[0], np.where(~inside)[0]
    Z = Z.copy()
    Z[i] = spla.spsolve(L[i][:, i].tocsc(), -L[i][:, b] @ Z[b])
    return Z


def top_on_border_ribs(R, M, strips, ramp=0.30):
    """With the fills in the rib layer, the shell is two layers thick (ribs or fills, then the top) except on the border
    ribs, which carry the along rows in between. So the top layer lies one layer lower over the fills and inner ribs and
    rises over the border ribs, on a ramp of `ramp` m from the edge of the along rows."""
    X = R.S[:, :2]
    dist = np.full(len(X), np.inf)
    for k in strips:
        r = M['ribs'][k]
        u = np.clip((X - r['A']) @ r['d'], r['u'][0], r['u'][-1])
        dist = np.minimum(dist, np.linalg.norm(X - (r['A'] + np.outer(u, r['d'])), axis=1))
    band = 0.5 * TILE_L + JOINT
    phi = np.clip(1.0 - (dist - band) / ramp, 0.0, 1.0)
    phi = phi * phi * (3 - 2 * phi)                      # smooth step
    off = OFFSET[2] + (OFFSET[3] - OFFSET[2]) * phi
    NS = vertex_normals(R.S, R.T)
    R.V = R.S + off[:, None] * NS
    R.N = vertex_normals(R.V, R.T)
    R.offset = off


def shell_region(M, strips, surf, h=None, layer=3):
    """Layer-3 region: the whole shell (all patches and free half strips) as one CGAL mesh with the two openings as
    holes and all rib centrelines as constraints; source: the springing line at the wall."""
    h = h or H_MESH_TOP
    if M.get('net') is not None:                          # the 3-point scheme: its own outline (parabola edges)
        loops = scheme_outline(M)
    else:
        outl = [patch_outline(M, f, strips)[:3] for f in sorted(M['patches'])]
        loops = union_outline(outl)
    dense = [resample_loop(*L, surf, h) for L in loops]
    curves = [r['P'][:, :2] for r in M['ribs']]
    holes = [L[0] for L in dense[1:]]
    fill = FILL_OPENINGS and TOP_SOURCE != 'edges'
    V2, T = mesh_region(dense[0][0], [] if fill else holes, curves, h)
    if M.get('net') is not None:                          # heights from the network itself (the node faces too)
        NSz = net_surface(M)
        surf = type('NetZ', (), {'z': staticmethod(lambda xy: NSz.point(np.asarray(xy)[:, :2])[:, 2])})()
    Z = surf.z(V2)
    if fill:                                              # the courses run on over the openings as if they were closed:
        Z = membrane_fill(V2, T, Z, holes)               # a membrane spans each opening, the tiles there are cut away
    VS, T = remesh3d(np.column_stack([V2, Z]), T, h)
    V2 = VS[:, :2]
    lines, chains = [], []
    for P, kinds, owner in loops:
        n = len(P)
        free = [kd in ('edge', 'end', 'mseam') for kd in kinds]
        if TOP_SOURCE == 'edges' and any(free) and not all(free):
            start = next(i for i in range(n) if free[i] and not free[i - 1])
            cur = []
            for j in range(n):
                i = (start + j) % n
                if free[i]:
                    cur.append(np.array([P[i], P[(i + 1) % n]]))
                elif cur:
                    chains.append(cur); cur = []
            if cur:
                chains.append(cur)
        elif TOP_SOURCE == 'edges' and all(free):
            chains.append([np.array([P[i], P[(i + 1) % n]]) for i in range(n)])
        for i, kd in enumerate(kinds):
            p, q = P[i], P[(i + 1) % n]
            on_wall = kd == 'support' and abs(p[0] - dg.WALL_X) < WALL_TOL and abs(q[0] - dg.WALL_X) < WALL_TOL
            if (TOP_SOURCE in ('wall', 'cross') and on_wall) or (TOP_SOURCE == 'outline' and kd in ('edge', 'end', 'support')):
                lines.append(np.array([p, q]))
    meta = None
    if TOP_SOURCE == 'edges':
        edges, ends, corners = split_reflex(chains)
        rays = [(C, u, ray_length(C, u, loops)) for (e, C, u) in ends]
        VS = snap_to_rays(VS, T, [(C, u, L) for C, u, L in rays], h, surf)
        V2 = VS[:, :2]
        groups, ext_groups = [], []
        for e, pts in enumerate(edges):
            g = [on_polyline(V2, pts)]
            groups.append(g[0])
            for (ee, C, u), (_, _, L) in zip(ends, rays):
                if ee == e and L > 0:
                    g.append(on_polyline(V2, np.array([C, C + L * u]), tol=1e-6))
            ext_groups.append(np.unique(np.concatenate(g)) if len(g) > 1 else None)
        src = np.unique(np.concatenate(groups))
        meta = dict(edges=edges, ext_groups=ext_groups, ends=[(e, C, u, L) for (e, C, u), (_, _, L) in zip(ends, rays)], corners=corners)
    elif TOP_SOURCE == 'cross':                           # petras: turned 90 deg, the courses run away from the wall
        groups = None
        wall = np.vstack([L_ for L_ in lines]) if lines else np.array([[dg.WALL_X, -3.3]])
        yc = float(0.5 * (wall[:, 1].min() + wall[:, 1].max()))
        VS, T, src = split_on_line(VS, T, yc, surf, snap=0.35 * h)
        V2 = VS[:, :2]
        meta = dict(cross_y=yc)
    else:
        groups = None
        src = np.unique(np.concatenate([on_polyline(V2, s) for s in lines]))
    how = {'cross': 'square to the wall: courses run from the wall to the far end, both sides of the line through the middle of the wall',
           'wall': 'parallel to the wall springing', 'outline': 'parallel to the shell edges, the openings and the springings',
           'edges': f'along the free edges ({len(groups) if groups else 0} edges, mitred at the opening corners, seams where they meet)'}[TOP_SOURCE]
    R = Region('top', layer, VS, T, src, JOINT if TOP_SOURCE == 'wall' else 0.0, how)
    R.cross_y = meta['cross_y'] if TOP_SOURCE == 'cross' else None
    R.groups, R.edge_meta = groups, meta
    R.hole_paths = [Path(np.vstack([P, P[:1]]), closed=True) for P in holes] if fill else []
    if FILL_LAYER == 1 and BORDER_ALONG:
        top_on_border_ribs(R, M, strips)
    R.loops = loops
    R.set_boundary(M, surf, loops)
    return R


# ============================================================================================== fields
def split_reflex(chains):
    """Split the free-edge chains (lists of plan segments, the shell on their left) at the corners where they turn away
    from the shell (to the right) by more than REFLEX_DEG. Returns the edges (plan polylines), the corner ends
    [(edge, corner point, direction pointing past the corner along the edge)] and the corners [(edge before, edge after,
    corner point, direction of the edge before, direction of the edge after)]."""
    edges, ends, corners = [], [], []
    for ch in chains:
        pts = [ch[0][0]] + [sg[1] for sg in ch]
        closed = np.linalg.norm(pts[0] - pts[-1]) < 1e-9
        if closed:
            pts = pts[:-1]
        n = len(pts)
        P = np.array(pts)
        def turn(i):                                   # signed turn at vertex i (right turn < 0), degrees
            a, b = P[i] - P[i - 1], P[(i + 1) % n] - P[i]
            return np.degrees(np.arctan2(dg.cross2(a, b), a @ b))
        cand = range(n) if closed else range(1, n - 1)
        cuts = [i for i in cand if turn(i) < -REFLEX_DEG]
        def seg_len(a, b):                             # length of the polyline from vertex a to vertex b (along the chain)
            idx = [(a + j) % n for j in range(((b - a) % n if closed else b - a) + 1)]
            return arclen(P[idx])[-1], idx
        changed = True
        while changed and cuts:                        # merge sides shorter than EDGE_MIN: drop the gentler of their corners
            changed = False
            bounds = cuts if closed else [0] + cuts + [n - 1]
            m = len(cuts) if closed else len(bounds) - 1
            for j in range(m):
                a, b = bounds[j], bounds[(j + 1) % len(bounds)]
                if closed and len(cuts) == 1:
                    break
                if seg_len(a, b)[0] < EDGE_MIN:
                    opts = [c for c in (a, b) if c in cuts]
                    if opts:
                        cuts.remove(max(opts, key=lambda c: turn(c)))
                        changed = True
                        break
        if not cuts:
            edges.append(np.vstack([P, P[:1]]) if closed else P)
            continue
        bounds = cuts + [cuts[0]] if closed else [0] + cuts + [n - 1]
        first = len(edges)
        for j in range(len(bounds) - 1):
            a, b = bounds[j], bounds[j + 1]
            idx = [(a + i) % n for i in range(((b - a) % n or n) + 1)] if closed else list(range(a, b + 1))
            edges.append(P[idx])
        k = len(edges) - first
        for j in range(k):
            e = first + j
            E = edges[e]
            if closed or j > 0:                        # starts at a cut corner
                ends.append((e, E[0], unit(np.append(E[0] - E[1], 0.0))[:2]))
            if closed or j < k - 1:                    # ends at a cut corner
                ends.append((e, E[-1], unit(np.append(E[-1] - E[-2], 0.0))[:2]))
                nxt = first + (j + 1) % k
                corners.append((e, nxt, E[-1].copy(), unit(np.append(E[-1] - E[-2], 0.0))[:2],
                                unit(np.append(edges[nxt][1] - edges[nxt][0], 0.0))[:2]))
    return edges, ends, corners


def ray_length(C, u, loops):
    """How far the plan ray C + s u runs inside the shell (to the first outline segment it meets), at most EXT_LEN."""
    best = EXT_LEN
    for P, kinds, owner in loops:
        A, B = P, np.roll(P, -1, axis=0)
        for a, b in zip(A, B):
            if min(np.linalg.norm(a - C), np.linalg.norm(b - C)) < 1e-7:
                continue
            M2 = np.column_stack([u, a - b])
            det = np.linalg.det(M2)
            if abs(det) < 1e-12:
                continue
            s_, t_ = np.linalg.solve(M2, a - C)
            if s_ > 1e-6 and -1e-9 <= t_ <= 1 + 1e-9:
                best = min(best, s_)
    return max(best - 0.5 * JOINT, 0.0)


def split_on_line(VS, T, yc, surf, tol=1e-9, snap=0.0):
    """Insert the plan line y = yc into the triangle mesh exactly: vertices closer than `snap` are first moved onto it
    (no slivers along the line), then every edge it still crosses is split there (height on S), every crossed triangle
    re-triangulated. Returns the mesh and the vertices on the line (the course source)."""
    VS = VS.copy()
    if snap > 0:
        near = np.abs(VS[:, 1] - yc) < snap
        VS[near, 1] = yc
        VS[near, 2] = surf.z(VS[near, :2])
    V = [p for p in VS]
    side = np.sign(VS[:, 1] - yc); side[np.abs(VS[:, 1] - yc) < tol] = 0
    newv = {}

    def cut(i, j):
        key = (min(i, j), max(i, j))
        if key not in newv:
            a, b = VS[key[0]], VS[key[1]]
            t = (yc - a[1]) / (b[1] - a[1])
            p = a + t * (b - a)
            p[2] = surf.z(p[None, :2])[0]
            newv[key] = len(V); V.append(p)
        return newv[key]
    out = []
    for tri in T:
        sd = side[tri]
        cross = [(k, (k + 1) % 3) for k in range(3) if sd[k] * sd[(k + 1) % 3] < 0]
        if not cross:
            out.append(tri); continue
        if len(cross) == 2:                       # vertex `a` alone on its side
            k = ({0, 1, 2} - {cross[0][0], cross[0][1]} ^ {cross[1][0], cross[1][1]}).pop() if False else None
            shared = set(cross[0]) & set(cross[1])
            ka = shared.pop()
            a, b, c = tri[ka], tri[(ka + 1) % 3], tri[(ka + 2) % 3]
            pab, pac = cut(a, b), cut(a, c)
            out += [[a, pab, pac], [pab, b, c], [pab, c, pac]]
        else:                                     # one vertex on the line, the opposite edge crossed
            k0, k1 = cross[0]
            ka = ({0, 1, 2} - {k0, k1}).pop()
            a, b, c = tri[ka], tri[(ka + 1) % 3], tri[(ka + 2) % 3]
            p = cut(b, c)
            out += [[a, b, p], [a, p, c]]
    V = np.array(V); T2 = np.array(out, np.int64)
    src = np.r_[np.where(side == 0)[0], np.array(sorted(newv.values()), int)]
    return V, T2, np.unique(src).astype(int)


def snap_to_rays(VS, T, rays, h, surf):
    """Move the mesh vertices next to each corner ray onto it (plan), so the ray is a clean source line; boundary vertices
    stay, and a move that would fold a triangle is undone."""
    V = VS.copy()
    E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    Eu, cnt = np.unique(E, axis=0, return_counts=True)
    bnd = np.zeros(len(V), bool); bnd[Eu[cnt == 1].ravel()] = True
    moved = {}
    for C, u, L in rays:
        if L <= 0:
            continue
        D = V[:, :2] - C
        s_ = D @ u
        off = D @ np.array([-u[1], u[0]])
        near = np.where((s_ > 0.25 * h) & (s_ < L) & (np.abs(off) < 0.45 * h) & ~bnd)[0]
        for i in near:
            if i in moved:
                continue
            moved[i] = V[i, :2].copy()
            V[i, :2] = C + s_[i] * u
    if moved:
        idx = np.array(list(moved))
        V[idx, 2] = surf.z(V[idx, :2])
    for _ in range(5):
        a = dg.cross2(V[T[:, 1], :2] - V[T[:, 0], :2], V[T[:, 2], :2] - V[T[:, 0], :2])
        a0 = dg.cross2(VS[T[:, 1], :2] - VS[T[:, 0], :2], VS[T[:, 2], :2] - VS[T[:, 0], :2])
        bad = np.where((np.sign(a) != np.sign(a0)) | (np.abs(a) < 1e-3 * np.abs(a0)))[0]
        if not len(bad):
            break
        for i in np.unique(T[bad]):
            if i in moved:
                V[i] = VS[i]
                moved.pop(i)
    return V


def edge_ownership(R, D, E):
    """Which edge's courses cover each vertex. D[e]: distance from edge e; E[e]: distance from edge e carried straight on
    past its corner ends (None without such ends). Every vertex goes to the nearest edge (D), except in the wedge past a
    corner, between the two edges carried on: there the edges compete with E, and the one with the LARGER distance takes
    the vertex. So the courses of both edges run straight on to the corner's mitre line (the bisector), as in the straight
    skeleton, instead of fanning around the corner point. Returns the course field of every edge (D, with E in its
    wedges) and the owner of every vertex."""
    X = R.S[:, :2]
    F = D.copy()
    meta = R.edge_meta
    R.wedges = []
    for A, B, C, tA, tB in meta['corners']:
        if E[A] is None or E[B] is None:
            continue
        r = X - C
        L = max([L for e, CC, u, L in meta['ends'] if e in (A, B) and np.linalg.norm(CC - C) < 1e-9] + [0.0])
        w = (r @ tA >= 0) & (r @ tB <= 0) & (np.linalg.norm(r, axis=1) < L + 0.3)
        F[A, w], F[B, w] = E[A][w], E[B][w]
        R.wedges.append((A, B, w))
    cand = F.copy()
    for A, B, w in R.wedges:
        a_wins = F[A] >= F[B]
        cand[B, w & a_wins] = np.inf
        cand[A, w & ~a_wins] = np.inf
    return F, cand.argmin(0)


def parallel_field(R, iters=3, n2=None, V=None, T=None, N=None, src=None):
    """petras 2026-12-01: a fill's course field as plain parallels of its lowest side (as laid: course on course, each
    straight from rib to rib), not the geodesic distance from it (which wraps round the side's ends in arcs, so the
    courses fan and converge where the zone runs past the side). Each mesh edge asks for d_j - d_i = e . u, u the
    direction square to the side's chord (in plan, lifted onto the surface); least squares with d = 0 on the side; then
    a few rounds towards unit spacing on the surface (the unit gradient direction, smoothed over SECTION_SMOOTH)."""
    if V is None:
        V, T, N, src = R.V, R.T, R.N, R.src
    E = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    m, n = len(E), len(V)
    A = sp.coo_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[E[:, 0], E[:, 1]])), shape=(m, n)).tocsr()
    src = np.atleast_1d(np.asarray(src))
    P = sp.coo_matrix((np.full(len(src), 1e3), (np.arange(len(src)), src)), shape=(len(src), n)).tocsr()
    solve = spla.factorized((A.T @ A + P.T @ P).tocsc())
    if n2 is None:
        Q = V[src, :2]
        c = np.linalg.svd(Q - Q.mean(0))[2][0]
        n2 = np.array([-c[1], c[0]])
        n2 = n2 if (V[:, :2].mean(0) - Q.mean(0)) @ n2 > 0 else -n2
    u = np.column_stack([np.tile(n2, (n, 1)), -(N[:, :2] @ n2) / np.maximum(N[:, 2], 0.15)])   # lifted onto the
    u = unit(u - np.einsum('ij,ij->i', u, N)[:, None] * N)                                        # tangent plane
    e3 = V[E[:, 1]] - V[E[:, 0]]
    w = 1.0 / np.maximum(np.einsum('ij,ij->i', e3, e3), 1e-10)
    W = sp.coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
    smooth = spla.factorized((sp.identity(n) + SECTION_SMOOTH ** 2 * (sp.diags(np.asarray(W.sum(1)).ravel()) - W)).tocsc())
    for it in range(iters + 1):
        d = solve(A.T @ np.einsum('ij,ij->i', e3, unit(u[E[:, 0]] + u[E[:, 1]])))
        if it == iters:
            break
        g = tri_grad(V, T, d)
        gv = np.zeros((n, 3))
        for i in range(3):
            np.add.at(gv, T[:, i], g)
        u = np.column_stack([smooth(gv[:, c]) for c in range(3)])
        u = unit(u - np.einsum('ij,ij->i', u, N)[:, None] * N)
    return d


def stripe_field(V, T, N, X, nu, iters=60):
    """Stripe pattern (Knoeppel, Crane, Pinkall, Schroeder 2015, "Stripe patterns on surfaces"), for a vector field X
    (no line-field sign flips): the complex vertex field psi whose phase advances by omega_ij = nu <X, e_ij> along every
    edge, as nearly as a field of unit length can: the smallest eigenvector of sum_ij w_ij |psi_j - exp(i omega_ij)
    psi_i|^2 against the vertex areas (cotan weights, inverse iteration). Where constant spacing is impossible (a
    concentrated curvature, a field turning round a point) psi has isolated zeros: a stripe ends there (a fork),
    instead of the spacing being spread out of true. Returns psi and the edges with their omega."""
    E = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    n = len(V)
    W = np.zeros(len(E))
    key = {(int(a), int(b)): i for i, (a, b) in enumerate(E)}
    area = np.zeros(n)
    for k in range(3):
        i, j, o = T[:, k], T[:, (k + 1) % 3], T[:, (k + 2) % 3]
        u, v = V[i] - V[o], V[j] - V[o]
        c = np.einsum('ij,ij->i', u, v) / np.maximum(np.linalg.norm(np.cross(u, v), axis=1), 1e-14)
        lo, hi = np.minimum(i, j), np.maximum(i, j)
        idx = np.array([key[(int(a), int(b))] for a, b in zip(lo, hi)])
        np.add.at(W, idx, 0.5 * c)
    for k in range(3):
        a = np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1) / 6
        np.add.at(area, T[:, k], a)
    W = np.maximum(W, 1e-3)
    i, j = E[:, 0], E[:, 1]
    om = nu * np.einsum('ij,ij->i', 0.5 * (X[i] + X[j]), V[j] - V[i])
    rows = np.r_[i, j, j, i]
    cols = np.r_[i, j, i, j]
    vals = np.r_[W, W, -W * np.exp(1j * om), -W * np.exp(-1j * om)]
    A = sp.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsc()
    B = sp.diags(area).tocsc()
    solve = spla.factorized((A + 1e-8 * B).tocsc())
    rng = np.random.default_rng(0)
    psi = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    for _ in range(iters):
        psi = solve(B @ psi)
        psi /= np.sqrt(np.real(np.conj(psi) @ (B @ psi)))
    return psi, E, om


def stripe_lines(V, T, N, psi, E, om, level):
    """The lines of phase = level (mod 2 pi) of a stripe field: per edge the phase runs linearly from arg psi_i by its
    jump d_ij = omega_ij + wrap(arg psi_j - arg psi_i - omega_ij); every crossing of level on an edge is a node, each
    triangle joins its crossings in pairs (a triangle whose jumps do not close, round a zero of psi, is left out: the
    stripe ends there). The pieces are chained through their shared edge crossings. Returns [(P, N)]."""
    wrap = lambda x: (x + np.pi) % (2 * np.pi) - np.pi
    ph = np.angle(psi)
    i, j = E[:, 0], E[:, 1]
    dj = om + wrap(ph[j] - ph[i] - om)
    eid = {(int(a), int(b)): k for k, (a, b) in enumerate(E)}
    def crossings(e):
        a0, d = ph[E[e, 0]] - level, dj[e]
        lo, hi = min(a0, a0 + d), max(a0, a0 + d)
        ms = np.arange(np.ceil(lo / (2 * np.pi)), np.floor(hi / (2 * np.pi)) + 1)
        return [(int(m), (2 * np.pi * m - a0) / d) for m in ms if abs(d) > 1e-12]
    cache = {}
    def node(e, m, t):
        if (e, m) not in cache:
            p = V[E[e, 0]] + t * (V[E[e, 1]] - V[E[e, 0]])
            nn = N[E[e, 0]] + t * (N[E[e, 1]] - N[E[e, 0]])
            cache[(e, m)] = (p, nn)
        return (e, m)
    adj = {}
    for tri in T:
        es, sg = [], []
        for k in range(3):
            a, b = int(tri[k]), int(tri[(k + 1) % 3])
            e = eid[(min(a, b), max(a, b))]
            es.append(e); sg.append(1.0 if a < b else -1.0)
        if abs(sum(s * dj[e] for e, s in zip(es, sg))) > np.pi:
            continue                                  # a zero of psi inside: no stripe through it
        a0 = ph[int(tri[0])] - level                  # crossings in the triangle's own unwrapped phase
        for e in es:
            for m, t in crossings(e):
                node(e, m, t)
        # pair the crossings of equal level: in the triangle the phase is linear, so each level crosses two edges;
        # the levels are matched through the unwrapped phase at the crossing (start vertex + path along the edges)
        ph_tri = [a0, a0 + sg[0] * dj[es[0]], a0 + sg[0] * dj[es[0]] + sg[1] * dj[es[1]]]
        lv = {}
        for k, (e, s) in enumerate(zip(es, sg)):
            u0 = ph_tri[k]; u1 = u0 + s * dj[e]
            lo, hi = min(u0, u1), max(u0, u1)
            for q in np.arange(np.ceil(lo / (2 * np.pi)), np.floor(hi / (2 * np.pi)) + 1):
                tt = (2 * np.pi * q - u0) / (u1 - u0) if abs(u1 - u0) > 1e-12 else 0.0
                t_e = tt if s > 0 else 1 - tt          # position along the edge from its lower vertex
                ce = crossings(e)
                if not ce:
                    continue
                m = min(ce, key=lambda c: abs(c[1] - t_e))[0]
                lv.setdefault(int(q), []).append((e, m))
        for q, nodes in lv.items():
            if len(nodes) == 2 and nodes[0] != nodes[1]:
                a, b = nodes
                adj.setdefault(a, []).append(b); adj.setdefault(b, []).append(a)
    out, seen = [], set()
    for start in list(adj):
        if start in seen or len(adj[start]) == 2:
            continue
        chain = [start]; seen.add(start); cur = start
        while True:
            nxt = [q for q in adj[cur] if q not in seen]
            if not nxt:
                break
            cur = nxt[0]; chain.append(cur); seen.add(cur)
        out.append(chain)
    for start in list(adj):                            # closed loops
        if start in seen:
            continue
        chain = [start]; seen.add(start); cur = start
        while True:
            nxt = [q for q in adj[cur] if q not in seen]
            if not nxt:
                break
            cur = nxt[0]; chain.append(cur); seen.add(cur)
        out.append(chain)
    res = []
    for ch in out:
        if len(ch) < 2:
            continue
        P = np.array([cache[c][0] for c in ch]); Nn = np.array([unit(cache[c][1]) for c in ch])
        res.append((P, Nn))
    return res


def stripe_pattern(R):
    """petras 2026-12-01: the top courses as a stripe pattern on the course field: its unit gradient (the smoothed
    course direction) at the course pitch, the phase turned so that phase 0 is the course centre line of the field at
    the source line. Away from node 91 the lines are the field's offsets; there the courses keep the pitch and end at
    a few forks instead of squeezing."""
    g = tri_grad(R.V, R.T, R.d)
    gv = np.zeros((len(R.V), 3)); cnt = np.zeros(len(R.V))
    for i in range(3):
        np.add.at(gv, R.T[:, i], g); np.add.at(cnt, R.T[:, i], 1.0)
    gv = gv / np.maximum(cnt, 1)[:, None]
    gv -= np.einsum('ij,ij->i', gv, R.N)[:, None] * R.N
    lo, hi = STRIPE_GRAD                               # the mason's slack: the joint between courses may run from 5 to
    X = unit(gv) * np.clip(np.linalg.norm(gv, axis=1), lo, hi)[:, None]   # 15 mm, so the courses follow the field's
    nu = 2 * np.pi / PITCH                             # offsets as long as its spacing stays in that range; only where it
                                                       # does not (node 91) does the pattern need forks
    psi, E, om = stripe_field(R.V, R.T, R.N, X, nu)
    src = np.asarray(R.src)
    c = R.o0 + TILE_W / 2
    rot = np.angle(np.sum(np.exp(1j * nu * (R.d[src] - c)) * np.conj(psi[src]) / np.abs(psi[src])))
    R.stripes = (psi * np.exp(1j * rot), E, om)
    return R.stripes


def section_field(R):
    """Course field of the top layer as plain offsets: the arc length along the vertical sections square to the wall
    (x = const), measured from the line through the middle of the wall. Each mesh edge asks for d_j - d_i = dy (1 +
    f_y^2)^(1/2) (f_y the slope across the courses); least squares over all edges with d = 0 on the line. The level
    sets are smooth parallels: no wrapping around the openings (the mesh spans them), no kinks behind them."""
    import scipy.sparse as sp, scipy.sparse.linalg as spla
    V, T = R.V, R.T
    E = np.unique(np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    N = R.N
    fy = -N[:, 1] / np.maximum(N[:, 2], 0.15)
    sec = np.sqrt(1.0 + (0.5 * (fy[E[:, 0]] + fy[E[:, 1]])) ** 2)
    dy = V[E[:, 1], 1] - V[E[:, 0], 1]
    m, n = len(E), len(V)
    A = sp.coo_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[np.arange(m), np.arange(m)], np.r_[E[:, 0], E[:, 1]])), shape=(m, n)).tocsr()
    src = np.asarray(R.src)
    P = sp.coo_matrix((np.full(len(src), 1e3), (np.arange(len(src)), src)), shape=(len(src), n)).tocsr()
    K = (A.T @ A + P.T @ P).tocsc()
    solve = spla.factorized(K)
    d = solve(A.T @ (dy * sec))
    e3 = V[E[:, 1]] - V[E[:, 0]]
    smooth = None
    if SECTION_SMOOTH > 0:                             # implicit diffusion (I + l^2 L) u = u0, L the edge-length graph
        w = 1.0 / np.maximum(np.einsum('ij,ij->i', e3, e3), 1e-10)    # Laplacian (weights 1 / |e|^2): l is a length
        W = sp.coo_matrix((np.r_[w, w], (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n)).tocsr()
        Lap = sp.diags(np.asarray(W.sum(1)).ravel()) - W
        smooth = spla.factorized((sp.identity(n) + SECTION_SMOOTH ** 2 * Lap).tocsc())
    for _ in range(SECTION_ITERS):                     # then towards unit spacing: the target of each edge from the
        g = tri_grad(V, T, d)                          # unit gradient direction of the last field (smoothed over the
        gv = np.zeros((n, 3))                          # vertices), solved again in least squares: smooth parallels
        for i in range(3):                             # whose spacing is the pitch, no kinks (least squares spreads
            np.add.at(gv, T[:, i], g)                  # what a geodesic field would fold)
        gv -= np.einsum('ij,ij->i', gv, N)[:, None] * N
        u = unit(gv)
        if smooth is not None:                         # the course direction diffused over SECTION_SMOOTH: courses
            u = np.column_stack([smooth(u[:, c]) for c in range(3)])   # cannot kink (a fold of the offsets becomes a
            u -= np.einsum('ij,ij->i', u, N)[:, None] * N              # gentle bend, the spacing gives a few %)
            u = unit(u)
        um = unit(u[E[:, 0]] + u[E[:, 1]])
        d = solve(A.T @ np.einsum('ij,ij->i', e3, um))
    return d


class SplineSurf:
    """A bicubic B-spline height field z(x, y) (the control points at the Greville abscissae, so x(u) = u and
    y(v) = v): the same point / normal interface as the network (scheme.NetSurf)."""

    def __init__(self, ku, kv, C):
        from scipy.interpolate import NdBSpline
        self.ku, self.kv, self.C = ku, kv, C
        self.f = NdBSpline((ku, kv), C, 3)

    def z(self, xy):
        return self.f(np.asarray(xy, float).reshape(-1, 2))

    def point(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return np.column_stack([xy, self.f(xy)])

    def normal(self, xy):
        xy = np.asarray(xy, float).reshape(-1, 2)
        return unit(np.column_stack([-self.f(xy, nu=(1, 0)), -self.f(xy, nu=(0, 1)), np.ones(len(xy))]))

    def control_points(self):
        gu = np.array([self.ku[i + 1:i + 4].mean() for i in range(self.C.shape[0])])
        gv = np.array([self.kv[j + 1:j + 4].mean() for j in range(self.C.shape[1])])
        return [[(gu[i], gv[j], self.C[i, j]) for j in range(self.C.shape[1])] for i in range(self.C.shape[0])]


def _bspline_gram(kn, nb, deriv):
    """G[i, j] = integral of B_i^(deriv) B_j^(deriv) over the knot range (cubic, Gauss-Legendre on every span)."""
    from scipy.interpolate import BSpline
    xg, wg = np.polynomial.legendre.leggauss(5)
    br = np.unique(kn)
    x = (0.5 * (br[:-1] + br[1:])[:, None] + 0.5 * (br[1:] - br[:-1])[:, None] * xg).ravel()
    w = (0.5 * (br[1:] - br[:-1])[:, None] * wg).ravel()
    D = BSpline.design_matrix(np.clip(x, kn[3], kn[-4]), kn, 3).toarray()
    if deriv:
        D = np.column_stack([BSpline(kn, np.eye(nb)[i], 3).derivative(deriv)(x) for i in range(nb)])
    return sp.csr_matrix(D.T @ (w[:, None] * D))


def _bspline_design(X, ku, kv):
    from scipy.interpolate import BSpline
    Bu = BSpline.design_matrix(X[:, 0], ku, 3).tocsr(); Bv = BSpline.design_matrix(X[:, 1], kv, 3).tocsr()
    nv = Bv.shape[1]
    iu, wu = Bu.indices.reshape(-1, 4), Bu.data.reshape(-1, 4)
    iv, wv = Bv.indices.reshape(-1, 4), Bv.data.reshape(-1, 4)
    cols = (iu[:, :, None] * nv + iv[:, None, :]).reshape(-1)
    vals = (wu[:, :, None] * wv[:, None, :]).reshape(-1)
    return sp.csr_matrix((vals, (np.repeat(np.arange(len(X)), 16), cols)), shape=(len(X), Bu.shape[1] * nv))


def _box_qp(P, q, B, lo, hi, iters=4000, tol=3e-4):
    """min 1/2 x'Px + q'x subject to lo <= Bx <= hi: ADMM (the OSQP iteration), rho raised while the constraints are
    still violated."""
    n = P.shape[0]
    BtB = (B.T @ B).tocsc()
    rho, sigma = 0.1 * P.diagonal().mean() / BtB.diagonal().mean(), 1e-6
    lu = spla.splu((P + sigma * sp.eye(n) + rho * BtB).tocsc())
    x = np.zeros(n); z = np.clip(np.zeros(B.shape[0]), lo, hi); y = np.zeros(B.shape[0]); rp = np.inf
    for it in range(iters):
        if it in (300, 900, 2000) and rp > tol:
            rho *= 5.0
            lu = spla.splu((P + sigma * sp.eye(n) + rho * BtB).tocsc())
        x = lu.solve(sigma * x - q + B.T @ (rho * z - y))
        Bx = B @ x
        z = np.clip(Bx + y / rho, lo, hi)
        y += rho * (Bx - z)
        if it % 50 == 0:
            rp = np.abs(Bx - z).max()
            if rp < tol and it > 200:
                break
    return x


def fit_top_surface(R, log=print):
    """petras: the top layer on one fitted smooth surface, tiled with plain offsets. A bicubic B-spline height field
    over the plan (knots every TOP_FIT_KNOT): the smoothest (thin plate energy) that stays within the mortar band of
    the network under it, TOP_BAND[0] below to TOP_BAND[1] above along the normal (the bed takes the difference); free
    over the openings. The kinks of the network at its seams are smoothed out, the courses then run on a surface
    without creases. The region's mesh is moved onto it (heights only; the plan mesh is kept)."""
    X, z0 = R.S[:, :2], R.S[:, 2]
    nz = np.clip(np.abs(vertex_normals(R.S, R.T)[:, 2]), 0.2, 1.0)
    holes = np.zeros(len(X), bool)
    for P in R.hole_paths:
        holes |= P.contains_points(X, radius=-1e-4)
    h = TOP_FIT_KNOT
    def knots(a, b):
        n = max(1, int(np.ceil((b - a) / h)))
        return np.r_[[a] * 3, np.linspace(a, b, n + 1), [b] * 3]
    ku, kv = knots(X[:, 0].min() - 0.05, X[:, 0].max() + 0.05), knots(X[:, 1].min() - 0.05, X[:, 1].max() + 0.05)
    nu, nv = len(ku) - 4, len(kv) - 4
    Gu = [_bspline_gram(ku, nu, d) for d in (0, 1, 2)]; Gv = [_bspline_gram(kv, nv, d) for d in (0, 1, 2)]
    E = sp.kron(Gu[2], Gv[0]) + 2 * sp.kron(Gu[1], Gv[1]) + sp.kron(Gu[0], Gv[2])
    B = _bspline_design(X, ku, kv)
    w = np.where(holes, 0.0, 1.0) * nz ** 2
    E2 = np.vstack([R.T[:, [0, 1]], R.T[:, [1, 2]], R.T[:, [2, 0]]]); key = np.sort(E2, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = np.unique(E2[cnt[inv.ravel()] == 1])         # on the outline the surface is the network itself (the
    db = cKDTree(X[bnd]).query(X)[0]                   # border cuts are made on it), the band opening up inwards
    ramp = np.clip(db / TOP_EDGE_RAMP, 0.0, 1.0) if TOP_EDGE_RAMP > 0 else np.ones(len(X))
    lo = np.where(holes, -1e9, z0 - ramp * TOP_BAND[0] / nz); hi = np.where(holes, 1e9, z0 + ramp * TOP_BAND[1] / nz)
    c = _box_qp((B.T @ sp.diags(w) @ B + TOP_FIT_SMOOTH * E).tocsc(), -(B.T @ (w * z0)), B, lo, hi)
    surf = SplineSurf(ku, kv, c.reshape(nu, nv))
    z = surf.z(X)
    dn = ((z - z0) * nz)[~holes]
    R.S = np.column_stack([X, z])
    R.V = R.S + OFFSET[R.layer] * surf.normal(X)
    R.N = vertex_normals(R.V, R.T)
    R.fit_surf = surf
    R.fit_dev = dict(below_mm=float(-dn.min() * 1000), above_p50_mm=float(np.median(dn) * 1000),
                     above_p99_mm=float(np.percentile(dn, 99) * 1000), above_max_mm=float(dn.max() * 1000), cp=[nu, nv])
    log(f'  top surface: bicubic B-spline {nu} x {nv} control points, off the network {R.fit_dev["below_mm"]:.1f} mm below'
        f' to {R.fit_dev["above_max_mm"]:.1f} mm above (p50 {R.fit_dev["above_p50_mm"]:.1f}, p99 {R.fit_dev["above_p99_mm"]:.1f})')
    return surf


def tri_grad(V, T, d):
    """Gradient (3D) per triangle of a piecewise linear field."""
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    nrm = np.cross(e1, e2); A2 = np.linalg.norm(nrm, axis=1); nh = nrm / A2[:, None]
    g = np.zeros((len(T), 3))
    for i, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        e = V[T[:, b]] - V[T[:, a]]
        g += d[T[:, i]][:, None] * np.cross(nh, e) / A2[:, None]
    return g


def heat_field(R):
    """Geodesic distance on the layer mid-surface from the source vertices: the heat method on the intrinsic Delaunay
    triangulation (CGAL Heat_method_3 with Intrinsic_Delaunay; compas_cgal binds only the direct mode, which fails on the
    steep legs: obtuse triangles give negative cotan weights). Restarted where the heat underflows (the top layer is
    10 m long, the heat dies out after about 7 m on its 20 mm mesh)."""
    if getattr(R, 'groups', None):
        D = np.array([geodesic.heat_idt_far(R.V, R.T, g, log=print)[0] for g in R.groups])
        if getattr(R, 'edge_meta', None):
            E = [None if g is None else geodesic.heat_idt_far(R.V, R.T, g, log=print)[0] for g in R.edge_meta['ext_groups']]
            D, R.owner = edge_ownership(R, D, E)
        else:
            R.owner = D.argmin(0)
        R.dk = D
        d = D[R.owner, np.arange(D.shape[1])]
    elif getattr(R, 'cross_y', None) is not None and TOP_COURSES == 'sections':
        d = section_field(R)                           # petras: plain offsets, the borders just cut
        d0 = -d.min()
        d = d + d0
        R.o0 = (d0 - 0.5 * JOINT) % PITCH - PITCH      # a joint centred on the source line
    elif R.layer != 3 and FILL_SIMPLE and FILL_FIELD == 'parallel':
        n2 = getattr(R, 'n2', None)
        if n2 is not None:                             # (pointing into the zone from its first course)
            Q = R.V[np.asarray(R.src), :2]
            n2 = n2 if (R.V[:, :2].mean(0) - Q.mean(0)) @ n2 > 0 else -n2
        d = parallel_field(R, iters=FILL_ITERS, n2=n2) if n2 is not None else parallel_field(R)
    else:
        d, R.heat_stages = geodesic.heat_idt_far(R.V, R.T, R.src, log=print)
        if getattr(R, 'cross_y', None) is not None:     # signed by the side of the source line, shifted to start at 0
            d = np.where(R.S[:, 1] >= R.cross_y, d, -d)
            d0 = -d.min()
            d = d + d0
            R.o0 = (d0 - 0.5 * JOINT) % PITCH - PITCH  # a joint centred on the source line
    R.d = d
    return d


def grad_norm(V, T, d):
    """|grad d| per triangle of a piecewise linear field."""
    e1, e2 = V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]
    nrm = np.cross(e1, e2); A2 = np.linalg.norm(nrm, axis=1); nh = nrm / A2[:, None]
    g = np.zeros((len(T), 3))
    for i, (a, b) in enumerate(((1, 2), (2, 0), (0, 1))):
        e = V[T[:, b]] - V[T[:, a]]
        g += d[T[:, i]][:, None] * np.cross(nh, e) / A2[:, None]
    return np.linalg.norm(g, axis=1)


def field_report(R, h=H_MESH):
    """Eikonal check |grad d| = 1 on triangles away from the source and from the cut locus."""
    gn = grad_norm(R.V, R.T, R.d)
    dT = R.d[R.T]
    away = dT.min(1) > 3 * h
    g = gn[away]
    return dict(median=float(np.median(g)), p1=float(np.percentile(g, 1)), p99=float(np.percentile(g, 99)),
                within_2pc=float(np.mean(np.abs(g - 1) <= 0.02)), n=int(away.sum()))


# ============================================================================================== iso-lines (course centre lines)
def isolines(V, T, N, d, v):
    """Level set d = v of a piecewise linear field, as oriented polylines (higher d on the left seen from above the
    surface). Returns a list of (points, normals)."""
    s = d[T] - v
    s[s == 0] = 1e-12
    pos = s > 0
    cnt = pos.sum(1)
    tris = np.where((cnt == 1) | (cnt == 2))[0]
    if len(tris) == 0:
        return []
    edges = ((0, 1), (1, 2), (2, 0))
    seg = {}
    nxt = {}
    pts = {}
    for t in tris:
        tv = T[t]
        cr = []
        for a, b in edges:
            if pos[t, a] != pos[t, b]:
                i, j = tv[a], tv[b]
                key = (min(i, j), max(i, j))
                if key not in pts:
                    lam = (v - d[key[0]]) / (d[key[1]] - d[key[0]])
                    pts[key] = lam
                cr.append(key)
        if len(cr) != 2:
            continue
        p0, p1 = [point_on(V, k, pts[k]) for k in cr]
        nt = np.cross(V[tv[1]] - V[tv[0]], V[tv[2]] - V[tv[0]])
        cpos = V[tv[pos[t]]].mean(0)
        if np.cross(p1 - p0, cpos - p0) @ nt < 0:
            cr = cr[::-1]
        nxt[cr[0]] = cr[1]
    prv = {b: a for a, b in nxt.items()}
    seen, lines = set(), []
    for start in list(nxt):
        if start in seen:
            continue
        a = start                                       # walk back to the beginning of an open line
        while a in prv and prv[a] not in seen and prv[a] != start:
            a = prv[a]
        chain = [a]; seen.add(a)
        while chain[-1] in nxt and nxt[chain[-1]] not in seen:
            chain.append(nxt[chain[-1]]); seen.add(chain[-1])
        closed = chain[-1] in nxt and nxt[chain[-1]] == chain[0]
        if closed:
            chain.append(chain[0])
        P = np.array([point_on(V, k, pts[k]) for k in chain])
        Nn = unit(np.array([point_on(N, k, pts[k]) for k in chain]))
        if len(P) >= 2 and arclen(P)[-1] > 0.02:
            lines.append((P, Nn))
    return lines


def point_on(A, key, lam):
    return A[key[0]] + lam * (A[key[1]] - A[key[0]])


def split_kinks(P, Nn):
    """Split a course line where it turns by more than KINK_DEG within KINK_WIN (a crease of the distance field).
    Returns pieces (P, N, kink_before, kink_after), a kink being (point, mitre normal m, normal)."""
    s = arclen(P)
    if s[-1] < 3 * KINK_WIN:
        return [(P, Nn, None, None)]
    xs = np.arange(max(KINK_WIN, KINK_EDGE), s[-1] - max(KINK_WIN, KINK_EDGE), 0.005)   # not at the ends: a line
    if len(xs) < 3:                                       # bends there where the offset mesh meets the outline
        return [(P, Nn, None, None)]
    a, c, b = at_arc(P, s, xs - KINK_WIN), at_arc(P, s, xs), at_arc(P, s, xs + KINK_WIN)
    t1, t2 = unit(c - a), unit(b - c)
    ang = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', t1, t2), -1, 1)))
    cuts = []
    i = 0
    while i < len(xs):
        if ang[i] > KINK_DEG:
            j = i
            while j + 1 < len(xs) and ang[j + 1] > KINK_DEG:
                j += 1
            k = i + int(np.argmax(ang[i:j + 1]))
            cuts.append(xs[k]); i = j + 1
        else:
            i += 1
    if not cuts:
        return [(P, Nn, None, None)]
    pieces, prev, prev_kink = [], 0.0, None
    for x in cuts + [s[-1]]:
        if x < s[-1]:
            K = at_arc(P, s, [x])[0]
            tin, tout = unit(K - at_arc(P, s, [x - KINK_WIN])[0]), unit(at_arc(P, s, [x + KINK_WIN])[0] - K)
            nK = unit(at_arc(Nn, s, [x])[0])
            m = tin + tout; m = unit(m - (m @ nK) * nK)
            kink = (K, m)
        else:
            kink = None
        sel = (s >= prev) & (s <= x)
        Pp = np.vstack([at_arc(P, s, [prev]), P[sel], at_arc(P, s, [x])])
        Np = unit(np.vstack([at_arc(Nn, s, [prev]), Nn[sel], at_arc(Nn, s, [x])]))
        keep = np.r_[True, np.linalg.norm(np.diff(Pp, axis=0), axis=1) > 1e-9]
        pieces.append((Pp[keep], Np[keep], prev_kink, kink))
        prev, prev_kink = x, kink
    return pieces


# ============================================================================================== courses (layers 2, 3)
def choose_phase(S, q):
    """Phase of the running bond on a course piece of length S. q: arc positions of the head joints of the course
    below, projected onto this piece. Head joints of this piece sit at phi + m * (L + J) - J / 2. Maximise the
    smallest distance to the joints below (stagger), then avoid slivers at the two ends."""
    pitch = TILE_L + JOINT
    best, best_phi = -np.inf, 0.0
    for phi in np.linspace(0.0, pitch, 56, endpoint=False):
        starts = phi + pitch * np.arange(int(np.floor((-TILE_L - phi) / pitch)), int(np.ceil((S - phi) / pitch)) + 1)
        starts = starts[(starts + TILE_L > 0) & (starts < S)]
        if len(starts) == 0:
            continue
        first = min(TILE_L, starts[0] + TILE_L) if starts[0] < 0 else TILE_L
        last = min(TILE_L, S - starts[-1])
        ends = min(first, last) if len(starts) > 1 else min(first, last, S)
        sliver = min(1.0, ends / 0.05)
        joints = starts[1:] - JOINT / 2
        if q is not None and len(q) and len(joints):
            st = np.min(np.abs(joints[:, None] - q[None, :]), axis=1).min()
            score = min(st, pitch / 2) / (pitch / 2) + 0.35 * sliver
        else:
            score = sliver
        if score > best:
            best, best_phi = score, phi
    return best_phi


def project_joints(P, s, J3):
    """Arc positions on polyline P of the joint points J3 lying within 1.5 course pitches of it."""
    if J3 is None or len(J3) == 0:
        return None
    dense = at_arc(P, s, np.linspace(0, s[-1], max(2, int(s[-1] / 0.005) + 1)))
    sd = np.linspace(0, s[-1], len(dense))
    dd, ii = cKDTree(dense).query(J3)
    ok = dd < 1.5 * PITCH
    return sd[ii[ok]] if ok.any() else None


def fit_plane(R, tl, iters=2):
    """Bed the tile on the layer surface: move and tilt it onto the least-squares plane of the surface under its
    footprint (7 x 3 points; points beyond the region outline are ignored)."""
    if getattr(R, 'vtree', None) is None:
        R.vtree = cKDTree(R.V)
    G = np.array([[a, b] for a in np.linspace(-0.5, 0.5, 7) for b in np.linspace(-0.5, 0.5, 3)]) * [TILE_L, TILE_W]
    for _ in range(iters):
        P = tl.C + np.outer(G[:, 0], tl.t) + np.outer(G[:, 1], tl.g)
        dist, idx = R.vtree.query(P)
        ok = dist < 0.04
        if ok.sum() < 6:
            return
        Q, N = R.V[idx[ok]], R.N[idx[ok]]
        s = np.einsum('ij,ij->i', Q - P[ok], N) / np.maximum(N @ tl.n, 0.3)
        A = np.column_stack([np.ones(ok.sum()), G[ok]])
        c0, c1, c2 = np.linalg.lstsq(A, s, rcond=None)[0]
        tl.C = tl.C + c0 * tl.n
        n = unit(tl.n - c1 * tl.t - c2 * tl.g)
        t = unit(tl.t - (tl.t @ n) * n)
        tl.n, tl.t, tl.g = n, t, np.cross(n, t)


def make_tile(R, P, s, Nn, a, course, i, shift, prio):
    """Full tile with its ends on the course line at arc positions a and a + TILE_L, bedded on the surface."""
    S = s[-1]
    xs = np.linspace(a, a + TILE_L, 9)
    pts = at_arc(P, s, xs)
    ca, cb = pts[0], pts[-1]
    nrm = unit(at_arc(Nn, s, [np.clip(a + TILE_L / 2, 0, S)])[0])
    t0 = cb - ca; t = unit(t0 - (t0 @ nrm) * nrm); g = np.cross(nrm, t)
    Mid = 0.5 * (ca + cb)
    C = Mid + np.mean((pts - Mid) @ g) * g + np.mean((pts - Mid) @ nrm) * nrm + shift * g
    poly = np.array([[-TILE_L / 2, -TILE_W / 2], [TILE_L / 2, -TILE_W / 2], [TILE_L / 2, TILE_W / 2], [-TILE_L / 2, TILE_W / 2]])
    tl = Tile(R.layer, R.name, course, i, C, t, g, nrm, poly, prio)
    fit_plane(R, tl)
    return tl


def on_surface(R, tl, max_deg=30.0):
    """Whether a laid tile lies along the region's surface: its normal within max_deg of the mesh normal under it."""
    if getattr(R, 'vtree', None) is None:
        R.vtree = cKDTree(R.V)
    dist, j = R.vtree.query(tl.C)
    return dist < 0.15 and float(R.N[j] @ tl.n) > np.cos(np.radians(max_deg))


def on_network(NS, tl, max_deg=30.0, max_off=0.05):
    """Whether a tile lies on its layer of the network: the foot of its centre on the network, its normal within
    max_deg of the network's there and its centre within max_off of the layer level."""
    P = tl.centre[None]; xy = P[:, :2].copy()
    for _ in range(4):
        Q, N = NS.point(xy), NS.normal(xy)
        d = np.einsum('ij,ij->i', P - Q, N)
        xy = (P - d[:, None] * N)[:, :2]
    return abs(d[0] - OFFSET[tl.layer]) < max_off and abs(float(N[0] @ tl.n)) > np.cos(np.radians(max_deg))


def lay_piece(R, P, Nn, kink0, kink1, course, piece_no, prev_joints, shift, gcuts, prio0):
    """Running bond along one course piece. The first head joint follows the stagger phase; every next tile is pushed
    along the course until its exact distance (GJK) to the previous full tile is JOINT at the tightest point, so the
    head joints open into wedges where the course or the surface curves instead of closing."""
    s = arclen(P); S = s[-1]
    pitch = TILE_L + JOINT
    q = project_joints(P, s, prev_joints)
    phi = choose_phase(S, q)
    ext0 = EXT_END if kink0 is None else 0.0          # petras: the courses run on past the border, every tile is cut
    ext1 = EXT_END if kink1 is None else 0.0          # there (a line end is on the outline, a kink is a mitre)
    if S < 0.1:                                        # a scrap of a line: its end tangent says nothing, no run-on
        ext0 = ext1 = 0.0
    a = phi + pitch * int(np.floor((-TILE_L - ext0 - phi) / pitch))
    while a + TILE_L <= -ext0:
        a += pitch
    tiles, joints, prev, i = [], [], None, 0
    while a < S + ext1:
        tl = make_tile(R, P, s, Nn, a, course, i, shift, prio0 + (piece_no, i))
        if prev is not None:
            Vp = prev.vertices()
            for _ in range(8):
                gap = gjk(Vp, tl.vertices())[0]
                if abs(gap - JOINT) < 3e-4:
                    break
                a += float(np.clip(JOINT - gap, -0.02, 0.06)) + (2e-4 if gap < JOINT else 0.0)   # bounded: the line
                                                       # always moves on (a far gap over a fold could pull it back)
                tl = make_tile(R, P, s, Nn, a, course, i, shift, prio0 + (piece_no, i))
            if a >= S + ext1:
                break
        full = tl
        if not on_surface(R, tl):                      # a tile turned off the surface (a degenerate line end): skip
            prev = None; a += pitch; i += 1
            continue
        R.clip(tl)
        for kink, sgn in ((kink0, 1.0), (kink1, -1.0)):
            if kink is not None and np.linalg.norm(kink[0] - tl.C) < 0.3:
                tl.clip(sgn * kink[1], sgn * kink[1] @ kink[0] + 0.5 * JOINT, 'mitre')
        apply_global(tl, gcuts)
        if tl.ok_size():
            tiles.append(tl)
        if i > 0 and 0 < a - JOINT / 2 < S:
            joints.append(at_arc(P, s, [a - JOINT / 2])[0])
        prev = Tile(full.layer, full.region, course, i, full.C, full.t, full.g, full.n,
                    np.array([[-TILE_L / 2, -TILE_W / 2], [TILE_L / 2, -TILE_W / 2], [TILE_L / 2, TILE_W / 2], [-TILE_L / 2, TILE_W / 2]]), None)
        a += pitch; i += 1
    return tiles, joints


def tile_courses(R, gcuts, prio_base=()):
    """Running bond along the level sets of R.d: course k is the band o0 + k p <= d <= o0 + k p + W. With several source
    chains (R.groups) every chain lays its own courses inside its cell (where its distance is the smallest, plus one
    ring of triangles so the courses reach the seam) and the tiles are cut on the seams."""
    if getattr(R, 'groups', None):
        T_all, d_all, tiles = R.T, R.d, []
        for c in range(len(R.groups)):
            own = (R.owner[T_all] == c).any(1)
            R.T, R.d, R.cell = T_all[own], R.dk[c], c
            tiles += tile_courses_one(R, gcuts, prio_base + (c,))
        R.T, R.d, R.cell = T_all, d_all, None
        return tiles
    return tile_courses_one(R, gcuts, prio_base)


def tile_courses_one(R, gcuts, prio_base=()):
    d = R.d; dmax = d[np.unique(R.T)].max(); dmin = d[np.unique(R.T)].min()
    tiles, k, prev = [], 0, None
    n_kinks = 0
    while R.o0 + k * PITCH < dmax - 0.005:
        v = R.o0 + k * PITCH + TILE_W / 2
        v_eff = min(v, 0.5 * (R.o0 + k * PITCH + dmax))
        v_eff = max(v_eff, 0.5 * (dmin + R.o0 + k * PITCH + TILE_W))   # a course reaching in from below the field
        shift = v - v_eff
        lines = isolines(R.V, R.T, R.N, d, v_eff)
        lo_v = R.o0 + k * PITCH + 0.003                # a course that only partly fits (the field ends inside it):
        if lo_v < v_eff:                               # laid from a line just inside its lower edge wherever that
            lines_lo = isolines(R.V, R.T, R.N, d, lo_v)    # line is longer, so the strip is filled up to the outline
            if sum(arclen(P)[-1] for P, _ in lines_lo) > 1.05 * sum(arclen(P)[-1] for P, _ in lines) + 0.5 * TILE_L:
                lines, shift = lines_lo, v - lo_v
        joints = []
        pno = 0
        for P, Nn in lines:
            pieces = split_kinks(P, Nn)
            n_kinks += len(pieces) - 1
            for Pp, Np, k0, k1 in pieces:
                if arclen(Pp)[-1] < 0.01:
                    continue
                tl, jn = lay_piece(R, Pp, Np, k0, k1, k, pno, prev, shift, gcuts, prio_base + (k,))
                tiles += tl; joints += jn; pno += 1
        prev = np.array(joints) if joints else None
        k += 1
    R.n_courses, R.n_kinks = k, n_kinks
    return tiles


def join_lines(lines, tol=0.03):
    """Join level-set pieces into whole polylines: a piece whose start lies within tol of another's end is appended
    to it (the level set is traced triangle by triangle, a sliver or a fold can break it). Returns [(P, N)]."""
    lines = [(P.copy(), N.copy()) for P, N in lines]
    out = []
    while lines:
        P, N = lines.pop(0)
        grown = True
        while grown:
            grown = False
            for k, (Q, M_) in enumerate(lines):
                if np.linalg.norm(Q[0] - P[-1]) < tol:
                    P, N = np.vstack([P, Q[1:]]), np.vstack([N, M_[1:]]); lines.pop(k); grown = True; break
                if np.linalg.norm(Q[-1] - P[0]) < tol:
                    P, N = np.vstack([Q[:-1], P]), np.vstack([M_[:-1], N]); lines.pop(k); grown = True; break
        out.append((P, N))
    return out


def extend_line(P, Nn, ext, base=0.03):
    """A polyline run on straight past both ends by ext (the end directions over the last `base` of arc length)."""
    s = arclen(P)
    j0 = min(len(s) - 1, max(1, int(np.searchsorted(s, base))))
    j1 = max(0, min(len(s) - 2, int(np.searchsorted(s, s[-1] - base)) - 1))
    u0 = unit(P[0] - P[j0]); u1 = unit(P[-1] - P[j1])
    return (np.vstack([P[0] + ext * u0, P, P[-1] + ext * u1]), np.vstack([Nn[:1], Nn, Nn[-1:]]))


def ring_polygon(R, df, level, F2):
    """The plan polygon inside the level set df = level round a fan's foot F2: the pieces of the ring (it closes over
    the membrane that spans the opening, and breaks where it leaves the outline) ordered by their angle round the
    foot and joined; a join runs outside the vault, where the plan cut takes over."""
    pieces = []
    for P, _ in join_lines(isolines(R.V, R.T, R.N, df, level)):
        Q = P[:, :2]
        if len(Q) < 2:
            continue
        if np.linalg.norm(Q[0] - Q[-1]) < 1e-6 and len(Q) > 3:
            Q = Q[:-1]
            return Q if poly_area(Q) > 0 else Q[::-1]
        ang = np.unwrap(np.arctan2(Q[:, 1] - F2[1], Q[:, 0] - F2[0]))
        if ang[-1] < ang[0]:
            Q, ang = Q[::-1], ang[::-1]
        pieces.append((np.arctan2(Q[0, 1] - F2[1], Q[0, 0] - F2[0]), Q))
    pieces.sort(key=lambda p: p[0])
    Q = np.vstack([q for _, q in pieces])
    if len(pieces) == 1 and abs(np.unwrap(np.arctan2(Q[:, 1] - F2[1], Q[:, 0] - F2[0]))[[0, -1]] @ [-1, 1]) < np.pi:
        Q = np.vstack([Q, F2])                         # an arc short of half a turn: closed through the foot
    return Q if poly_area(Q) > 0 else Q[::-1]


def make_fan(R, xy):
    """A fan round the foot nearest xy: the lowest vertex there, the geodesic distance from it (heat method), the plan
    polygons a half joint inside and outside FAN_RADIUS (triangulated: the fan tiles are cut to the inner one, the main
    courses cut away from the outer one)."""
    near = np.where(np.linalg.norm(R.S[:, :2] - np.asarray(xy), axis=1) < 0.25)[0]
    src = int(near[np.argmin(R.S[near, 2])])
    df = geodesic.heat_idt_far(R.V, R.T, [src])[0]
    F2 = R.S[src, :2]
    Pin = ring_polygon(R, df, FAN_RADIUS - 0.5 * JOINT, F2)
    Pout = ring_polygon(R, df, FAN_RADIUS + 0.5 * JOINT, F2)
    holes = [np.asarray(L[0], float)[:, :2] for L in R.loops[1:]]
    hole = min(holes, key=lambda H: np.linalg.norm(H.mean(0) - F2))
    return dict(src=src, d=df, F=F2, inner=Pin, outer=Pout, dom=plan_triangles(Pin), out=list(plan_triangles(Pout)[0]),
                path=Path(np.vstack([Pout, Pout[:1]]), closed=True), towards=unit(hole.mean(0) - F2))


def tile_fan(R, fan, gcuts, prio_base=()):
    """The rings of a fan: level sets of the distance from the foot, the outermost a whole course inside the fan's
    edge, inwards at the course pitch down to FAN_CAP; each ring started over the opening (the running bond runs round
    from one opening edge to the other), divided at the tile pitch, every tile cut square to the ring at both ends (on
    the planes normal to the ring through its end points: radial joints, a joint wide on the ring line, no clash with
    the ring's next tile), running bond ring to ring, cut to the fan and the plan. Inside FAN_CAP, where a ring is
    tighter than a tile can follow, the cap: straight courses of the main field cut to the cap's circle."""
    pitch = TILE_L + JOINT
    df, tiles, j = fan['d'], [], 0
    v_in = FAN_RADIUS
    while True:
        v = FAN_RADIUS - 0.5 * JOINT - 0.5 * TILE_W - j * PITCH
        if v - 0.5 * TILE_W < FAN_CAP:
            break
        v_in = v - 0.5 * TILE_W
        for li, (P, Nn) in enumerate(join_lines(isolines(R.V, R.T, R.N, df, v))):
            if len(P) < 3:
                continue
            if np.linalg.norm(P[0] - P[-1]) < 1e-6:
                k0 = int(np.argmax((P[:-1, :2] - fan['F']) @ fan['towards']))
                P = np.vstack([P[k0:-1], P[:k0 + 1]]); Nn = np.vstack([Nn[k0:-1], Nn[:k0 + 1]])
            if poly_area(P[:, :2]) < 0:
                P, Nn = P[::-1], Nn[::-1]
            s = arclen(P)
            phase = 0.5 * pitch * (j % 2) + 0.5 * JOINT
            for i in range(-1, int(np.ceil(s[-1] / pitch)) + 1):
                a = phase + (i - 1) * pitch
                if a + TILE_L <= 0 or a >= s[-1]:
                    continue
                tl = make_tile(R, P, s, Nn, a, 1000 + j, i, 0.0, prio_base + (1000 + j, li, i))
                tl.notes.append('fan')
                for x, sg in ((a, 1.0), (a + TILE_L, -1.0)):      # radial joints
                    q = at_arc(P, s, [x - 0.005, x, x + 0.005])
                    m = sg * unit(q[2] - q[0])
                    tl.clip(m, m @ q[1], 'fan')
                if not R.clip_plan(tl, fan['dom']) or not R.clip_plan(tl):
                    continue
                apply_global(tl, gcuts)
                if tl.ok_size():
                    tiles.append(tl)
        j += 1
    Pcap = ring_polygon(R, df, v_in - JOINT, fan['F'])            # the cap: straight parallel courses cut to its
    cap = plan_triangles(Pcap)                                       # circle (one direction: square to the opening)
    keepT = (df[R.T] < v_in + 2 * TILE_L).all(1)
    used = np.unique(R.T[keepT]); remap = -np.ones(len(R.V), int); remap[used] = np.arange(len(used))
    Vc, Tc, Nc = R.V[used], remap[R.T[keepT]], R.N[used]
    d = parallel_field(R, iters=0, n2=fan['towards'], V=Vc, T=Tc, N=Nc, src=int(remap[fan['src']]))
    d -= d.min()
    for k in range(-1, int(np.ceil(d.max() / PITCH)) + 1):
        v = k * PITCH + 0.5 * TILE_W
        for li, (P, Nn) in enumerate(join_lines(isolines(Vc, Tc, Nc, d, v))):
            if len(P) < 2:
                continue
            s = arclen(P)
            Pe, Ne = extend_line(P, Nn, TILE_L); se = arclen(Pe)
            for a in np.arange(-TILE_L - 0.5 * pitch * (k % 2), s[-1] + TILE_L, pitch):
                tl = make_tile(R, Pe, se, Ne, a + TILE_L, 2000 + k, int(a / pitch), 0.0, prio_base + (2000 + k, li, int(a * 1000)))
                tl.notes.append('fan')
                if not R.clip_plan(tl, cap) or not R.clip_plan(tl):
                    continue
                apply_global(tl, gcuts)
                if tl.ok_size():
                    tiles.append(tl)
    return tiles


def edge_chains(R, corner_deg=TOP_EDGE_CORNER, min_len=0.15):
    """The free edges of the top outline (shell edge and openings) as straight-ish pieces: each run of 'edge' samples
    between supports, split where the edge turns by more than corner_deg (over +-3 samples)."""
    out = []
    for P, kinds, owner in R.loops:
        n = len(P)
        free = np.array([k in ('edge', 'end', 'mseam') for k in kinds])
        if not free.any():
            continue
        start = 0 if free.all() else next(i for i in range(n) if free[i] and not free[i - 1])
        runs, cur = [], []
        for j in range(n + (1 if free.all() else 0)):
            i = (start + j) % n
            if free[i]:
                cur.append(i)
            elif cur:
                runs.append(cur); cur = []
        if cur:
            runs.append(cur)
        for run in runs:
            Q = P[run]
            if free.all():
                Q = np.vstack([Q, Q[:1]])
            if len(Q) < 2:
                continue
            d = np.gradient(Q, axis=0)
            a = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
            turn = np.abs(np.r_[np.zeros(3), a[6:] - a[:-6], np.zeros(3)])
            cuts, j = [0], 3
            while j < len(Q) - 3:
                if np.degrees(turn[j]) > corner_deg:
                    k = j + int(np.argmax(turn[j:j + 7]))
                    cuts.append(k); j = k + 6
                else:
                    j += 1
            cuts.append(len(Q) - 1)
            for a_, b_ in zip(cuts[:-1], cuts[1:]):
                piece = Q[a_:b_ + 1]
                if len(piece) >= 2 and arclen(piece)[-1] >= min_len:
                    out.append(piece)
    return out


def top_edge_seams(R, gcuts, log=print):
    """petras's colleague, 2026-12-01, on the top layer: a heat source along every free edge (shell edge and
    openings, split at their corners), each edge laying its own courses (geodesic parallels, constant joints)
    inside its cell, the part of the shell nearer to it than to any other edge; where two cells meet the masonry
    from the two sides is joined by a seam course cut to the width left, as in fill_seam."""
    import copy
    chains = edge_chains(R)
    P2 = R.S[:, :2]
    pt = cKDTree(P2)
    D, srcs = [], []
    for Q in chains:
        s_ = arclen(Q)
        X = np.column_stack([np.interp(np.arange(0, s_[-1], 0.004), s_, Q[:, c]) for c in range(2)])
        src = np.unique(np.concatenate([np.asarray(r, int) for r in pt.query_ball_point(X, 0.008)] + [np.zeros(0, int)]))
        if len(src) < 3:
            continue
        D.append(geodesic.heat_idt_far(R.V, R.T, src, log=None)[0]); srcs.append(src)
    D = np.array(D)
    if log:
        log(f'top: {len(D)} free edges as heat sources')
    if getattr(R, 'ptri', None) is None:
        R.plan_domain()
    order2 = np.sort(D, axis=0)
    laid = []
    for g in range(len(D)):
        other = np.where(np.arange(len(D))[:, None] == g, np.inf, D).min(0)
        near = (D[g] - other) < 2 * PITCH               # its cell and two courses beyond
        Rg = copy.copy(R)
        Rg.T = R.T[near[R.T].any(1)]
        Rg.d, Rg.src, Rg.o0 = D[g], srcs[g], 0.0
        Rg.cross_y, Rg.groups, Rg.stripes, Rg.fans = None, None, None, []
        tl = tile_courses_simple(Rg, gcuts, prio_base=(g,))
        laid.append((tl, other))
    vt = cKDTree(P2)
    seam = []                                          # the seam courses first: whole tiles along every line where two
    srt = np.argsort(D, axis=0)                        # cells meet (their distances equal), cut only by the outline and
    g1, g2 = srt[0], srt[1]                            # where two seams cross; the courses of the cells are cut
    pairs = {}                                         # against them as against the outline
    key = np.sort(np.c_[g1, g2], 1)
    same = (key[R.T[:, 0]] == key[R.T[:, 1]]).all(1) & (key[R.T[:, 0]] == key[R.T[:, 2]]).all(1)
    for tri in R.T[same]:
        pairs.setdefault(tuple(int(x) for x in key[tri[0]]), []).append(tri)
    for (g, h), tris in pairs.items():
        if len(tris) < 4:
            continue
        for li, (P, Nn) in enumerate(join_lines(isolines(R.V, np.array(tris), R.N, D[g] - D[h], 0.0))):
            s_ = arclen(P)
            if s_[-1] < 0.5 * TILE_L:
                continue
            n_t = max(1, int(round((s_[-1] + JOINT) / (TILE_L + JOINT))))
            step = (s_[-1] + JOINT) / n_t                  # (the seam divided evenly: whole tiles, the head joints a
            for q in range(n_t):                           # little wider where the length does not divide)
                t = make_tile(R, P, s_, Nn, q * step, -1, q, 0.0, (g, h, li, q))
                R.clip(t)
                apply_global(t, gcuts)
                subtract_tiles(t, [o for o in seam if np.linalg.norm(o.C - t.C) < 0.3], JOINT)
                if t.ok_size() and t.area() >= STACK_SEAM_MIN * TILE_L:
                    t.notes.append('seam')
                    seam.append(t)
    st = cKDTree(np.array([t.C for t in seam])) if seam else None
    kept = []
    for g, (tl, other) in enumerate(laid):             # each cell's courses: its tiles centred in the cell, cut off the
        for t in tl:                                   # seam tiles (a joint), pieces beyond the seam dropped
            if D[g][vt.query(t.C[:2])[1]] - other[vt.query(t.C[:2])[1]] > 0:
                continue
            if st is not None:
                hit = subtract_tiles(t, [seam[j] for j in st.query_ball_point(t.C, 0.3)], JOINT)
                if hit:
                    parts = []
                    for p_ in t.parts:
                        if len(p_) < 3:
                            continue
                        c_ = (t.centre + p_.mean(0) @ np.array([t.t, t.g]))[:2]
                        j_ = vt.query(c_)[1]
                        if D[g][j_] - other[j_] <= 0:
                            parts.append(p_)
                    t.parts = parts or [np.zeros((0, 2))]
            if t.ok_size() and t.area() > 0:
                kept.append(t)
    if log:
        log(f'top: {len(kept)} tiles from the edges, {len(seam)} whole tiles on the seams')
    return kept + seam


def fill_seam(R, gcuts, prio_base=(), f=None, log=None):
    """petras's colleague, 2026-12-01 (the South Africa vault): a fill laid from both of its long sides inwards, each
    course a geodesic parallel of its side at the course pitch with constant bed joints, and the geometric problem
    solved once, where the masonry from the two sides meets: a seam course down the middle (where the distances to
    the two sides are equal), its tiles cut lengthwise to the width left between the last whole courses, which
    varies along it. The long sides are the two most nearly along the course direction petras drew (FILL_DIRECTION)."""
    sides = [sd for sd in R.sides if len(sd['source']) >= 2]
    a = np.radians(FILL_DIRECTION.get(f, 0.0)) if f in FILL_DIRECTION else None
    def par(sd):
        c = sd['source'][-1, :2] - sd['source'][0, :2]
        if a is None:
            return np.linalg.norm(c)
        return abs(c @ np.array([np.cos(a), np.sin(a)])) / max(np.linalg.norm(c), 1e-12)
    order = sorted(range(len(sides)), key=lambda i: -par(sides[i]))
    if len(order) < 2:
        return tile_courses_simple(R, gcuts, prio_base)
    A, B = sides[order[0]], sides[order[1]]
    V2 = R.S[:, :2]
    D = []
    for sd in (A, B):
        src = on_polyline(V2, sd['source'][:, :2], tol=1e-6)
        D.append(geodesic.heat_idt_far(R.V, R.T, src, log=None)[0] if len(src) else None)
    if D[0] is None or D[1] is None:
        return tile_courses_simple(R, gcuts, prio_base)
    m = D[0] - D[1]                                    # < 0 on side A's half, > 0 on side B's
    vt = cKDTree(V2)
    save = (R.d, R.src, R.o0, getattr(R, 'n2', None), R.how)
    laid = []
    for side, (sd, d) in enumerate(zip((A, B), D)):
        R.d, R.n2 = d, None
        R.src = on_polyline(V2, sd['source'][:, :2], tol=1e-6)
        R.o0 = FILL_SETBACK if sd['kind'] == 'rib' else 0.0
        R.ptri = None
        laid.append(tile_courses_simple(R, gcuts, prio_base + (side,)))
    R.d, R.src, R.o0, R.n2, R.how = save
    R.ptri = None
    R.plan_domain()
    def mvals(t):
        Q = np.vstack([(t.centre + np.outer(p_[:, 0], t.t) + np.outer(p_[:, 1], t.g))[:, :2] for p_ in t.parts if len(p_) >= 3])
        return m[vt.query(Q)[1]]
    def clear_of(t, others, e):
        saved, was = [q.copy() for q in t.parts], t.cut
        hit = subtract_tiles(t, [o for o in others if np.linalg.norm(o.C - t.C) < 0.3], e)
        t.parts, t.cut = saved, was
        return not hit
    near_seam = lambda t: np.abs(mvals(t)).min() < 2 * PITCH
    keepA = [t for t in laid[0] if mvals(t).max() <= -JOINT]          # side A: its whole tiles on its half
    kt = cKDTree(np.array([t.C for t in keepA])) if keepA else None
    nearA = lambda t: [keepA[j] for j in kt.query_ball_point(t.C, 0.3)] if kt is not None else []
    keepB = [t for t in laid[1] if mvals(t).min() >= JOINT              # side B: its half, and on past the middle
             or (near_seam(t) and clear_of(t, nearA(t), JOINT_MIN + 0.001))]   # where a tile still fits
    kept = keepA + keepB
    seam = []                                          # the seam course: side A's next course, each tile cut lengthwise
    for t in laid[0] + laid[1]:                        # to the strip left between the last whole courses (then side B's
        if any(t is k_ for k_ in kept) or not near_seam(t):   # for what is still open)
            continue
        others = [o for o in kept + seam if np.linalg.norm(o.C - t.C) < 0.3]
        subtract_tiles(t, others, JOINT)
        if t.ok_size() and t.area() >= STACK_SEAM_MIN * TILE_L:
            t.cut = True
            t.notes.append('seam')
            seam.append(t)
    if log:
        log(f'   F{f}: {len(kept)} whole tiles from rib/side {A.get("seg")} and {B.get("seg")}, {len(seam)} seam tiles')
    return kept + seam


def tile_courses_simple(R, gcuts, prio_base=()):
    """petras 2026-12-01: the top layer in four plain steps. (1) Every course line (the level set of the course field
    at the course centre) joined into one polyline and run on straight past both ends by a tile length, so a course
    reaches every corner of the outline its strip touches. (2) Divided by arc length at the tile pitch (tile length +
    joint), every other course shifted half a tile (running bond), counted from the wall so neighbouring courses
    stagger. (3) A whole tile at every division: its plane from the course direction (the chord over the tile) and the
    mesh normal, bedded on the surface under it. (4) Cut exactly by the plan outline (Region.clip, vertical cuts).
    Where the strip of a course reaches the outline but its centre line does not (a corner of the outline between two
    course lines), the strip's edge line carries the tiles there, shifted half a tile width onto the course."""
    d = R.d; dmax, dmin = d.max(), d.min()
    pitch = TILE_L + JOINT
    eps = 0.006
    if getattr(R, 'ptri', None) is None:
        R.plan_domain()
    R.fans = [make_fan(R, xy) for xy in TOP_FANS] if R.layer == 3 else []
    if R.layer == 3:                                   # the running bond counted from the wall (x = WALL_X) ...
        u_ref, x_ref = np.array([1.0, 0.0]), dg.WALL_X
    else:                                              # ... in a fill from the zone's end across the courses
        Q = R.V[np.asarray(R.src), :2]
        u_ref = np.linalg.svd(Q - Q.mean(0))[2][0]
        u_ref = u_ref if u_ref[0] + 1e-3 * u_ref[1] >= 0 else -u_ref
        x_ref = float((R.V[:, :2] @ u_ref).min())
    tiles, k = [], 0

    stripes = getattr(R, 'stripes', None)             # (psi, edges, omega): course lines from a stripe pattern
    bt = cKDTree(R.BP[:, :2]) if getattr(R, 'BP', None) is not None else None
    vt = cKDTree(R.V) if stripes is not None else None
    lcache = {}

    def course_lines(k, off):
        """The centre line(s) of course k moved off across it: a level set of d, or with a stripe pattern its phase
        line, each piece given to the course of its median d (a line through a fork belongs to one course)."""
        v = R.o0 + k * PITCH + TILE_W / 2 + off
        if stripes is None:
            return join_lines(isolines(R.V, R.T, R.N, d, v)) if dmin < v < dmax else []
        if off not in lcache:
            by = {}
            for P, Nn in stripe_lines(R.V, R.T, R.N, stripes[0], stripes[1], stripes[2], 2 * np.pi * off / PITCH):
                if arclen(P)[-1] < 0.02:
                    continue
                kk = int(np.round((np.median(d[vt.query(P)[1]]) - off - R.o0 - TILE_W / 2) / PITCH))
                j = len(P) // 2                         # oriented as a level set: higher d on its left
                tg_ = P[min(j + 1, len(P) - 1)] - P[max(j - 1, 0)]
                lf = unit(np.cross(Nn[j], tg_))
                if d[vt.query(P[j] + 0.03 * lf)[1]] < d[vt.query(P[j] - 0.03 * lf)[1]]:
                    P, Nn = P[::-1], Nn[::-1]
                by.setdefault(kk, []).append((P, Nn))
            lcache[off] = by
        return lcache[off].get(k, [])

    placed = {}                                        # course -> (centres tree, tiles): the courses laid so far
    Gd = tri_grad(R.V, R.T, d)                         # (which way is up the field: away from the source line)
    gtree = cKDTree(R.V[R.T].mean(1))
    gap = JOINT_MIN + 0.001
    stack = TOP_STACK if R.layer == 3 else FILL_STACK

    def clearance(tl, others):
        """The smallest gap from tl to the tiles `others` near it, and the nearest offender."""
        best, who = np.inf, None
        Vt = tl.vertices()
        for o in others:
            if np.linalg.norm(o.C - tl.C) > 0.25:
                continue
            dd = tile_gap(tl, o)
            if dd < best:
                best, who = dd, o
        return best, who

    def lay(P, Nn, k, li, shift, keep=None, away=None, below=None, up=1.0):
        if (P[-1, :2] - P[0, :2]) @ u_ref < 0:             # every course run from the wall side
            P, Nn, shift = P[::-1], Nn[::-1], -shift       # (reversed: its left side, higher d, is now on the right)
        s = arclen(P)
        if s[-1] < 0.005:
            return
        j0 = min(len(s) - 1, int(np.searchsorted(s, 0.05)))
        dxds = max((P[j0, :2] - P[0, :2]) @ u_ref / max(s[j0], 1e-9), 0.2)
        ext = (P[0, :2] @ u_ref - x_ref) / dxds            # the course's arc length from the wall
        phase = 0.5 * pitch * (k % 2) - ext + 0.5 * JOINT
        Pe, Ne = extend_line(P, Nn, TILE_L)
        se = arclen(Pe)                                    # arc positions on the extended line: + TILE_L
        lo_a, hi_a = -2 * TILE_L, s[-1] + TILE_L
        if stripes is not None and bt is not None:         # a stripe line ending inside (at a fork) is not run on
            if bt.query(P[0, :2])[0] > 0.1:
                lo_a = -0.5 * TILE_L
            if bt.query(P[-1, :2])[0] > 0.1:
                hi_a = s[-1] - 0.5 * TILE_L
        i = int(np.floor((-2 * TILE_L - phase) / pitch))
        a = phase + i * pitch
        prev, prev_sh = None, shift
        while a < s[-1] + TILE_L:
            if a + TILE_L <= -TILE_L or a < lo_a or a > hi_a or (keep is not None and not keep(a)):
                a += pitch; i += 1; prev = None
                continue
            sh = shift
            if stack == 'stack' and below and prev is not None:   # (from where the last tile of the course sat)
                sh = prev_sh
            tl = make_tile(R, Pe, se, Ne, a + TILE_L, k, i, sh, prio_base + (k, li, i))
            if below is not None and stack == 'stack' and below:   # petras: laid on the course below like a mason:
                for _ in range(12):                                # the bed joint to the tile below brought to JOINT,
                    moved = False                                  # pulled down into a strip where a course ended,
                    if prev is not None:                           # pushed up where the courses converge; a tile
                        dd = tile_gap(prev, tl)                    # pushed more than half a course off its line
                        if dd < gap:                               # ends the course there
                            a += 1.5 * (gap - dd) + 0.001; moved = True
                    dd, who = clearance(tl, below)
                    sg = up * (1.0 if Gd[gtree.query(tl.C)[1]] @ tl.g >= 0 else -1.0)
                    if dd < STACK_REACH and abs(dd - JOINT) > 0.0015:
                        sh += sg * (JOINT - dd) * (1.0 if dd < JOINT else 0.9); moved = True
                        sh = shift + float(np.clip(sh - shift, -STACK_PULL, np.inf))
                    if sg * (sh - shift) > STACK_PUSH:     # the course runs out here (pushed past half a course off
                        if STACK_SEAM:                        # its line): a seam tile, laid on the course below and cut
                            vt = -(sh - shift) + sg * TILE_W / 2  # on its upper side to its own strip, so the course
                            tl = make_tile(R, Pe, se, Ne, a + TILE_L, k, i, sh, prio_base + (k, li, i))
                            subtract_tiles(tl, [o for o in below if np.linalg.norm(o.C - tl.C) < 0.3], JOINT_MIN + 0.001)
                            tl.parts = [q for q in (clip_halfplane(p_, 0.0, -sg, -sg * vt) for p_ in tl.parts) if len(q) >= 3] or [np.zeros((0, 2))]
                            tl.cut = True                     # above starts on its own line again (the course tapers
                            tl.notes.append('seam')           # out as where the masonry from two sides meets)
                            if tl.area() < STACK_SEAM_MIN * TILE_L:
                                tl = None
                        else:
                            tl = None
                        break
                    if not moved:
                        break
                    tl = make_tile(R, Pe, se, Ne, a + TILE_L, k, i, sh, prio_base + (k, li, i))
                if tl is not None and 'seam' not in tl.notes and clearance(tl, below)[0] < gap:
                    tl = None
                if tl is None:
                    a += pitch; i += 1; prev = None
                    continue
                prev_sh = sh
            elif below is not None:                          # petras: whole tiles inside, so each course is laid on the
                for _ in range(16):                        # one before it, like a mason: a tile that would come closer
                    moved = False                          # than the minimum joint is moved, never cut: along the course
                    if prev is not None:                   # away from the last tile, across it away from the course below
                        dd = tile_gap(prev, tl)
                        if dd < gap:
                            a += 1.5 * (gap - dd) + 0.001; moved = True
                    dd, who = clearance(tl, below)
                    if dd < gap and stack == 'drop':      # a dropped course: where the course below has come
                        tl = None                            # too close, this one ends (the gap gets cut pieces)
                        break
                    if dd < gap:
                        sg = up * (1.0 if Gd[gtree.query(tl.C)[1]] @ tl.g >= 0 else -1.0)
                        sh += sg * (1.5 * (gap - dd) + 0.001); moved = True
                    if not moved:
                        break
                    tl = make_tile(R, Pe, se, Ne, a + TILE_L, k, i, sh, prio_base + (k, li, i))
                else:
                    tl.notes.append('unresolved %.1f' % (1000 * clearance(tl, below)[0]))
                if tl is None:
                    a += pitch; i += 1; prev = None
                    continue
            R.clip(tl)
            apply_global(tl, gcuts)
            if away:                                       # petras: "tiles must not be cut, fit at least inside the
                def fits(t_):                              # boundaries": an edge tile is only ever cut by the outline;
                    near_ = [o for o in away if np.linalg.norm(o.C - t_.C) < 0.3]   # where it would come closer than a
                    saved, was = [p.copy() for p in t_.parts], t_.cut               # joint to a laid tile it slides
                    hit = subtract_tiles(t_, near_, JOINT_MIN + 0.001)              # along its line (up to half a
                    t_.parts, t_.cut = saved, was                                   # pitch) to a spot where it fits
                    return not hit                                                  # whole, else it is left out
                if tl.cut:                                 # (one the outline cuts anyway is cut off its neighbours
                    subtract_tiles(tl, [o for o in away if np.linalg.norm(o.C - tl.C) < 0.3], JOINT)   # too)
                got = tl if (tl.ok_size() and (tl.cut or fits(tl))) else None
                for dlt in ([] if got is not None else [sg * x for x in np.arange(0.01, 0.5 * pitch, 0.01) for sg in (1, -1)]):
                    t_ = make_tile(R, Pe, se, Ne, a + dlt + TILE_L, k, i, sh, prio_base + (k, li, i))
                    R.clip(t_)
                    apply_global(t_, gcuts)
                    if t_.ok_size() and fits(t_):
                        got = t_
                        break
                if got is None and STACK_SEAM:   # (petras 2026-12-01, the seam: a hole no whole tile
                    subtract_tiles(tl, [o for o in away if np.linalg.norm(o.C - tl.C) < 0.3], JOINT)   # fits is
                    if tl.ok_size() and tl.area() >= STACK_SEAM_MIN * TILE_L:   # filled with a tile cut to it)
                        tl.notes.append('seam')
                        got = tl
                if got is None:
                    a += pitch; i += 1; prev = None
                    continue
                tl = got
            if tl.ok_size():
                tiles.append(tl)
                prev = tl
                if away is not None:                       # (and the next edge tiles keep clear of it)
                    away.append(tl)
            else:
                prev = None
            a += pitch; i += 1

    ks = []                                            # pass 1: every course on its centre line, outwards from the
    while R.o0 + k * PITCH < dmax:                     # source line both ways (each course laid on the one before)
        if R.o0 + k * PITCH + TILE_W > dmin:
            ks.append(k)
        k += 1
    d0 = float(np.mean(d[np.asarray(R.src)]))
    k0 = min(ks, key=lambda q: abs(R.o0 + q * PITCH + TILE_W / 2 - d0))
    order = [q for q in ks if q >= k0] + [q for q in ks if q < k0][::-1]
    for q in order:
        v = R.o0 + q * PITCH + TILE_W / 2
        n0 = len(tiles)
        if dmin < v < dmax:
            sgn = 1 if q > k0 else -1                      # (the two courses before: where one is missing, the next one
            below = (placed.get(q - sgn, []) + placed.get(q - 2 * sgn, [])) if q != k0 else None   # sits on the other)
            for li, (P, Nn) in enumerate(course_lines(q, 0.0)):
                lay(P, Nn, q, li, 0.0, below=below if below is not None else ([] if TOP_STACK else None),
                    up=1.0 if q >= k0 else -1.0)
        placed[q] = tiles[n0:] if TOP_STACK else []
    plan = {}                                          # the plan of the laid tiles per course: enlarged a little (the
    for tl in tiles:                                   # coverage test) and by a joint (cut away from the edge tiles)
        for part in tl.parts:
            if len(part) >= 3:
                B = part + JOINT * np.sign(part)
                B = (tl.C + np.outer(B[:, 0], tl.t) + np.outer(B[:, 1], tl.g))[:, :2]
                cov = []
                for e in (0.02, 0.003):                   # the course's own tiles cover its strip edge give or take the
                    Q = part + e * np.sign(part)           # sagitta of a tile on a bending course (20 mm); a neighbouring
                    Q = (tl.C + np.outer(Q[:, 0], tl.t) + np.outer(Q[:, 1], tl.g))[:, :2]     # course's only to a
                    cov.append((Q.min(0), Q.max(0), Path(np.vstack([Q, Q[:1]]), closed=True)))  # hair (a joint away)
                plan.setdefault(tl.course, []).append((cov, tl))
    n_pass1 = len(tiles)
    for k in ks:                                       # pass 2: what the strip of a course reaches past its tiles
        v = R.o0 + k * PITCH + TILE_W / 2
        near = [(c[1], b) for c, b in plan.get(k - 2, []) + plan.get(k - 1, []) + plan.get(k + 1, []) + plan.get(k + 2, [])] + [(c[0], b) for c, b in plan.get(k, [])]
        away = list({id(b): b for _, b in near}.values()) + tiles[n_pass1:]   # (the edge tiles laid so far too)
        for side, ve in ((-1, v - TILE_W / 2 + eps), (1, v + TILE_W / 2 - eps)):
            if not dmin < ve < dmax:
                continue
            for lj, (P, Nn) in enumerate(course_lines(k, ve - v)):
                far = np.ones(len(P), bool)                # edge points under none of the tiles of this or the next courses
                for (lo_, hi_, path), _ in near:
                    m = far & (P[:, 0] >= lo_[0]) & (P[:, 0] <= hi_[0]) & (P[:, 1] >= lo_[1]) & (P[:, 1] <= hi_[1])
                    if m.any():
                        far[np.where(m)[0][path.contains_points(P[m, :2])]] = False
                far &= R.outer_path.contains_points(P[:, :2]) & ~np.any([h.contains_points(P[:, :2]) for h in R.hole_paths + [f['path'] for f in R.fans]] or [np.zeros(len(P), bool)], axis=0)
                s = arclen(P)
                far &= (s > 0.01) & (s < s[-1] - 0.01)    # (the end points lie on the outline itself)
                if not far.any():
                    continue
                j = np.where(far)[0]                       # the uncovered runs of the edge line (arc ranges)
                cuts = np.where(np.diff(j) > 1)[0]
                runs = [(s[r[0]], s[r[-1]]) for r in np.split(j, cuts + 1)]
                if (P[-1, :2] - P[0, :2]) @ u_ref < 0:
                    runs = [(s[-1] - hi, s[-1] - lo) for lo, hi in runs]
                lay(P, Nn, k, 100 + 10 * lj + (side > 0), -side * (TILE_W / 2 - eps),
                    keep=lambda a, runs=runs: any(a + TILE_L > lo and a < hi for lo, hi in runs), away=away)
    for fan in R.fans:
        tiles += tile_fan(R, fan, gcuts, prio_base)
    R.n_courses = k
    return tiles


# ============================================================================================== layer 1: ribs
def border_rib_along(M, strips, gcuts):
    """Layer 2 on the border ribs: two rows of tiles along the rib (rotated 90 deg to the rib layer below), running bond
    between the rows, on the layer-2 mid-surface. At a corner with the next border rib the rows are mitred on the
    bisector; other ends are cut square to the rib, a half joint short of the node, or by the wall / floor."""
    ribs, segs, X = M['ribs'], M['segs'], M['X']
    tiles, c2 = [], OFFSET[2]
    pitch = TILE_L + JOINT
    for k, st in strips.items():
        r = ribs[k]
        Q = r['P'] + c2 * r['N']
        s = arclen(Q); S = s[-1]
        a_node, _, b_node = segs[k]
        planes = []
        for end, v in ((0, a_node), (1, b_node)):
            d_away = r['d'] if end == 0 else -r['d']
            info = st['ends'][end]
            if info is not None and info['kind'] == 'mitre':
                ro = ribs[info['other']]; ao, _, bo = segs[info['other']]
                d_other = ro['d'] if ao == v else -ro['d']
                m = unit(d_away - d_other)
            elif info is not None and info['kind'] == 'wall':
                continue                                   # the global wall / window wall cut
            else:
                m = d_away
            m3 = np.array([m[0], m[1], 0.0])
            planes.append((m3, m3[:2] @ X[v] + 0.5 * JOINT))
        for row, y in enumerate((-(TILE_W + JOINT) / 2, (TILE_W + JOINT) / 2)):
            a = -0.5 * pitch * row - 0.25 * TILE_L
            i = 0
            while a < S:
                if a + TILE_L > 0:
                    xs = np.linspace(a, a + TILE_L, 9)
                    pts = at_arc(Q, s, xs)
                    um = np.clip(a + TILE_L / 2, 0, S)
                    nn = unit(at_arc(r['N'], s, [um])[0]); bb = unit(at_arc(r['b'], s, [um])[0])
                    t0 = pts[-1] - pts[0]; t = unit(t0 - (t0 @ nn) * nn); g = np.cross(nn, t)
                    if g @ bb < 0:
                        g = -g
                    C = pts.mean(0) + y * bb
                    poly = np.array([[-TILE_L / 2, -TILE_W / 2], [TILE_L / 2, -TILE_W / 2], [TILE_L / 2, TILE_W / 2], [-TILE_L / 2, TILE_W / 2]])
                    tl = Tile(2, f'B{k}', row, i, C, t, g, nn, poly, (-1, k, row, i))
                    for m3, h in planes:
                        tl.clip(m3, h, 'end')
                    apply_global(tl, gcuts)
                    if tl.ok_size():
                        tiles.append(tl)
                    i += 1
                a += pitch
    return tiles


def rib_layer(M, gcuts, along=False, clip_by=None):
    """One tile across each rib, long sides next to each other along the rib (laid on the falsework). With `along`, the
    rib's second layer instead: two rows of tiles along the rib, running bond, on the layer-2 mid-surface. Both follow the
    rib chains: the longer chain runs on through a node (mitred where it bends), the other stops at its band; so every
    rib is one continuous band. `clip_by`: a region whose outline cuts the tiles (the shell edge and openings)."""
    ribs, segs, X, Z, cls = M['ribs'], M['segs'], M['X'], M['Z'], M['cls']
    chains = M['lines']
    length = [sum(ribs[k]['L'] for k, _ in ch) for ch in chains]
    rank = {c: i for i, c in enumerate(sorted(range(len(chains)), key=lambda c: -length[c]))}
    # chains meeting at each node
    at = {}
    for c, ch in enumerate(chains):
        for k, rev in ch:
            a, _, b = segs[k]
            for v in (a, b):
                at.setdefault(v, {}).setdefault(c, []).append(k)
    w = 0.5 * TILE_L + JOINT
    tiles = []
    info = []
    c1 = -OFFSET[2] if along else -OFFSET[1]
    for c in sorted(range(len(chains)), key=lambda c: rank[c]):
        ch = chains[c]
        # chain samples (centreline, frames), in chain direction
        P, Tg, Bn, Nn, nodes_at = [], [], [], [], []
        for k, rev in ch:
            r = ribs[k]
            sl = slice(None, None, -1) if rev else slice(None)
            Pk, tk, bk, Nk = r['P'][sl], (-r['t'] if rev else r['t'])[sl], r['b'][sl], r['N'][sl]
            a, _, b = segs[k]
            first, last = (b, a) if rev else (a, b)
            if P:
                Pk, tk, bk, Nk = Pk[1:], tk[1:], bk[1:], Nk[1:]
            else:
                nodes_at.append((first, 0))
            P.append(Pk); Tg.append(tk); Bn.append(bk); Nn.append(Nk)
            nodes_at.append((last, sum(len(x) for x in P) - 1))
        P, Tg, Bn, Nn = np.vstack(P), unit(np.vstack(Tg)), unit(np.vstack(Bn)), unit(np.vstack(Nn))
        Q = P - c1 * Nn                                   # layer-1 mid-curve
        s = arclen(Q)
        # where the chain is cut: (arc position of the node, planes for the piece before, planes for the piece after)
        breaks = []
        ends = {}
        for j, (v, i) in enumerate(nodes_at):
            here = at[v]
            others = [o for o in here if o != c]
            dom = min(here, key=lambda o: rank[o])
            inner = 0 < j < len(nodes_at) - 1
            planes_before, planes_after, extend = [], [], 0.0
            if dom != c:                                   # stop at the edges of the dominant rib
                for kd in here[dom]:
                    rd = ribs[kd]; a, _, b = segs[kd]
                    d_away = rd['d'] if a == v else -rd['d']
                    nrm = np.array([-d_away[1], d_away[0]])
                    for side_pts, plist in ((-1, planes_before), (1, planes_after)):
                        if not inner and ((side_pts == -1 and j == 0) or (side_pts == 1 and j == len(nodes_at) - 1)):
                            continue
                        # direction of this chain's piece away from the node
                        ii = min(max(i + side_pts * 4, 0), len(Q) - 1)
                        dirp = unit((Q[ii] - Q[i])[:2])
                        sgn = 1.0 if nrm @ dirp > 0 else -1.0
                        m = np.array([*(sgn * nrm), 0.0])
                        plist.append((m, m[:2] @ X[v] + w, 'stop', X[v]))
            elif inner:                                    # dominant and passing through: mitre if it bends
                tin, tout = unit(Tg[max(i - 1, 0), :2]), unit(Tg[min(i + 1, len(Q) - 1), :2])
                bend = np.degrees(np.arccos(np.clip(tin @ tout, -1, 1)))
                if bend > MITRE_DEG:
                    mm = unit(tin + tout); m = np.array([*mm, 0.0])
                    planes_before.append((-m, -m[:2] @ X[v] + 0.5 * JOINT, 'mitre', X[v]))
                    planes_after.append((m, m[:2] @ X[v] + 0.5 * JOINT, 'mitre', X[v]))
            else:                                          # dominant chain ending at a junction: run over it
                if len(here) > 1:
                    extend = 0.5 * TILE_L
            if not inner:
                ends[j] = dict(node=v, planes=planes_after if j == 0 else planes_before, extend=extend)
            elif planes_before or planes_after:
                breaks.append((s[i], planes_before, planes_after, v))
        # pieces between breaks
        cuts = [(0.0, ends[0]['planes'], ends[0]['extend'], nodes_at[0][0])]
        for x, pb, pa, v in breaks:
            cuts.append((x, pb, pa, v))
        cuts.append((s[-1], ends[len(nodes_at) - 1]['planes'], ends[len(nodes_at) - 1]['extend'], nodes_at[-1][0]))
        for pi in range(len(cuts) - 1):
            x0, x1 = cuts[pi][0], cuts[pi + 1][0]
            start_planes = cuts[pi][1] if pi == 0 else cuts[pi][2]
            end_planes = cuts[pi + 1][1]
            ext0 = cuts[pi][2] if pi == 0 else 0.0
            ext1 = cuts[pi + 1][2] if pi + 1 == len(cuts) - 1 else 0.0
            v0, v1 = cuts[pi][3], cuts[pi + 1][3]
            planes = start_planes + end_planes
            # wall / window wall / floor ends
            for v, plist in ((v0, 'start'), (v1, 'end')):
                if cls[v] == 'S' and abs(X[v][0] - dg.WALL_X) < WALL_TOL:
                    pass                                    # the global wall cut does it
            lo, hi = piece_extent(Q, s, Bn, x0 - ext0, x1 + ext1, planes)
            if along:
                n_al = lay_along(Q, s, Tg, Nn, Bn, lo, hi, planes, c, pi, rank[c], gcuts, clip_by, tiles)
                info.append(dict(chain=c + 1, piece=pi, nodes=(v0, v1), length=float(hi - lo), n=n_al, joint=JOINT))
                continue
            n_full, jt, rest = layout_rib(hi - lo)
            pos, wid = [], []
            a = lo
            for m_ in range(n_full):
                pos.append(a + TILE_W / 2); wid.append(TILE_W); a += TILE_W + jt
            if rest > 0:
                pos.append(a + rest / 2); wid.append(rest)
            for ti, (xc, wd) in enumerate(zip(pos, wid)):
                C = at_arc(Q, s, [xc])[0]
                tt = unit(at_arc(Tg, s, [np.clip(xc, 0, s[-1])])[0])
                nn = unit(at_arc(Nn, s, [np.clip(xc, 0, s[-1])])[0]); nn = unit(nn - (nn @ tt) * tt)
                bb = np.cross(nn, tt)
                poly = np.array([[-TILE_L / 2, -wd / 2], [TILE_L / 2, -wd / 2], [TILE_L / 2, wd / 2], [-TILE_L / 2, wd / 2]])
                tl = Tile(1, f'C{c + 1:02d}', pi, ti, C, bb, np.cross(nn, bb), nn, poly, (rank[c], pi, ti))
                if wd < TILE_W - 1e-9:
                    tl.cut = True; tl.notes.append('end')
                for m, h, why, pv in planes:
                    if np.linalg.norm((C - np.r_[pv, C[2]])[:2]) < 0.45:
                        tl.clip(m, h, why)
                apply_global(tl, gcuts)
                if tl.ok_size():
                    tiles.append(tl)
            info.append(dict(chain=c + 1, piece=pi, nodes=(v0, v1), length=float(hi - lo), n=len(pos), joint=float(jt)))
    return tiles, info


def lay_along(Q, s, Tg, Nn, Bn, lo, hi, planes, c, pi, rank_c, gcuts, clip_by, out):
    """Two rows of tiles along a rib piece [lo, hi] of mid-curve Q: running bond (the rows shifted by half a tile), every
    tile cut by the node planes, square at the piece ends, by the wall / floor and by the shell outline."""
    pitch = TILE_L + JOINT
    poly0 = np.array([[-TILE_L / 2, -TILE_W / 2], [TILE_L / 2, -TILE_W / 2], [TILE_L / 2, TILE_W / 2], [-TILE_L / 2, TILE_W / 2]])
    S = s[-1]
    ends = []
    for x, sg in ((lo, 1.0), (hi, -1.0)):
        p = at_arc(Q, s, [np.clip(x, 0, S)])[0]; t = unit(at_arc(Tg, s, [np.clip(x, 0, S)])[0])
        m = sg * np.array([t[0], t[1], 0.0]); m = m / max(np.linalg.norm(m), 1e-12)
        ends.append((m, m @ p + (0.5 * JOINT if any(np.linalg.norm(pv - p[:2]) < 0.45 for _, _, _, pv in planes) else 0.0)))
    n = 0
    for row, y in enumerate((-(TILE_W + JOINT) / 2, (TILE_W + JOINT) / 2)):
        a = lo - 0.5 * pitch * row
        i = 0
        while a < hi:
            if a + TILE_L > lo:
                xs = np.clip(np.linspace(a, a + TILE_L, 9), 0, S)
                pts = at_arc(Q, s, xs)
                um = np.clip(a + TILE_L / 2, 0, S)
                nn = unit(at_arc(Nn, s, [um])[0]); bb = unit(at_arc(Bn, s, [um])[0])
                t0 = unit(at_arc(Tg, s, [um])[0]); t = unit(t0 - (t0 @ nn) * nn); g = np.cross(nn, t)
                if g @ bb < 0:
                    g = -g
                C = at_arc(Q, s, [um])[0] + (a + TILE_L / 2 - um) * t + y * g
                tl = Tile(2, f'A{c + 1:02d}', pi * 2 + row, i, C, t, g, nn, poly0.copy(), (rank_c, pi, row, i))
                for m, h in ends:
                    tl.clip(m, h, 'end')
                for m, h, why, pv in planes:
                    if np.linalg.norm((C - np.r_[pv, C[2]])[:2]) < 0.45:
                        tl.clip(m, h, why)
                apply_global(tl, gcuts)
                if clip_by is not None and len(tl.poly):
                    clip_by.clip(tl)
                if tl.ok_size():
                    out.append(tl); n += 1
                i += 1
            a += pitch
    return n


def piece_extent(Q, s, Bn, x0, x1, planes):
    """Arc range [lo, hi] of a rib piece: from where any part of the strip (centre or either edge) enters the kept side
    of the start planes to where it leaves the end planes."""
    xs = np.linspace(x0 - 0.2, x1 + 0.2, int((x1 - x0 + 0.4) / 0.002) + 2)
    C = at_arc(Q, s, xs); Bx = unit(at_arc(Bn, s, np.clip(xs, 0, s[-1])))
    ok_any = np.zeros(len(xs), bool)
    for y in (-TILE_L / 2, 0.0, TILE_L / 2):
        Pp = C + y * Bx
        ok = (xs >= x0 - 1e-9) & (xs <= x1 + 1e-9)
        for m, h, why, pv in planes:
            near = np.linalg.norm(Pp[:, :2] - pv, axis=1) < 0.45
            ok &= ~near | (Pp @ m >= h - 1e-9)
        ok_any |= ok
    if not ok_any.any():
        return x0, x0
    idx = np.where(ok_any)[0]
    return float(xs[idx[0]]), float(xs[idx[-1]])


def layout_rib(length):
    """Number of full tiles, joint width and leftover cut-tile width for a rib piece of the given length."""
    n = int(np.floor((length + JOINT) / (TILE_W + JOINT)))
    if n <= 0:
        return 0, JOINT, max(0.0, length)
    rest = length - n * TILE_W - (n - 1) * JOINT       # what is left after n tiles and n - 1 joints
    if rest <= JOINT:                                   # fits exactly (joints a little wider)
        jt = JOINT + rest / max(n - 1, 1) if n > 1 else JOINT
        return n, min(jt, JOINT_MAX), 0.0
    cut = rest - JOINT
    if cut >= PIECE_MIN_W:
        return n, JOINT, cut
    jt = JOINT + rest / max(n - 1, 1)
    if jt <= JOINT_MAX:
        return n, jt, 0.0
    return n, JOINT, cut


# ============================================================================================== exact distances
def closest_on_simplex(W):
    """Closest point to the origin of conv(W), W: k x 3 (k <= 4). Brute force over sub-simplices (Johnson)."""
    best = None
    k = len(W)
    for mask in range(1, 1 << k):
        idx = [i for i in range(k) if mask >> i & 1]
        S = W[idx]
        if len(idx) == 1:
            lam = np.array([1.0]); p = S[0]
        else:
            mm = len(idx)
            A = np.zeros((mm + 1, mm + 1)); A[:mm, :mm] = S @ S.T; A[:mm, mm] = 1.0; A[mm, :mm] = 1.0
            rhs = np.zeros(mm + 1); rhs[mm] = 1.0
            try:
                sol = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                continue
            lam = sol[:mm]
            if not np.isfinite(lam).all() or (lam <= 1e-12).any():
                continue
            p = lam @ S
        d2 = float(p @ p)
        if best is None or d2 < best[0] - 1e-20:
            best = (d2, idx, lam, p)
    return best


def tile_gap(A, B, shift=None):
    """Exact smallest distance between two tiles, part by part (GJK on every pair of convex prisms); B moved by
    shift."""
    best = np.inf
    for P in A.part_vertices():
        for Q in B.part_vertices():
            best = min(best, gjk(P, Q if shift is None else Q + shift)[0])
    return best


def gjk(A, B, maxit=60):
    """Minimum distance between the convex hulls of point sets A and B (GJK). Returns (distance, pA, pB);
    distance 0 when they overlap."""
    v = A[0] - B[0]
    Wp, Wi = [], []
    pA, pB = A[0], B[0]
    for _ in range(maxit):
        i = int(np.argmax(A @ -v)); j = int(np.argmin(B @ -v))
        w = A[i] - B[j]
        vv = float(v @ v)
        if vv - float(v @ w) <= 1e-12 * max(vv, 1e-12) + 1e-16 or any((i, j) == x for x in Wi):
            break
        Wp.append(w); Wi.append((i, j))
        best = closest_on_simplex(np.array(Wp))
        if best is None:
            break
        d2, idx, lam, p = best
        Wp = [Wp[t] for t in idx]; Wi = [Wi[t] for t in idx]
        v = p
        pA = sum(l * A[a] for l, (a, b) in zip(lam, Wi)); pB = sum(l * B[b] for l, (a, b) in zip(lam, Wi))
        if len(Wp) == 4 or d2 < 1e-18:
            return 0.0, pA, pB
    return float(np.linalg.norm(v)), pA, pB


def qp_distance(A, B):
    """Reference: the same distance as a small quadratic programme (SLSQP), for validating gjk()."""
    from scipy.optimize import minimize
    n, m = len(A), len(B)
    def f(x):
        p = x[:n] @ A - x[n:] @ B; return p @ p
    def jac(x):
        p = x[:n] @ A - x[n:] @ B; return np.r_[2 * A @ p, -2 * B @ p]
    cons = [{'type': 'eq', 'fun': lambda x: x[:n].sum() - 1}, {'type': 'eq', 'fun': lambda x: x[n:].sum() - 1}]
    x0 = np.r_[np.full(n, 1 / n), np.full(m, 1 / m)]
    res = minimize(f, x0, jac=jac, bounds=[(0, 1)] * (n + m), constraints=cons, method='SLSQP',
                   options=dict(ftol=1e-16, maxiter=500))
    return float(np.sqrt(max(res.fun, 0.0)))


# ============================================================================================== collision check and repair
def padded_vertices(tiles):
    Vs = [t.vertices() for t in tiles]
    n = max(len(v) for v in Vs)
    out = np.empty((len(tiles), n, 3))
    for i, v in enumerate(Vs):
        out[i, :len(v)] = v; out[i, len(v):] = v[0]
    return out, Vs


def candidate_pairs(tiles, Vpad):
    C = np.array([t.centre for t in tiles])
    rad = np.linalg.norm(Vpad - C[:, None], axis=2).max(1)
    tree = cKDTree(C)
    pairs = np.array(sorted(tree.query_pairs(2 * rad.max() + max(JOINT_MIN, BED_MIN))), int).reshape(-1, 2)
    if len(pairs) == 0:
        return pairs
    L = np.array([t.layer for t in tiles])
    dl = np.abs(L[pairs[:, 0]] - L[pairs[:, 1]])
    gap = np.where(dl == 0, JOINT_MIN, BED_MIN)
    dc = np.linalg.norm(C[pairs[:, 0]] - C[pairs[:, 1]], axis=1)
    keep = (dl <= 1) & (dc <= rad[pairs[:, 0]] + rad[pairs[:, 1]] + gap)
    return pairs[keep]


def sat_lower_bound(tiles, Vpad, pairs):
    """Separation of each pair along a few axes (both normals, both long and short axes, the centre line): a lower
    bound of the true distance. Pairs whose bound already clears the gap need no exact test."""
    i, j = pairs[:, 0], pairs[:, 1]
    C = np.array([t.centre for t in tiles])
    ax = [np.array([t.n for t in tiles]), np.array([t.t for t in tiles]), np.array([t.g for t in tiles])]
    axes = [a[i] for a in ax] + [a[j] for a in ax] + [unit(C[j] - C[i])]
    best = np.full(len(pairs), -np.inf)
    for a in axes:
        pi = np.einsum('pkc,pc->pk', Vpad[i], a); pj = np.einsum('pkc,pc->pk', Vpad[j], a)
        sep = np.maximum(pj.min(1) - pi.max(1), pi.min(1) - pj.max(1))
        best = np.maximum(best, sep)
    return best


def edge_axes(tile):
    """Outward in-plane normals of the tile outline edges, in 3D."""
    P = tile.poly; out = []
    for k in range(len(P)):
        e = P[(k + 1) % len(P)] - P[k]
        if np.linalg.norm(e) < 1e-9:
            continue
        nrm2 = unit(np.array([e[1], -e[0]]))
        out.append(nrm2[0] * tile.t + nrm2[1] * tile.g)
    return out


def repair_in_layer(keep, cut, VA, VB):
    """Cut tile `cut` so that it clears tile `keep` by JOINT: along the in-plane axis that removes the least."""
    best = None
    cB = cut.centre
    for a in edge_axes(keep) + edge_axes(cut):
        a = a - (a @ cut.n) * cut.n
        if np.linalg.norm(a) < 0.3:
            continue
        a = unit(a)
        if (cB - keep.centre) @ a < 0:
            a = -a
        h = (VA @ a).max() + JOINT
        trial = cut.poly
        aa, bb = a @ cut.t, a @ cut.g
        c = h - a @ cB + 0.5 * TILE_T * abs(a @ cut.n)
        Pn = clip_halfplane(trial, aa, bb, c)
        lost = cut.area() - poly_area(Pn)
        if best is None or lost < best[0]:
            best = (lost, a, h)
    if best is None:
        cut.poly = np.zeros((0, 2)); return
    cut.clip(best[1], best[2], 'clash')


def min_lift(lo, up):
    """Smallest move of `up` along its normal that leaves BED_MIN between the two prisms (bisection on GJK)."""
    Vl, Vu = lo.vertices(), up.vertices()
    a, b = 0.0, max((Vl @ up.n).max() - (Vu @ up.n).min() + BED_MIN, 0.0)
    if tile_gap(lo, up) >= BED_MIN:
        return 0.0
    for _ in range(30):
        m = 0.5 * (a + b)
        if tile_gap(lo, up, m * up.n) >= BED_MIN:
            b = m
        else:
            a = m
        if b - a < 1e-4:
            break
    return b


def mitre_pair(A, B, done):
    """Two rib tiles of different ribs ending at the same face (node or foot) that clash: both cut on the mitre plane of
    the two ribs there, the plane through the face centre that halves the angle between the two rib directions (as
    at a pipe junction), half a joint off it on each side. Each pair is mitred once; a pair still clashing after it
    is cut the usual way. Returns True when the pair was mitred now."""
    ea, eb = getattr(A, 'ends', None), getattr(B, 'ends', None)
    if ea is None or eb is None or (id(A), id(B)) in done:
        return False
    if A.region == B.region:                           # two neighbours along a twisted rib: a wedge joint, both cut
        if A.course != B.course or abs(A.index - B.index) != 1:     # on the plane halfway between them (the
            return False                               # joint opens on one side, at least the minimum on the other)
        a, b = (A, B) if A.index < B.index else (B, A)
        d = b.centre - a.centre
        ga, gb = a.g * np.sign(a.g @ d), b.g * np.sign(b.g @ d)
        m = unit(ga + gb)
        p0 = 0.5 * (a.centre + b.centre)
        h = 0.5 * JOINT_MIN + 3e-4
        b.clip(m, m @ p0 + h, 'wedge joint')
        a.clip(-m, -m @ p0 + h, 'wedge joint')
        done.update(((id(A), id(B)), (id(B), id(A))))
        return True
    common = set(ea) & set(eb)
    if not common:
        return False
    key = min(common, key=lambda k_: np.linalg.norm(ea[k_][0] - A.centre) + np.linalg.norm(eb[k_][0] - B.centre))
    (c, da), (_, db) = ea[key], eb[key]
    m = da - db
    if np.linalg.norm(m) < 1e-6:
        return False
    m = unit(m)
    A.clip(m, m @ c + 0.5 * JOINT, 'mitre')
    B.clip(-m, -m @ c + 0.5 * JOINT, 'mitre')
    done.update(((id(A), id(B)), (id(B), id(A))))
    return True


def check_and_repair(tiles, max_rounds=8, log=print):
    """Exact pairwise check; cut (same layer) or lift (layer above) until no pair is below the minimum gap."""
    history, mitred = [], set()
    for rnd in range(max_rounds):
        tiles = [t for t in tiles if t.ok_size()]
        Vpad, Vs = padded_vertices(tiles)
        pairs = candidate_pairs(tiles, Vpad)
        lb = sat_lower_bound(tiles, Vpad, pairs)
        L = np.array([t.layer for t in tiles])
        need = np.where(L[pairs[:, 0]] == L[pairs[:, 1]], JOINT_MIN, BED_MIN)
        todo = pairs[lb < need - 1e-9]
        bad = []
        for i, j in todo:
            dist = gjk(Vs[i], Vs[j])[0]               # (the hulls; if those are too close, part by part)
            if dist < JOINT_MIN and (len(tiles[i].parts) > 1 or len(tiles[j].parts) > 1):
                dist = tile_gap(tiles[i], tiles[j])
            g = JOINT_MIN if tiles[i].layer == tiles[j].layer else BED_MIN
            if dist < g - 1e-9:
                bad.append((i, j, dist))
        history.append(dict(round=rnd, tiles=len(tiles), pairs=len(pairs), exact=len(todo), failing=len(bad)))
        log(f'   round {rnd}: {len(tiles)} tiles, {len(pairs)} candidate pairs, {len(todo)} exact tests, {len(bad)} below the gap')
        if not bad:
            return tiles, history
        bad.sort(key=lambda b: b[2])
        touched = set()
        for i, j, dist in bad:
            if i in touched or j in touched:
                continue
            A, Bt = tiles[i], tiles[j]
            if A.layer == Bt.layer and mitre_pair(A, Bt, mitred):
                touched.update((i, j))
            elif A.layer == Bt.layer:
                keep, cut = (A, Bt) if A.prio <= Bt.prio else (Bt, A)
                repair_in_layer(keep, cut, keep.vertices(), cut.vertices())
                if 'by same layer' not in cut.notes:
                    cut.notes.append('by same layer')
                touched.add(i if cut is A else j)
            else:
                lo, up = (A, Bt) if A.layer < Bt.layer else (Bt, A)
                dz = min_lift(lo, up)
                if up.lift + dz > LIFT_MAX:            # a bed this thick is not mortar any more: cut the tile instead
                    repair_in_layer(lo, up, lo.vertices(), up.vertices())
                    if 'by layer below' not in up.notes:
                        up.notes.append('by layer below')
                else:
                    up.lift += dz + 2e-4
                    if 'lifted' not in up.notes:
                        up.notes.append('lifted')
                touched.add(i if up is A else j)
    return [t for t in tiles if t.ok_size()], history


TOP_CREASES = [                # petras 2026-12-01 "for these sharp creases it makes sense to have a seam": the creases of
    ((7.00, -2.535), (7.31, -2.483), (7.60, -2.460)),   # the top surface (normals turning more than 10 deg within 6 cm),
    ((4.772, -2.12), (4.755, -2.27), (4.745, -2.42)),   # from the node 91 foot up the arm and from the foot at the waist;
]                              # each a parabola through 3 points (plan). The top tiles are cut on them, a joint apart.
CREASE_SPLIT_DEG = 8.0   # a top tile over a network seam kinked more than this is split on the seam, each half bedded


def crease_segments(lines, step=0.02):
    """The plan segments (about step long) of the crease lines, each one parabola through its three points."""
    segs = []
    for A, B, C in lines:
        A, B, C = (np.asarray(x, float) for x in (A, B, C))
        Bc = 2 * B - 0.5 * (A + C)                     # (the control point that puts the parabola through B)
        L = np.linalg.norm(B - A) + np.linalg.norm(C - B)
        t = np.linspace(0, 1, max(int(L / step), 2) + 1)
        E = bern2t_local(t) @ np.array([A, Bc, C])
        segs += [(E[i], E[i + 1]) for i in range(len(E) - 1)]
    return segs


def split_on_creases(M, tiles, layer, log=print, segs=None, NS=None):
    """Top tiles over a kinked seam of the network (a rib edge where patch and rib quad meet at an angle), or over a
    crease line of the top surface (segs, with the surface NS): each is cut on the seam (half a joint off it on each
    side) and every piece bedded on its own side (best-fit plane of the layer's level surface under it), instead of
    one flat tile bridging the kink."""
    NS = NS if NS is not None else net_surface(M)
    if NS is None:
        return tiles
    if segs is not None:
        return split_tiles_on(NS, tiles, layer, segs, 'crease seam', log)
    segs = []                                          # (a, b, kink deg) of the seam pieces, in plan
    t = np.linspace(0, 1, 41)
    for (kind, k), CV in M['net']['CV'].items():
        if kind != 'q':
            continue
        for row in (0, 1):
            E = (bern2t_local(t) @ CV[:, row])[:, :2]
            out = unit(np.gradient(E, axis=0) @ np.array([[0, -1], [1, 0]]))
            out = out if row == 0 else -out
            Ni = NS.normal(E - 0.02 * out); No = NS.normal(E + 0.02 * out)
            ang = np.degrees(np.arccos(np.clip(np.einsum('ij,ij->i', Ni, No), -1, 1)))
            for i in range(len(E) - 1):
                if max(ang[i], ang[i + 1]) > CREASE_SPLIT_DEG:
                    segs.append((E[i], E[i + 1]))
    return split_tiles_on(NS, tiles, layer, segs, f'kinked seams (over {CREASE_SPLIT_DEG:.0f} deg)', log)


def split_tiles_on(NS, tiles, layer, segs, what, log=print):
    """Every tile of the layer that a seam segment (plan) runs through cut on it, half a joint off it on each side,
    and each piece bedded on its own side."""
    if not segs:
        return tiles
    mids = cKDTree(np.array([0.5 * (a + b) for a, b in segs]))
    out_tiles, n_split = [], 0
    for tl in tiles:
        if tl.layer != layer:
            out_tiles.append(tl); continue
        c0 = tl.C - OFFSET[layer] * tl.n
        near = mids.query_ball_point(c0[:2], 0.12)
        if not near:
            out_tiles.append(tl); continue
        A = np.array([segs[i][0] for i in near]); B = np.array([segs[i][1] for i in near])
        L3 = lambda P: NS.point(P) + OFFSET[layer] * NS.normal(P)
        A3, B3 = L3(A), L3(B)
        a2 = np.c_[(A3 - tl.centre) @ tl.t, (A3 - tl.centre) @ tl.g]; b2 = np.c_[(B3 - tl.centre) @ tl.t, (B3 - tl.centre) @ tl.g]
        P = tl.poly
        hit = None
        for p, q in zip(a2, b2):
            d = q - p; m = np.array([-d[1], d[0]]) / max(np.linalg.norm(d), 1e-12)
            s = P @ m - p @ m
            if s.min() < -0.01 and s.max() > 0.01:     # the seam line runs through the tile
                hit = (m, p @ m); break
        if hit is None:
            out_tiles.append(tl); continue
        m, h = hit
        for sgn in (1.0, -1.0):
            parts = []
            for part in tl.parts:
                if len(part) < 3:
                    continue
                Q = clip_halfplane(part, sgn * m[0], sgn * m[1], sgn * h + 0.5 * JOINT)
                if len(Q) >= 3 and poly_area(Q) > 1e-6:
                    parts.append(Q)
            if not parts:
                continue
            nt = Tile(tl.layer, tl.region, tl.course, tl.index, tl.C, tl.t, tl.g, tl.n, parts[0], tl.prio + (sgn,))
            nt.parts = parts; nt.notes = list(tl.notes) + ['crease']; nt.cut = True; nt.lift = tl.lift
            bed_part(NS, nt, layer)
            if nt.ok_size():
                out_tiles.append(nt)
        n_split += 1
    log(f'layer {layer}: {n_split} tiles split on {what}, each piece bedded on its side')
    return out_tiles


def bern2t_local(t):
    t = np.asarray(t, float)
    return np.column_stack([(1 - t) ** 2, 2 * t * (1 - t), t ** 2])


def bed_part(NS, tl, layer):
    """Turn and move a (cut) tile onto the best-fit plane of its layer's level surface under its outline."""
    G = np.vstack([p for p in tl.parts if len(p) >= 3])
    G = np.vstack([G, G.mean(0)[None]])
    P = tl.centre + np.outer(G[:, 0], tl.t) + np.outer(G[:, 1], tl.g)
    xy = P[:, :2].copy()
    for _ in range(3):
        Q, N = NS.point(xy), NS.normal(xy)
        d = np.einsum('ij,ij->i', P - Q, N)
        xy = (P - d[:, None] * N)[:, :2]
    Bp = Q + OFFSET[layer] * N
    c = Bp.mean(0)
    nn = np.linalg.svd(Bp - c)[2][2]
    nn = nn if nn @ tl.n > 0 else -nn
    if np.degrees(np.arccos(np.clip(nn @ tl.n, -1, 1))) > 30:
        return
    T = unit(tl.t - (tl.t @ nn) * nn); Gv = np.cross(nn, T)
    C_new = tl.C + ((c - tl.C) @ nn) * nn               # the old centre moved onto the plane
    new_parts = []
    for part in tl.parts:                              # the outline carried over into the new plane
        V3 = tl.C + np.outer(part[:, 0], tl.t) + np.outer(part[:, 1], tl.g)
        new_parts.append(np.c_[(V3 - C_new) @ T, (V3 - C_new) @ Gv])
    tl.C, tl.t, tl.g, tl.n, tl.parts = C_new, T, Gv, nn, new_parts


def fill_holes(M, tiles, layer, R, gcuts, h=0.005, min_area=5e-4, log=print):
    """Close the open spots a layer still has (wider than a 15 mm joint, larger than min_area): seen from above at the
    layer's level, every spot gets the tiles of its nearest course carried on over it (running bond, the same
    frame, each bedded on the network), cut to the outline; the collision repair then trims them against their
    neighbours with a joint. Returns the new tiles."""
    from scipy import ndimage
    NS = (getattr(R, 'fit_surf', None) if layer == R.layer else None) or net_surface(M)
    mine = [t for t in tiles if t.layer == layer]
    if NS is None or not mine:
        return []
    P0 = np.vstack([P for P, _, _ in R.loops])
    lo = P0.min(0) - 0.1; hi = P0.max(0) + 0.1
    nx, ny = int((hi[0] - lo[0]) / h) + 1, int((hi[1] - lo[1]) / h) + 1
    X, Y = np.meshgrid(lo[0] + h * np.arange(nx), lo[1] + h * np.arange(ny))
    G = np.c_[X.ravel(), Y.ravel()]
    up = lambda P: (NS.point(P) + OFFSET[layer] * NS.normal(P))[:, :2]
    dom = np.zeros(len(G), bool)
    for li, (P, _, _) in enumerate(R.loops):
        inside = Path(up(P)).contains_points(G)
        dom = inside if li == 0 else dom ^ inside
    dom = ndimage.binary_erosion(dom.reshape(ny, nx), iterations=int(0.015 / h))
    cov = np.zeros((ny, nx), bool)
    cen = []
    for t in mine:
        for part in t.parts:
            if len(part) < 3:
                continue
            Q = (t.centre + np.outer(part[:, 0], t.t) + np.outer(part[:, 1], t.g))[:, :2]
            a, b = Q.min(0), Q.max(0)
            ix = slice(max(0, int((a[0] - lo[0]) / h)), int((b[0] - lo[0]) / h) + 2)
            iy = slice(max(0, int((a[1] - lo[1]) / h)), int((b[1] - lo[1]) / h) + 2)
            sub = np.c_[X[iy, ix].ravel(), Y[iy, ix].ravel()]
            cov[iy, ix] |= Path(Q).contains_points(sub).reshape(X[iy, ix].shape)
        cen.append(t.centre[:2])
    hole = dom & (ndimage.distance_transform_edt(~cov) * h > 0.0075)
    lab, n = ndimage.label(hole)
    if not n:
        return []
    tree = cKDTree(np.array(cen))
    full = np.array([[-TILE_L / 2, -TILE_W / 2], [TILE_L / 2, -TILE_W / 2], [TILE_L / 2, TILE_W / 2], [-TILE_L / 2, TILE_W / 2]])
    new, laid = [], set()
    for c in range(1, n + 1):
        yy, xx = np.where(lab == c)
        if len(yy) * h * h < min_area:
            continue
        pts = np.c_[lo[0] + h * xx, lo[1] + h * yy]
        ref = mine[tree.query(pts.mean(0))[1]]
        hp = Path(np.array([[0, 0]]))
        done = set()
        for p in pts[:: max(1, len(pts) // 60)]:
            d = np.array([(np.r_[p, ref.centre[2]] - ref.centre) @ ref.t, (np.r_[p, ref.centre[2]] - ref.centre) @ ref.g])
            j = int(np.round(d[1] / PITCH))
            sh = 0.5 * (TILE_L + JOINT) * (j % 2)
            i = int(np.round((d[0] - sh) / (TILE_L + JOINT)))
            if (i, j) in done:
                continue
            done.add((i, j))
            C = ref.centre + (sh + i * (TILE_L + JOINT)) * ref.t + j * PITCH * ref.g
            xy = C[:2][None]
            for _ in range(3):                         # its foot on the network, the tile on the layer above it
                Q, N = NS.point(xy), NS.normal(xy)
                xy = (C[None] - ((C[None] - Q) @ N[0])[:, None] * N)[:, :2]
            nn = N[0]; T = unit(ref.t - (ref.t @ nn) * nn)
            tl = Tile(layer, ref.region, ref.course, 900 + len(new), Q[0] + OFFSET[layer] * nn, T, np.cross(nn, T), nn,
                      full.copy(), (9999, c, i, j))
            R.clip(tl)
            apply_global(tl, gcuts)
            key = tuple(np.round(tl.C, 3))
            if tl.ok_size() and on_network(NS, tl) and key not in laid:   # (two spots can ask for the same tile)
                laid.add(key)
                tl.cut = True
                tl.notes.append('fill')
                new.append(tl)
    log(f'layer {layer}: {n} open spots, {len(new)} tiles laid over the larger ones')
    return new


def final_gaps(tiles):
    """Smallest exact gap of every tile to its neighbours, in its layer and to the layer below."""
    Vpad, Vs = padded_vertices(tiles)
    pairs = candidate_pairs(tiles, Vpad)
    L = np.array([t.layer for t in tiles])
    out_in, out_bed = [], []
    for i, j in pairs:
        dist = gjk(Vs[i], Vs[j])[0]
        if dist < 0.02 and (len(tiles[i].parts) > 1 or len(tiles[j].parts) > 1):
            dist = tile_gap(tiles[i], tiles[j])
        (out_in if L[i] == L[j] else out_bed).append(dist)
    return np.array(out_in), np.array(out_bed), len(pairs)


# ============================================================================================== main
def build_fields(log=print):
    t0 = time.time()
    M = build_geometry()
    gcuts = global_cuts(M)
    strips = free_strips(M)
    log(f'free half strips: {len(strips)}, mitred corners: {sum(1 for s in strips.values() for e in s["ends"].values() if e and e["kind"] == "mitre") // 2}')
    surf = Surface(M, strips)
    top = shell_region(M, strips, surf)
    if TOP_FIT:
        fit_top_surface(top, log)
    heat_field(top)
    if TOP_STRIPES:
        stripe_pattern(top)
    rep = field_report(top, H_MESH_TOP)
    log(f'  top: {len(top.V)} vertices, courses {top.how}; |grad d| median {rep["median"]:.3f}, within 2 %: {rep["within_2pc"]:.0%}')
    net = geodesic_network(M, strips, surf, log=log) if (RIB_ALONG == 'all' and not USE_SCHEME) else None
    regions = {}
    for f in sorted(M['patches']):
        R = patch_region(M, f, strips, surf, top=top, net=net)
        heat_field(R)
        if PATCH_COURSES == 'best' and M.get('scheme_pieces') is not None:
            R = best_source(M, f, strips, surf, top, net, gcuts, R, log)
        rep = field_report(R)
        log(f'  F{f}: {len(R.V)} vertices, courses {R.how}; |grad d| median {rep["median"]:.3f}, within 2 %: {rep["within_2pc"]:.0%}')
        regions[f] = R
    log(f'fields done ({time.time() - t0:.1f} s)')
    return dict(M=M, strips=strips, surf=surf, regions=regions, top=top, gcuts=gcuts, net=net)


def fill_score(R, gcuts):
    """How clean a fill is: the tile area lost to cuts (in tiles) plus one tile for every small piece (under 40 %)."""
    tl = tile_courses(R, gcuts)
    full = TILE_L * TILE_W
    a = np.array([t.area() / full for t in tl])
    return float(np.sum(1 - a) + np.sum(a < 0.4)), len(tl), int(np.sum(a < 0.999)), int(np.sum(a < 0.4))


def best_source(M, f, strips, surf, top, net, gcuts, R0, log=print):
    """Layer-2 fill of patch f with the courses started at each side in turn (sides at least 0.3 m long); keeps the
    cleanest (least tile area cut away, fewest small pieces)."""
    sides = R0.sides
    best = (fill_score(R0, gcuts), R0)
    for i, sd in enumerate(sides):
        if sd['length'] < 0.3:
            continue
        R = patch_region(M, f, strips, surf, top=top, net=net, force=i)
        if R.how == R0.how:
            continue
        heat_field(R)
        sc = fill_score(R, gcuts)
        if sc[0] < best[0][0]:
            best = (sc, R)
    (s, n, ncut, nsmall), R = best
    s0 = fill_score(R0, gcuts)
    if log and R is not R0:
        log(f'  F{f}: courses {R.how} instead of {R0.how}: cut area {s0[0]:.1f} -> {s:.1f} tiles, small pieces {s0[3]} -> {nsmall}')
    return R


def bed_spread(R, tl):
    """How far the layer surface under the tile's (cut) outline departs from the tile's mid-plane: max - min of the
    offset along the tile normal, sampled on a 7 x 3 grid clipped to the outline. The mortar bed takes this up."""
    if getattr(R, 'vtree', None) is None:
        R.vtree = cKDTree(R.V)
    G = np.array([[a, b] for a in np.linspace(-0.5, 0.5, 7) for b in np.linspace(-0.5, 0.5, 3)]) * [TILE_L, TILE_W]
    G = G[Path(tl.poly).contains_points(G, radius=1e-6)] if len(tl.poly) >= 3 else G[:0]
    if len(G) < 3:
        return 0.0
    P = tl.C + np.outer(G[:, 0], tl.t) + np.outer(G[:, 1], tl.g)
    dist, idx = R.vtree.query(P)
    ok = dist < 0.04
    if ok.sum() < 3:
        return 0.0
    Q, N = R.V[idx[ok]], R.N[idx[ok]]
    s = np.einsum('ij,ij->i', Q - P[ok], N) / np.maximum(N @ tl.n, 0.3)
    return float(s.max() - s.min())



def convex_part(R):
    """The convex polygon to cut a tile to from the (maybe concave) piece R of it: R itself when convex, else R cut
    at its sharpest reflex vertex along one of the two edges there (the larger side kept), until convex. The piece
    only shrinks, never grows past the outline."""
    for _ in range(len(R)):
        n = len(R)
        if n < 3:
            return R
        cr = np.array([dg.cross2(R[i] - R[i - 1], R[(i + 1) % n] - R[i]) for i in range(n)])
        bad = np.flatnonzero(cr < -1e-12)
        if not len(bad):
            return R
        i = bad[np.argmin(cr[bad])]                     # the sharpest reflex vertex: keep the larger side of it
        best = None
        for e0, e1 in ((R[i - 1], R[i]), (R[i], R[(i + 1) % n])):
            d = e1 - e0
            if np.linalg.norm(d) < 1e-12:
                continue
            m = np.array([-d[1], d[0]])
            piece = clip_halfplane(R, m[0], m[1], m @ e0)
            if best is None or poly_area(piece) > poly_area(best):
                best = piece
        R = best if best is not None else R[np.arange(n) != i]
    return R


def cut_to_face(tl, Q3):
    """Cut a tile to a face outline Q3 (CCW seen from above, 3d points at the tile's layer): the outline projected into
    the tile plane, intersected with the tile (Sutherland-Hodgman, the tile as the convex clipper), kept convex."""
    X = np.c_[(Q3 - tl.C) @ tl.t, (Q3 - tl.C) @ tl.g]
    if poly_area(X) < 0:
        X = X[::-1]
    R, P = X, tl.poly
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        d = b - a
        R = clip_halfplane(R, -d[1], d[0], -d[1] * a[0] + d[0] * a[1])   # also right for a concave R
        if len(R) < 3:
            tl.poly = R
            return False
    R = convex_part(dedupe2(R))
    if len(R) < 3:
        tl.poly = R
        return False
    if abs(poly_area(R) - poly_area(P)) > 1e-9:
        tl.poly, tl.cut = R, True
        if 'face' not in tl.notes:
            tl.notes.append('face')
    return True


def dedupe2(R, tol=1e-7):
    if len(R) == 0:
        return R
    keep = [R[0]]
    for p in R[1:]:
        if np.linalg.norm(p - keep[-1]) > tol:
            keep.append(p)
    if len(keep) > 1 and np.linalg.norm(keep[0] - keep[-1]) <= tol:
        keep.pop()
    return np.array(keep)

def skeleton_rib_layer(M, gcuts, layer=1):
    """A rib layer on the skeleton. Layer 1: one tile across the rib in every cell of every edge quad, turned to the
    cell's mid-line (the joints fan out over a skewed quad), cut to the cell less half the minimum joint. Layer 2: two
    rows of tiles along the rib, a joint between them, the rows staggered by half a tile, cut to the quad less half a
    joint at its ends. The node faces and leg feet are filled by carrying the tiles of the ribs that end there on into
    them, one rib after the other (at a node the rib whose chain runs on through it first, then by length); each
    later rib butts against the bands of the earlier ones, a joint off their edge."""
    import copy
    S, sk, strips, segs = M['S'], M['skeleton'], M['scheme_strips'], M['segs']
    if M.get('net') is not None:                       # petras: the tiles on the network surfaces themselves (the ribs'
        S = net_surface(M)                             # ruled quads, the patches), not on a height field refitted to them
    c1 = OFFSET[layer]
    lo = c1 - TILE_T / 2                               # the underside level: on the falsework for layer 1

    def seat(tl):
        """Bed the tile on its level: turned to the plane that best fits the offset surface under its outline (least
        squares), then moved along that normal. Layer 1 rests on the falsework: its underside touches the surface at
        the lowest point (no point below it, the rest a thin gap the mortar fills). Layer 2 is centred on its level
        (the bed to layer 1 is then checked and lifted where too thin)."""
        G = np.array([[a, b] for a in np.linspace(-0.5, 0.5, 7) for b in np.linspace(-0.5, 0.5, 3)]) * [TILE_L, TILE_W]
        G = np.vstack([tl.poly, G[Path(tl.poly).contains_points(G)]])
        level = lo if layer == 1 else c1 - TILE_T / 2
        for _ in range(2):
            P = tl.centre + np.outer(G[:, 0], tl.t) + np.outer(G[:, 1], tl.g) - 0.5 * TILE_T * tl.n
            xy = P[:, :2].copy()
            for _ in range(3):
                Q, N = S.point(xy), S.normal(xy)
                d = np.einsum('ij,ij->i', P - Q, N)
                xy = (P - d[:, None] * N)[:, :2]
            B = Q + level * N                          # the level surface under the outline
            c = B.mean(0)
            nn = np.linalg.svd(B - c)[2][2]
            nn = nn if nn @ tl.n > 0 else -nn
            if np.degrees(np.arccos(np.clip(nn @ tl.n, -1, 1))) > 20:
                break                                  # a footprint over a fold: keep the tile as laid
            T = unit(tl.t - (tl.t @ nn) * nn)
            tl.C = tl.C + ((c - tl.centre) @ nn + 0.5 * TILE_T) * nn       # underside on the plane through c
            tl.t, tl.n = T, nn
            tl.g = np.cross(nn, T)
        P = tl.centre + np.outer(G[:, 0], tl.t) + np.outer(G[:, 1], tl.g) - 0.5 * TILE_T * tl.n
        xy = P[:, :2].copy()
        for _ in range(3):
            Q, N = S.point(xy), S.normal(xy)
            d = np.einsum('ij,ij->i', P - Q, N)
            xy = (P - d[:, None] * N)[:, :2]
        tl.C = tl.C + ((level - d.min()) if layer == 1 else (level - d.mean())) * tl.n
    rect = lambda wd: np.array([[-TILE_L / 2, -wd / 2], [TILE_L / 2, -wd / 2], [TILE_L / 2, wd / 2], [-TILE_L / 2, wd / 2]])

    def tile(xy, dplan, region, course, index, prio):
        """A whole tile centred over plan point xy, its long side along the plan direction dplan."""
        T = unit(S.lift(xy[None], dplan[None])[0])
        nn = S.normal(xy[None])[0]; nn = unit(nn - (nn @ T) * T)
        return Tile(layer, region, course, index, S.point(xy[None])[0] + c1 * nn, T, np.cross(nn, T), nn, rect(TILE_W), prio)

    def layer_pts(xy):
        return S.point(xy) + c1 * S.normal(xy)

    def outline(P2, mask, setback):
        """Plan polygon P2 (CCW) at the layer level, the edges in mask moved in by setback (each corner the crossing
        of its two moved edges)."""
        return layer_pts(inset(P2, mask, setback))

    def keep(tl, out):
        if not tl.ok_size():
            return
        seat(tl)                                       # bedded first, then cut by the floor and facade planes
        apply_global(tl, gcuts)
        if tl.ok_size():
            out.append(tl)

    tiles = []
    if 'rib_rank' not in M:
        apply_hierarchy(M)
    chain_of, rib_rank = M['chain_of'], M.get('rib_rank', {})

    def face_ins(key, P):
        """The ribs ending at face P: ((runs on through, length), k, end), the rib whose chain runs on first."""
        ins = []
        for k, q in sk['quads'].items():
            for end, R_ in ((0, q['rulings'][0]), (1, q['rulings'][-1])):
                if max(dist_to_outline(p, P) for p in R_[[0, -1]]) > 1e-6:
                    continue
                through = 0
                if key[0] == 'node':
                    through = sum(1 for k2 in sk['quads'] if k2 != k and chain_of.get(k2) == chain_of.get(k)
                                  and key[1] in (segs[k2][0], segs[k2][2]))
                ins.append(((-rib_rank.get(k, 9), through, M['ribs'][k]['L']), k, end))
        ins.sort(key=lambda x: x[0], reverse=True)
        return ins

    row_axes = {}                                      # layer 2 with LINE_ROWS: rib -> {fraction of the width: plan axis}
    node_end, cellxy = {}, {}                          # (rib, end) -> node face it ends at; (rib, cell) -> plan centre, across
    if layer == 1 and NODE_THROUGH:
        for key, P in sk['faces'].items():
            if key[0] != 'node':
                continue
            P = dedupe2(np.asarray(P, float), tol=1e-4)
            for _, k, end in face_ins(key, P):
                node_end[(k, end)] = key
    foot_end, ground_feet = set(), set()                # (rib, end) at a leg foot on the floor (FOOT_GROUND)
    if FOOT_GROUND:
        for key, P in sk['faces'].items():
            P = dedupe2(np.asarray(P, float), tol=1e-4)
            if key[0] == 'foot' and S.point(P)[:, 2].max() < GROUND_Z:
                ground_feet.add(key)
                for _, k, end in face_ins(key, P):
                    foot_end.add((k, end))
    ROW = 0.5 * (TILE_W + JOINT) / (2 * scheme_half())          # the row axes, as a fraction of the width off the centre
    for k, q in sk['quads'].items():
        rul, n, r = q['rulings'], q['n'], M['ribs'][k]
        R0, R1, L1, L0 = rul[0][0], rul[-1][0], rul[-1][-1], rul[0][-1]
        if layer == 1:
            sq = 0                                     # whole cells: the tile square to the rib, as one rigid piece
            for i, kind in enumerate(q['cells']):
                cell = [rul[i][0], rul[i + 1][0], rul[i + 1][-1], rul[i][-1]]
                if kind == 'wedge' and ((k, 0 if i == 0 else 1) in node_end or (k, 0 if i == 0 else 1) in foot_end):
                    continue                           # (at a node the rib is carried on by node_through, at a foot
                                                       # on the floor by whole tiles down to the floor)
                if kind == 'tile':
                    pr, pl = S.point(np.array([rul[i][0] * 0.5 + rul[i + 1][0] * 0.5, rul[i][-1] * 0.5 + rul[i + 1][-1] * 0.5]))
                    xy = np.mean(cell, axis=0)
                else:                                  # a wedge at a skewed end: the next square tile, cut to it
                    st = strips[k]; sc = arclen(S.point(st['grid'][len(st['grid']) // 2]))
                    s0 = np.interp(q['lo'] if i == 0 else q['hi'], st['u'], sc)
                    uc = np.interp(s0 + (-1 if i == 0 else 1) * (q['joint'] + TILE_W) / 2, sc, st['u'])
                    ends = np.array([[np.interp(uc, st['u'], st['grid'][row][:, c]) for c in range(2)] for row in (0, -1)])
                    pr, pl = S.point(ends)
                    xy = ends.mean(0)
                nn = S.normal(xy[None])[0]
                T = unit((pl - pr) - ((pl - pr) @ nn) * nn)
                tl = Tile(layer, f'R{k + 1:02d}', 0, i, S.point(xy[None])[0] + c1 * nn, T, np.cross(nn, T), nn, rect(TILE_W), (0, k, i))
                if kind == 'wedge' and not cut_to_face(tl, outline(cell, [False, True, False, True], 0.5 * q['joint'])):
                    continue
                if kind == 'tile':
                    cellxy[(k, i)] = (np.asarray(xy, float), unit((pl - pr)[:2]))
                keep(tl, tiles)
            continue
        # layer 2: two rows along; a row axis runs across the chords at a fixed fraction of the width
        nr = len(rul) - 1
        x = np.linspace(0, nr, 8 * nr + 1); i_ = np.arange(nr + 1)
        Rx = np.column_stack([np.interp(x, i_, np.array([p[0][c] for p in rul])) for c in range(2)])
        Lx = np.column_stack([np.interp(x, i_, np.array([p[-1][c] for p in rul])) for c in range(2)])
        Mx = 0.5 * (Rx + Lx)
        if LINE_ROWS and RIB_HIERARCHY:                # the row axes only: laid per rib line below (lay_line_rows)
            row_axes[k] = {f: Rx + f * (Lx - Rx) for f in (0.5 - ROW, 0.5 + ROW)}
            continue
        for row, f in ((0, 0.5 - ROW), (1, 0.5 + ROW)):
            A = Rx + f * (Lx - Rx)                    # the row axis in plan
            s = arclen(S.point(A))
            m_ = len(Mx) - 1
            if row == 0:                               # right row: the right edge, the end, the mid-line back, the end
                band = np.vstack([Rx, Mx[::-1]]); mask = [False] * m_ + [True] * (m_ + 2)
            else:                                      # left row: the mid-line, the end, the left edge back, the end
                band = np.vstack([Mx, Lx[::-1]]); mask = [True] * (m_ + 1) + [False] * m_ + [True]
            Q3 = outline(band, mask, 0.5 * JOINT)
            if M.get('net') is not None:               # the band's side on the bisector plane with the fill beyond
                side = np.arange(m_ + 1) if row == 0 else np.arange(m_ + 1, 2 * m_ + 2)
                P2 = inset(band, mask, 0.5 * JOINT)[side]
                out = -r['n'] if row == 0 else r['n']
                Q3[side] = S.point(P2) + c1 * seam_normal(S, P2, out) / np.maximum(
                    np.einsum('ij,ij->i', seam_normal(S, P2, out), S.normal(P2 - 0.02 * out)), 0.5)[:, None]
            start = -0.5 * (TILE_L + JOINT) * row      # stagger the rows by half a tile
            j = -1                                     # from one tile before the end ruling to one past the other:
            while start + j * (TILE_L + JOINT) < s[-1] + TILE_L:     # a skewed end is filled by the cut pieces
                sc = start + JOINT / 2 + TILE_L / 2 + j * (TILE_L + JOINT)
                scc = min(max(sc, 0.0), s[-1])
                d = np.array([np.interp(min(scc + 0.01, s[-1]), s, A[:, c]) - np.interp(max(scc - 0.01, 0), s, A[:, c]) for c in range(2)])
                xy = np.array([np.interp(scc, s, A[:, c]) for c in range(2)]) + (sc - scc) * unit(d)   # straight on past the ends
                tl = tile(xy, d, f'R{k + 1:02d}', row, j, (0, k, row, j))
                if cut_to_face(tl, Q3):
                    keep(tl, tiles)
                j += 1

    # faces: carry the ribs on into them
    end_pts = []
    for q in sk['quads'].values():
        end_pts += [q['rulings'][0], q['rulings'][-1]]
    end_tree = cKDTree(np.vstack(end_pts))
    chain_of = M['chain_of']

    def band_cut(tl, kk, keep_xy):
        """Cut tile tl to the outside of rib kk's band, a joint off the band edge on the side of plan point keep_xy."""
        r, st = M['ribs'][kk], strips[kk]
        side = (keep_xy - r['A']) @ r['n'] > 0
        E3 = layer_pts(st['grid'][-1 if side else 0])
        near = np.linalg.norm(E3 - tl.C, axis=1) < 0.3
        if near.sum() < 2:
            return
        E = np.c_[(E3[near] - tl.C) @ tl.t, (E3[near] - tl.C) @ tl.g]
        d = E[-1] - E[0]
        m = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        K3 = layer_pts(keep_xy[None])[0]
        K = np.array([(K3 - tl.C) @ tl.t, (K3 - tl.C) @ tl.g])
        if m @ (K - E[0]) < 0:
            m = -m
        h = m @ E[0] + JOINT
        if (tl.poly @ m).min() < h - 1e-12:
            tl.poly = clip_halfplane(tl.poly, m[0], m[1], h)
            tl.cut = True
            if 'band' not in tl.notes:
                tl.notes.append('band')

    def end_cell(k, e):
        cells = sk['quads'][k]['cells']
        idx = [i for i, c in enumerate(cells) if c == 'tile' and (k, i) in cellxy]
        return cellxy[(k, idx[0] if e == 0 else idx[-1])] if idx else None

    def node_through(key, P, ins):
        """petras 2026-12-01 ("a lot of small segments at the rib junctions"), the rib ladder of the MADA axonometric:
        layer 1 runs on through every node along the rib whose chain continues there, as whole tiles shared out
        evenly between the last whole cells of its two arms (the joints a little wider where the gap does not
        divide); every other rib ending at the node is carried on, tile by tile, until it meets that band, and its
        last tile is cut there by one straight line a joint off the band's edge. No tile is cut to the node face."""
        region = f'K{key[1]}'
        cen = P.mean(0)
        _, k0, e0 = ins[0]
        partner = next(((k, e) for _, k, e in ins[1:] if chain_of.get(k) is not None and chain_of.get(k) == chain_of.get(k0)), None)
        a = end_cell(k0, e0)
        if a is None:
            return
        band = []
        if partner is not None and end_cell(*partner) is not None:
            b = end_cell(*partner)
            L_ = np.linalg.norm(b[0] - a[0])
            n = max(0, int(np.floor(L_ / (TILE_W + JOINT_MIN))) - 1)
            db = b[1] if b[1] @ a[1] > 0 else -b[1]
            for i in range(1, n + 1):
                f = i / (n + 1)
                tl = tile(a[0] + f * (b[0] - a[0]), unit((1 - f) * a[1] + f * db), region, 0, i, (0, -2, i))
                keep(tl, band)
            ends = [(k0, e0), partner]
        else:                                          # the chain turns or ends here: carried on across the face
            r = M['ribs'][k0]
            u = r['d'] if (cen - a[0]) @ r['d'] > 0 else -r['d']
            for j in range(1, 6):
                xy = a[0] + j * (TILE_W + JOINT) * u
                if not Path(np.vstack([P, P[:1]]), closed=True).contains_point(xy) and dist_to_outline(xy, P) > TILE_W / 2:
                    break
                keep(tile(xy, a[1], region, 0, j, (0, -2, j)), band)
            ends = [(k0, e0)]
        tiles.extend(band)
        whole = band + [o for o in tiles if o.region.startswith('R') and int(o.region[1:]) - 1 in [k for k, _ in ends]
                        and np.linalg.norm(o.C[:2] - cen) < 0.35]
        whole_band = list(whole)
        done = {k for k, _ in ends}
        for _, k, e in ins[1:]:
            if k in done:
                continue
            c = end_cell(k, e)
            if c is None:
                continue
            r = M['ribs'][k]
            u = r['d'] if (cen - c[0]) @ r['d'] > 0 else -r['d']
            mine = []
            for j in range(1, 8):
                tl = tile(c[0] + j * (TILE_W + JOINT) * u, c[1], f'R{k + 1:02d}', 0, 1000 + j, (0, k, 1000 + j))
                hit = line_cut(tl, whole_band, c[0])
                if len(tl.poly) >= 3 and tl.area() > 0 and poly_min_width(tl.poly) >= BUTT_MIN_W:
                    tl.notes.append('butt')            # (a sliver or a thin wedge against the band is mortar)
                    keep(tl, mine)
                if hit:
                    break
            tiles.extend(mine)
            whole += mine

    def node_through_rows(key, P, ins):
        """Layer 2 at a node, as node_through: the two rows along the through rib run on across the node to the rows of
        its other arm (whole tiles a joint apart, the last one cut square to the length left); the rows of every other
        rib run on until they meet that band, cut there by one straight line a joint off its edge. The end pieces the
        quads left at the node are taken out first."""
        cen = P.mean(0)
        _, k0, e0 = ins[0]
        partner = next(((k, e) for _, k, e in ins[1:] if chain_of.get(k) is not None and chain_of.get(k) == chain_of.get(k0)), None)
        mine = lambda k, row: [t for t in tiles if t.layer == layer and t.region == f'R{k + 1:02d}' and t.course == row]
        reach = 0.12 + max(np.linalg.norm(P - cen, axis=1))

        def last_whole(k, row):
            """The row's tiles at this node: its cut end pieces taken out, its last whole tile returned."""
            rt = [t for t in mine(k, row) if np.linalg.norm(t.C[:2] - cen) < reach + 0.15]
            for t in rt:
                if t.cut and np.linalg.norm(t.C[:2] - cen) < reach:
                    tiles.remove(t)
            rt = [t for t in rt if not (t.cut and np.linalg.norm(t.C[:2] - cen) < reach)]
            return min(rt, key=lambda t: np.linalg.norm(t.C[:2] - cen)) if rt else None

        def end_pt(t):                                 # the end of a row tile facing the node (plan), the row direction
            u = t.t[:2] / np.linalg.norm(t.t[:2])
            u = u if (cen - t.C[:2]) @ u > 0 else -u
            return t.C[:2] + 0.5 * TILE_L * np.linalg.norm(t.t[:2]) * u, u

        def run(p0, u, L_, k, row, tag, band=None, keep_xy=None):
            """Tiles along plan direction u from p0 (a joint off it) over plan length L_ (None: until the band)."""
            out, x, i = [], JOINT, 0
            while i < 8:
                if L_ is not None and x + JOINT_MIN > L_:
                    break
                xy = p0 + (x + TILE_L / 2) * u
                tl = tile(xy, u, f'K{key[1]}' if band is None else f'R{k + 1:02d}', row, 2000 + i, (0, -3, k, row, i))
                hit = False
                if L_ is not None and x + TILE_L + JOINT > L_:     # the last one cut square to the length left
                    xm = L_ - JOINT - x - TILE_L / 2
                    sg = 1.0 if tl.t[:2] @ u > 0 else -1.0
                    tl.poly = clip_halfplane(tl.poly, -sg, 0.0, -xm) if sg > 0 else clip_halfplane(tl.poly, 1.0, 0.0, -xm)
                    tl.cut = True; hit = True
                if band is not None:
                    hit = line_cut(tl, band, keep_xy)
                if len(tl.poly) >= 3 and tl.area() > 0 and poly_min_width(tl.poly) >= BUTT_MIN_W:
                    tl.notes.append(tag)
                    keep(tl, out)
                if hit:
                    break
                x += TILE_L + JOINT; i += 1
            return out

        band = []
        sides = {}
        for row in (0, 1):
            A = last_whole(k0, row)
            if A is None:
                continue
            pA, uA = end_pt(A)
            if partner is not None:
                cand = [last_whole(partner[0], r2) for r2 in (0, 1)] if (partner[0], 'rows') not in sides else sides[(partner[0], 'rows')]
                sides[(partner[0], 'rows')] = cand
                cand = [c for c in cand if c is not None]
                if cand:
                    B = min(cand, key=lambda c: np.linalg.norm(end_pt(c)[0] - (pA + 0.1 * uA)))
                    pB, _ = end_pt(B)
                    u = unit(pB - pA)
                    band += run(pA, u, float(np.linalg.norm(pB - pA)), k0, row, 'through')
                    continue
            band += run(pA, uA, float(np.linalg.norm(P - cen, axis=1).max()) * 1.5, k0, row, 'through')
        tiles.extend(band)
        ends = {k0} | ({partner[0]} if partner is not None else set())
        whole = band + [o for o in tiles if o.layer == layer and o.region.startswith('R') and int(o.region[1:]) - 1 in ends
                        and np.linalg.norm(o.C[:2] - cen) < reach + 0.2]
        for _, k, e in ins[1:]:
            if k in ends:
                continue
            for row in (0, 1):
                A = last_whole(k, row)
                if A is None:
                    continue
                pA, uA = end_pt(A)
                new = run(pA, uA, None, k, row, 'butt', band=whole, keep_xy=A.C[:2])
                tiles.extend(new)

    def line_cut(tl, band, keep_xy):
        """Cut tile tl off the band a joint away, the band taken as one piece: the convex hull of the band tiles near
        tl (their prisms projected along tl's normal), so the cut is one straight line along the band's edge and not
        a notch at every joint of the band. True if the tile reached the band."""
        near = [o for o in band if np.linalg.norm(o.C - tl.C) < 0.25]
        if not near:
            return False
        def prism(o):
            X = []
            for q in o.parts:
                if len(q) >= 3:
                    Q = o.centre + np.outer(q[:, 0], o.t) + np.outer(q[:, 1], o.g)
                    X.append(np.vstack([Q - 0.5 * TILE_T * o.n, Q + 0.5 * TILE_T * o.n]) - tl.centre)
            return np.vstack(X) if X else np.zeros((0, 3))
        hulls = []                                     # each band tile with its neighbour along the band (the joint
        for i_, o in enumerate(near):                  # between them closed, a bend of the band not filled)
            mates = [o2 for o2 in near if o2 is not o and np.linalg.norm(o2.C - o.C) < (TILE_L if layer == 2 else TILE_W) + 2 * JOINT + 0.01] or [o]
            for o2 in mates:
                X = np.vstack([prism(o), prism(o2)])
                if len(X):
                    H = convex_hull_2d(np.column_stack([X @ tl.t, X @ tl.g]))
                    if len(H) >= 3:
                        hulls.append(inset(H, np.ones(len(H), bool), -JOINT))
        a0 = tl.area()
        parts = [p_ if poly_area(p_) > 0 else p_[::-1] for p_ in tl.parts if len(p_) >= 3]
        for H in hulls:
            new_ = []
            for p_ in parts:
                new_ += diff_convex(p_, H)
            parts = new_
        if keep_xy is None:                            # all the pieces, each its own tile (see lay_line_rows)
            return [q if poly_area(q) > 0 else q[::-1] for q in parts if len(q) >= 3]
        K3 = layer_pts(keep_xy[None])[0]               # (the piece on the rib's own side)
        K = np.array([(K3 - tl.centre) @ tl.t, (K3 - tl.centre) @ tl.g])
        if len(parts) > 1:
            parts = [min(parts, key=lambda q: np.linalg.norm(q.mean(0) - K))]
        tl.parts = [q if poly_area(q) > 0 else q[::-1] for q in parts] or [np.zeros((0, 2))]
        if tl.area() < a0 - 1e-10:
            tl.cut = True
            return True
        return False

    def lay_line_rows():
        """Layer 2 along the ribs, petras 2026-12-01: every rib line of RIB_HIERARCHY, highest rank first, gets its two
        rows as one running bond from end to end. The row axes of its ribs are joined (straight across each node) and
        run on past the line's ends to the far side of the end faces; whole tiles a joint apart, the last ones cut
        square there. A tile that meets the rows of a line laid before (a higher one) is cut a joint off them, along
        one straight line (line_cut), its pieces kept as tiles where at least BUTT_MIN_W wide."""
        import copy
        faces = {k_[1]: dedupe2(np.asarray(P_, float), tol=1e-4) for k_, P_ in sk['faces'].items() if k_[0] == 'node'}
        lines = [(r_, li, line) for r_, ls in RIB_HIERARCHY for li, line in enumerate(ls)]
        lines.sort(key=lambda x: (x[0], -sum(M['ribs'][k]['L'] for k in x[2])))
        laid, laid_C, laid_L = [], np.zeros((0, 3)), []
        for r_, li, line in lines:
            line = [k for k in line if k in row_axes]
            if not line:
                continue
            fwd = []                                   # each rib's direction along the line
            for i_, k in enumerate(line):
                a, _, b = segs[k]
                if len(line) == 1:
                    fwd.append(True)
                elif i_ < len(line) - 1:
                    a2, _, b2 = segs[line[i_ + 1]]
                    fwd.append(b in (a2, b2))
                else:
                    a2, _, b2 = segs[line[i_ - 1]]
                    fwd.append(a in (a2, b2))
            v_start = segs[line[0]][0] if fwd[0] else segs[line[0]][2]
            v_end = segs[line[-1]][2] if fwd[-1] else segs[line[-1]][0]
            fr = sorted(row_axes[line[0]])
            for row in (0, 1):
                parts_, owner = [], []
                for k, fw in zip(line, fwd):
                    A = row_axes[k][fr[row] if fw else fr[1 - row]]
                    A = A if fw else A[::-1]
                    parts_.append(A); owner += [k] * len(A)
                A = np.vstack(parts_); owner = np.array(owner)
                def ext(v, p_end, d):                  # how far the row runs on past an end: across the end face
                    if v in faces:
                        return max(0.0, float(((faces[v] - p_end) @ d).max()) - 0.5 * JOINT)
                    return 0.3                         # a foot: cut by the floor
                d0, d1 = unit(A[0] - A[min(3, len(A) - 1)]), unit(A[-1] - A[max(-4, -len(A))])
                e0, e1 = ext(v_start, A[0], d0), ext(v_end, A[-1], d1)
                A = np.vstack([A[0] + e0 * d0, A, A[-1] + e1 * d1]); owner = np.r_[owner[0], owner, owner[-1]]
                s_ = arclen(S.point(A))
                start = -0.5 * (TILE_L + JOINT) * row
                j = 0
                while start + j * (TILE_L + JOINT) < s_[-1]:
                    sc = start + JOINT / 2 + TILE_L / 2 + j * (TILE_L + JOINT)
                    j += 1
                    if sc + TILE_L / 2 < 0:
                        continue
                    scc = min(max(sc, 0.0), s_[-1])
                    d = np.array([np.interp(min(scc + 0.01, s_[-1]), s_, A[:, c]) - np.interp(max(scc - 0.01, 0), s_, A[:, c]) for c in range(2)])
                    xy = np.array([np.interp(scc, s_, A[:, c]) for c in range(2)])
                    k = int(owner[min(np.searchsorted(s_, scc), len(owner) - 1)])
                    tl = tile(xy, d, f'R{k + 1:02d}', row, j, (0, r_, li, row, j))
                    sg = 1.0 if tl.t[:2] @ unit(d) > 0 else -1.0
                    lo_, hi_ = -sc, s_[-1] - sc        # the line's run, in the tile's own length coordinate
                    if sc - TILE_L / 2 < 0 or sc + TILE_L / 2 > s_[-1]:
                        tl.parts = [q for q in (clip_halfplane(clip_halfplane(p_, sg, 0.0, lo_), -sg, 0.0, -hi_) for p_ in tl.parts) if len(q) >= 3] \
                            or [np.zeros((0, 2))]
                        tl.cut = True
                    if tl.area() <= 0:
                        continue
                    pieces = [tl]
                    if len(laid):
                        near = [laid[i_] for i_ in np.where(np.linalg.norm(laid_C - tl.C, axis=1) < 0.3)[0]
                                if laid_L[i_] != (r_, li)]            # (not its own line's other row)
                        if near:
                            a0 = tl.area()
                            ps = line_cut(tl, near, None)
                            if not isinstance(ps, bool) and sum(abs(poly_area(q)) for q in ps) < a0 - 1e-10:
                                pieces = []
                                for q in ps:
                                    t2 = copy.deepcopy(tl); t2.parts = [q]; t2.cut = True; t2.notes.append('butt')
                                    pieces.append(t2)
                    for t2 in pieces:
                        if t2.area() > 0 and poly_min_width(t2.parts[0]) >= BUTT_MIN_W:
                            n0 = len(tiles)
                            keep(t2, tiles)
                            if len(tiles) > n0:
                                laid.append(t2); laid_C = np.vstack([laid_C, t2.C]); laid_L.append((r_, li))

    if layer == 2 and LINE_ROWS and RIB_HIERARCHY:
        lay_line_rows()

    axes = {}                                          # rib -> {face: (face centre, rib direction away from it)}
    for key, P in sk['faces'].items():
        P = dedupe2(np.asarray(P, float), tol=1e-4)    # a face outline without its zero-length edges, counter-clockwise
        if poly_area(P) < 0:
            P = P[::-1]
        cen = P.mean(0)
        ins = []                                       # (score, k, end) of the ribs ending at this face
        for k, q in sk['quads'].items():
            for end, R_ in ((0, q['rulings'][0]), (1, q['rulings'][-1])):
                if max(dist_to_outline(p, P) for p in R_[[0, -1]]) > 1e-6:
                    continue                           # both corners of the quad end lie on the face outline
                through = 0
                if key[0] == 'node':                  # does the chain of k run on through this node?
                    through = sum(1 for k2 in sk['quads'] if k2 != k and chain_of.get(k2) == chain_of.get(k)
                                  and key[1] in (segs[k2][0], segs[k2][2]))
                ins.append(((-rib_rank.get(k, 9), through, M['ribs'][k]['L']), k, end))
        c3 = layer_pts(cen[None])[0]
        for _, k, end in ins:                          # the mitre axes at this face (see check_and_repair)
            q, r = sk['quads'][k], M['ribs'][k]
            u_in = (q['lo'] + 0.3) if end == 0 else (q['hi'] - 0.3)
            axes.setdefault(k, {})[key] = (c3, unit(layer_pts((r['A'] + u_in * r['d'])[None])[0] - c3))
        ins.sort(key=lambda x: x[0], reverse=True)
        n = len(P)
        on_end = np.array([end_tree.query(P[i])[0] < 1e-6 and end_tree.query(P[(i + 1) % n])[0] < 1e-6 for i in range(n)])
        Q3 = outline(P, on_end, 0.5 * JOINT)
        if layer == 1 and NODE_THROUGH and key[0] == 'node' and ins:
            node_through(key, P, ins)
            continue
        if layer == 2 and LINE_ROWS and RIB_HIERARCHY:
            continue                                   # (laid by lay_line_rows, across the faces)
        if layer == 2 and NODE_THROUGH and key[0] == 'node' and ins:
            node_through_rows(key, P, ins)
            continue
        if KNOTS and key[0] == 'node' and ins:         # petras: a knot, a few tiles mortared together as one block,
            _, k0, end0 = ins[0]                       # cut to the node polygon. The block carries the through rib
            r = M['ribs'][k0]                          # on: layer 1 as its ladder (tiles along the end ruling, rows
            R_ = sk['quads'][k0]['rulings'][0 if end0 == 0 else -1]     # between the rib's two end rulings, the
            er = unit(R_[-1] - R_[0])                  # joints shared out), layer 2 as its two rows along (turned
            ed = np.array([er[1], -er[0]])             # 90 deg: cross-bonded), centred on the rib line
            ed = ed if ed @ r['d'] > 0 else -ed
            pw, pl = TILE_W + JOINT, TILE_L + JOINT
            region = f'K{key[1]}'
            on_rul = [i_ for i_ in range(n) if on_end[i_] and abs(unit(P[(i_ + 1) % n] - P[i_]) @ er) > 0.9]
            if layer == 1:
                b = (P - cen) @ ed
                s_r = sorted(((P[i_] + P[(i_ + 1) % n]) / 2 - cen) @ ed for i_ in on_rul)
                if len(s_r) >= 2 and s_r[-1] - s_r[0] > TILE_W / 2:    # the two end rulings of the through chain:
                    start, sgn = s_r[0] + JOINT / 2, 1.0               # the ladder between them
                    W = s_r[-1] - JOINT / 2 - start
                elif s_r:                              # one end ruling (a node where the chain turns): the ladder
                    s0 = s_r[0]                        # runs on from it across the face
                    sgn = 1.0 if b.max() - s0 > s0 - b.min() else -1.0
                    start = s0 + sgn * JOINT / 2
                    W = (b.max() - start) if sgn > 0 else (start - b.min())
                else:
                    start, sgn, W = b.min(), 1.0, b.max() - b.min()
                m = max(1, int(np.ceil((W + JOINT) / pw)))   # at the rib's pitch from one ruling; the last row is cut
                a = (P - cen) @ er                           # at the other side (kept, however narrow)
                for jr in range(m):
                    y = start + sgn * (TILE_W / 2 + jr * pw)
                    for ii in range(int(np.floor(a.min() / pl)) - 1, int(np.ceil(a.max() / pl)) + 2):
                        tl = tile(cen + ii * pl * er + y * ed, er, region, jr, ii, (0, -2, jr, ii))
                        if cut_to_face(tl, Q3):
                            tl.notes.append('knot'); keep(tl, tiles)
            else:
                c0 = r['A'] + ((cen - r['A']) @ r['d']) * r['d']          # on the through rib's centre line
                a = (P - c0) @ er; b = (P - c0) @ ed
                for jr in range(int(np.floor(a.min() / pw)) - 1, int(np.ceil(a.max() / pw)) + 2):
                    y = (jr + 0.5) * pw                # the joint between the two rows on the rib line
                    for ii in range(int(np.floor(b.min() / pl)) - 1, int(np.ceil(b.max() / pl)) + 2):
                        tl = tile(c0 + y * er + ii * pl * ed, ed, region, jr, ii, (0, -2, jr, ii))
                        if cut_to_face(tl, Q3):
                            tl.notes.append('knot'); keep(tl, tiles)
            continue
        reach = np.linalg.norm(P - cen, axis=1).max() * 2
        on_floor = key in ground_feet                  # whole tiles on down past the foot, cut by the floor only
        if on_floor:
            reach += FOOT_RUN
        placed = []
        region = f'{key[0][0].upper()}{key[1]}'
        for rank, (_, k, end) in enumerate(ins):
            if any(chain_of.get(kk) is not None and chain_of.get(kk) == chain_of.get(k) for kk, _ in placed):
                continue                               # the same rib running on through: its band is laid already
            q, r = sk['quads'][k], M['ribs'][k]
            u0 = q['lo'] if end == 0 else q['hi']
            sgn = -1 if end == 0 else 1                # out of the quad, into the face
            mid = r['A'] + (u0 - sgn * 0.2) * r['d']   # a point on the rib, off the face
            if layer == 1:
                gen = [(r['A'] + (u0 + sgn * (j + 0.5) * (TILE_W + JOINT)) * r['d'], r['n'], j)
                       for j in range(int(np.ceil(reach / (TILE_W + JOINT))) + 1)]
            else:
                off = 0.5 * (TILE_W + JOINT)
                gen = [(r['A'] + (u0 + sgn * (JOINT / 2 + TILE_L / 2 + j * (TILE_L + JOINT))) * r['d'] + sd * off * r['n'],
                        r['d'], (j, sd)) for j in range(int(np.ceil(reach / (TILE_L + JOINT))) + 1) for sd in (-1, 1)]
            for xy, dp, j in gen:
                tl = tile(xy, dp, region, 1, j if layer == 1 else j[0], (0, -1, rank, j if layer == 1 else j[0]))
                if on_floor:                           # past the face only down to the floor (a tile off the face
                    t2 = copy.deepcopy(tl)             # that does not reach the floor runs up the far side)
                    if not cut_to_face(t2, Q3) and tl.vertices()[:, 2].min() > 0.03:
                        continue
                elif not cut_to_face(tl, Q3):
                    continue
                for kk, _ in placed:
                    band_cut(tl, kk, mid)
                    if len(tl.poly) < 3:
                        break
                if len(tl.poly) >= 3:
                    keep(tl, tiles)
            placed.append((k, mid))
    for tl in tiles:
        if tl.region.startswith('R'):
            tl.ends = axes.get(int(tl.region[1:]) - 1, {})
    return tiles, None


def inset(P, mask, h):
    """Plan polygon P (CCW) with the edges in mask moved inward by h, the others kept; each corner where its two
    edges, moved or not, cross (moved along the moved edge where the two are parallel)."""
    P = np.asarray(P, float); n = len(P)
    m = np.empty((n, 2)); off = np.where(np.asarray(mask, bool), h, 0.0) * np.ones(n)
    for i in range(n):
        e = P[(i + 1) % n] - P[i]
        m[i] = np.array([-e[1], e[0]]) / max(np.linalg.norm(e), 1e-12)
    Q = P.copy()
    for i in range(n):
        j = i - 1                                   # edge j ends at vertex i, edge i starts there
        A = np.array([m[j], m[i]]); rhs = np.array([m[j] @ P[i] + off[j], m[i] @ P[i] + off[i]])
        if abs(np.linalg.det(A)) > 1e-6:
            Q[i] = np.linalg.solve(A, rhs)
        else:
            Q[i] = P[i] + max(off[j], off[i]) * (m[i] if off[i] >= off[j] else m[j])
        h_ = max(abs(off[j]), abs(off[i]))
        if np.linalg.norm(Q[i] - P[i]) > 3 * h_ + 1e-12:   # (nearly parallel edges: the crossing runs far off)
            Q[i] = P[i] + (off[i] if abs(off[i]) >= abs(off[j]) else off[j]) * unit(m[i] + m[j])
    return Q


def inset_clean(P, mask, h, tol=5e-4):
    """inset() on a densely sampled loop: the loop is thinned first (points within tol of the chord left out), then an
    edge that the inset turns round (shorter than the inset at a corner) is merged into its neighbour, until none is."""
    P = np.asarray(P, float); mask = np.asarray(mask, bool); h = np.broadcast_to(np.asarray(h, float), (len(P),)).copy()
    keep = np.ones(len(P), bool)
    for i in range(len(P)):                            # thinning: a point on the chord of its neighbours (same kind)
        j = i - 1
        while not keep[j % len(P)]:
            j -= 1
        a, b, c = P[j % len(P)], P[i], P[(i + 1) % len(P)]
        e = c - a; L = np.linalg.norm(e)
        if L > 1e-12 and mask[j % len(P)] == mask[i] and abs(e[0] * (b - a)[1] - e[1] * (b - a)[0]) / L < tol and (b - a) @ e > 0 and (c - b) @ e > 0:
            keep[i] = False
            h[j % len(P)] = max(h[j % len(P)], h[i])
    P, mask, h = P[keep], mask[keep], h[keep]
    for _ in range(len(P)):
        Q = inset(P, mask, h)
        e0 = np.roll(P, -1, 0) - P; e1 = np.roll(Q, -1, 0) - Q
        bad = np.where(np.einsum('ij,ij->i', e0, e1) <= 1e-12)[0]
        if not len(bad):
            return Q
        i = bad[0]; j = (i + 1) % len(P)               # edge i folded: its end vertex left out (edges i, i + 1 merged)
        mask[i] = mask[i] or mask[j]; h[i] = max(h[i], h[j])
        P, mask, h = np.delete(P, j, 0), np.delete(mask, j), np.delete(h, j)
    return inset(P, mask, h)


def dist_to_outline(p, P):
    A, B = P, np.roll(P, -1, axis=0); D = B - A
    t = np.clip(((p - A) * D).sum(1) / np.maximum((D ** 2).sum(1), 1e-30), 0, 1)
    return float(np.linalg.norm(A + t[:, None] * D - p, axis=1).min())


def scheme_half():
    import scheme as sch
    return sch.HALF


def top_guides(R, gcuts, guides, log=print):
    """Layer 3 as a mason lays it from the edges (TOP_GUIDES): the geodesic distance from each guide edge chain
    (heat method); a family's courses are the levels TILE_W / 2 + k PITCH of its distance on its own triangles
    (nearer to its chain than to any other), so its courses end at the seam with the next family. On every course
    whole tiles in running bond (the bond phase from the course laid before, a head joint opened to JOINT at the
    tightest point on a bend), run on past the outline and cut there exactly; then the seams and any gap wider
    than a few cm get a course along it of tiles cut a joint off their neighbours (notes 'seam')."""
    from matplotlib.path import Path as _Path
    from scipy import ndimage
    P0, kinds, owners = R.loops[0]
    P0 = np.asarray(P0); owners = list(owners)
    vt2 = cKDTree(R.V[:, :2])
    D = []
    for g in guides:
        pts = np.array([P0[a] for a in range(len(P0)) if owners[a] is not None and int(owners[a]) in g
                        and kinds[a] == 'edge'])
        _, src = vt2.query(pts)
        D.append(geodesic.heat_idt_far(R.V, R.T, np.unique(src), log=None)[0])
    D = np.array(D)
    bt = cKDTree(np.vstack([np.asarray(L[0]) for L in R.loops]))
    pitch = TILE_L + JOINT
    tiles, st = [], dict(cent=np.zeros((0, 3)), li=0)
    course_tiles, ctrees = {}, {}
    zt = R.V[vt2.query(P0[:, :2])[1], 2]
    FP = P0[[i_ for i_ in range(len(P0)) if kinds[i_] == 'support' and zt[i_] < GROUND_Z], :2] if FOOT_GROUND else np.zeros((0, 2))
    ftree = cKDTree(FP) if len(FP) else None

    def cut_tips(P, Nn):
        """A course ending at a foot on the floor: cut back to FOOT_TIP from the foot (there it still runs straight
        down the leg), to be run on straight to the floor. Returns P, Nn and which ends were cut."""
        tip = [False, False]
        if ftree is None:
            return P, Nn, tip
        dd = ftree.query(P[:, :2])[0]
        keep = np.ones(len(P), bool)
        if dd[0] < FOOT_TIP:
            j = np.argmax(dd >= FOOT_TIP) if (dd >= FOOT_TIP).any() else len(P)
            keep[:j] = False; tip[0] = True
        if dd[-1] < FOOT_TIP:
            j = len(P) - 1 - np.argmax(dd[::-1] >= FOOT_TIP) if (dd >= FOOT_TIP).any() else -1
            keep[j + 1:] = False; tip[1] = True
        if keep.sum() < 3 or arclen(P[keep])[-1] < 0.1:
            return P, Nn, [False, False]
        return P[keep], Nn[keep], tip

    def bed_on(tl, gi, k):                             # the tiles of the course before (same family) beside tl
        key = (gi, k - 1)
        if key not in course_tiles:
            return []
        if key not in ctrees:
            ctrees[key] = cKDTree(np.array([t.C for t in course_tiles[key]]))
        return [course_tiles[key][j] for j in ctrees[key].query_ball_point(tl.C, TILE_L + 0.03)]

    def lay_piece(gi, k, P, Nn):
        li = st['li']; st['li'] += 1
        cent = st['cent']
        L = P[:, :2]                                   # R.V is the layer's level: the courses stay where they were traced (lifting their plan points again
        Nn = Nn / np.linalg.norm(Nn, axis=1)[:, None]  # moved them up to 13 cm along a slope, the beds opened by 2 mm)
        s = arclen(P)
        end_in = [bt.query(L[0])[0] > 0.06, bt.query(L[-1])[0] > 0.06]     # a course ending at a seam
        if TOP_SEAM == 'through':                      # at a seam the family laid first runs through (its last tile
            for e_, j_ in ((0, 0), (1, -1)):           # stays whole, up to half over the seam); the other runs on past
                if end_in[e_]:                         # the seam and is cut a joint off it (below): no gap left
                    vj = vt2.query(L[j_])[1]
                    oth = int(np.argmin(np.where(np.arange(len(guides)) == gi, np.inf, D[:, vj])))
                    end_in[e_] = 'half' if oth > gi else False
        P, Nn, tip = cut_tips(P, Nn)
        s = arclen(P)
        EXT = TILE_L + (FOOT_TIP + FOOT_RUN if any(tip) else 0.0)
        a0 = 0.0
        if len(cent):                                  # the bond: a head joint under the middle of the tiles beside
            near = np.where(cKDTree(P).query(cent)[0] < 0.11)[0]
            if len(near):
                xc = s[cKDTree(P).query(cent[near])[1]]
                a0 = np.angle(np.mean(np.exp(2j * np.pi * (xc - TILE_L - JOINT / 2) / pitch))) / (2 * np.pi) * pitch
        Pe, Ne = extend_line(P, Nn, EXT, base=0.12 if any(tip) else 0.03)
        se = arclen(Pe)
        lo = -EXT + TILE_L / 2 if tip[0] else 0.0 if end_in[0] else -TILE_L
        hi = s[-1] + EXT - TILE_L / 2 if tip[1] else s[-1] if end_in[1] else s[-1] + TILE_L
        prev, push, n0 = None, 0.0, len(tiles)
        i = int(np.floor((lo - TILE_L - a0) / pitch)) - 1
        while True:
            a = a0 + i * pitch + push
            if a > hi or (end_in[1] and a + (0.5 if end_in[1] == 'half' else 1.0) * TILE_L > hi + 0.01):
                break
            if a + TILE_L < lo or (end_in[0] and a + (0.5 if end_in[0] == 'half' else 0.0) * TILE_L < lo - 0.01):
                i += 1
                continue
            tl = make_tile(R, Pe, se, Ne, a + EXT, li, i, 0.0, (gi, k, li, i))
            for _ in range(6):
                if prev is None:
                    break
                g_ = tile_gap(tl, prev)
                if g_ >= JOINT - 0.0005:
                    break
                push += (JOINT - g_) + 0.0005
                tl = make_tile(R, Pe, se, Ne, a0 + i * pitch + push + EXT, li, i, 0.0, (gi, k, li, i))
            below = bed_on(tl, gi, k)
            if below:                                  # bedded on the course before: a straight tile on a bent course
                sh = 0.0                               # comes closer to it at its ends, so it is moved off by the
                for _ in range(5):                     # shortfall (up to TOP_BED_PUSH), as a mason beds the tile
                    g_, nb = min(((tile_gap(tl, b), b) for b in below), key=lambda x: x[0])
                    if g_ >= JOINT_MIN + 0.0005 or abs(sh) >= TOP_BED_PUSH:
                        break
                    sg = 1.0 if (tl.C - nb.C) @ tl.g >= 0 else -1.0
                    sh = float(np.clip(sh + sg * (JOINT_MIN + 0.0008 - g_), -TOP_BED_PUSH, TOP_BED_PUSH))
                    tl = make_tile(R, Pe, se, Ne, a0 + i * pitch + push + EXT, li, i, sh, (gi, k, li, i))
            prev = tl
            tiles.append(tl)
            course_tiles.setdefault((gi, k), []).append(tl)
            i += 1
        if len(tiles) > n0:
            st['cent'] = np.vstack([st['cent'], np.array([t.C for t in tiles[n0:]])])

    def shortfall(gi, k):                              # how much the course's beds fall short of JOINT_MIN (p90)
        short = []
        for tl in course_tiles.get((gi, k), []):
            below = bed_on(tl, gi, k)
            if below:
                short.append(max(0.0, JOINT_MIN + 0.0005 - min(tile_gap(tl, b) for b in below)))
        return float(np.percentile(short, 90)) if short else 0.0
    ncourses = 0
    for gi in range(len(guides)):                      # each family course by course from its guide edge: a course
        d = D[gi]                                      # one pitch on from the one before, moved on by the shortfall
        other = np.min(np.delete(D, gi, axis=0), axis=0) if len(guides) > 1 else np.full(len(d), np.inf)
        own = d <= other                               # of its beds where the courses bend (a straight tile on a
        Town = R.T[np.all(own[R.T], axis=1)]           # bent course comes closer to the course before at its ends),
        dmax, level, k = d[own].max(), TILE_W / 2, 0   # as a mason beds each course on the last
        while level < dmax:
            for attempt in range(2):
                n_start, c_start = len(tiles), len(st['cent'])
                for P, Nn in join_lines(isolines(R.V, Town, R.N, d, level)):
                    if len(P) > 2 and arclen(P)[-1] > 0.05:
                        lay_piece(gi, k, P, Nn); ncourses += 1
                sf = shortfall(gi, k) if TOP_BED_STACK and k > 0 else 0.0
                if attempt == 1 or sf < 0.0003:
                    break
                del tiles[n_start:]; st['cent'] = st['cent'][:c_start]
                course_tiles.pop((gi, k), None); ctrees.pop((gi, k), None)
                level += sf + 0.0002
            level += PITCH
            k += 1
    log(f'layer 3: {ncourses} courses from {len(guides)} guide edges')
    if TOP_SEAM == 'through':                          # a family's tiles cut a joint off those of the families before
        ctr = cKDTree(np.array([t.C for t in tiles]))
        fam_of = np.array([t.prio[0] for t in tiles])
        for j, tl in enumerate(tiles):
            near = [tiles[q] for q in ctr.query_ball_point(tl.C, 0.25) if fam_of[q] < fam_of[j]]
            if near and subtract_tiles(tl, near, JOINT):
                tl.cut = True
                tl.parts = [p for p in tl.parts if len(p) >= 3 and poly_min_width(p) >= 0.02]
                if 'seam' not in tl.notes:
                    tl.notes.append('seam')
    out = []
    for tl in tiles:
        R.clip(tl)
        apply_global(tl, gcuts)
        if tl.ok_size():
            out.append(tl)
    # seams and gaps: a coverage raster of the plan (1 cm), a course along the field through each gap
    h = 0.01
    lo2, hi2 = P0.min(0) - 0.05, P0.max(0) + 0.05
    nx, ny = int((hi2[0] - lo2[0]) / h), int((hi2[1] - lo2[1]) / h)
    gx, gy = np.meshgrid(lo2[0] + h * (np.arange(nx) + 0.5), lo2[1] + h * (np.arange(ny) + 0.5))
    G2 = np.c_[gx.ravel(), gy.ravel()]
    dom = R.outer_path.contains_points(G2)
    for hp in R.hole_paths:
        dom &= ~hp.contains_points(G2)
    dom = dom.reshape(ny, nx)
    cov = np.zeros((ny, nx), bool)
    def cover(tl):
        for p in tl.parts:
            if len(p) < 3:
                continue
            q = p + JOINT * np.sign(p)
            Q = (tl.centre + np.outer(q[:, 0], tl.t) + np.outer(q[:, 1], tl.g))[:, :2]
            a_ = np.maximum(np.floor((Q.min(0) - lo2) / h).astype(int), 0)
            b_ = np.minimum(np.ceil((Q.max(0) - lo2) / h).astype(int), [nx, ny])
            if (b_ <= a_).any():
                continue
            sub = np.c_[gx[a_[1]:b_[1], a_[0]:b_[0]].ravel(), gy[a_[1]:b_[1], a_[0]:b_[0]].ravel()]
            cov[a_[1]:b_[1], a_[0]:b_[0]] |= _Path(Q).contains_points(sub).reshape(b_[1] - a_[1], b_[0] - a_[0])
    for tl in out:
        cover(tl)
    # the course direction in a gap: along the levels of the nearest family
    fam = np.argmin(D, axis=0)
    Gd = [tri_grad(R.V, R.T, D[gi]) for gi in range(len(guides))]
    ctree = cKDTree(R.V[R.T].mean(1)[:, :2])
    def along(xy, prev):
        j = ctree.query(xy)[1]
        gi = fam[R.T[j][0]]
        gv = Gd[gi][j]
        nn = R.N[R.T[j][0]]
        c = unit(np.cross(nn, gv))
        return c if prev is None or c @ prev >= 0 else -c
    S = R.fit_surf

    def level(xy):                                     # the point of the layer's level over plan point xy (and its
        x0 = np.array(xy, float)                       # normal): the foot on S, OFFSET[3] below along the normal
        for _ in range(8):
            x0 = xy - OFFSET[3] * S.normal(x0)[:, :2]
        n_ = S.normal(x0)
        return S.point(x0) + OFFSET[3] * n_, n_
    otree = cKDTree(np.array([t.C for t in out]))
    seam = []
    for it in range(600):
        dt = ndimage.distance_transform_edt(dom & ~cov) * h
        kk = int(np.argmax(dt))
        if dt.flat[kk] < 0.012:                        # under 2.4 cm wide: a joint, mortar
            break
        seed = G2[kk]
        halves = []
        for sg in (1, -1):
            xy, prev, run = seed.copy(), None, []
            for _ in range(400):
                c = along(xy, prev)
                c = c if prev is not None else sg * c
                nxt = xy + c[:2] * h / max(np.linalg.norm(c), 1e-9)
                ij = np.floor((nxt - lo2) / h).astype(int)
                if not (0 <= ij[0] < nx and 0 <= ij[1] < ny) or dt[ij[1], ij[0]] < 0.004:
                    break
                run.append(nxt); xy, prev = nxt, c
            halves.append(run)
        Lp = np.array(halves[1][::-1] + [seed] + halves[0])
        P, Nn = level(Lp)
        s = arclen(P)
        if s[-1] >= 0.03:
            Pe, Ne = extend_line(P, Nn, TILE_L)
            se = arclen(Pe)
            nt = max(1, int(np.ceil((s[-1] + JOINT) / pitch)))
            a0 = 0.5 * (s[-1] - (nt * pitch - JOINT))
            for i in range(nt):
                tl = make_tile(R, Pe, se, Ne, a0 + i * pitch + TILE_L, 9000 + it, i, 0.0, (99, 9000 + it, i))
                near = [out[j] for j in otree.query_ball_point(tl.C, 0.25)] + \
                       [o for o in seam if np.linalg.norm(o.C - tl.C) < 0.25]
                subtract_tiles(tl, near, JOINT)
                tl.cut = True
                R.clip(tl)
                apply_global(tl, gcuts)
                parts = [p for p in tl.parts if len(p) >= 3 and poly_min_width(p) >= 0.02]
                if parts:
                    tl.parts = parts
                    tl.notes.append('seam')
                    seam.append(tl)
                    cover(tl)
        rr = 2
        cov[max(0, kk // nx - rr):kk // nx + rr + 1, max(0, kk % nx - rr):kk % nx + rr + 1] = True
    log(f'layer 3: {len(out)} tiles on the courses, {len(seam)} seam tiles')
    return out + seam


FW_SMOOTH = 0.08     # falsework: the profile edge's change smoothed over this (about half a rib tile row, 2 tiles)
FW_TOUCH = 0.0005    # and lowered until no tile underside lies more than this below it


def falsework_under_tiles(M, tiles1, step=0.005, log=print):
    """petras 2026-12-01: the falsework stands exactly below the bricks. The top edge of every masonite profile
    (M['walls'], from develop_geometry.falsework on S) is moved to the underside of the layer 1 tiles above it: at each
    sample along the profile (across its MASONITE thickness) the lowest tile underside over that point. The flat tiles
    make that a saw-tooth (every tile a chord, a step at each joint), so the edge is the smooth curve below it: the
    change against the S profile smoothed over FW_SMOOTH, then lowered where it still runs into a tile (to FW_TOUCH),
    so each tile bears on the edge without the edge cutting into it. The studs are cut again to the new tops."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from matplotlib.path import Path
    U = []
    for t in tiles1:
        c = t.centre - 0.5 * TILE_T * t.n
        for p in t.parts:
            if len(p) >= 3 and abs(t.n[2]) > 0.05:
                P3 = c + p[:, :1] * t.t + p[:, 1:2] * t.g
                U.append((Path(P3[:, :2]), t.n, c))
    if not U:
        return
    tree = cKDTree(np.array([u[0].vertices.mean(0) for u in U]))

    def under(xy):
        z = None
        for i in tree.query_ball_point(xy, 0.5 * TILE_L + 0.02):
            path, n, c = U[i]
            if path.contains_point(xy):
                zi = c[2] - (n[0] * (xy[0] - c[0]) + n[1] * (xy[1] - c[1])) / n[2]
                z = zi if z is None else min(z, zi)
        return z
    moved, cover, touch = [], [], []
    for w in M['walls']:
        for nm, p in w['profiles'].items():
            if p is None:
                continue
            sg = 1 if nm == 'L' else -1
            u = np.linspace(p['u'][0], p['u'][-1], max(3, int(np.ceil((p['u'][-1] - p['u'][0]) / step)) + 1))
            z0 = np.interp(u, p['u'], p['z'])
            dz, at = [], []
            for x in u:
                zs = [under(w['A'] + x * w['d'] + (sg * dg.E_PROFILE + o) * w['n'])
                      for o in (-0.5 * dg.MASONITE, 0.0, 0.5 * dg.MASONITE)]
                zs = [v for v in zs if v is not None]
                at.append(bool(zs)); dz.append(min(zs) - np.interp(x, p['u'], p['z']) if zs else 0.0)
            at, dz = np.array(at), np.array(dz)
            cover.append(at.mean())
            if at.sum() < 2:
                continue
            d = gaussian_filter1d(np.interp(u, u[at], dz[at]), FW_SMOOTH / step, mode='nearest')
            for _ in range(12):                        # lowered where the smooth edge still runs into a tile
                pen = np.where(at, d - dz, 0.0)
                if pen.max() <= FW_TOUCH:
                    break
                wnd = int(2 * FW_SMOOTH / step) | 1
                d -= 1.1 * gaussian_filter1d(maximum_filter1d(np.maximum(pen, 0.0), wnd), FW_SMOOTH / (2 * step), mode='nearest')
            z = np.maximum(0.0, z0 + d)
            moved.append(np.abs(d)); touch.append(np.where(at, dz - d, np.nan))
            p['u'], p['z'], p['zb'] = u, z, np.maximum(0.0, z - dg.PROFILE_DEPTH)
        P_ok = [p for p in w['profiles'].values() if p is not None]
        for st in w['studs']:
            xs = np.linspace(st['u'] - dg.STUD_T / 2, st['u'] + dg.STUD_T / 2, 5)
            top = min(np.interp(xs, p['u'], p['z']).min() for p in P_ok)
            st['length'] = float(np.floor((top - dg.TOP_CLEAR) * 1000) / 1000)
        w['studs'] = [st for st in w['studs'] if st['length'] >= dg.MIN_STUD]
    if moved and log:
        m = np.concatenate(moved) * 1000
        log(f'falsework: profile tops moved to the layer 1 tile undersides by p50 {np.median(m):.1f}, p95'
            f' {np.percentile(m, 95):.1f}, max {m.max():.1f} mm; {100 * np.mean(cover):.0f} % of the profile length'
            f' under a tile, {sum(len(w["studs"]) for w in M["walls"])} studs')
        g = np.concatenate(touch); g = g[np.isfinite(g)] * 1000
        log(f'falsework: tile underside above the smooth edge p50 {np.median(g):.1f}, p95 {np.percentile(g, 95):.1f} mm,'
            f' deepest into a tile {max(0.0, -g.min()):.1f} mm')


def lay_tiles(F, log=print):
    M, gcuts, regions, top = F['M'], F['gcuts'], F['regions'], F['top']
    t0 = time.time()
    tiles1, rib_info = skeleton_rib_layer(M, gcuts) if M.get('skeleton') is not None else rib_layer(M, gcuts)
    log(f'layer 1: {len(tiles1)} tiles')
    if M.get('skeleton') is not None:
        tiles2, _ = skeleton_rib_layer(M, gcuts, layer=2)
    elif RIB_ALONG == 'all':
        tiles2, _ = rib_layer(M, gcuts, along=True, clip_by=top)
    else:
        tiles2 = border_rib_along(M, F['strips'], gcuts) if (BORDER_ALONG and RIB_ALONG == 'border') else []
    log(f'layer 2 on the ribs ({RIB_ALONG}): {len(tiles2)} tiles along the rib')
    if FILL_SIMPLE:                                    # the rib tiles of the fill layer (the fills keep a joint off them)
        rt = [t for t in tiles2 if t.layer == FILL_LAYER]
        obs = (rt, cKDTree(np.array([t.C for t in rt])))
    for f, R in regions.items():
        if FILL_SIMPLE:
            R.obstacles = obs
        if FILL_SEAM and FILL_SIMPLE:                  # petras's colleague: from both long sides, a seam in the middle
            tl = fill_seam(R, gcuts, prio_base=(1000 + f,), f=f, log=log)
        else:
            tl = (tile_courses_simple if FILL_SIMPLE else tile_courses)(R, gcuts, prio_base=(1000 + f,))   # the rib tiles win a clash
        tiles2 += tl
    log(f'fills: {sum(t.layer == 1 for t in tiles2)} tiles in layer 1, {sum(t.layer == 2 for t in tiles2)} in layer 2')
    if TOP_GUIDES:
        tiles3 = top_guides(top, gcuts, TOP_GUIDES, log=log)
    else:
        tiles3 = tile_courses_simple(top, gcuts) if TOP_SIMPLE else tile_courses(top, gcuts)
    log(f'layer 3: {len(tiles3)} tiles ({time.time() - t0:.1f} s)')
    NS = net_surface(M)
    if NS is not None:                                 # a last check against the network itself: a tile turned off
        keep2 = [t for t in tiles2 if on_network(NS, t)]                  # the surface (more than 30 deg) or far
        keep3 = [t for t in tiles3 if on_network(getattr(top, 'fit_surf', None) or NS, t)]   # off its level (50 mm): a stray
        log(f'strays left out: {len(tiles2) - len(keep2)} in layer 2, {len(tiles3) - len(keep3)} in layer 3')
        tiles2, tiles3 = keep2, keep3
    if getattr(top, 'fit_surf', None) is None:        # (the fitted top surface has no creases from the network seams)
        tiles3 = split_on_creases(M, tiles3, 3, log=log)
    elif TOP_CREASES:                                  # petras 2026-12-01: a seam on the sharp creases of the top surface
        tiles3 = split_on_creases(M, tiles3, 3, log=log, segs=crease_segments(TOP_CREASES), NS=top.fit_surf)
    spread = np.array([bed_spread(top, t) for t in tiles3])   # a piece on a fold of the surface (the crease at the
    if (spread > TOP_SPREAD_MAX).any():                        # node 91 foot) that no flat tile can follow: mortar
        log(f'layer 3: {int((spread > TOP_SPREAD_MAX).sum())} pieces left out, the surface under them departs more'
            f' than {TOP_SPREAD_MAX * 1000:.0f} mm from a flat tile')
        tiles3 = [t for t, b in zip(tiles3, spread) if b <= TOP_SPREAD_MAX]
    log('collision check (GJK on every pair of neighbouring tiles):')
    for t in tiles1 + tiles2 + tiles3:                  # (no outline edge shorter than SLIVER_EDGE: the cuts leave
        t.drop_slivers()                               # near-duplicate corners, drawn as tiny sharp faces)
    nj = sum(join_near_convex(t) for t in tiles1 + tiles2 + tiles3)
    log(f'tiles cut into two convex pieces on a nearly straight border joined back into one: {nj}')
    tiles, history = check_and_repair(tiles1 + tiles2 + tiles3, log=log)
    for t in tiles:                                    # (and none left by the clash cuts)
        t.drop_slivers()
    extra = ([] if FILL_SIMPLE else fill_holes(M, tiles, 2, top, gcuts, log=log)) + ([] if TOP_SIMPLE else fill_holes(M, tiles, 3, top, gcuts, log=log))
    if extra:                                          # the new tiles are trimmed against the laid ones (lowest priority)
        tiles, h2 = check_and_repair(tiles + extra, log=log)
        history += h2
    gin, gbed, npairs = final_gaps(tiles)
    log(f'final: {npairs} pairs; smallest joint in a layer {gin.min() * 1000:.1f} mm (minimum {JOINT_MIN * 1000:.0f}),'
        f' smallest bed between layers {gbed.min() * 1000:.1f} mm (minimum {BED_MIN * 1000:.0f})')
    for i, t in enumerate(tiles):
        t.id = i
    byname = dict((f'F{f}', R) for f, R in regions.items()); byname['top'] = top
    beds = {L: np.array([bed_spread(byname[t.region], t) for t in tiles if t.layer == L and t.region in byname]) for L in (1, 2, 3)}
    beds = {L: b for L, b in beds.items() if len(b)}
    for L, b in beds.items():
        log(f'layer {L}: surface under a tile departs from the tile plane by p50 {np.median(b) * 1000:.1f}, p90'
            f' {np.percentile(b, 90) * 1000:.1f}, max {b.max() * 1000:.1f} mm')
    lifts = np.array([t.lift for t in tiles])
    stats = dict(n={L: sum(t.layer == L for t in tiles) for L in (1, 2, 3)},
                 cut={L: sum(t.cut for t in tiles if t.layer == L) for L in (1, 2, 3)},
                 clash_cut=sum('clash' in t.notes for t in tiles), lifted=int((lifts > 0).sum()),
                 lift_max=float(lifts.max()), joint_min=float(gin.min()), bed_min=float(gbed.min()), pairs=int(npairs),
                 rounds=history, bed_spread={L: dict(p50=float(np.median(b)), p90=float(np.percentile(b, 90)),
                                                     p99=float(np.percentile(b, 99)), max=float(b.max())) for L, b in beds.items()})
    F.update(tiles={L: [t for t in tiles if t.layer == L] for L in (1, 2, 3)}, rib_info=rib_info, tiling_stats=stats)
    if M.get('walls'):
        falsework_under_tiles(M, F['tiles'][1], log=log)
    return F


def main(log=print):
    return lay_tiles(build_fields(log), log)


if __name__ == '__main__':
    F = main()
    if '--no-export' not in sys.argv:
        from export_tiling import export_all
        export_all(F, OUT)
