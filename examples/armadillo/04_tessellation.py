"""Step 4 of the Armadillo vault: the thrust surface of step 3 cut into voussoirs, and compared with the 399 stones.

The thrust surface is the network of step 3 made smooth, as the middle surface of the vault was (AAG 2016, section
3.1: the thrust network "converted to a mesh that, after subdivision and smoothing, represents the middle surface"): its
faces in triangles, refined to MESH and laid onto the Loop subdivision of the network (LOOP levels); the network in flat
triangles keeps its folds and draws the openings as polygons.

The tessellation follows the transverse-cutting-curve method used for the vault (Rippmann et al., AAG 2016, section 3.2;
Rippmann and Block, Computational Tessellation of Freeform, Cut-Stone Vaults, Nexus Network Journal 2018):

- courses: the bed joints are curves perpendicular to the force flow, so the force crosses them square and nothing
  slides (Rankine: courses "perpendicular to the direction of the pressure"). Their spacing, the course height, goes
  from 80 cm at the supports to 40 cm at the top (Nexus 2018, the Armadillo case study);
- joints: every course is divided into voussoirs about 50 cm long, by head joints that run with the force flow from
  one bed joint to the next;
- bond: the head joints of neighbouring courses are pushed apart until every voussoir sits across the joint below it
  (a staggered bond, ideally half a voussoir), courses starting alternately with a whole and a half voussoir at an
  open edge;
- thickness: the voussoirs are the thrust surface offset to both sides along its normal, by half the thickness of the
  stones as built at that point (5 to 12 cm in the papers).

Here the course curves are the level sets of one scalar field phi on the thrust surface, built from distance fields as
the MADA tile courses are (tools/tiling/mada/signed_distance.py): the heat-method geodesic distance to the supports,
its gradient smoothed and turned square to the free edges within EDGE metres of them (a second distance field, to
the edge arches and openings, where the force runs along the edge), divided by the course height (70 cm at the
supports, 40 cm at the farthest point, lower where the stones are thicker so that they weigh the same) and integrated
by least squares (a Poisson equation, phi = 0 on the supports).
So the courses are offsets of the supports, ring-shaped around the internal touchdown, meeting at ridges where two
supports are equally far, and square to every open edge, as in the course drawing of the built vault (DETAIL 2016,
Fig. 10b), which was drawn partly by hand. FIELD = "distance" leaves out the turn at the free edges; FIELD = "force"
follows the principal compression of the network instead. Course k lies between phi = k and phi = k + 1, its voussoirs
are divided along phi = k + 0.5.

The script prints the counts, sizes and weights of both sets of blocks and the share of joint length that runs across
the force (a bed joint, within 30 degrees of square to it: the sliding limit for a friction coefficient of 0.6), with
it (a head joint, within 30 degrees) or in between, and the same for the stones as built against the new courses.
It then measures the new pattern against the stones as built in plan, centimetre by centimetre: how far every joint
lies from the closest joint of the other pattern, and the share within 5 and 10 cm, for all joints and for the bed
joints alone. The rules alone reach about 60 % of the bed joint length within 10 cm (a pattern placed at random reaches
48 %): the courses of the built vault keep their own phase in every leg and are denser around the internal support,
decisions of the hand-drawn patches that no global parameter reproduces.

FIELD = "lines" (the default) therefore takes the pattern as drawn lines (LINES, a JSON file): 69 course lines, each a
polyline on the middle surface with a point where a head joint meets it, and 331 head joints, each one straight line
from a course line to the next (or to the edge). No outline of a stone is drawn, and no outline of the vault: every
line is laid on the thrust surface and walked from triangle to triangle, the edges it crosses are joints, a line that
ends free runs on to the edge of the surface, and what hangs together between the joints is a voussoir. That gives the
399 voussoirs of the vault, one under every stone, their joints 0.4 cm from the joints of the stones on average and
all within 5 cm (the stones stand 1 - 3 cm apart). JOINTS = False cuts along the course lines alone: the course
stripes of DETAIL 2016, Fig. 10b. The lines were read from the stones (the line that runs through a T-junction is a
course line, the one that ends there a head joint); rules do not give them: with the course lines as built, head
joints set evenly along each course, with the number of stones as built, come within 10 cm of the built ones for 58 %.
FIELD = "patches" takes the course lines from a rough global subdivision instead (PATCHES, a JSON file): 28 lines, each
given by a few points (93 in all) and drawn as the geodesics on the thrust surface from point to point. 15 of them
bound 11 strips of the vault (one from each support, the leg in two, and two along each arm between an opening and
the edge) and are smoothed (a cubic spline, a knot every KNOTS); 13 lie at the centre, round the three singular
points, keep their corners and meet in one point at each, as in AAG 2016 Fig. 6b (the stones as built join
there by short pieces). Many are one geodesic between their two end points: the lines across the arms and the
leg are geodesics to 1 - 2 cm. Inside a strip a course line is a blend of the strip's two ends: where the distance on
the surface to the first (a support or a line, by the heat method) is a given share of the sum of the distances to
both, so it is an offset of the support next to a support and of the line next to a line. Each strip gives only its
number of course lines and one grading factor (the course height grows by it from the first end to the last; 1 =
even). That generates 39 of the 69 course lines, 3.3 cm from the built ones on average and 97 % of their length
within 10 cm; with the head joints of LINES ending on them, the 392 voussoirs have their joints 2.1 cm from the
stones' on average (measured on the thrust surface), 91 % within 5 cm. The courses of the vault were drawn by hand from geodesic curves, guided by the
force-aligned mesh of the thrust surface (AAG 2016, section 3.2); the points, counts and gradings here were read
from the stones as built (the fewest points whose geodesics stay within 10 cm of the built line).
FIELD = "built" gives every triangle of the thrust surface the stone above it (along the surface normal) instead; phi
is then fitted to the stones' courses (numbered automatically from the shared joints) for the stripes.
FIELD = "guides" takes a few course lines as input instead of drawn patches: polylines in plan with their course
numbers (GUIDES, a JSON file); phi passes through them and follows the rules in between. The file given holds every
second course line of the vault as built (five lines, 27 pieces), which brings about three quarters of the bed joints
within 10 cm of the stones as built.
The viewer shows, from above as in the figures, the course stripes, the new voussoirs and the stones as built.

    pip install compas compas_dem compas_tna compas_viewer scipy potpourri3d
    python 04_tessellation.py
"""
import json
import os
import runpy

import numpy as np
import potpourri3d as pp3d
from compas.colors import Color
from compas.datastructures import Mesh
from scipy.interpolate import make_lsq_spline
from scipy.sparse import coo_matrix
from scipy.sparse import diags
from scipy.sparse import vstack as sparse_vstack
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import factorized
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
HEIGHT = 0.70, 0.40                                   # course height at the supports and at the top, m
WIDTH = 0.50                                          # voussoir length along a course, m
MESH = 0.06                                           # m, longest edge of the triangles the thrust surface is refined into
LOOP = 4                                              # Loop subdivisions of the network for the smooth middle surface (0: the network in flat triangles)
FIELD = "lines"                                       # "lines" (drawn joint lines), "patches" (strips between a few lines), "guides", "built" (the stones), "edges", "distance", "force" (rules)
LINES = os.path.join(HERE, "..", "..", "data", "templates", "armadillo", "armadillo_joint_lines.json")  # FIELD = "lines"; the head joints of "patches"
PATCHES = os.path.join(HERE, "..", "..", "data", "templates", "armadillo", "armadillo_course_patches.json")  # FIELD = "patches"
KNOTS = 1.5                                           # m, FIELD = "patches": every course line is smoothed on the surface into a cubic spline with a knot this often
SNAP = 0.15                                           # m, FIELD = "patches": a line that ends this close to a course line ends on it
RIM_STEP = 0.12                                       # m, the tiles keep a point this often along the edge of the vault
JOINTS = True                                         # False: the course lines alone, without the head joints (the course stripes)
REACH = 0.25                                          # m, a drawn line that ends free is carried on this far, across the edge
GUIDES = os.path.join(HERE, "..", "..", "data", "templates", "armadillo", "armadillo_guide_curves.json")  # FIELD = "guides"
EDGE = 0.6                                            # m, band along the free edges where the courses turn square to them
FIT = 50.0                                            # 1/m2, pull of phi to the courses of the stones as built (FIELD = "built")
WEIGHT = 1.0                                          # 0 - 1, courses lower where the stones are thicker (1: equal weight)
SPREAD = 0.15                                         # m, smoothing length of the distance gradient
SMOOTH = 3                                            # averaging passes of the force tensors over the network
STAGGER = 200                                         # iterations of the bond optimisation
DENSITY = 2320                                        # kg/m3 (Van Mele et al., IASS 2016)

SHOW = globals().get("SHOW", True)

# step 3: the best-fit thrust network inside the stones as built
step3 = runpy.run_path(os.path.join(HERE, "03_best_fit_tna.py"), init_globals={"SHOW": False})
form, stones, stone = step3["form"], step3["stones"], step3["stone"]

# 1. the thrust surface: the faces of the network as triangles, the force of every edge as a membrane tensor
k_i = form.vertex_index()
V = np.array(form.vertices_attributes("xyz"))
support = np.array([bool(form.vertex_attribute(v, "is_support")) for v in form.vertices()])
F = []
for face in form.faces():
    loop = [k_i[v] for v in form.face_vertices(face)]
    if not form.face_attribute(face, "_is_loaded") and len(loop) > 3:
        continue                                      # the two openings; the unloaded triangles fill the leg's foot
    F += [[loop[0], loop[i], loop[i + 1]] for i in range(1, len(loop) - 1)]
F = np.array(F)
N = np.zeros((len(V), 3, 3))                          # sum of q (x_j - x_i)(x_j - x_i)^T / 2 at both ends of an edge
for u, v in form.edges_where(_is_edge=True):
    i, j = k_i[u], k_i[v]
    d = V[j] - V[i]
    N[[i, j]] += 0.5 * form.edge_attribute((u, v), "q") * np.outer(d, d)
for _ in range(SMOOTH):                               # the triangulated diagram zig-zags: average over neighbours
    N = 0.5 * N + 0.5 * np.array([N[[k_i[n] for n in form.vertex_neighbors(v)]].mean(0) for v in form.vertices()])


# the fit of step 3 leaves a triangle or two turned over (a node pulled across the edge opposite, at the foot of a
# support): the nodes of such a triangle move to the middle of their neighbours until it lies the right way up again
around = [set() for _ in V]
for i, j, k in F:
    around[i] |= {j, k}; around[j] |= {i, k}; around[k] |= {i, j}
pairs = {}
for t, f_ in enumerate(F):
    for k in range(3):
        pairs.setdefault((min(f_[k], f_[(k + 1) % 3]), max(f_[k], f_[(k + 1) % 3])), []).append(t)
on_edge = np.zeros(len(V), bool)
on_edge[[i for key, t in pairs.items() if len(t) == 1 for i in key]] = True
pairs = np.array([t for t in pairs.values() if len(t) == 2])
for turned_over in range(10):
    normal = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-12
    against = np.einsum("ij,ij->i", normal[pairs[:, 0]], normal[pairs[:, 1]]) < -0.5
    size = np.linalg.norm(np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), axis=1)
    turned = np.unique(np.where(size[pairs[against, 0]] < size[pairs[against, 1]], pairs[against, 0], pairs[against, 1]))  # the smaller one
    if not len(turned):
        break
    for i in set(F[turned].ravel()):
        if not on_edge[i] and not support[i]:
            V[i] = V[list(around[i])].mean(0)


def refine(V, F, N, support, longest):
    """split every edge longer than `longest` at its midpoint (the tensors averaged, a midpoint between supports a
    support) and every triangle along with its split edges, into two, three or four."""
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    E, index = np.unique(E, axis=0, return_inverse=True)
    split = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1) > longest
    middle = np.full(len(E), -1)
    middle[split] = len(V) + np.arange(split.sum())
    m = middle[index.reshape(3, -1).T]                 # per triangle: the midpoints of ab, bc, ca, or -1
    count = (m >= 0).sum(1)
    out = [F[count == 0]]
    a, b, c = F[count == 3].T
    ab, bc, ca = m[count == 3].T
    out += [np.column_stack(t) for t in ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])]
    for k in range(3):                                # turned so that the edge that differs from the other two comes first
        turn = [k, (k + 1) % 3, (k + 2) % 3]
        one = (count == 1) & (m[:, k] >= 0)
        a, b, c = F[one][:, turn].T
        ab = m[one, k]
        out += [np.column_stack(t) for t in ([a, ab, c], [ab, b, c])]
        two = (count == 2) & (m[:, k] < 0)
        a, b, c = F[two][:, turn].T                   # ab is whole, bc and ca are split
        bc, ca = m[two, (k + 1) % 3], m[two, (k + 2) % 3]
        out += [np.column_stack(t) for t in ([c, ca, bc], [a, b, bc], [a, bc, ca])]
    V = np.vstack([V, V[E[split]].mean(1)])
    N = np.concatenate([N, N[E[split]].mean(1)])
    support = np.concatenate([support, support[E[split]].all(1)])
    return V, np.vstack(out), N, support, split.sum()


network_V, network_F, network_support = V.copy(), F.copy(), support.copy()
# the longest edges first, so that the long thin triangles of the fans at the supports end up as well shaped as the rest
longest = 2.0
while True:
    V, F, N, support, split = refine(V, F, N, support, longest)
    if not split:
        if longest == MESH:
            break
        longest = max(MESH, longest / np.sqrt(2))


def loop_subdivision(V, F, fixed, levels):
    """Loop subdivision of a triangle mesh: a smooth surface through the network, as the 'subdivision and smoothing'
    of the middle surface in AAG 2016 (section 3.1). The free edges follow the cubic B-spline of their polygon; the
    support vertices, and the edges between two of them on the boundary, stay where they are."""
    for _ in range(levels):
        E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        E, index, count = np.unique(E, axis=0, return_inverse=True, return_counts=True)
        index = index.reshape(3, -1).T
        free = count == 1
        opposite = np.full((len(E), 2), -1)
        for t, corner in enumerate(F):
            for k in range(3):
                slot = 0 if opposite[index[t, k], 0] < 0 else 1
                opposite[index[t, k], slot] = corner[(k + 2) % 3]
        edge_points = 0.5 * (V[E[:, 0]] + V[E[:, 1]])
        inner = ~free & (opposite[:, 1] >= 0)
        edge_points[inner] = 0.375 * (V[E[inner, 0]] + V[E[inner, 1]]) + 0.125 * (V[opposite[inner, 0]] + V[opposite[inner, 1]])
        n = np.bincount(E.ravel(), minlength=len(V))
        around = np.zeros_like(V)
        np.add.at(around, E[:, 0], V[E[:, 1]])
        np.add.at(around, E[:, 1], V[E[:, 0]])
        beta = (0.625 - (0.375 + 0.25 * np.cos(2 * np.pi / np.maximum(n, 3))) ** 2) / np.maximum(n, 3)
        points = (1 - n * beta)[:, None] * V + beta[:, None] * around
        on_rim = np.zeros(len(V), bool)
        on_rim[E[free].ravel()] = True
        rim_n = np.bincount(E[free].ravel(), minlength=len(V))
        rim_around = np.zeros_like(V)
        np.add.at(rim_around, E[free, 0], V[E[free, 1]])
        np.add.at(rim_around, E[free, 1], V[E[free, 0]])
        points[on_rim] = np.where((rim_n[on_rim] == 2)[:, None], 0.75 * V[on_rim] + 0.125 * rim_around[on_rim], V[on_rim])
        points[fixed] = V[fixed]
        middle = len(V) + np.arange(len(E))
        a, b, c = F.T
        ab, bc, ca = middle[index[:, 0]], middle[index[:, 1]], middle[index[:, 2]]
        F = np.vstack([np.column_stack(t) for t in ([a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca])])
        fixed = np.concatenate([fixed, fixed[E].all(1) & free])
        V = np.vstack([points, edge_points])
    return V, F


def closest_points(P, V, F):
    """the closest point of the triangles V[F] to every point of P"""
    near = cKDTree(V[F].mean(1)).query(P, k=12)[1]
    a, b, c = V[F[near, 0]], V[F[near, 1]], V[F[near, 2]]
    p = P[:, None, :]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    normal /= np.linalg.norm(normal, axis=-1)[..., None] + 1e-15
    q = p - np.einsum("ijk,ijk->ij", p - a, normal)[..., None] * normal
    inside = np.ones(near.shape, bool)
    for u, v in ((a, b), (b, c), (c, a)):              # the plane point is inside if it lies left of all three sides
        inside &= np.einsum("ijk,ijk->ij", np.cross(v - u, q - u), normal) >= 0
    best = np.where(inside[..., None], q, np.inf)
    for u, v in ((a, b), (b, c), (c, a)):              # or the closest point of a side
        s_ = np.clip(np.einsum("ijk,ijk->ij", p - u, v - u) / np.maximum(np.einsum("ijk,ijk->ij", v - u, v - u), 1e-15), 0, 1)
        side = u + s_[..., None] * (v - u)
        closer = np.linalg.norm(side - p, axis=-1) < np.linalg.norm(best - p, axis=-1)
        best[closer] = side[closer]
    pick = np.argmin(np.linalg.norm(best - p, axis=-1), axis=1)
    return best[np.arange(len(P)), pick]


# the refined triangles are flat pieces of the network's faces (its folds stay sharp, 91 % of the edge length lies flat):
# every vertex goes onto the smooth surface of the network's Loop subdivision, the supports stay where they are
if LOOP:
    smooth_V, smooth_F = loop_subdivision(network_V, network_F, network_support.copy(), LOOP)
    E = np.sort(np.vstack([smooth_F[:, [0, 1]], smooth_F[:, [1, 2]], smooth_F[:, [2, 0]]]), axis=1)
    E, count = np.unique(E, axis=0, return_counts=True)
    smooth_rim = E[count == 1]                         # the rim of the smooth surface: the B-splines of the free edges
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    E, count = np.unique(E, axis=0, return_counts=True)
    rim = np.zeros(len(V), bool)
    rim[E[count == 1].ravel()] = True
    inner = ~support & ~rim
    V[inner] = closest_points(V[inner], smooth_V, smooth_F)
    # a vertex on a free edge goes onto the rim of the smooth surface (along an opening the polygon of the network lies
    # on the smooth surface, which reaches past it into the opening, so its closest point would stay on the polygon)
    free = rim & ~support
    a, b = smooth_V[smooth_rim[:, 0]], smooth_V[smooth_rim[:, 1]]
    near = cKDTree(0.5 * (a + b)).query(V[free], k=16)[1]
    s_ = np.clip(np.einsum("ijk,ijk->ij", V[free][:, None] - a[near], b[near] - a[near]) / np.maximum(np.einsum("ijk,ijk->ij", b[near] - a[near], b[near] - a[near]), 1e-15), 0, 1)
    on = a[near] + s_[..., None] * (b[near] - a[near])
    V[free] = on[np.arange(len(near)), np.argmin(np.linalg.norm(on - V[free][:, None], axis=-1), axis=1)]
A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
normal = np.cross(B - A, C - A)
area = np.linalg.norm(normal, axis=1) / 2
normal /= 2 * area[:, None]
vertex_normal = np.zeros_like(V)
for k in range(3):
    np.add.at(vertex_normal, F[:, k], normal * area[:, None])
vertex_normal /= np.linalg.norm(vertex_normal, axis=1)[:, None] + 1e-12
print(f"4. thrust surface: {len(V)} vertices, {len(F)} triangles, {area.sum():.1f} m2")

# 2. the force flow per triangle: principal compression direction in the tangent plane and its anisotropy m (0 - 1)
T = N[F].mean(1)
P = np.eye(3)[None] - normal[:, :, None] * normal[:, None, :]
T = P @ T @ P
values, vectors = np.linalg.eigh(T)
flow = vectors[:, :, 2]
anisotropy = np.clip((values[:, 2] - values[:, 1]) / (values[:, 2] + values[:, 1] + 1e-12), 0, 1)

# the gradient operator of a piecewise linear field on the triangles: grad = sum phi_i (n x e_i) / 2A
rows, cols, data = [], [], []
for k in range(3):
    e = V[F[:, (k + 2) % 3]] - V[F[:, (k + 1) % 3]]
    g = np.cross(normal, e) / (2 * area[:, None])
    for d in range(3):
        rows.append(3 * np.arange(len(F)) + d)
        cols.append(F[:, k])
        data.append(g[:, d])
G = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(3 * len(F), len(V))).tocsr()

# 3. the distance to the supports on the surface: the heat method (Crane, Weischedel and Wardetzky 2013, geometry-central
# through potpourri3d), as for the MADA courses in tools/tiling/mada/signed_distance.py; its gradient, smoothed by a
# short vector diffusion (mass + l^2 cotan Laplacian) and set to unit length, points away from the nearest support
geodesic = pp3d.MeshHeatMethodDistanceSolver(V, F).compute_distance_multisource(np.flatnonzero(support))
mass = pp3d.vertex_areas(V, F)
diffuse = factorized((diags(mass) + SPREAD**2 * pp3d.cotan_laplacian(V, F)).tocsc())
raw = (G @ geodesic).reshape(-1, 3)
at_vertex = np.zeros_like(V)
for k in range(3):
    np.add.at(at_vertex, F[:, k], raw * area[:, None] / 3)
at_vertex = np.column_stack([diffuse(at_vertex[:, d]) for d in range(3)])
away = at_vertex[F].mean(1)
away -= np.einsum("ij,ij->i", away, normal)[:, None] * normal
away /= np.linalg.norm(away, axis=1)[:, None] + 1e-12
flow *= np.sign(np.einsum("ij,ij->i", flow, away))[:, None] + (np.einsum("ij,ij->i", flow, away) == 0)[:, None]

# the free edges (the edge arches and the openings): the force runs along them, so a course must meet them square.
# Near a free edge (a band of EDGE metres, from a second heat-method distance) the distance gradient is turned along it.
edge_count = {}
for f_ in F:
    for k in range(3):
        key = (min(f_[k], f_[(k + 1) % 3]), max(f_[k], f_[(k + 1) % 3]))
        edge_count[key] = edge_count.get(key, 0) + 1
rim = np.zeros(len(V), bool)
rim[[i for key, c in edge_count.items() if c == 1 for i in key]] = True
to_edge = pp3d.MeshHeatMethodDistanceSolver(V, F).compute_distance_multisource(np.flatnonzero(rim & ~support))
across = (G @ to_edge).reshape(-1, 3)
across -= np.einsum("ij,ij->i", across, normal)[:, None] * normal
across /= np.linalg.norm(across, axis=1)[:, None] + 1e-12
along_edge = away - np.einsum("ij,ij->i", away, across)[:, None] * across
along_edge /= np.linalg.norm(along_edge, axis=1)[:, None] + 1e-12
edge_weight = np.exp(-((to_edge[F].mean(1) / EDGE) ** 2))

# phi, the course number: 0 on the supports, one course per course height. With FIELD = "distance" (the striping of the
# built vault, DETAIL 2016 Fig. 10b) the courses are offsets of the supports: phi is the geodesic distance counted in
# course heights, h = 80 cm at a support shrinking linearly to 40 cm at the farthest point (the top), so
# phi = integral of 1 / h. With FIELD = "force" phi is fitted by least squares (a Poisson equation) to the principal
# compression of the network over h where it has a clear direction, to the distance gradient elsewhere.
centroid = (A + B + C) / 3
farthest = geodesic.max()
if FIELD == "force":
    direction = anisotropy[:, None] * flow + (1 - anisotropy[:, None]) * away
else:
    direction = (1 - edge_weight[:, None]) * away + edge_weight[:, None] * along_edge
direction /= np.linalg.norm(direction, axis=1)[:, None] + 1e-12
if FIELD in ("force", "edges", "built", "guides", "lines", "patches"):
    level = np.clip(geodesic[F].mean(1) / farthest, 0, 1)
    height = HEIGHT[0] + (HEIGHT[1] - HEIGHT[0]) * level
    zb_, zt_ = stone(((A + B + C) / 3)[:, :2])
    thick = np.clip((zt_ - zb_) * np.abs(normal[:, 2]), 0.04, 0.4)
    height = height * (np.median(thick) / thick) ** WEIGHT
    W = diags(np.repeat(area, 3))
    L = (G.T @ W @ G).tocsr()
    rhs = G.T @ W @ (direction / height[:, None]).ravel()
    if FIELD == "built":
        # the courses of the stones as built, read automatically: every stone's extrados outline; two stones that share
        # a joint across the force lie in neighbouring courses (the one farther from the supports one higher), along
        # the force in the same course; the course numbers follow by least squares from the stones on the supports (0)
        centre_of = cKDTree(centroid)
        loops, middles, owners = [], [], []
        for i_, s_ in enumerate(stones):
            _, t_ = centre_of.query(np.array(s_.centroid()))
            face = max(s_.faces(), key=lambda f: np.dot(s_.face_normal(f), normal[t_]) * (s_.face_area(f) > 0.02))
            loop = np.array(s_.face_coordinates(face))
            loops.append(loop)
            middles += list(0.5 * (loop + np.roll(loop, -1, 0)))
            owners += [i_] * len(loop)
        middles, owners = np.array(middles), np.array(owners)
        sides = np.vstack([np.roll(l_, -1, 0) - l_ for l_ in loops])
        _, t_ = centre_of.query(middles)
        is_bed = np.abs(np.einsum("ij,ij->i", sides, direction[t_])) < np.cos(np.radians(45)) * np.linalg.norm(sides, axis=1)
        far = geodesic[cKDTree(V).query([l_.mean(0) for l_ in loops])[1]]
        rows, value = [], []
        for a_, b_ in cKDTree(middles).query_pairs(0.06):
            i_, j_ = owners[a_], owners[b_]
            if i_ == j_:
                continue
            bed = is_bed[a_] and is_bed[b_]
            if bed:
                i_, j_ = (i_, j_) if far[i_] < far[j_] else (j_, i_)
            rows.append((i_, j_)); value.append(1.0 if bed else 0.0)
        rows, value = np.array(rows), np.array(value)
        on_support = np.array([cKDTree(V[support]).query(l_)[0].min() < 0.10 for l_ in loops])
        n_ = len(loops)
        D_ = coo_matrix((np.concatenate([-np.ones(len(rows)), np.ones(len(rows))]),
                         (np.tile(np.arange(len(rows)), 2), np.concatenate([rows[:, 0], rows[:, 1]]))), shape=(len(rows), n_)).tocsr()
        S_ = coo_matrix((np.full(on_support.sum(), 10.0), (np.arange(on_support.sum()), np.flatnonzero(on_support))), shape=(on_support.sum(), n_)).tocsr()
        M_ = sparse_vstack([D_, S_]).tocsc()
        course_of_stone = np.round(spsolve((M_.T @ M_).tocsc(), M_.T @ np.concatenate([value, np.zeros(on_support.sum())]))).astype(int)
        ok_ = np.abs(course_of_stone[rows[:, 1]] - course_of_stone[rows[:, 0]] - value) < 0.5
        print(f"   stones as built: {len(rows)} shared joints, {100 * ok_.mean():.0f} % agree with the course numbers 0 - {course_of_stone.max()}")
        # every triangle under a stone (its centroid moved along the surface normal onto the stone's extrados face lies
        # inside that face) wants phi = its course + 1/2; the triangles also take that stone as their voussoir (below)
        inside = np.full(len(F), -1)
        _, near_ = cKDTree(np.array([l_.mean(0) for l_ in loops])).query(centroid, k=8)
        for i_, l_ in enumerate(loops):
            o_ = l_.mean(0)
            n_ = np.sum(np.cross(l_ - o_, np.roll(l_, -1, 0) - o_), axis=0)
            n_ /= np.linalg.norm(n_)
            e1 = l_[0] - o_
            e1 -= (e1 @ n_) * n_
            e1 /= np.linalg.norm(e1)
            e2 = np.cross(n_, e1)
            ts_ = np.flatnonzero((near_ == i_).any(1) & (inside < 0))
            if not len(ts_):
                continue
            c_ = centroid[ts_]
            m_ = normal[ts_]
            q_ = c_ + (((o_ - c_) @ n_) / (m_ @ n_))[:, None] * m_
            x_, y_ = (q_ - o_) @ e1, (q_ - o_) @ e2
            px, py = (l_ - o_) @ e1, (l_ - o_) @ e2
            qx, qy = np.roll(px, -1), np.roll(py, -1)
            cross = ((py[None] > y_[:, None]) != (qy[None] > y_[:, None])) & \
                    (x_[:, None] < (qx - px)[None] * (y_[:, None] - py[None]) / (qy - py + 1e-12)[None] + px[None])
            inside[ts_[cross.sum(1) % 2 == 1]] = i_
        target = np.zeros(len(V)); weight_v = np.zeros(len(V))
        have = inside >= 0
        for k_ in range(3):
            np.add.at(target, F[have, k_], area[have] * (course_of_stone[inside[have]] + 0.5))
            np.add.at(weight_v, F[have, k_], area[have])
        target = np.divide(target, weight_v, out=np.zeros_like(target), where=weight_v > 0)
        P_ = diags(FIT * weight_v)
        L = (L + P_).tocsr()
        rhs = rhs + P_ @ target
    fixed = support.copy()
    phi = np.zeros(len(V))
    if FIELD == "guides":
        # a few course lines given as input (GUIDES: polylines in plan, each with its course number): phi equals the
        # course number along them, every 2 cm, and follows the rules above in between
        plan = cKDTree(V[:, :2])
        for guide in json.load(open(GUIDES))["guides"]:
            points = np.array(guide["points"], float)[:, :2]
            for a_, b_ in zip(points[:-1], points[1:]):
                n_ = max(2, int(np.linalg.norm(b_ - a_) / 0.02))
                _, v_ = plan.query(a_ + np.linspace(0, 1, n_)[:, None] * (b_ - a_))
                fixed[v_] = True
                phi[v_] = guide["course"]
    free = np.flatnonzero(~fixed)
    phi[free] = spsolve(L[free][:, free].tocsc(), rhs[free] - L[free][:, fixed] @ phi[fixed])
else:
    shrink = HEIGHT[0] - HEIGHT[1]
    phi = -farthest / shrink * np.log(1 - shrink * geodesic / (farthest * HEIGHT[0]))
grad = (G @ phi).reshape(-1, 3)
cosine = np.abs(np.einsum("ij,ij->i", grad, flow)) / (np.linalg.norm(grad, axis=1) + 1e-12)
off = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
clear = anisotropy > 0.3
print(f"   phi: 0 - {phi.max():.2f}, course lines off the force flow by {np.average(off[clear], weights=area[clear]):.1f} deg on average "
      f"where it has a clear direction ({100 * area[clear].sum() / area.sum():.0f} % of the surface)")


# 4. the course curves phi = k + 1/2: marching triangles, chained into polylines
def isolines(c, field=None, where=True):
    """the curves phi = c (or field = c, in the triangles where), as a list of (points, closed)."""
    g_ = (phi if field is None else field) - c
    g_[g_ == 0] = 1e-12                              # a vertex exactly on the curve (on a guide) counts as above it
    f = g_[F]
    points, links = {}, {}
    for t in np.flatnonzero((f.min(1) < 0) & (f.max(1) > 0) & where):
        keys = []
        for k in range(3):
            i, j = F[t, k], F[t, (k + 1) % 3]
            if g_[i] * g_[j] < 0:
                key = (min(i, j), max(i, j))
                s = g_[key[0]] / (g_[key[0]] - g_[key[1]])
                points[key] = V[key[0]] + s * (V[key[1]] - V[key[0]])
                keys.append(key)
        a, b = keys
        links.setdefault(a, []).append(b)
        links.setdefault(b, []).append(a)
    curves, seen = [], set()
    for start in [key for key, n in links.items() if len(n) == 1] + list(links):
        if start in seen:
            continue
        chain, key = [start], start
        seen.add(start)
        while True:
            nxt = [n for n in links[key] if n not in seen]
            if not nxt:
                break
            key = nxt[0]
            chain.append(key)
            seen.add(key)
        closed = len(chain) > 2 and len(links[start]) == 2 and start in links[chain[-1]]
        if len(chain) > 2:
            curves.append((np.array([points[k] for k in chain]), closed))
    return curves


class Curve:
    """a polyline with its arc length, open or closed."""

    def __init__(self, points, closed):
        self.closed = closed
        self.points = np.vstack([points, points[:1]]) if closed else points
        self.s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(self.points, axis=0), axis=1))])
        self.length = self.s[-1]

    def at(self, s):
        s = np.mod(s, self.length) if self.closed else np.clip(s, 0, self.length)
        return np.column_stack([np.interp(s, self.s, self.points[:, d]) for d in range(3)])

    def samples(self, step=0.01):
        s = np.linspace(0, self.length, max(2, int(self.length / step)))
        return s, self.at(s)


K = int(np.floor(phi.max()))
courses = []                                          # per course curve: course k, the curve, the head joint positions s
for k in range(K + 1):
    for points, closed in isolines(k + 0.5):
        curve = Curve(points, closed)
        if curve.length < WIDTH / 2:
            continue
        n = max(3 if closed else 1, int(round(curve.length / WIDTH)))
        # 5. head joints every WIDTH, alternately a whole and a half voussoir at an open edge (Rippmann et al. 2016)
        if closed:
            s = np.arange(n) * curve.length / n
        elif k % 2 and n > 1:
            s = np.concatenate([[0], (np.arange(n) + 0.5) * curve.length / n, [curve.length]])
        else:
            s = np.linspace(0, curve.length, n + 1)
        courses.append([k, curve, s])
print(f"   {K + 1} courses, {len(courses)} course curves")

# 6. the bond: every head joint moves towards halfway between the head joints of the courses above and below
# (Rippmann and Block 2018, Fig. 13), no closer than a third of a voussoir to the next joint in its own course
for _ in range(STAGGER):
    joints = {}
    for k, curve, s in courses:
        joints.setdefault(k, []).append(curve.at(s if curve.closed else s[1:-1]))
    joints = {k: np.vstack(j) for k, j in joints.items()}
    for course in courses:
        k, curve, s = course
        others = [joints[kk] for kk in (k - 1, k + 1) if kk in joints and len(joints[kk])]
        if not others:
            continue
        where, points = curve.samples()
        distance, nearest = cKDTree(points).query(np.vstack(others))
        mark = np.sort(where[nearest[distance < HEIGHT[0]]])
        if curve.closed:
            mark = np.concatenate([mark - curve.length, mark, mark + curve.length])
            s_ = np.concatenate([s[-1:] - curve.length, s, s[:1] + curve.length])
        else:
            s_ = s
        new = s.copy()
        for j in range(len(s)) if curve.closed else range(1, len(s) - 1):
            jj = j + 1 if curve.closed else j
            a, b = s_[jj - 1], s_[jj + 1]
            target = 0.5 * (a + b)
            left, right = mark[mark < s[j]], mark[mark > s[j]]
            if len(left) and len(right) and right[0] - left[-1] < 2 * WIDTH:
                target = 0.5 * target + 0.25 * (left[-1] + right[0])
            new[j] = s[j] + 0.3 * (target - s[j])
            new[j] = np.clip(new[j], a + WIDTH / 3, b - WIDTH / 3) if b - a > 2 * WIDTH / 3 else 0.5 * (a + b)
        course[2] = np.sort(np.mod(new, curve.length)) if curve.closed else new

# 7. the voussoirs: every triangle goes to the voussoir of the closest course curve of its course (its phi rounded
# down), between the head joints there; so a bed joint follows phi = k and a head joint runs square to the course
# curve, with the force. A sliver of a course with no course curve of its own (at a ridge) joins the closest one.
centroid_phi = phi[F].mean(1)
course_of_triangle = np.clip(np.floor(centroid_phi), 0, K).astype(int)
first, samples, owner, where = [], [], [], []
offset = 0
for n, (k, curve, s) in enumerate(courses):
    first.append(offset)
    offset += len(s) if curve.closed else len(s) - 1
    w, p = curve.samples()
    samples.append(p)
    owner.append(np.full(len(w), n))
    where.append(w)
samples, owner, where = np.vstack(samples), np.concatenate(owner), np.concatenate(where)
course_k = np.array([c[0] for c in courses])
label = np.full(len(F), -1)
for k in range(K + 1):
    mine = np.flatnonzero(course_k[owner] == k)
    rows = np.flatnonzero(course_of_triangle == k)
    if not len(rows):
        continue
    distance, nearest = cKDTree(samples[mine]).query(centroid[rows]) if len(mine) else (np.full(len(rows), np.inf), None)
    near = distance < HEIGHT[0]
    if len(mine):
        n_, w_ = owner[mine[nearest[near]]], where[mine[nearest[near]]]
        for r, n__, w__ in zip(rows[near], n_, w_):
            k_, curve, s = courses[n__]
            j = np.searchsorted(s, w__) - 1
            label[r] = first[n__] + (j % len(s) if curve.closed else int(np.clip(j, 0, len(s) - 2)))
lonely = np.flatnonzero(label < 0)
if len(lonely):
    labelled = np.flatnonzero(label >= 0)
    _, nearest = cKDTree(centroid[labelled]).query(centroid[lonely])
    label[lonely] = label[labelled[nearest]]
print(f"   {len(lonely)} triangles ({100 * area[lonely].sum() / area.sum():.1f} % of the surface) at ridges joined the closest voussoir")

if FIELD == "built":
    # the voussoirs of the stones as built: every triangle takes the stone above it, the joints between stones (gaps of
    # a centimetre or two) the closest one, so bed and head joints follow the outlines of the stones
    label = inside.copy()
    gap = np.flatnonzero(label < 0)
    have = np.flatnonzero(label >= 0)
    label[gap] = label[have[cKDTree(centroid[have]).query(centroid[gap])[1]]]
    course_of_triangle = course_of_stone[label]

edge_triangles = {}
for t in range(len(F)):
    for k in range(3):
        key = (min(F[t, k], F[t, (k + 1) % 3]), max(F[t, k], F[t, (k + 1) % 3]))
        edge_triangles.setdefault(key, []).append(t)
inner_edges = np.array([key for key, t in edge_triangles.items() if len(t) == 2])
inner_pairs = np.array([t for t in edge_triangles.values() if len(t) == 2])

if FIELD in ("lines", "patches"):
    # the voussoirs from drawn lines (LINES: course lines and head joints, polylines on the middle surface of the vault):
    # every point goes onto the thrust surface, every segment is walked from triangle to triangle straight to its end, a
    # line that ends free is carried on to the edge of the surface (REACH at most); the edges of the surface crossed on
    # the way are joints, and the triangles that hang together without crossing a joint are one voussoir
    drawn = json.load(open(LINES))
    course_lines = [np.array(line, float) for line in drawn["courses"]]
    head_joints = [np.array(line, float) for line in drawn["joints"]] if JOINTS else []
    triangle_tree = cKDTree(centroid)

    # every drawn point onto the thrust surface: the closest of the triangles around it
    def onto_surface(point):
        _, near = triangle_tree.query(point, k=64)
        corners = np.stack([A[near], B[near], C[near]], axis=1)
        w = np.linalg.solve(np.stack([A[near] - C[near], B[near] - C[near], normal[near]], axis=2), (point - C[near])[:, :, None])[:, :, 0]
        on = np.where(((w[:, 0] >= 0) & (w[:, 1] >= 0) & (w[:, 0] + w[:, 1] <= 1))[:, None], point - w[:, 2:] * normal[near], np.inf)
        for k in range(3):                            # or on one of the three sides
            a, b = corners[:, k], corners[:, (k + 1) % 3]
            s_ = np.clip(np.einsum("ij,ij->i", point - a, b - a) / np.einsum("ij,ij->i", b - a, b - a), 0, 1)
            side = a + s_[:, None] * (b - a)
            closer = np.linalg.norm(side - point, axis=1) < np.linalg.norm(on - point, axis=1)
            on[closer] = side[closer]
        best = np.argmin(np.linalg.norm(on - point, axis=1))
        return near[best], on[best]

    if FIELD == "patches":
        # the course lines from the rough global subdivision of the vault (PATCHES): a few lines, each the geodesics on the
        # thrust surface through a few given points, bound strips, one from each support and one along each arm between
        # the openings and the edge. Inside a strip a course line is a blend of its two ends: the points where the distance
        # on the surface to the first curve (a support or a line; the heat method) is a given share of the sum of the
        # distances to both. Next to a support such a line is an offset of the support, next to a line an offset of that line.
        given = json.load(open(PATCHES))
        heat = pp3d.MeshHeatMethodDistanceSolver(V, F)
        vertex_tree = cKDTree(V)

        geodesics = pp3d.EdgeFlipGeodesicSolver(V, F)

        def geodesic(points):
            """the line through the given points: from each to the next the shortest way on the thrust surface"""
            points = [onto_surface(np.array(point, float))[1] for point in points]
            at = [int(vertex_tree.query(point)[1]) for point in points]
            pieces = [geodesics.find_geodesic_path(a_, b_)[1:-1] if a_ != b_ else np.zeros((0, 3)) for a_, b_ in zip(at[:-1], at[1:])]
            return np.vstack([points[0]] + [row for piece, point in zip(pieces, points[1:]) for row in (piece, point)])

        def smoothed(points):
            """a cubic spline through points on the surface (a knot every KNOTS, the ends held). The thrust surface is the
            network in flat triangles, so the spline is left as it is, a centimetre off it, and not laid back on its folds."""
            curve = Curve(points, False)
            s_ = np.linspace(0, 1, max(8, int(curve.length / 0.02)))
            knots = np.concatenate([[0] * 3, np.linspace(0, 1, max(2, int(round(curve.length / KNOTS)) + 1)), [1] * 3])
            spline_ = make_lsq_spline(s_, curve.at(s_ * curve.length), knots, k=3, w=np.where((s_ == 0) | (s_ == 1), 100.0, 1.0))
            return spline_(np.linspace(0, 1, max(2, int(curve.length / 0.05))))

        def distance_to(line):
            dense = np.vstack([a_ + np.linspace(0, 1, max(2, int(np.linalg.norm(b_ - a_) / 0.01)))[:, None] * (b_ - a_) for a_, b_ in zip(line[:-1], line[1:])])
            return heat.compute_distance_multisource(np.unique(vertex_tree.query(dense)[1]).tolist())

        given_lines = {name: smoothed(geodesic(points)) for name, points in given["lines"].items()}
        given_lines.update({name: geodesic(points) for name, points in given["centre"].items()})   # with their corners
        pairs = np.array(list(edge_count))
        pairs = pairs[support[pairs].all(1)]              # the supports one by one: the support vertices that hang together
        group = connected_components(coo_matrix((np.ones(len(pairs)), pairs.T), shape=(len(V), len(V))), directed=False)[1]
        to_support = [heat.compute_distance_multisource(np.flatnonzero(support & (group == g_)).tolist())
                      for g_ in np.unique(group[support]) if (support & (group == g_)).sum() > 3]
        course_lines = list(given_lines.values())
        for patch in given["patches"]:
            last = given_lines[patch["to"]]
            to_last = distance_to(last)
            to_first = min(to_support, key=lambda d_: d_[vertex_tree.query(last)[1]].mean()) if patch["from"] == "support" else distance_to(given_lines[patch["from"]])
            share = to_first / np.maximum(to_first + to_last, 1e-9)
            between = np.einsum("ij,ij->i", (G @ to_first).reshape(-1, 3), (G @ to_last).reshape(-1, 3)) < 0
            # the course lines of the strip: its count, spaced evenly or graded (the course height grows by the factor
            # "grading" from the first end of the strip to the last; 1 = even)
            n_, g_ = patch["count"], patch.get("grading", 1.0)
            u_ = np.arange(1, n_ + 1) / (n_ + 1)
            for at in (u_ if abs(g_ - 1) < 1e-9 else (g_ ** u_ - 1) / (g_ - 1)):
                pieces = [Curve(points, False) for points, closed in isolines(at, share, between)]
                piece = min([c for c in pieces if c.length > 0.3], key=lambda c: (to_first + to_last)[vertex_tree.query(c.points)[1]].mean())
                course_lines.append(smoothed(piece.points))   # the level set follows the triangles and the corners of the support

        # a course line or head joint that ends within SNAP of another course line ends on it, at a point of that line
        def closest_on(line, point):
            a_, b_ = line[:-1], line[1:]
            s_ = np.clip(np.einsum("ij,ij->i", point - a_, b_ - a_) / np.einsum("ij,ij->i", b_ - a_, b_ - a_), 0, 1)
            n = np.argmin(np.linalg.norm(a_ + s_[:, None] * (b_ - a_) - point, axis=1))
            on = line[n] if s_[n] == 0 else line[n + 1] if s_[n] == 1 else a_[n] + s_[n] * (b_[n] - a_[n])
            return np.linalg.norm(on - point), n + s_[n], on

        added = [[] for _ in course_lines]
        for n_, line in enumerate(course_lines + head_joints):
            for end in (0, -1):
                distance, place, point, m = min(closest_on(other, line[end]) + (m,) for m, other in enumerate(course_lines) if m != n_)
                if distance < SNAP:
                    line[end] = point
                    if place % 1:
                        added[m].append((place, point))
        course_lines = [np.array([point for _, point in sorted([(float(n), point) for n, point in enumerate(line)] + extra, key=lambda x: x[0])])
                        for line, extra in zip(course_lines, added)]
        print(f"   patches: {len(given_lines)} lines given ({sum(len(c) for c in list(given['lines'].values()) + list(given['centre'].values()))} points), "
              f"{len(course_lines) - len(given_lines)} course lines generated in {len(given['patches'])} strips")

    courses_drawn = len(course_lines)
    drawn = course_lines + head_joints
    times, passing = {}, set()
    for line in drawn:
        passing.update(tuple(point) for point in line[1:-1])
        for point in line:
            times[tuple(point)] = times.get(tuple(point), 0) + 1
    nodes = np.array(list(times) if FIELD == "lines" else [point for point, n in times.items() if n > 1])

    def walk(t, p, q, goal):
        """cut the edges of the surface from triangle t at p straight towards q, up to triangle goal; the triangle reached."""
        d = q - p
        length = np.linalg.norm(d)
        m = np.cross(d, normal[t] + (normal[goal] if goal >= 0 else normal[t]))
        came = None
        for _ in range(100000):
            if t == goal:
                break
            side = (V[F[t]] - p) @ m
            side[side == 0] = 1e-12
            leave = None
            for k in range(3):
                a, b = F[t, k], F[t, (k + 1) % 3]
                key = (min(a, b), max(a, b))
                if side[k] * side[(k + 1) % 3] < 0 and key != came:
                    along = (V[a] + side[k] / (side[k] - side[(k + 1) % 3]) * (V[b] - V[a]) - p) @ d / length
                    if leave is None or along > leave[0]:
                        leave = along, key
            if leave is None or leave[0] > length:
                break
            came = leave[1]
            crossed.add(came)
            if len(edge_triangles[came]) == 1:
                return -1                              # over the edge of the surface
            t = [n for n in edge_triangles[came] if n != t][0]
        return t

    crossed, lost, as_drawn = set(), 0, []
    for n_, line in enumerate(drawn):
        as_drawn += list(zip(line[:-1], line[1:]))
        where = [onto_surface(point) for point in line]
        # an end that no line passes (for a head joint: that no line touches) is free, and carried on
        free = [tuple(line[end]) not in passing and (n_ < courses_drawn or times[tuple(line[end])] == 1) for end in (0, -1)]
        if free[0]:
            (t0, a_), (t1, b_) = where[:2]
            walk(t0, a_, a_ + REACH * (a_ - b_) / np.linalg.norm(a_ - b_), -2)
        for n, ((t0, a_), (t1, b_)) in enumerate(zip(where[:-1], where[1:])):
            if free[1] and n == len(line) - 2:
                walk(t0, a_, b_ + REACH * (b_ - a_) / np.linalg.norm(b_ - a_), -2)
            else:
                reached = walk(t0, a_, b_, t1)
                if reached not in (t1, -1):           # stopped at the side of the last triangle: that side is crossed too
                    sides = lambda t: {(min(F[t, k], F[t, (k + 1) % 3]), max(F[t, k], F[t, (k + 1) % 3])) for k in range(3)}
                    shared = sides(reached) & sides(t1)
                    crossed.update(shared)
                    if not shared:                    # or at a corner: the same walk from the other end
                        lost += walk(t1, b_, a_, reached) != reached
    cut = np.array([tuple(key) in crossed for key in inner_edges])
    label = connected_components(coo_matrix((np.ones((~cut).sum()), inner_pairs[~cut].T), shape=(len(F), len(F))), directed=False)[1]
    course_of_triangle = np.zeros(len(F), int)
    print(f"   drawn lines: {courses_drawn} course lines and {len(drawn) - courses_drawn} head joints, {len(times)} points, "
          f"{cut.sum()} edges of the surface cut, {lost} segments ended beside the triangle of their end point")

# 8. clean up: a voussoir keeps only its largest connected piece, and pieces or voussoirs smaller than a quarter of
# the target size go to the neighbour they share the longest joint with
smallest = 0.0 if FIELD == "built" else 0.004 if FIELD in ("lines", "patches") else 0.25 * WIDTH * HEIGHT[1]
for _ in range(10):
    same = label[inner_pairs[:, 0]] == label[inner_pairs[:, 1]]
    pieces = connected_components(coo_matrix((np.ones(same.sum()), inner_pairs[same].T), shape=(len(F), len(F))), directed=False)[1]
    piece_area = np.bincount(pieces, weights=area)
    biggest = np.zeros(label.max() + 1, int) - 1
    order = np.argsort(-piece_area[pieces])
    for t in order:
        if biggest[label[t]] < 0:
            biggest[label[t]] = pieces[t]
    loose = (pieces != biggest[label]) | (piece_area[pieces] < smallest)
    if not loose.any():
        break
    a, b = inner_pairs[:, 0], inner_pairs[:, 1]
    across = pieces[a] != pieces[b]
    votes = {}
    for x, y in zip(np.concatenate([a[across], b[across]]), np.concatenate([b[across], a[across]])):
        if loose[x] and not loose[y]:
            votes.setdefault(pieces[x], {}).setdefault(label[y], 0)
            votes[pieces[x]][label[y]] += 1
    if not votes:
        break
    for piece, others in votes.items():
        label[pieces == piece] = max(others, key=others.get)
used, label = np.unique(label, return_inverse=True)
course_of = np.zeros(len(used), int)
course_of[label] = course_of_triangle
print(f"   {len(used)} voussoirs")

# 9. the joints: the edges between triangles of two voussoirs (and the free edges), smoothed into straight-ish lines
# between their corners, so that both neighbours keep the same, shared joint
boundary = [key for key, t in edge_triangles.items() if len(t) == 1 or label[t[0]] != label[t[1]]]
on_rim = np.zeros(len(V), bool)
for key, t in edge_triangles.items():
    if len(t) == 1:
        on_rim[list(key)] = True
links = [[] for _ in V]
for i, j in boundary:
    links[i].append(j)
    links[j].append(i)
smooth = np.array([len(n) == 2 and not on_rim[i] for i, n in enumerate(links)])
idx = np.flatnonzero(smooth)
pair = np.array([links[i] for i in idx])
X = V.copy()
for _ in range(0 if FIELD in ("lines", "patches") else 200):
    X[idx] = 0.5 * X[idx] + 0.25 * (X[pair[:, 0]] + X[pair[:, 1]])
if FIELD in ("lines", "patches"):
    # the joints run along edges of the surface next to the drawn lines: every vertex of a joint moves onto the closest
    # drawn line (a vertex where three voussoirs meet onto the closest drawn point)
    fine = np.vstack([a_ + np.linspace(0, 1, max(2, int(np.linalg.norm(b_ - a_) / 0.002)))[:, None] * (b_ - a_) for a_, b_ in as_drawn])
    count = np.array([len(n) for n in links])
    on_joint = np.flatnonzero((count >= 2) & ~on_rim)
    target = fine[cKDTree(fine).query(V[on_joint])[1]]
    corner = count[on_joint] >= 3
    distance, nearest = cKDTree(nodes).query(V[on_joint[corner]])
    target[corner] = np.where((distance < 0.12)[:, None], nodes[nearest], target[corner])
    X[on_joint] = target

# outlines: the boundary loop of every voussoir, from its triangles' edges
loops = [[] for _ in used]
next_of = [dict() for _ in used]
for t in range(len(F)):
    b = label[t]
    for k in range(3):
        i, j = F[t, k], F[t, (k + 1) % 3]
        key = (min(i, j), max(i, j))
        if len(edge_triangles[key]) == 1 or label[edge_triangles[key][0]] != label[edge_triangles[key][1]]:
            next_of[b][i] = j
polygons, split = [], 0
for b in range(len(used)):
    nxt = next_of[b]
    rings, seen = [], set()
    for start in nxt:
        if start in seen:
            continue
        ring, i = [], start
        while i not in seen and i in nxt:
            seen.add(i)
            ring.append(i)
            i = nxt[i]
        rings.append(ring)
    split += len(rings) > 1
    ring = max(rings, key=len)
    polygons.append(X[ring])
print(f"   {split} voussoirs with more than one outline (a hole or two parts)")

# the tiles as one polygon mesh, as the stone pattern of the vault: a face per voussoir, its corners the points where
# three voussoirs meet (at a T-junction too, so the face along the through line has that point as well and the
# neighbours share every edge) or where a joint meets the edge of the surface; along the edge of the surface a point
# every RIM_STEP keeps it curved
degree = np.array([len(n) for n in links])
corners = degree >= 3
rim_next = {}
for i, j in boundary:
    if on_rim[i] and on_rim[j] and len(edge_triangles[(min(i, j), max(i, j))]) == 1:
        rim_next.setdefault(i, []).append(j)
        rim_next.setdefault(j, []).append(i)
seen = set()
for start in rim_next:                                 # along each loop of the edge: a point every RIM_STEP, so it stays curved
    if start in seen:
        continue
    loop, i, before = [], start, None
    while i not in seen:
        seen.add(i)
        loop.append(i)
        i, before = next((j for j in rim_next[i] if j != before), rim_next[i][0]), i
    run = 0.0
    for a_, b_ in zip(loop, loop[1:] + loop[:1]):
        run = 0.0 if corners[a_] else run + np.linalg.norm(X[b_] - X[a_])
        if run > RIM_STEP:
            corners[b_], run = True, 0.0
faces = []
for b in range(len(used)):
    nxt, seen, rings = next_of[b], set(), []
    for start in nxt:
        ring, i = [], start
        while i not in seen and i in nxt:
            seen.add(i)
            ring.append(i)
            i = nxt[i]
        if ring:
            rings.append(ring)
    ring = max(rings, key=len)
    face = [i for i in ring if corners[i]]
    faces.append(face if len(face) >= 3 else ring[:: max(1, len(ring) // 6)])
keys = {v: k for k, v in enumerate(sorted({i for face in faces for i in face}))}
tiles = Mesh.from_vertices_and_faces(X[sorted(keys)].tolist(), [[keys[i] for i in face] for face in faces])
shared = {}
for face in tiles.faces():
    for u_, w_ in tiles.face_halfedges(face):
        shared[frozenset((u_, w_))] = shared.get(frozenset((u_, w_)), 0) + 1
print(f"   tiles: one mesh of {tiles.number_of_faces()} faces and {tiles.number_of_vertices()} vertices, {sum(c == 2 for c in shared.values())} "
      f"edges shared by two tiles, {sum(c == 1 for c in shared.values())} on the edge of the vault, {sum(c > 2 for c in shared.values())} by more")

# 10. the voussoirs as solids: the outline offset along the surface normal by half the thickness of the stones as built
tree = cKDTree(V)
blocks, tops, mass = [], [], []
patch = np.bincount(label, weights=area)
for b, polygon in enumerate(polygons):
    _, nearest = tree.query(polygon)
    n = vertex_normal[nearest]
    zb, zt = stone(polygon[:, :2])
    t = np.clip((zt - zb) * np.abs(n[:, 2]), 0.04, 0.4)
    top, bottom = polygon + 0.5 * t[:, None] * n, polygon - 0.5 * t[:, None] * n
    m = len(polygon)
    faces = [list(range(m)), list(range(2 * m - 1, m - 1, -1))] + [[(i + 1) % m, m + (i + 1) % m, m + i, i] for i in range(m)]
    blocks.append(Mesh.from_vertices_and_faces(np.vstack([top, bottom]).tolist(), faces))
    tops.append(np.vstack([top, top[:1]]))
    mass.append(DENSITY * patch[b] * t.mean())
mass = np.array(mass)


# 11. the stones as built: weight, and the edges of the face that looks outwards (the extrados), for the joint check
def closed_volume(mesh):
    total = 0.0
    for face in mesh.faces():
        loop = np.array(mesh.face_coordinates(face))
        for i in range(1, len(loop) - 1):
            total += np.dot(loop[0], np.cross(loop[i], loop[i + 1]))
    return abs(total) / 6


built = np.array([DENSITY * closed_volume(s_) for s_ in stones])
built_edges, new_edges = [], []
for s_ in stones:
    centre = np.array(s_.centroid())
    _, nearest = tree.query(centre)
    face = max(s_.faces(), key=lambda f: np.dot(s_.face_normal(f), vertex_normal[nearest]) * (s_.face_area(f) > 0.02))
    loop = np.array(s_.face_coordinates(face))
    if FIELD in ("lines", "patches"):                 # drawn on the middle surface: every corner halfway to the intrados
        below = {}
        for other in s_.faces():
            ring = s_.face_vertices(other)
            for a_, b_ in zip(ring, ring[1:] + ring[:1]):
                if (a_ in s_.face_vertices(face)) != (b_ in s_.face_vertices(face)):
                    below[a_ if a_ in s_.face_vertices(face) else b_] = b_ if a_ in s_.face_vertices(face) else a_
        loop = 0.5 * (loop + np.array([s_.vertex_coordinates(below[v]) for v in s_.face_vertices(face)]))
    if FIELD == "patches":                            # the generated lines lie on the thrust surface: the outline is laid on it too
        ring = np.vstack([loop, loop[:1]])
        loop = np.array([onto_surface(a_ + s_ * (b_ - a_))[1] for a_, b_ in zip(ring[:-1], ring[1:])
                         for s_ in np.linspace(0, 1, max(2, int(np.linalg.norm(b_ - a_) / 0.1)), endpoint=False)])
    built_edges += list(zip(loop, np.roll(loop, -1, 0)))
for top, polygon in zip(tops, polygons):              # the extrados outlines, as for the stones (or the middle ones)
    if FIELD in ("lines", "patches"):
        top = np.vstack([polygon, polygon[:1]])
    new_edges += list(zip(top[:-1], top[1:]))

triangle_tree = cKDTree(centroid)


course_direction = grad / (np.linalg.norm(grad, axis=1)[:, None] + 1e-12)


def joints(segments, field, mask):
    """length shares of joints square to a direction field within 30 deg (bed joints), along it, and in between."""
    a, b = np.array([s_[0] for s_ in segments]), np.array([s_[1] for s_ in segments])
    d = b - a
    length_ = np.linalg.norm(d, axis=1)
    _, t = triangle_tree.query(0.5 * (a + b))
    keep = mask[t] & (length_ > 1e-6)
    angle = np.degrees(np.arccos(np.clip(np.abs(np.einsum("ij,ij->i", d, field[t])) / (length_ + 1e-12), 0, 1)))
    w = length_ * keep
    return w[angle > 60].sum() / w.sum(), w[angle < 30].sum() / w.sum(), w[(angle >= 30) & (angle <= 60)].sum() / w.sum()


for name, count, weight, segments in (("new", len(blocks), mass, new_edges), ("as built", len(stones), built, built_edges)):
    bed_, head_, rest_ = joints(segments, flow, anisotropy > 0.3)
    print(f"   {name:8s}: {count} voussoirs, {weight.sum() / 1000:.1f} t, {np.percentile(weight, 5):.0f} - {np.percentile(weight, 95):.0f} kg "
          f"(5 - 95 %), joints {100 * bed_:.0f} % across the force, {100 * head_:.0f} % along it, {100 * rest_:.0f} % in between")
bed_, head_, rest_ = joints(built_edges, course_direction, np.ones(len(F), bool))
print(f"   the stones as built against the new courses: {100 * bed_:.0f} % of their joint length runs with the courses, "
      f"{100 * head_:.0f} % across them, {100 * rest_:.0f} % in between")

# the pattern measured against the stones as built, in plan: both joint networks sampled every centimetre (as pixels of
# 1 cm), every sample's distance to the closest joint of the other network, away from the outline (8 cm), for all joints
# and for the bed joints (across the force) alone. Courses of 40 - 80 cm put at random give about a third within 10 cm.
in_space = 3 if FIELD in ("lines", "patches") else 2               # the drawn lines are measured where they are, not in plan
rim_tree = cKDTree(V[rim, :in_space])


def samples(segments, bed_only):
    a, b = np.array([s_[0] for s_ in segments]), np.array([s_[1] for s_ in segments])
    _, t = triangle_tree.query(0.5 * (a + b))
    d = b - a
    across = np.abs(np.einsum("ij,ij->i", d, flow[t])) < np.cos(np.radians(45)) * np.linalg.norm(d, axis=1)
    out = [p_[:in_space] + s_ * (q_[:in_space] - p_[:in_space]) for p_, q_, keep in zip(a, b, across | (not bed_only))
           if keep for s_ in np.linspace(0, 1, max(2, int(np.linalg.norm(q_[:in_space] - p_[:in_space]) / 0.01)))]
    out = np.array(out)
    return out[rim_tree.query(out)[0] > 0.08]


for kind, bed_only in (("all joints", False), ("bed joints", True)):
    new_, built_ = samples(new_edges, bed_only), samples(built_edges, bed_only)
    to_built, to_new = cKDTree(built_).query(new_)[0], cKDTree(new_).query(built_)[0]
    print(f"   {kind}: new to built {100 * to_built.mean():.1f} cm on average, {100 * np.mean(to_built < 0.05):.0f} / "
          f"{100 * np.mean(to_built < 0.10):.0f} % within 5 / 10 cm; built to new {100 * to_new.mean():.1f} cm, "
          f"{100 * np.mean(to_new < 0.05):.0f} / {100 * np.mean(to_new < 0.10):.0f} %; within 1 / 2 cm: "
          f"{100 * np.mean(to_built < 0.01):.0f} / {100 * np.mean(to_built < 0.02):.0f} % and {100 * np.mean(to_new < 0.01):.0f} / {100 * np.mean(to_new < 0.02):.0f} %")

# viewer, from above with the leg at the bottom as in the papers' figures: the course stripes (the bed joints phi = k
# on the thrust surface), the new voussoirs (courses in two alternating greys) and the stones as built
if SHOW:
    from compas.geometry import Polyline
    from compas.geometry import Translation
    from compas_viewer import Viewer
    from compas_viewer.scene import Tag

    box = form.aabb()
    step = box.xsize + 2.0
    to_left = [Translation.from_vector([-i * step, 0.0, 0.0]) for i in range(4)]
    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    middle = [box.xmin + box.xsize / 2 - 1.5 * step, box.ymin + box.ysize / 2, 0.0]
    viewer.renderer.camera.target = middle
    viewer.renderer.camera.fov = 8.0                  # nearly parallel projection, like the figures
    viewer.renderer.camera.position = [middle[0], middle[1] + 0.01, 1.1 * step / np.tan(np.radians(4.0))]

    surface = Mesh.from_vertices_and_faces(V.tolist(), F.tolist())
    group = viewer.scene.add_group(name="course stripes")
    group.add(surface, facecolor=Color.grey().lightened(80), show_lines=False)
    for k in range(1, K + 1) if FIELD not in ("lines", "patches") else []:
        for points, closed in isolines(k):
            points = np.vstack([points, points[:1]]) if closed else points
            group.add(Polyline(points.tolist()), linecolor=Color.black(), linewidth=1.5)
    for points in [V[[i, j]] for (i, j), c in edge_count.items() if c == 1]:
        group.add(Polyline(points.tolist()), linecolor=Color.black(), linewidth=1.5)
    if FIELD in ("lines", "patches"):                # the course lines: drawn in black, those generated in a strip thinner
        for n_, line in enumerate(drawn[:courses_drawn]):
            is_given = FIELD == "lines" or n_ < len(given_lines)
            group.add(Polyline((line + [0.0, 0.0, 0.08]).tolist()), linecolor=Color.black(), linewidth=3.5 if is_given else 1.2)
    if FIELD == "guides":
        plan = cKDTree(V[:, :2])
        for guide in json.load(open(GUIDES))["guides"]:
            points = np.array(guide["points"], float)[:, :2]
            points = np.column_stack([points, V[plan.query(points)[1], 2] + 0.05])
            group.add(Polyline(points.tolist()), linecolor=Color.blue(), linewidth=4.0)

    light, dark = Color.grey().lightened(70), Color.grey().lightened(35)
    group = viewer.scene.add_group(name="new voussoirs")
    for block, k in zip(blocks, course_of):
        group.add(block.transformed(to_left[1]), facecolor=light if k % 2 or FIELD in ("built", "lines", "patches") else dark, show_lines=False)
    for top in tops:
        group.add(Polyline(top.tolist()).transformed(to_left[1]), linecolor=Color.black(), linewidth=1.5)
    group = viewer.scene.add_group(name="tiles, one mesh")
    group.add(tiles.transformed(to_left[3]), facecolor=Color.grey().lightened(80), linecolor=Color.black(), linewidth=1.5)
    group = viewer.scene.add_group(name="stones as built")
    for s_ in stones:
        group.add(s_.transformed(to_left[2]), facecolor=Color.grey().lightened(55), linecolor=Color.black(), linewidth=1.5)

    tags = viewer.scene.add_group(name="labels")
    for i, text in enumerate([f"{courses_drawn} drawn course lines" if FIELD == "lines" else f"{len(given_lines)} lines given, {courses_drawn - len(given_lines)} generated" if FIELD == "patches" else f"{K + 1} courses", f"{len(blocks)} voussoirs", f"{len(stones)} stones as built", f"{tiles.number_of_faces()} tiles, one mesh"]):
        tags.add(Tag(text, [box.xmin + box.xsize / 2 - i * step + 1.0, box.ymax + 1.2, 0.0]))
    viewer.show()
