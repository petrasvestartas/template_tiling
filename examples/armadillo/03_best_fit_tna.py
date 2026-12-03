"""Step 3 of the Armadillo vault: the thrust network fitted into the as-built stones (best-fit TNA).

Step 2 shows that the published force densities leave the network 0.25 m under the stones, and holding the published
plan fixed does not help: no set of positive force densities on that exact plan keeps every node inside the stones.
So the plan is allowed to move a little, as in the design process, where the form diagram was the free outcome of the
best fit. With vertical loads only, any positive force densities q give, through the force density method, a network
whose plan is in horizontal equilibrium: the form diagram, with its force diagram as reciprocal. So q is the only
unknown (q = exp(u), compression only), started from the published q, and a damped Gauss-Newton loop fits the network:

- the height of every node on the middle surface of the stones, at the node's own (moving) plan position;
- a penalty when a node comes closer than 10 % of the thickness to the intrados or the extrados;
- a penalty when a node leaves the plan of the stones (closer than 4 cm to their edge), so the arches along the open
  edges run in the edge stones and not beside them; the supports are first moved the few centimetres onto the stones;
- the same two penalties at the middle of every edge along an open edge: such an edge is a straight chord of a curved
  stone edge, so with only its two nodes inside, its middle would cut across the opening or dip under the intrados;
- a penalty when an edge gets shorter in plan than half its published length, so the pattern does not collapse (without
  it the fit pulls whole fans of nodes together at the touchdowns, down to edges of a few millimetres);
- a pull of every node to its place in the plan, so the pattern stays the published one. The plan is the published
  one corrected to the stones: in plan the stones as built do not follow the published form diagram everywhere (their
  edge lies 13 cm outside it on average and the two openings are up to 0.5 m larger), so every node of an open edge
  (the three arches and the two openings) is first put on the edge of the stones, 5 cm in and further where its edges
  would cut the corner, and the other nodes are carried along smoothly; the pull is twenty
  times stronger on the open edges, so the arches follow the edge stones.
- a pull of every force density to the published one times a single scale, so the forces stay those of Fig. 5 where
  the stones allow it (REG; step 6 compares weaker and stronger pulls). The pull grows with the published force of
  the edge, so the strong members of Fig. 5, the arches along the open edges and the fans at the supports, keep
  their forces and the many light edges in between take up the fit.

compas_tna `vertical_from_q` then gives the heights and the reactions from the fitted q, and the force diagram is
placed from q as in step 1, in kN. The reactions are summed per support as in Van Mele et al., IASS 2016: A the leg,
B and C the two linear supports, D the internal touchdown.

    pip install compas compas_dem compas_tna compas_viewer scipy
    python 03_best_fit_tna.py
"""
import os
import runpy

import numpy as np
from compas.colors import Color
from compas.matrices import connectivity_matrix
from compas_tna.equilibrium import vertical_from_q
from scipy.interpolate import LinearNDInterpolator
from scipy.interpolate import NearestNDInterpolator
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import distance_transform_edt
from scipy.sparse import diags
from scipy.sparse.linalg import splu

HERE = os.path.dirname(os.path.abspath(__file__))
ITERATIONS = globals().get("ITERATIONS", 50)
PLAN = globals().get("PLAN", 0.3)                                            # weight of the pull to the corrected plan, against 1 for height
EDGE = 0.05                                           # m, the open edges of the network this far inside the edge of the stones
GRID = 0.05                                           # m, plan grid of the stone sampling
BAND = globals().get("BAND", 20.0)                    # weight of the penalty for a node outside the stones
FOOT = 20.0                                           # weight of the penalty for a node beside the stones in plan
MARGIN = 0.04                                         # m, every node at least this far inside the plan of the stones
REG = globals().get("REG", 0.1)                       # weight of the pull of every log q to the published log q

SHORT = globals().get("SHORT", 5.0)                  # weight of the penalty for an edge shorter than half its published length
SHOW = globals().get("SHOW", True)

# step 2: the published network on the stones, with their self-weight
step2 = runpy.run_path(os.path.join(HERE, "02_as_built_stones.py"), init_globals={"SHOW": False})
form, force, stones, ray, load, V = step2["form"], step2["force"], step2["stones"], step2["ray"], step2["load"], step2["V"]

# 1. the stones as two height fields on a 8 cm plan grid: intrados and extrados, where there is one stone layer
x, y = np.meshgrid(np.arange(V[:, 0].min(), V[:, 0].max(), GRID), np.arange(V[:, 1].min(), V[:, 1].max(), GRID))
grid = np.column_stack([x.ravel(), y.ravel()])
low, high = np.concatenate([np.column_stack(ray(chunk)) for chunk in np.array_split(grid, 150)]).T
ok = np.isfinite(low) & (high - low > 0.02) & (high - low < 0.4)
fields = [(LinearNDInterpolator(grid[ok], values), NearestNDInterpolator(grid[ok], values)) for values in (low[ok], high[ok])]


# the plan of the stones as a signed distance on the same grid: negative over the stones, positive beside them
covered = (np.isfinite(low) & (high > low)).reshape(x.shape)
signed = GRID * (distance_transform_edt(~covered) - distance_transform_edt(covered))
beside = RegularGridInterpolator((y[:, 0], x[0]), signed, bounds_error=False, fill_value=None)


def footprint(xy):
    """distance of plan points to the edge of the stones plus the margin: positive where a node has to move in."""
    return beside(xy[:, ::-1]) + MARGIN


def slope(field, xy, h=0.02):
    """gradient of a plan field by central differences."""
    return (field(xy + [h, 0]) - field(xy - [h, 0])) / (2 * h), (field(xy + [0, h]) - field(xy - [0, h])) / (2 * h)


def stone(xy):
    """intrados and extrados height at plan points, the nearest grid value outside the stones."""
    out = []
    for linear, nearest in fields:
        z = linear(xy)
        z[np.isnan(z)] = nearest(xy[np.isnan(z)])
        out.append(z)
    return out


# 2. force density method on the fixed supports: the free nodes for given q
k_i = form.vertex_index()
edges = list(form.edges_where(_is_edge=True))
C = connectivity_matrix([(k_i[u], k_i[v]) for u, v in edges], "csr")
fixed = [k_i[v] for v in form.vertices_where(is_support=True)]
free = [i for i in range(form.number_of_vertices()) if i not in set(fixed)]
Ci, Cf = C[:, free], C[:, fixed]
X0 = np.array(form.vertices_attributes("xyz"))
for _ in range(30):                                   # supports that sit beside the stones move onto them
    off = np.maximum(footprint(X0[fixed, :2]), 0.0)
    gx, gy = slope(footprint, X0[fixed, :2])
    X0[fixed, :2] -= (off / np.maximum(np.hypot(gx, gy), 1e-9))[:, None] * np.column_stack([gx, gy])

# the plan corrected to the stones: the nodes of the open edges and of the two openings onto the edge of the stones,
# EDGE inside it, the other free nodes carried along (their shift is the average of their neighbours' shifts)
openings = [face for face in form.faces_where(_is_loaded=False) if len(form.face_vertices(face)) > 3]     # 3 arches, 2 openings
rim = {v for face in openings for v in form.face_vertices(face)}
rim = [k_i[v] for v in rim if k_i[v] not in set(fixed)]
inner = [i for i in free if i not in set(rim)]
plan = X0[:, :2].copy()
along = [e for e, (u_, v_) in enumerate(edges) if form.halfedge_face((u_, v_)) in openings or form.halfedge_face((v_, u_)) in openings]
Mid = abs(C[along]) / 2                               # the middles of the edges along the open edges
on_rim = np.zeros(len(X0))
on_rim[rim] = 1.0
for _ in range(100):
    off = footprint(plan[rim]) - MARGIN + EDGE
    gx, gy = slope(footprint, plan[rim])
    plan[rim] -= (off / np.maximum(np.hypot(gx, gy), 1e-9))[:, None] * np.column_stack([gx, gy])
    middle = Mid @ plan                               # an edge is a chord of the curved edge: its middle inside too
    off = np.maximum(footprint(middle) - MARGIN + EDGE, 0.0)
    gx, gy = slope(footprint, middle)
    push = (off / np.maximum(np.hypot(gx, gy), 1e-9))[:, None] * np.column_stack([gx, gy])
    plan -= on_rim[:, None] * (Mid.T @ push)
shift = plan - X0[:, :2]
L = (C.T @ C).tocsr()
shift[inner] = splu(L[inner][:, inner].tocsc()).solve(-(L[inner][:, rim] @ shift[rim]))
plan = X0[:, :2] + shift
length0 = np.linalg.norm(C @ X0[:, :2], axis=1)       # the published edge lengths in plan
pull = np.ones(len(X0))
pull[rim] = 20.0
print(f"3. plan: the {len(rim)} nodes of the open edges were {100 * np.abs(footprint(X0[rim, :2]) - MARGIN + EDGE).mean():.0f} cm (mean, {100 * np.abs(footprint(X0[rim, :2]) - MARGIN + EDGE).max():.0f} cm at most) "
      f"off the edge of the stones in the published plan; corrected plan: inner nodes shifted {100 * np.linalg.norm(shift[inner], axis=1).mean():.0f} cm on average")

P = np.zeros((len(free), 3))
P[:, 2] = load[free]
q0 = np.array(form.edges_attribute("q", keys=edges))

# the touchdown D sits inside the pattern: around it the force diagram closes, so its horizontal reactions sum to zero
box = form.aabb()
center = np.array([box.xmin + box.xsize / 2, box.ymin + box.ysize / 2])
touchdown = np.zeros(len(X0))
touchdown[[i for i in fixed if np.linalg.norm(X0[i, :2] - center) < 3.0]] = 1.0
TD = touchdown @ C.T                                  # per edge: +1 / -1 where it leaves / enters the touchdown


def network(q):
    lu = splu((Ci.T @ diags(q) @ Ci).tocsc())
    return lu.solve(P - Ci.T @ (q[:, None] * (Cf @ X0[fixed]))), lu


def band(X):
    """signed distance of each node outside the stones shrunk by 10 % of their thickness, the mask of those, the middle."""
    zb, zt = stone(X[:, :2])
    below, above = zb + 0.1 * (zt - zb) - X[:, 2], X[:, 2] - zt + 0.1 * (zt - zb)
    return np.where(below > 0, -below, np.maximum(above, 0)), (below > 0) | (above > 0), (zb + zt) / 2


def thrust(q, X):
    """sum of the horizontal reactions of the touchdown."""
    XX = X0.copy()
    XX[free] = X
    return (TD * q) @ (C @ XX[:, :2])


def residual(u):
    q = np.exp(u)
    X, _ = network(q)
    out, _, middle = band(X)
    XX = X0.copy()
    XX[free] = X
    chord, _, _ = band(Mid @ XX)
    short = np.maximum(0.25 - np.sum((C @ XX[:, :2]) ** 2, axis=1) / length0**2, 0.0)
    return np.concatenate([X[:, 2] - middle, BAND * out, BAND * chord, SHORT * short, FOOT * np.maximum(footprint(X[:, :2]), 0.0), FOOT * np.maximum(footprint(Mid @ XX[:, :2]), 0.0), PLAN * (pull[free, None] * (X[:, :2] - plan[free])).ravel(), REG * weight * (u - u0), 10 * thrust(q, X)]), X


def jacobian(u, X):
    q = np.exp(u)
    _, lu = network(q)
    XX = X0.copy()
    XX[free] = X
    dX = [-lu.solve((Ci.T @ diags(C @ XX[:, d])).toarray() * q) for d in range(3)]
    h = 0.02
    gx = (np.sum(stone(X[:, :2] + [h, 0]), 0) - np.sum(stone(X[:, :2] - [h, 0]), 0)) / (4 * h)
    gy = (np.sum(stone(X[:, :2] + [0, h]), 0) - np.sum(stone(X[:, :2] - [0, h]), 0)) / (4 * h)
    dz = dX[2] - gx[:, None] * dX[0] - gy[:, None] * dX[1]
    _, outside, _ = band(X)
    dT = [(TD * q * (C @ XX[:, d])) + (TD * q) @ (Ci @ dX[d]) for d in range(2)]
    fx, fy = slope(footprint, X[:, :2])
    away = (footprint(X[:, :2]) > 0)[:, None]
    M = Mid @ XX
    mx, my = slope(footprint, M[:, :2])
    chord = (footprint(M[:, :2]) > 0)[:, None]
    Mi = Mid[:, free]
    _, off, _ = band(M)                               # the middles of the open-edge edges inside the thickness too
    sx = (np.sum(stone(M[:, :2] + [h, 0]), 0) - np.sum(stone(M[:, :2] - [h, 0]), 0)) / (4 * h)
    sy = (np.sum(stone(M[:, :2] + [0, h]), 0) - np.sum(stone(M[:, :2] - [0, h]), 0)) / (4 * h)
    dm = Mi @ dX[2] - sx[:, None] * (Mi @ dX[0]) - sy[:, None] * (Mi @ dX[1])
    D = C @ XX[:, :2]
    short = (np.sum(D**2, axis=1) < 0.25 * length0**2)[:, None]
    dshort = -2 * short * (D[:, :1] * (Ci @ dX[0]) + D[:, 1:] * (Ci @ dX[1])) / length0[:, None] ** 2
    return np.vstack([dz, BAND * outside[:, None] * dz, BAND * off[:, None] * dm, SHORT * dshort, FOOT * away * (fx[:, None] * dX[0] + fy[:, None] * dX[1]), FOOT * chord * (mx[:, None] * (Mi @ dX[0]) + my[:, None] * (Mi @ dX[1])), PLAN * np.stack([pull[free, None] * dX[0], pull[free, None] * dX[1]], 1).reshape(-1, len(q)), REG * np.diag(weight), 10 * np.array(dT)])


# 3. best fit: the best single scale of the published q first, then damped Gauss-Newton on u = log q
scales = np.logspace(-1, 1, 41)
errors = []
for s in scales:
    X, _ = network(s * q0)
    errors.append(np.sqrt(np.mean((X[:, 2] - band(X)[2]) ** 2)))
scale0 = scales[np.argmin(errors)]
u0 = np.log(np.maximum(scale0 * q0, 1e-4 * np.median(q0)))
u = u0.copy()
published_force = np.exp(u0) * np.linalg.norm(C @ X0[:, :2], axis=1)
weight = np.clip(published_force / np.median(published_force), 0.3, 8.0)   # strong members held hardest
r, X = residual(u)
damping = 1e-2
for _ in range(ITERATIONS):
    J = jacobian(u, X)
    JtJ, g = J.T @ J, J.T @ r
    while damping < 1e8:
        step = np.clip(np.linalg.solve(JtJ + damping * np.diag(np.diag(JtJ) + 1e-9), -g), -1, 1)
        r_new, X_new = residual(u + step)
        if r_new @ r_new < r @ r:
            u, r, X, damping = u + step, r_new, X_new, max(damping / 3, 1e-7)
            break
        damping *= 4
q = np.exp(u)

# 4. the fitted plan into the form diagram, vertical equilibrium with compas_tna, the force diagram placed from q
vertices = list(form.vertices())
for i in fixed:
    form.vertex_attributes(vertices[i], "xy", X0[i, :2].tolist())
for row, i in enumerate(free):
    form.vertex_attributes(vertices[i], "xy", X[row, :2].tolist())
for edge, q_ in zip(edges, q):
    form.edge_attribute(edge, "q", float(q_))
vertical_from_q(form, scale=1.0, density=0.0, kmax=100, tol=1e-6)
xyz = np.array(form.vertices_attributes("xyz"))
zb, zt = ray(xyz[:, :2])
hit = np.isfinite(zb)
hit[fixed] = False
inside = (xyz[:, 2] >= zb) & (xyz[:, 2] <= zt)        # a node beside the stones in plan is not inside
deviation = (xyz[:, 2] - (zb + zt) / 2)[hit]
move = np.linalg.norm(xyz[free, :2] - plan[free], axis=1)
edge = footprint(xyz[rim, :2]) - MARGIN
change = np.abs(np.log(q / np.exp(u0)))
print(f"3. best fit: network - stone middle {100 * np.sqrt(np.mean(deviation**2)):.1f} cm rms, "
      f"{inside[free].sum()} of {len(free)} nodes inside the stones, {100 * move.mean():.0f} cm mean ({100 * move.max():.0f} cm max) off the corrected plan, open edges {-100 * edge.mean():.0f} cm (mean, {-100 * edge.max():.0f} - {-100 * edge.min():.0f} cm) inside the edge of the stones, "
      f"force densities off the published x {scale0:.2f} by {100 * (np.exp(np.median(change)) - 1):.0f} % median")

f_k_i = force.vertex_index()
force_edges = [[f_k_i[a], f_k_i[b]] for a, b in force.ordered_edges(form)]
xy = xyz[:, :2]
A = np.zeros((2 * len(edges) + 2, 2 * len(f_k_i)))
b = np.zeros(2 * len(edges) + 2)
for row, ((i, j), (u_, v_), q_) in enumerate(zip(force_edges, edges, q)):
    du, dv = (xy[k_i[v_]] - xy[k_i[u_]]) * q_
    A[2 * row, 2 * j], A[2 * row, 2 * i], b[2 * row] = 1, -1, du
    A[2 * row + 1, 2 * j + 1], A[2 * row + 1, 2 * i + 1], b[2 * row + 1] = 1, -1, dv
A[-2, 0] = A[-1, 1] = 1
solution = np.linalg.lstsq(A, b, rcond=None)[0].reshape(-1, 2)
for key, i in f_k_i.items():
    force.vertex_attributes(key, "xy", [solution[i, 1], -solution[i, 0]])
force.attributes["scale"] = 1.0
form_vectors = np.array([xy[k_i[v_]] - xy[k_i[u_]] for u_, v_ in edges])
force_vectors = solution[[j for _, j in force_edges]] - solution[[i for i, _ in force_edges]]
cosine = np.abs(np.einsum("ij,ij->i", form_vectors, force_vectors)) / np.linalg.norm(form_vectors, axis=1) / np.linalg.norm(force_vectors, axis=1)
angle = np.degrees(np.arccos(np.clip(cosine, 0, 1)))
carrying = np.linalg.norm(force_vectors, axis=1) > 0.01 * np.linalg.norm(force_vectors, axis=1).max()
print(f"   force diagram: {len(force_edges)} edges, largest angle to their form edge {angle.max():.2f} deg over all edges, "
      f"{angle[carrying].max():.2f} deg over the {carrying.sum()} edges above 1 % of the largest force")

# equilibrium: at every free node the edge forces q (xi - xj) and the load sum to zero; and the edges along the open
# edges sampled at eleven points against the stones, by vertical rays
out_of_balance = np.asarray(C.T @ (q[:, None] * (C @ xyz)))[free] - P
samples = np.array([xyz[k_i[u_]] + t * (xyz[k_i[v_]] - xyz[k_i[u_]]) for u_, v_ in (edges[e] for e in along) for t in np.linspace(0, 1, 11)])
zb, zt = ray(samples[:, :2])
print(f"   equilibrium: largest out-of-balance force at a free node {np.abs(out_of_balance[:, :2]).max():.0e} kN horizontal, {np.abs(out_of_balance[:, 2]).max():.0e} kN vertical")
print(f"   open edges: {len(along)} edges sampled at {len(samples)} points, {(~np.isfinite(zb)).sum()} beside the stones in plan, "
      f"{((samples[:, 2] < zb) | (samples[:, 2] > zt)).sum()} under the intrados or over the extrados (at most {100 * np.nanmax(np.maximum(zb - samples[:, 2], samples[:, 2] - zt)):.0f} cm); "
      f"shortest edge {np.min(np.linalg.norm(C @ xyz[:, :2], axis=1) / length0):.2f} of its published length")

# 5. reactions per support (Van Mele et al. 2016): A the leg, D the internal touchdown, B and C the linear supports
supports = list(form.vertices_where(is_support=True))
S = np.array(form.vertices_attributes("xy", keys=supports))
reaction = -np.array(form.vertices_attributes(["_rx", "_ry", "_rz"], keys=supports))
box = form.aabb()
inner = np.linalg.norm(S - center, axis=1) < 3.0      # the touchdown sits inside, the three others on the rim
leg = ~inner & (S[:, 1] > center[1])                  # the leg points to +y in the frame of the stones
groups = {"A": leg, "B": ~inner & ~leg & (S[:, 0] > center[0]), "C": ~inner & ~leg & (S[:, 0] < center[0]), "D": inner}
published = {"A": 40.2, "B": 45.5, "C": 50.9, "D": 53.7}
print(f"   self-weight {load.sum():.1f} kN, vertical reactions {reaction[:, 2].sum():.1f} kN")
for name, group in groups.items():
    rx, ry, rz = reaction[group].sum(0)
    print(f"   {name}: {group.sum():2d} supports, vertical {rz:5.1f} kN (paper {published[name]}), horizontal {np.hypot(rx, ry):5.1f} kN")

# viewer: as RhinoVAULT shows it: the stones in grey, the fitted network as pipes, radius and colour by force, and the
# force diagram beside it, closed by the support reactions, turned half a turn and tilted to the camera so it reads
# like Fig. 5b
if SHOW:
    from compas.datastructures import Mesh
    from compas.geometry import Line
    from compas.geometry import Rotation
    from compas.geometry import Scale
    from compas.geometry import Translation
    from compas_viewer import Viewer

    STOPS = [(0.0, (0.60, 0.76, 0.92)), (0.25, (0.40, 0.75, 0.85)), (0.45, (0.58, 0.82, 0.18)), (0.65, (0.95, 0.85, 0.08)), (0.85, (0.96, 0.50, 0.10)), (1.0, (0.90, 0.10, 0.15))]

    def rhinovault(i):
        """RhinoVAULT force colours: pale blue for the lowest force, through green and yellow to red for the highest."""
        i = float(np.clip(i, 0.0, 1.0))
        for (a, ca), (b, cb) in zip(STOPS, STOPS[1:]):
            if i <= b:
                return Color(*(np.array(ca) + (i - a) / (b - a) * (np.array(cb) - np.array(ca))))

    def pipes(lines, radii, sides=10):
        """one mesh of pipes, a cylinder of its own radius around every line."""
        vertices, faces = [], []
        angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        for (a, b), r in zip(lines, radii):
            a, b = np.array(a), np.array(b)
            w = (b - a) / np.linalg.norm(b - a)
            u = np.cross(w, [0, 0, 1] if abs(w[2]) < 0.9 else [1, 0, 0])
            u /= np.linalg.norm(u)
            ring = r * (np.outer(np.cos(angle), u) + np.outer(np.sin(angle), np.cross(w, u)))
            n = len(vertices)
            vertices += (a + ring).tolist() + (b + ring).tolist()
            faces += [[n + i, n + (i + 1) % sides, n + sides + (i + 1) % sides, n + sides + i] for i in range(sides)]
            faces += [list(range(n + sides - 1, n - 1, -1)), list(range(n + sides, n + 2 * sides))]
        return Mesh.from_vertices_and_faces(vertices, faces)

    force_edges = list(force.ordered_edges(form))
    forces = np.array([force.edge_length(edge) for edge in force_edges])
    level = np.sqrt(np.minimum(forces / np.percentile(forces, 99.5), 1.0))      # pipe section proportional to force
    LEVELS = 16
    band = np.minimum((level * LEVELS).astype(int), LEVELS - 1)


    # the horizontal reaction of every support closes its force polygon: the outer edges of the force diagram
    fixed_ = set(form.vertices_where(is_support=True))
    reactions = []
    for v in fixed_:
        ends = []
        for n in form.vertex_neighbors(v):
            if n in fixed_ and not form.edge_attribute((v, n), "_is_edge"):
                ends += [f for f in (form.halfedge_face((v, n)), form.halfedge_face((n, v))) if f is not None and force.has_vertex(f)]
        if len(ends) == 2:
            reactions.append(ends)

    dual = force.transformed(Rotation.from_axis_and_angle([0, 0, 1], np.pi))
    force_box = dual.aabb()
    size = max(box.xsize, box.ysize) / max(force_box.xsize, force_box.ysize)
    to_side = Translation.from_vector([box.xmax + 1.5 - size * force_box.xmin, box.ymin - size * force_box.ymin, 0.0])
    tilt = Rotation.from_axis_and_angle([1, 0, 0], np.arctan2(0.95, 0.75), point=[0, box.ymin, 0])    # square to the camera
    dual.transform(tilt * to_side * Scale.from_factors([size, size, size]))

    viewer = Viewer()
    width = box.xsize + 1.5 + dual.aabb().xsize            # the vault and the force diagram side by side
    middle = [box.xmin + width / 2, box.ymin + box.ysize / 2, 1.0]
    viewer.renderer.camera.target = middle
    viewer.renderer.camera.position = [middle[0], middle[1] - 0.95 * width, 0.75 * width]
    group = viewer.scene.add_group(name="stones")
    for stone_ in stones:
        group.add(stone_, facecolor=Color.grey().lightened(60), linecolor=Color.grey().lightened(20), opacity=0.35)
    thrust = viewer.scene.add_group(name="thrust network")
    diagram = viewer.scene.add_group(name="force diagram")
    for n in range(LEVELS):
        color = rhinovault((n + 0.5) / LEVELS)
        members = [(edge, force_edge, i) for edge, force_edge, i, b in zip(edges, force_edges, level, band) if b == n]
        if members:
            thrust.add(pipes([form.edge_coordinates(edge) for edge, _, _ in members], [max(0.010, 0.05 * i) for _, _, i in members]), facecolor=color, show_lines=False)
        for _, force_edge, _ in members:
            diagram.add(Line(*dual.edge_coordinates(force_edge)), linecolor=color.darkened(15), linewidth=2)
    for a, b in reactions:
        length = np.linalg.norm(np.array(force.vertex_coordinates(a)) - np.array(force.vertex_coordinates(b)))
        color = rhinovault(np.sqrt(min(length / np.percentile(forces, 99.5), 1.0)))
        diagram.add(Line(dual.vertex_coordinates(a), dual.vertex_coordinates(b)), linecolor=color.darkened(15), linewidth=2)
    viewer.show()
