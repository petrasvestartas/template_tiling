"""Step 6 of the Striatus bridge: stairs between floors, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z, and the compression-only network keeps those supports where they are. Here a stair climbs between two buildings facing each other across a 14 m gap, one
floor (3.5 m) per flight: a flight starts on a floor of one building, branches soon after it, 4 m out, and its
branches climb across the gap to the next floor of the other building; the next flight starts
where one branch lands and jumps back, mirrored, so the stair zigzags up as one walkway.
Every floor of both buildings is a flat slab.

Each flight is first designed, then fitted, as Striatus was (Dell'Endice et al. 2023, sec. 2): the skeleton pattern
gives the plan, walkways 2.8 m wide, and the target is a smooth ramp over it, level across the walkway and raised a
little in the middle so that it arches. The compression-only network closest to that ramp is then found by fitting the
force densities of a coarse form diagram, without trial loops: a few seconds a flight. Only the deck blocks are shown,
no balustrades yet. Every walkway ends flush on the edge of its slab.

- Y: one way up, branching into two.
- lambda: two ways up, joining into one.
- X: two ways up, two ways out.

    pip install compas compas_tna compas_skeleton compas_viewer scipy
    python 06_skeleton_ramps.py
"""
import math
import os

import numpy as np
from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame
from compas.geometry import Line
from compas.geometry import Scale
from compas.geometry import Translation
from compas.matrices import connectivity_matrix
from scipy.sparse import diags
from scipy.sparse.linalg import splu
from scipy.sparse.linalg import spsolve

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_RAMPS = globals().get("SHOW", True)
SHOW = False
source = open(os.path.join(HERE, "04_skeleton_topologies.py")).read()
exec(source[: source.index("results = ")])  # the functions of step 4: split, ring, thrust_network
source = open(os.path.join(HERE, "05_skeleton_bridges.py")).read()
exec(source[source.index("DEPTH = ") : source.index("bridges = ")])  # the functions of step 5: materialise, show


def floors(span, levels, depth=2.5, thickness=0.3):
    """The floors on both sides of the gap: one flat slab per level and side, from the face at y = -GAP / 2 or
    y = GAP / 2 back by `depth`, along the face from span[0] to span[1], its top flush with the deck."""
    slabs = []
    for height in levels:
        top = height + 0.5 * DEPTH
        for side in (-1, 1):
            frame = Frame([(span[0] + span[1]) / 2, side * (GAP / 2 + depth / 2), top - thickness / 2], [1, 0, 0], [0, 1, 0])
            slabs.append(Mesh.from_shape(Box(span[1] - span[0], depth, thickness, frame=frame)))
    return slabs


# 1. one flight between two floors across the gap between two buildings: (lines with the height of every foot as the z
# of its leaf), in metres. The lower feet land on a floor on one side (y = -GAP / 2), the higher on the next floor on
# the other side (y = GAP / 2); the branch point is near the lower floor
HOP = 3.5  # the height of a floor
FLOORS = 3  # flights, one floor each
GAP = 14.0  # between the faces of the two buildings
WIDTH = 1.4  # walkways 2.8 m wide
DENSITY = 1  # a coarse form diagram: a few seconds a flight
STIFF = 5.0  # softer free edges than on the bridges: the thrust spreads across the walkway, which stays level like a ramp
a, b = -GAP / 2, GAP / 2
n = [0, a + 4.0, 0]  # the branch point, 4 m out from the lower floor: a short stem, then the long branches
flights = {  # (lines, pitch): the next flight starts where one leg of this one lands, `pitch` further along the gap
    "Y": ([Line([-1, a, 0], n), Line(n, [-6, b, HOP]), Line(n, [8, b, HOP])], 9.0),  # one way up, branching into two
    "lambda": ([Line([-5, a, 0], n), Line([4, a, 0], n), Line(n, [3, b, HOP])], 8.0),  # two ways up, joining into one
    "X": ([Line([-5, a, 0], n), Line([4, a, 0], n), Line(n, [-5, b, HOP]), Line(n, [7, b, HOP])], 12.0),  # two up, two out
}


def landed(skeleton, form):
    """The end of every walkway on the edge of its slab: the supports moved across onto the face of the building, so
    the corners cut by the skeleton are squared off and the end lies flush along the slab."""
    for vertex in form.vertices_where(is_support=True):
        form.vertex_attribute(vertex, "y", math.copysign(GAP / 2, form.vertex_attribute(vertex, "y")))
    return skeleton, form

def best_fit(form, rise, plan=1.0, iterations=40):
    """Best-fit TNA as for Striatus (Dell'Endice et al. 2023, sec. 2.2): the deck is first designed as a target, then
    the compression-only network closest to it is found. The target keeps the plan of the form diagram and, for the
    heights, a ramp: the smooth (harmonic) surface through the feet, level across the walkway because its free edges
    are natural boundaries, raised in the middle by `rise` (a Poisson bump) so that it can arch. Every positive set of
    force densities q is an exact compression network under the self-weight, with the plan from the same q; q is
    fitted (as log q, so it stays positive) by damped Gauss-Newton to the target heights and, weighted by `plan`, to the
    target plan. Returns the RMS distance in height from the target."""
    k_i = form.vertex_index()
    vertices = list(form.vertices())
    edges = list(form.edges_where(_is_edge=True))
    C = connectivity_matrix([(k_i[u], k_i[v]) for u, v in edges], "csr")
    fixed = [k_i[v] for v in form.vertices_where(is_support=True)]
    free = [i for i in range(len(vertices)) if i not in set(fixed)]
    Ci, Cf = C[:, free], C[:, fixed]
    X = np.array(form.vertices_attributes("xyz"))
    # 1. the target ramp
    L = (C.T @ C).tocsr()
    Lff, Lfs = L[free][:, free].tocsc(), L[free][:, fixed]
    bump = spsolve(Lff, np.ones(len(free)))
    target = X[free].copy()
    target[:, 2] = spsolve(Lff, -Lfs @ X[fixed, 2]) + rise * bump / bump.max()
    # 2. the self-weight of the deck on every free node: its share of the plan area of the faces around it
    area = np.zeros(len(vertices))
    for face in form.faces_where(_is_loaded=True):
        loop = form.face_vertices(face)
        x, y = X[[k_i[v] for v in loop], :2].T
        for v in loop:
            area[k_i[v]] += 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / len(loop)
    load = np.zeros((len(free), 3))
    load[:, 2] = area[free] * DEPTH * 24.0  # kN, concrete
    weight = np.array([plan, plan, 1.0])

    def network(q):
        lu = splu((Ci.T @ diags(q) @ Ci).tocsc())
        return np.column_stack([lu.solve(load[:, j] - Ci.T @ (q * (Cf @ X[fixed, j]))) for j in range(3)]), lu

    def residual(lq):
        return ((network(np.exp(lq))[0] - target) * weight).ravel(order="F")

    def jacobian(lq):
        q = np.exp(lq)
        x, lu = network(q)
        full = X.copy()
        full[free] = x
        return np.vstack([-weight[j] * lu.solve((Ci.T @ diags(C @ full[:, j])).toarray()) * q[None, :] for j in range(3)])

    lq = np.zeros(len(edges))  # q = 1 inside, STIFF on the free edges, to start
    for k, edge in enumerate(edges):
        if sum(1 for f in form.edge_faces(edge) if f is not None and form.face_attribute(f, "_is_loaded")) == 1:
            lq[k] = np.log(STIFF)
    r, damping = residual(lq), 1.0
    for _ in range(iterations):
        J = jacobian(lq)
        JtJ, g = J.T @ J + 1e-4 * np.eye(len(lq)), J.T @ r
        while damping < 1e8:
            step = np.linalg.solve(JtJ + damping * np.diag(np.diag(JtJ)), -g)
            r_new = residual(lq + step)
            if r_new @ r_new < r @ r:
                lq, r, damping = lq + step, r_new, max(damping / 3, 1e-7)
                break
            damping *= 4
    x, _ = network(np.exp(lq))
    for i, xyz in zip(free, x):
        form.vertex_attributes(vertices[i], "xyz", [float(c) for c in xyz])
    for edge, q in zip(edges, np.exp(lq)):
        form.edge_attribute(edge, "q", float(q))
    off = np.abs(x[:, 2] - target[:, 2])
    return float(np.sqrt(np.mean(off**2))), float(off.max())


# 2. one thrust network per flight as the start, then the best fit to its ramp, then its deck blocks (no balustrades on
# the stairs for now). The flight is repeated from floor to floor: one floor higher, `pitch` further along and mirrored
# across the gap each time, so that it starts where the last flight landed and zigzags from side to side
RISE = 0.6  # the ramp raised by this much in the middle, in metres, so that it arches
results = {name: landed(*form_diagram(lines)) for name, (lines, pitch) in flights.items()}
fits = {name: best_fit(form, RISE) for name, (skeleton, form) in results.items()}
built = {}
for name, (skeleton, form) in results.items():
    lines, pitch = flights[name]
    mesh, owner, supports, _ = surface(skeleton, form, lines)
    deck = deck_blocks(mesh, owner)
    built[name] = {"deck": [], "ties": []}
    for k in range(FLOORS):  # one floor up and `pitch` along each time, mirrored across the gap: a zigzag
        move = Translation.from_vector([pitch * k, 0, HOP * k]) * Scale.from_factors([1, (-1) ** k, 1])
        for block in deck:
            block = block.transformed(move)
            if k % 2:
                block.flip_cycles()  # the mirror turns the faces inside out
            built[name]["deck"].append(block)
    built[name]["floors"] = floors((-10.0, pitch * (FLOORS - 1) + 10.0), [HOP * k for k in range(FLOORS + 1)])
    print(f"6. {name}: best fit {100 * fits[name][0]:.0f} cm RMS, at most {100 * fits[name][1]:.0f} cm from the ramp, {len(deck)} deck blocks a flight, {FLOORS} flights")

# viewer: the three stairs side by side, each between its floors, as the bridges of step 5
if SHOW_RAMPS:
    show(built, spacing=40.0, columns=1, view=([10, -40, 5], [-35, -90, 50]))  # from above, along the gap: the three side by side
