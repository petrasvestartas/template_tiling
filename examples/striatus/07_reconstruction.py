"""Step 7 of the Striatus bridge: the bridge reconstructed from its spine graph, block by block, from the evidence.

Steps 3 to 5 grew a bridge from a spine graph, but several of their rules were guesses that the as-built model and the
paper contradict. This script rebuilds the whole chain with one rule per step, each traced to a source
(B = Bhooshan et al. 2022, Architecture, Structures and Construction 2; 3dm = Striatus_Blocks.3dm as built, measured
through data/templates/striatus/striatus_form_diagram.json, which is derived from it):

1. Guide mesh. The spine graph of Striatus (three branch nodes, five feet, read off the plan as built) is cut into
   segments of about SEGMENT; compas_skeleton builds two coarse quads per segment, one either side of the spine
   (B Fig. 9b), and subdivides them twice, so every block has four spine edges (B Fig. 10b, stride 4).
2. Global form. The plan is designed first, as on Striatus: the deck's edge at a constant distance from the spine graph,
   0.62 m on the spans, narrowing to 0.43 m at the feet (0.10 m per metre up a leg), filleted at the nodes by a smooth
   minimum of radius 0.45 m (WALK; 3dm: the walkway between the balustrades is nearly constant, 1.45-1.7 m). compas_tna
   starts from that plan: supports on the end edges of the feet, horizontal equilibrium with the dual force diagram
   (the free edges move up to about 0.15 m), vertical equilibrium for the rise as built. Loads: the deck's own weight
   and the weight of the balustrade arches hanging on the free edges (they lean on the deck, Dell'Endice et al. 2023).
3. Deck blocks. A block is the faces of one segment's two coarse quads (B Figs. 7c, 10b): a pentagon at a node,
   three in a Y (B Fig. 7a). Thickened along the vertex normals (B Fig. 11b) by a depth that falls from 0.25 m at the
   feet to 0.115 m at the crown (3dm, 1.2 cm RMS). Every joint is one plane through its spine vertex, square to the
   deck there, shared by both blocks: B Fig. 7d fits two planes per joint (P_sl, P_sr), but on the as-built model
   they are 0.9-8.9 deg apart and a single plane reads as one clean cut. Both blocks of a joint share the same points:
   no gap is modelled (the as-built model has none; the neoprene pads of B are not in it). A foot ends on a vertical
   plane through its straight line on the ground, deck and balustrade flush.
4. Balustrades. Every free edge, from foot to foot or around an opening, carries a balustrade arch. A section at every
   vertex of the edge (as the as-built sections, one per mesh edge), its plane square to the edge, its up axis plumb
   (3dm: 4 deg from the tangent, 4 deg from plumb, medians over 133 sections). The section is the 14-corner profile
   as built, every corner linear in the height H of the rail above the deck (3dm: 2-7 cm RMS), H rising from 0.71 m at
   the feet to 1.14 m at the top of each arch (3dm: H = 0.706 + 0.431 zeta, zeta the height along the edge from 0 to 1,
   4 cm RMS). Its two inner corners are the top and bottom edge of the deck, so the balustrade's inner face is the
   deck block's side face (3dm: same points). The arches are cut at the middle of every deck block they stand on,
   staggered by half a block against the deck joints (B Fig. 10c: stride offset by two; 3dm: 37 balustrade blocks,
   their joints 0.35-0.83 m from the deck joints). Every cut is one section plane, shared by both blocks.
5. Guide curves (B Fig. 8a). Before the blocks are cut, the subdivided mesh is driven by a few long curves: every free
   edge and every spine one cubic B-spline with a span every 5 m (a few control points), every foot one straight line
   on the ground, every joint one plane with its top and bottom edge one parabola, the vertices in between spread
   evenly. The handrail is built on the same idea: one curve per section corner along the arch, cut by the section
   planes.
6. NURBS solids (laika_py). Every block is a closed BRep of NURBS faces: a deck block's top and bottom are two
   surfaces each, free edge to spine and spine to free edge, cubic through its grid of points and smooth across the
   spine; its free sides are pieces of one cubic spline per free edge, the same curves as the balustrade's inner
   corners, so deck and balustrade touch along their whole length; its joints are ruled between top and bottom
   curves that lie in the joint plane. A balustrade block has one face per edge of its section, each a piece of one
   spline per section corner along the whole arch (smooth across its joints), and its two planar end sections.

It prints the checks: block counts against 16 + 37 = 53 as built, the largest distance of a joint point from its plane
before and after planarisation, the kink between the left and right halves of the joints, matching interfaces, the
turn of the rail between sections, and the distance of the rebuilt deck from the deck as built.

    pip install compas compas_tna compas_skeleton scipy git+https://github.com/petrasvestartas/laika_py
    python 07_reconstruction.py     # opens the solids in laika-viewer (github.com/petrasvestartas/laika)
"""
import json
import os

import numpy as np
from compas.datastructures import Mesh
from compas.geometry import Line
from compas_skeleton.datastructures import Skeleton
from compas_tna.diagrams import ForceDiagram
from compas_tna.diagrams import FormDiagram
from compas_tna.equilibrium import horizontal_nodal
from compas_tna.equilibrium import relax_boundary_openings
from compas_tna.equilibrium import vertical_from_zmax

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("STRIATUS_DATA", os.path.join(HERE, "..", "..", "data", "templates", "striatus"))
SHOW = globals().get("SHOW", True)

# the parameters of Striatus, each with its source (documented: in a paper or measured on the model as built;
# inferred: chosen to reproduce it)
SEGMENT = 1.7  # inferred: the deck blocks as built are 1.6-1.8 m long along the spine, 16 of them on 7 lines
HALF = 0.9  # inferred: half the walkway of the coarse mesh at the nodes (as step 3)
FOOT = 0.43  # documented (3dm): half the width of a foot, the deck's middle surface 0.85 m wide at every foot
STIFF = 7.0  # inferred: force density of the free edges against 1 inside, fitted to the plan as built (0.10 m mean
# distance between the outlines, 84 % overlap; the walkway 0.9-1.35 m wide along the middle span, 1.1-1.7 m as built)
RISE = 2.2  # documented (3dm): the crown of the deck's middle surface above the feet
DENSITY = 2  # documented (B Fig. 10b): four spine edges per block, two subdivisions of the coarse quads
CONCRETE = 15.0  # documented (Dell'Endice et al. 2023): kN/m3, 2400 kg/m3 at about 60 % solid
DEPTH = (0.249, -0.134)  # documented (3dm): deck depth = 0.249 - 0.134 zeta, zeta the height from feet (0) to crown (1)
RAIL = (0.706, 0.431)  # documented (3dm): rail height above the deck = 0.706 + 0.431 zeta along its own arch
# documented (3dm): the balustrade section as built, 14 corners (x out of the deck, y up, in metres, from the deck's
# edge on its middle surface), each corner (x0, x1, y0, y1) with x = x0 + x1 H, y = y0 + y1 H: corner 0 and 1 are the
# top and bottom edge of the deck, 2-3 the lip under the deck, 4-6 the flared outer face, 7-8 the top, 9-11 the inner
# face, 12-13 the kerb at the level of the walkway
SECTION = np.array([
    [0.017, -0.017, 0.076, 0.009], [0.039, -0.002, -0.248, 0.145], [0.237, -0.056, -0.206, 0.065],
    [0.442, -0.118, -0.174, -0.003], [0.52, -0.123, 0.047, -0.087], [0.34, 0.22, 0.485, -0.452],
    [0.642, -0.232, 0.515, -0.135], [0.768, -0.4, -0.048, 1.04], [0.724, -0.409, 0.011, 0.987],
    [0.71, -0.482, -0.095, 0.984], [0.499, -0.3, 0.002, 0.523], [0.288, -0.116, 0.087, 0.075],
    [0.212, -0.052, -0.011, 0.068], [0.116, -0.036, 0.028, 0.044],
])
_q = SECTION[:, [0, 2]] + SECTION[:, [1, 3]] * 0.9
_a, _b = np.roll(_q, 1, axis=0) - _q, np.roll(_q, -1, axis=0) - _q
SHARP = [k for k in range(len(_q)) if np.degrees(np.arccos(_a[k] @ _b[k] / np.linalg.norm(_a[k]) / np.linalg.norm(_b[k]))) < 150]  # corners turning by 30 deg or more
WALK = (0.62, 0.10, 0.45)  # documented (3dm): the plan as built is one rule, the deck's edge at a constant distance from
# the spine graph: 0.62 m on the spans, 0.43 m (FOOT) at a foot widening 0.10 m per metre up the leg, the branches
# filleted at the nodes by a smooth minimum of the distances to the lines of radius 0.45 m (petras 2026-12-10: walkways
# of constant width as built)
SPAN = 5.0  # the guide curves (free edges, spines, handrail lines) one cubic B-spline with a span every 5 m: a few control points each (B Fig. 8a; petras 2026-12-10)
LIP = (-0.04, -0.075)  # inferred: corners 2 and 3 this far below the bottom edge of the deck, as at a 0.19 m deck


def segments(lines, length):
    """Every line cut into segments of about `length`; a leg (a line to a foot) into two at least, so that every foot
    has its own block beside the node's (3dm: every leg of Striatus is two blocks)."""
    ends = [tuple(np.round(p[:2], 6)) for line in lines for p in (line.start, line.end)]
    result = []
    for line in lines:
        leg = ends.count(tuple(np.round(line.start[:2], 6))) == 1 or ends.count(tuple(np.round(line.end[:2], 6))) == 1
        count = max(2 if leg else 1, round(line.length / length))
        points = [line.point_at(i / count) for i in range(count + 1)]
        result += [Line([*a[:2], 0], [*b[:2], 0]) for a, b in zip(points, points[1:])]
    return result


def guide_mesh(lines, half, length, foot=None):
    """compas_skeleton: the coarse mesh of two quads per segment, subdivided DENSITY times. Returns the skeleton, the
    block of every face of the pattern (the segment of its coarse quad), the spine vertices of the pattern (on the
    graph's nodes and segment ends) and the feet (the leaves of the graph)."""
    skeleton = Skeleton(segments(lines, length))
    skeleton.node_width = half
    skeleton.leaf_angle = 0
    skeleton.density = DENSITY
    coarse = skeleton.mesh
    ends = [tuple(np.round(p[:2], 6)) for line in lines for p in (line.start, line.end)]
    leaves = [np.array(p) for p in set(ends) if ends.count(p) == 1]
    if foot:  # the end edges of the legs narrowed to `foot` either side of the leaf (3dm: feet 0.85 m wide)
        for v in coarse.vertices():
            if coarse.vertex_attribute(v, "node") is None:
                xy = np.array(coarse.vertex_coordinates(v)[:2])
                leaf = min(leaves, key=lambda p: np.linalg.norm(p - xy))
                if np.linalg.norm(leaf - xy) < half + 0.05:
                    coarse.vertex_attributes(v, "xy", (leaf + foot * (xy - leaf) / np.linalg.norm(xy - leaf)).tolist())
    skeleton.compute_pattern()
    pattern = skeleton.pattern
    # every face of the pattern comes from one coarse quad, in the order in which the subdivision adds them
    parents = list(coarse.faces())
    for _ in range(DENSITY):
        parents = [f for f in parents for _ in range(4)]
    block, parent_of = {}, {}
    for face, parent in zip(sorted(pattern.faces()), parents):
        parent_of[face] = parent
        nodes = [coarse.vertex_attribute(v, "node") for v in coarse.face_vertices(parent)]
        spine = [i for i in range(4) if nodes[i] is not None and nodes[(i + 1) % 4] is not None][0]
        block[face] = tuple(sorted((nodes[spine], nodes[(spine + 1) % 4])))
    # the subdivision keeps the keys of the coarse vertices: those on the graph are the spine vertices of the joints
    spine = {v for v in coarse.vertices() if coarse.vertex_attribute(v, "node") is not None and pattern.has_vertex(v)}
    ends = [tuple(np.round(p[:2], 6)) for line in lines for p in (line.start, line.end)]
    feet = []  # every leaf of the graph: its point and the direction of its line, out to the foot
    for line in lines:
        for p, q in ((line.end, line.start), (line.start, line.end)):
            if ends.count(tuple(np.round(p[:2], 6))) == 1:
                d = np.array(p[:2]) - np.array(q[:2])
                feet.append((np.array(p[:2]), d / np.linalg.norm(d)))
    return skeleton, block, spine, feet, parent_of, coarse


def relax(form, nodes, pull, stiff):
    """The free edges relaxed as cables of force density `stiff`, the faces pulling `pull` times harder within about
    1.5 m of a branch node (0: the plain relaxation of step 3)."""
    for edge in form.edges():
        middle = np.array(form.edge_midpoint(edge)[:2])
        near = min([np.linalg.norm(middle - node) for node in nodes] or [np.inf])
        form.edge_attribute(edge, "q", 1.0 + pull * np.exp(-near / 1.5))
    for edge in form.edges_where(_is_edge=True):
        if sum(1 for f in form.edge_faces(edge) if f is not None and form.face_attribute(f, "_is_loaded")) == 1:
            form.edge_attribute(edge, "q", stiff)
    relax_boundary_openings(form, list(form.vertices_where(is_support=True)))


def walkway(lines, feet, foot, walk=WALK):
    """The designed plan: a function of a point in plan, zero on the deck's edge (WALK), negative inside."""
    a = np.array([line.start[:2] for line in lines], float)
    ab = np.array([line.end[:2] for line in lines], float) - a
    leaves = [p for p, _ in feet]
    span, taper, fillet = walk
    # a leg's line runs on past its foot, so that its edges reach the foot straight (no round end to bend them)
    leaf = lambda q: any(np.linalg.norm(q - p) < 1e-6 for p in leaves)  # noqa: E731
    low = np.array([-np.inf if leaf(q) else 0.0 for q in a])
    high = np.array([np.inf if leaf(q) else 1.0 for q in a + ab])

    def edge(p):
        t = np.clip(((p - a) * ab).sum(1) / (ab * ab).sum(1), low, high)
        d = np.linalg.norm(a + t[:, None] * ab - p, axis=1)
        nearest = -fillet * np.log(np.exp(-d / fillet).sum())  # the smooth minimum: a round fillet at every node
        return nearest - min(span, foot + taper * min(np.linalg.norm(p - leaf) for leaf in leaves))

    return edge


def onto_edge(edge, p):
    """The point p in plan moved onto the designed edge (Newton along the gradient of `edge`)."""
    p = np.array(p, float)
    for _ in range(30):
        value = edge(p)
        if abs(value) < 1e-6:
            break
        g = np.array([edge(p + [1e-5, 0]) - value, edge(p + [0, 1e-5]) - value]) / 1e-5
        p = p - value * g / (g @ g)
    return p


def designed(form, edge):
    """The form diagram's free edges moved onto the designed edge (Newton along the gradient), the inside spread
    between them as a net of force density 1 (Laplacian, boundary fixed): the plan that compas_tna then holds."""
    fixed = set(form.vertices_where(is_support=True))
    free = set()  # the vertices of the free edges: edges of one loaded face (the openings are faces of compas_tna too)
    for u, v in form.edges_where(_is_edge=True):
        if sum(1 for f in form.edge_faces((u, v)) if f is not None and form.face_attribute(f, "_is_loaded")) == 1:
            free.update((u, v))
    for v in free - fixed:
        form.vertex_attributes(v, "xy", onto_edge(edge, form.vertex_coordinates(v)[:2]).tolist())
        fixed.add(v)
    inside = [v for v in form.vertices() if v not in fixed]
    for _ in range(300):
        xy = {v: np.mean([form.vertex_coordinates(w)[:2] for w in form.vertex_neighbors(v)], axis=0) for v in inside}
        for v, p in xy.items():
            form.vertex_attributes(v, "xy", p.tolist())


def thrust(skeleton, lines, feet, half, rise, ladder=((0.0, STIFF),), rail=None, edge=None):
    """compas_tna on the pattern: supports on the end edges of the feet, free edges relaxed, horizontal equilibrium
    with the dual force diagram (the form allowed to move a little), vertical equilibrium for `rise`. `ladder` is a
    list of (pull, stiff) tried in turn until horizontal equilibrium holds within 5 degrees. `rail` is the weight of the
    balustrades per metre of free edge, in kN/m. Returns form, force, scale."""
    pattern = skeleton.pattern
    ends = [tuple(np.round(p[:2], 6)) for line in lines for p in (line.start, line.end)]
    nodes = [np.array(p) for p in set(ends) if ends.count(p) >= 3]
    plan = edge  # kept under its own name: the loops below reuse `edge` for the edges of the form diagram
    for pull, stiff in ladder:
        form = FormDiagram.from_mesh(pattern)
        for vertex in form.vertices():
            form.vertex_attribute(vertex, "t", 0.16)  # documented (01): the deck's mean equivalent solid thickness
        for vertex in form.vertices_on_boundary():
            xy = np.array(form.vertex_coordinates(vertex)[:2])
            if any(abs((xy - foot) @ d) < 0.05 and np.linalg.norm(xy - foot) < half + 0.15 for foot, d in feet):
                form.vertex_attribute(vertex, "is_support", True)  # on the end edge of a leg, square to it
        form.update_boundaries()
        if plan:  # the designed plan as the start of compas_tna (held exactly, alpha 100, the legs' cross edges would
            # need tension: alpha 95 lets the free edges move by up to about 0.15 m)
            designed(form, plan)
        else:
            relax(form, nodes, pull, stiff)
        for edge in form.edges():
            form.edge_attribute(edge, "q", 1.0)
        if rail:  # the balustrades hang on the free edges (edges of one loaded face), by the length of edge around a vertex
            for edge in form.edges_where(_is_edge=True):
                if sum(1 for f in form.edge_faces(edge) if f is not None and form.face_attribute(f, "_is_loaded")) == 1:
                    for vertex in edge:
                        form.vertex_attribute(vertex, "pz", form.vertex_attribute(vertex, "pz") + 0.5 * form.edge_length(edge) * rail)
        force = ForceDiagram.from_formdiagram(form)
        edges = list(form.edges_where(_is_edge=True))
        for edge in edges:
            form.edge_attribute(edge, "lmin", 0.3 * form.edge_length(edge))
        try:
            for _ in range(40):
                horizontal_nodal(form, force, alpha=95, kmax=200)
                if max(form.edges_attribute("_a", keys=edges)) < 1.0:
                    break
        except IndexError:  # a pull that folds the form diagram has no force diagram
            continue
        if max(form.edges_attribute("_a", keys=edges)) < 5.0:
            break
    form, scale = vertical_from_zmax(form, rise, density=CONCRETE, kmax=300)
    return form, force, scale


def middle_surface(pattern, form, scale=1.0, edge=None):
    """The deck's middle surface: the pattern with the coordinates of the thrust network. The two corners of every foot,
    which compas_tna leaves out of the form diagram, go on the ground where the line of the foot meets the side edge of
    the leg run on straight, so the free edge reaches the ground without a kink (inferred). The whole is scaled by
    `scale`. With a designed `edge`, the free edges are put back on it in plan (compas_tna moved them up to 0.15 m; the
    legs then run straight to their feet as built, petras 2026-12-10: the handrail looked bent). Returns the mesh and its
    vertices on the ground."""
    mesh = pattern.copy()
    ground = set()
    for v in mesh.vertices():
        if form.has_vertex(v):
            mesh.vertex_attributes(v, "xyz", form.vertex_coordinates(v))
            if form.vertex_attribute(v, "is_support"):
                ground.add(v)
    if edge:
        for v in mesh.vertices_on_boundary():
            if form.has_vertex(v) and v not in ground:
                mesh.vertex_attributes(v, "xy", onto_edge(edge, mesh.vertex_coordinates(v)[:2]).tolist())
    for v in mesh.vertices():
        if form.has_vertex(v):
            continue
        support = next(w for w in mesh.vertex_neighbors(v) if w in ground)
        free = next(w for w in mesh.vertex_neighbors(v) if w not in ground)
        onward = next(w for w in mesh.vertex_neighbors(free) if mesh.is_vertex_on_boundary(w) and w != v)
        a, b = np.array(mesh.vertex_coordinates(support)), np.array(mesh.vertex_coordinates(v))
        p, q = np.array(mesh.vertex_coordinates(onward)), np.array(mesh.vertex_coordinates(free))
        m = np.array([q[:2] - p[:2], a[:2] - b[:2]]).T
        corner = b[:2]
        if abs(np.linalg.det(m)) > 1e-9:
            s, u = np.linalg.solve(m, a[:2] - p[:2])  # p + s (q - p) = a + u (b - a), the corner itself at u = 1
            if 0.0 < u < 2.0:
                corner = p[:2] + s * (q[:2] - p[:2])
        mesh.vertex_attributes(v, "xyz", [*corner, a[2]])
        ground.add(v)
    for v in mesh.vertices():
        mesh.vertex_attributes(v, "xyz", [scale * x for x in mesh.vertex_coordinates(v)])
    return mesh, ground


def straighten(mesh, block, spine):
    """Every joint made straight in plan, from boundary to boundary across a walkway or from a node out to the edge
    (3dm: the joints as built bend less than 9 deg at the spine), its vertices spread along it as before and put back
    on the surface in height."""
    from scipy.interpolate import LinearNDInterpolator

    points = np.array([mesh.vertex_coordinates(v) for v in mesh.vertices()])
    height = LinearNDInterpolator(points[:, :2], points[:, 2])
    spokes = {}
    for u, v in mesh.edges():
        f, g = mesh.edge_faces((u, v))
        if f is not None and g is not None and block[f] != block[g]:
            spokes.setdefault(u, []).append(v)
            spokes.setdefault(v, []).append(u)
    # chains between the ends of whole joints: boundary vertices and nodes (vertices on three or more joints); a spine
    # vertex in the middle of a joint across the walkway is passed through
    ends = {v for v, around in spokes.items() if len(around) != 2 or mesh.is_vertex_on_boundary(v)}
    done = set()
    for start in ends:
        for step in spokes[start]:
            if frozenset((start, step)) in done:
                continue
            chain = [start, step]
            done.add(frozenset((start, step)))
            while chain[-1] not in ends:
                onward = next(w for w in spokes[chain[-1]] if w != chain[-2])
                done.add(frozenset((chain[-1], onward)))
                chain.append(onward)
            xyz = np.array([mesh.vertex_coordinates(v) for v in chain])
            t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1))])
            t /= t[-1]
            for v, s in zip(chain[1:-1], t[1:-1]):
                xy = (1 - s) * xyz[0, :2] + s * xyz[-1, :2]
                z = height(xy[None])[0]
                mesh.vertex_attributes(v, "xyz", [*xy, float(z) if np.isfinite(z) else mesh.vertex_coordinates(v)[2]])


def onto_plane(points, axis_point, axis):
    """The plane through the line (axis_point, axis) that best fits the points: unit normal and offset."""
    axis = axis / np.linalg.norm(axis)
    d = points - axis_point
    d = d - np.outer(d @ axis, axis)
    e1 = np.cross(axis, [1.0, 0.0, 0.0] if abs(axis[0]) < 0.9 else [0.0, 1.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(axis, e1)
    basis = np.array([e1, e2])
    w, v = np.linalg.eigh(basis @ (d.T @ d) @ basis.T)
    normal = v[:, 0] @ basis
    return normal, normal @ axis_point


def deck(mesh, block, spine, ground, crown):
    """The deck blocks: the faces of every block thickened along the vertex normals by the depth law, every joint split
    at the spine into halves, each one plane through the normal at its spine end, the joint points moved onto it.
    Returns the blocks (block id -> closed mesh), the top and bottom point of every vertex, the joint halves
    [(pair, vertices, normal, offset)] and the checks."""
    points = np.array([mesh.vertex_coordinates(v) for v in mesh.vertices()])
    index = {v: i for i, v in enumerate(mesh.vertices())}
    low = min(mesh.vertex_coordinates(v)[2] for v in ground)
    depth = {v: DEPTH[0] + DEPTH[1] * np.clip((points[index[v]][2] - low) / (crown - low), 0, 1) for v in mesh.vertices()}
    normal = {v: np.array(mesh.vertex_normal(v)) for v in mesh.vertices()}
    for _ in range(10):  # the normals made fair as well, so that top and bottom are as smooth as the middle surface
        normal = {v: normal[v] + sum(normal[w] for w in mesh.vertex_neighbors(v)) for v in mesh.vertices()}
        normal = {v: n / np.linalg.norm(n) for v, n in normal.items()}
    top = {v: points[index[v]] + 0.5 * depth[v] * normal[v] for v in mesh.vertices()}
    bottom = {v: points[index[v]] - 0.5 * depth[v] * normal[v] for v in mesh.vertices()}
    # the joints: edges between faces of two blocks, chained between ends (the spine, the boundary, the nodes)
    spokes, pair_of = {}, {}
    for u, v in mesh.edges():
        f, g = mesh.edge_faces((u, v))
        if f is not None and g is not None and block[f] != block[g]:
            spokes.setdefault(u, []).append(v)
            spokes.setdefault(v, []).append(u)
            pair_of[frozenset((u, v))] = frozenset((block[f], block[g]))
    ends = {v for v, around in spokes.items() if len(around) != 2 or mesh.is_vertex_on_boundary(v) or v in spine}
    halves, done = [], set()
    for start in ends:
        for step in spokes[start]:
            if frozenset((start, step)) in done:
                continue
            chain = [start, step]
            done.add(frozenset((start, step)))
            while chain[-1] not in ends:
                onward = next(w for w in spokes[chain[-1]] if w != chain[-2])
                done.add(frozenset((chain[-1], onward)))
                chain.append(onward)
            halves.append((pair_of[frozenset(chain[:2])], chain))
    # every joint one plane (petras 2026-12-08: every joint section one plane): the two halves of a joint across a
    # walkway together, through the normal at their spine vertex; a spoke of a node through the node's normal
    merged = {}
    for pair, chain in halves:
        hinge = next((v for v in (chain[0], chain[-1]) if v in spine), None)
        key = (pair, hinge) if hinge is not None else (pair, chain[0], chain[-1])
        if key in merged:
            first = merged[key][1]
            merged[key] = (pair, (first[::-1] if first[0] == hinge else first) + (chain[1:] if chain[0] == hinge else chain[::-1][1:]))
        else:
            merged[key] = (pair, chain)
    halves = list(merged.values())
    planes, before, kinks = [], 0.0, []
    for pair, chain in halves:
        cloud = np.array([top[v] for v in chain] + [bottom[v] for v in chain])
        hinge = next((v for v in chain if v in spine), None)
        if (pair, hinge) in mesh.attributes.get("joint_planes", {}):  # the plane the guide mesh was made fair on
            n, d = mesh.attributes["joint_planes"][(pair, hinge)]
        elif hinge is not None:
            n, d = onto_plane(cloud, 0.5 * (top[hinge] + bottom[hinge]), top[hinge] - bottom[hinge])
        else:
            centre = cloud.mean(axis=0)
            n = np.linalg.svd(cloud - centre)[2][-1]
            d = n @ centre
        before = max(before, np.abs(cloud @ n - d).max())
        planes.append((pair, chain, n, d, hinge))
    # the joint points onto their planes: a point on one plane slides onto it, a point on several (a node) moves onto
    # all of them at once
    on = {}
    for pair, chain, n, d, hinge in planes:
        for v in chain:
            on.setdefault(v, []).append((n, d))
    joint_of = {}
    for pair, chain, n, d, hinge in planes:
        for k, v in enumerate(chain):
            joint_of.setdefault(v, set()).update(chain[max(0, k - 1): k + 2])
    for v, around in on.items():
        across = [w for w in mesh.vertex_neighbors(v) if w not in joint_of[v]]
        if len(around) == 1 and len(across) == 2:  # one plane: slide along the walkway (across the joint, on the deck
            # and, at a free edge, along it) rather than square to the plane, so that the deck's surface and its free
            # edges stay smooth (petras 2026-12-10: no wiggly rails)
            (n, d), = around
            t = points[index[across[0]]] - points[index[across[1]]]
            if abs(n @ t) > 0.3 * np.linalg.norm(t):
                for side in (top, bottom):
                    side[v] = side[v] - t * (n @ side[v] - d) / (n @ t)
                continue
        m = np.array([n for n, _ in around])
        d = np.array([d for _, d in around])
        for side in (top, bottom):
            x = side[v]
            side[v] = x - m.T @ np.linalg.solve(m @ m.T + 1e-12 * np.eye(len(around)), m @ x - d)
    # every joint edge, top and bottom, one parabola in its plane between its two ends (petras 2026-12-10: few control
    # points, arcs or parabolas, no wiggly lines): across a walkway from free edge to free edge over the spine, a node
    # spoke from the node to the free edge; the ends stay, the points between move square to the chord in the plane
    for pair, chain, n, d, hinge in planes:
        if len(chain) < 3:
            continue
        for side in (top, bottom):
            a, b = side[chain[0]], side[chain[-1]]
            chord = b - a
            span = np.linalg.norm(chord)
            u = chord / span
            w = np.cross(n, u)
            x = np.array([(side[v] - a) @ u for v in chain])
            y = np.array([(side[v] - a) @ w for v in chain])
            h = x * (span - x)
            k = (h[1:-1] @ y[1:-1]) / max(h[1:-1] @ h[1:-1], 1e-12)
            for v, xi in zip(chain[1:-1], x[1:-1]):
                side[v] = a + xi * u + k * xi * (span - xi) * w
    after = max(np.abs(np.array([top[v] for v in chain] + [bottom[v] for v in chain]) @ n - d).max() for _, chain, n, d, _ in planes)
    # the kink between the left and right half of every joint across a walkway
    by_pair = {}
    for pair, chain, n, d, hinge in planes:
        by_pair.setdefault(pair, []).append(n)
    for pair, normals in by_pair.items():
        if len(normals) == 2:
            kinks.append(np.degrees(np.arccos(min(1.0, abs(normals[0] @ normals[1])))))
    blocks = {}
    for name in sorted(set(block.values())):
        faces = [mesh.face_vertices(f) for f in mesh.faces() if block[f] == name]
        used = sorted({v for face in faces for v in face})
        at = {v: i for i, v in enumerate(used)}
        count = len(used)
        polygons = [[at[v] for v in face] for face in faces] + [[count + at[v] for v in reversed(face)] for face in faces]
        halfedges = {(a, b) for face in faces for a, b in zip(face, face[1:] + face[:1])}
        polygons += [[at[b], at[a], count + at[a], count + at[b]] for a, b in halfedges if (b, a) not in halfedges]
        solid = Mesh.from_vertices_and_faces([top[v].tolist() for v in used] + [bottom[v].tolist() for v in used], polygons)
        # its outline: the edges where top, bottom and sides meet, and where two side faces turn by 30 deg or more
        role = {f: 0 if f < len(faces) else 1 if f < 2 * len(faces) else 2 for f in solid.faces()}
        outline = []
        for edge in solid.edges():
            f, g = solid.edge_faces(edge)
            if role[f] != role[g] or (role[f] == 2 and np.dot(solid.face_normal(f), solid.face_normal(g)) < np.cos(np.radians(30))):
                outline.append(edge)
        solid.attributes["outline"] = outline
        blocks[name] = solid
    checks = {"joints": len(by_pair), "halves": len(planes), "before": before, "after": after, "kinks": kinks}
    return blocks, top, bottom, planes, checks


def free_edges(mesh, ground):
    """The free edges of the deck, each a chain of boundary vertices from foot to foot, or a closed loop around an
    opening (first vertex repeated at the end): every boundary edge but the end edges of the feet."""
    chains = []
    for loop in mesh.vertices_on_boundaries():
        loop = loop[:-1] if loop[0] == loop[-1] else loop
        count = len(loop)
        foot = [loop[i] in ground and loop[(i + 1) % count] in ground for i in range(count)]
        if not any(foot):
            chains.append(loop + loop[:1])
            continue
        k = next(i for i in range(count) if foot[i - 1] and not foot[i])
        loop, foot = loop[k:] + loop[:k], foot[k:] + foot[:k]
        chain = []
        for i, v in enumerate(loop):
            if foot[i]:
                if chain:
                    chains.append(chain + [v])
                chain = []
            else:
                chain.append(v)
        if chain:
            chains.append(chain + [loop[0]])
    return chains


def section_area(height):
    """The area of the balustrade section at rail height `height`, in m2 (the deck's edge taken 0.17 m deep)."""
    q = SECTION[:, [0, 2]] + SECTION[:, [1, 3]] * height
    return 0.5 * abs(np.sum(q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]))


def balustrades(mesh, block, chain, top, bottom, ends=None):
    """The balustrade arch on one free edge: a section at every vertex, square to the edge and plumb, its two inner
    corners the deck's edge; cut at the middle of every deck block along the edge. Returns the rail blocks, the sections,
    the cut indices and the turn of the rail between sections in degrees."""
    closed = chain[0] == chain[-1]
    path = chain[:-1] if closed else chain
    n = len(path)
    p = np.array([0.5 * (top[v] + bottom[v]) for v in path])
    z = p[:, 2]
    zeta = (z - z.min()) / max(z.max() - z.min(), 1e-9)
    height = RAIL[0] + RAIL[1] * zeta
    # the frame of every section from one smooth curve through the edge (a least-squares cubic B-spline, a span every
    # SPAN), not from neighbouring points, so that every corner of the section runs along the arch as a smooth
    # curve (petras 2026-12-10: handrails controlled by continuous curves)
    from scipy.interpolate import make_lsq_spline

    q = np.concatenate([p, p[:1]]) if closed else p
    s_ = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    length = s_[-1]
    if closed:  # periodic: three turns of the loop, fitted, the middle one used
        q3, s3 = np.concatenate([q[:-1]] * 3 + [q[:1]]), np.concatenate([s_[:-1] - length, s_[:-1], s_[:-1] + length, [2 * length]])
        spans = 3 * max(4, int(round(length / SPAN)))  # the same knots on every turn
        inner = np.linspace(s3[0], s3[-1], spans + 1)[1:-1]
        guide = make_lsq_spline(s3, q3, np.concatenate([[s3[0]] * 4, inner, [s3[-1]] * 4]), k=3)
    else:
        spans = max(1, min(n - 4, int(round(length / SPAN))))
        inner = np.linspace(0, length, spans + 1)[1:-1]
        weights = np.ones(n)
        weights[[0, -1]] = 1e6
        guide = make_lsq_spline(s_, q, np.concatenate([[0.0] * 4, inner, [length] * 4]), k=3, w=weights)
    tangents = []
    for i, v in enumerate(path):
        t = guide(s_[i], 1)
        e = top[v] - bottom[v]
        e /= np.linalg.norm(e)
        t = t - (t @ e) * e  # square to the edge, through the deck's edge line at this vertex
        tangents.append(t / np.linalg.norm(t))
    sections, turns, previous = [], [], None
    for i, v in enumerate(path):
        t = tangents[i]
        up = np.array([0.0, 0.0, 1.0]) - t[2] * t
        up /= np.linalg.norm(up)
        out = np.cross(up, t)
        inner = np.mean([mesh.face_centroid(f) for f in mesh.vertex_faces(v)], axis=0)
        if out @ (p[i] - inner) < 0:
            out = -out
        q = SECTION[:, [0, 2]] + SECTION[:, [1, 3]] * height[i]
        ring = [p[i] + x * out + y * up for x, y in q]
        local = [((top[v] - p[i]) @ out, (top[v] - p[i]) @ up), ((bottom[v] - p[i]) @ out, (bottom[v] - p[i]) @ up)]
        ring[0], ring[1] = top[v], bottom[v]  # the inner face is the deck block's side face
        ring[12] = p[i] + q[12][0] * out + local[0][1] * up  # the kerb at the level of the walkway
        ring[13] = p[i] + q[13][0] * out + local[0][1] * up
        ring[2] = p[i] + q[2][0] * out + (local[1][1] + LIP[0]) * up  # the lip below the deck
        ring[3] = p[i] + q[3][0] * out + (local[1][1] + LIP[1]) * up
        sections.append(np.array(ring))
        if previous is not None:
            turns.append(np.degrees(np.arccos(np.clip(previous @ t, -1, 1))))
        previous = t
    # the handrail's edges as continuous lines (petras 2026-12-10: "construct sections in relation to these continuous
    # lines and then cut them"): every outer corner of the section one least-squares cubic B-spline along the whole
    # arch, its ends kept; the two inner corners are the deck's edge, already one spline each
    S = np.array(sections)
    if closed:
        Sq, sq = np.concatenate([S] * 3 + [S[:1]]), np.concatenate([s_[:-1] - length, s_[:-1], s_[:-1] + length, [2 * length]])
        knots = guide.t
    else:
        Sq, sq = S, s_
        knots = np.concatenate([[0.0] * 4, np.linspace(0, length, max(1, min(n - 4, int(round(length / SPAN)))) + 1)[1:-1], [length] * 4])
    weights = np.ones(len(sq))
    if not closed:
        weights[[0, -1]] = 1e6
    lines_ = {c: make_lsq_spline(sq, Sq[:, c], knots, k=3, w=weights) for c in range(2, S.shape[1])}
    if closed:  # one curve all round: the middle turn, met again after every turn of the loop
        lines_ = {c: _Loop(line, length) for c, line in lines_.items()}
    for i in range(n):
        for c, line in lines_.items():
            sections[i][c] = line(s_[i])
    # the cuts: at the middle vertex of every deck block's run along the edge (stride offset by half)
    owner = []
    for u, v in zip(chain, chain[1:]):
        f = mesh.halfedge_face((u, v))
        owner.append(block[f if f is not None else mesh.halfedge_face((v, u))])
    runs, start = [], 0
    for i in range(1, len(owner) + 1):
        if i == len(owner) or owner[i] != owner[start]:
            runs.append((start, i))
            start = i
    if closed and len(runs) > 1 and owner[0] == owner[-1]:  # a run across the start of a loop
        runs = runs[1:-1] + [(runs[-1][0], runs[0][1] + len(owner))]
    cuts = sorted({((a + b) // 2) % n for a, b in runs if b - a >= 2})
    if not closed:
        cuts = [c for c in cuts if 0 < c < n - 1]
        spans = [(a, b) for a, b in zip([0] + cuts, cuts + [n - 1])]
    else:
        spans = [(a, b if b > a else b + n) for a, b in zip(cuts, cuts[1:] + cuts[:1])]
    foot_planes = {}  # at a foot the lines run on with the arch's curvature and are cut by the foot's plane,
    # so deck and rail end flush on one straight line, the end section a sharp polygon (petras 2026-12-10)
    for end in (0, n - 1):
        if not closed and ends and path[end] in ends:
            foot_planes[end] = ends[path[end]]
    sigma = {c: np.array(s_[:n], dtype=float) for c in lines_}  # where every section meets every line (arc length)
    for i in set(cuts) | set(foot_planes):  # every cut a plane through the lines: the section plane at the cut (square
        # to the edge, through the deck's edge line), or the foot's plane, each line met where it crosses it
        normal, origin = foot_planes.get(i, tangents[i]), p[i]
        reach = 1.5 if i in foot_planes else 0.5
        for c, line in lines_.items():
            a_, b_ = s_[i] - reach, s_[i] + reach
            fa, fb = (line(a_) - origin) @ normal, (line(b_) - origin) @ normal
            if fa * fb > 0:
                continue
            for _ in range(50):
                m_ = 0.5 * (a_ + b_)
                fm = (line(m_) - origin) @ normal
                if fa * fm <= 0:
                    b_ = m_
                else:
                    a_, fa = m_, fm
            sigma[c][i] = 0.5 * (a_ + b_)
            sections[i][c] = line(sigma[c][i])
    rails = []
    for a, b in spans:
        rings = [sections[i % n] for i in range(a, b + 1)]
        count = len(rings[0])
        vertices = np.vstack(rings).tolist()
        polygons = []
        for r in range(len(rings) - 1):
            polygons += [[r * count + (k + 1) % count, r * count + k, (r + 1) * count + k, (r + 1) * count + (k + 1) % count] for k in range(count)]
        polygons += [list(range(count)), list(range((len(rings) - 1) * count, len(rings) * count))[::-1]]
        rail = Mesh.from_vertices_and_faces(vertices, polygons)
        rail.attributes["rings"] = rings
        rail.attributes["span"] = (a, b)
        last = (len(rings) - 1) * count  # its outline: the two end sections and the sharp corners along it
        rail.attributes["outline"] = [(r + k, r + (k + 1) % count) for r in (0, last) for k in range(count)]
        rail.attributes["outline"] += [(r * count + k, (r + 1) * count + k) for k in SHARP for r in range(len(rings) - 1)]
        rails.append(rail)
    guide = {"lines": lines_, "sigma": sigma, "length": length if closed else None}
    return rails, sections, cuts, turns, height, guide


class _Loop:
    """A closed guide line: the middle turn of a spline fitted over three turns of a loop, periodic in its arc length."""

    def __init__(self, line, length):
        self.line, self.length = line, length

    def __call__(self, s, nu=0):
        return self.line(np.mod(s, self.length), nu)


def grids(mesh, coarse, parent):
    """Every coarse quad as the grid of its pattern vertices, (2^DENSITY + 1) square: row 0 on the spine, from its first
    spine corner to the second, the last row on the outside (the free edge)."""
    n = 2 ** DENSITY + 1
    faces_of = {}
    for f, c in parent.items():
        faces_of.setdefault(c, []).append(f)
    result = {}
    for c, faces in faces_of.items():
        corners = coarse.face_vertices(c)
        nodes = [coarse.vertex_attribute(v, "node") for v in corners]
        k = [i for i in range(4) if nodes[i] is not None and nodes[(i + 1) % 4] is not None][0]
        corners = corners[k:] + corners[:k]
        halfedges = {}
        for f in faces:
            fv = mesh.face_vertices(f)
            for u, v in zip(fv, fv[1:] + fv[:1]):
                halfedges[(u, v)] = f
        onward = {u: v for u, v in halfedges if (v, u) not in halfedges}
        row = [corners[0]]
        while row[-1] != corners[1]:
            row.append(onward[row[-1]])
        grid = [row]
        for _ in range(1, n):
            new = [None] * n
            for i in range(n - 1):
                fv = mesh.face_vertices(halfedges[(grid[-1][i], grid[-1][i + 1])])
                s = fv.index(grid[-1][i])
                fv = fv[s:] + fv[:s]
                new[i], new[i + 1] = fv[3], fv[2]
            grid.append(new)
        result[c] = grid
    return result


def block_grids(quads, block_of):
    """Every deck block as one grid: rows across the walkway from the free edge on one side, over the spine, to the free
    edge on the other; columns along the spine. Its first and last column are its two joints (or a foot)."""
    pairs = {}
    for c, grid in quads.items():
        pairs.setdefault(block_of[c], []).append(grid)
    result = {}
    for name, quads in pairs.items():
        if len(quads) == 1:  # a segment of a ring of the graph: the skeleton meshes only its outer side
            result[name] = quads[0][::-1]
            continue
        a, b = quads
        assert a[0] == b[0][::-1]
        result[name] = a[::-1] + [row[::-1] for row in b[1:]]
    return result


def fitted(points, spans, keep=(), curve_too=False):
    """A least-squares cubic B-spline through points, by chord length, with `spans` spans, the ends kept. Returns the
    points moved onto it, the indices in `keep` at their own parameter and the rest spread evenly by arc length between
    them, so that a block's grid is even along it."""
    from scipy.interpolate import make_lsq_spline

    points = np.asarray(points, dtype=float)
    if len(points) < 5:
        return points
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    t /= t[-1]
    spans = max(1, min(len(points) - 4, spans))
    knots = np.concatenate([[0.0] * 4, np.linspace(0, 1, spans + 1)[1:-1], [1.0] * 4])
    weights = np.ones(len(points))
    weights[[0, -1]] = 1e6
    spline = make_lsq_spline(t, points, knots, k=3, w=weights)
    dense = np.linspace(0, 1, 2001)
    curve = spline(dense)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    at = np.interp(t, dense, arc)
    keep = sorted({0, len(points) - 1, *keep})
    for a, b in zip(keep, keep[1:]):
        at[a: b + 1] = np.linspace(at[a], at[b], b - a + 1)
    out = np.array([np.interp(at, arc, curve[:, k]) for k in range(3)]).T
    out[[0, -1]] = points[[0, -1]]
    return (out, curve, arc, at) if curve_too else out


def fitted_loop(points, spans, keep=()):
    """As `fitted`, for a closed loop (the first point repeated at the end): one cubic B-spline all round, fitted over
    three turns of the loop with the middle one used, so that the loop has no seam and no corner anywhere."""
    from scipy.interpolate import make_lsq_spline

    points = np.asarray(points, dtype=float)
    t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    length = t[-1]
    t3 = np.concatenate([t[:-1] - length, t[:-1], t[:-1] + length, [2 * length]])
    p3 = np.concatenate([points[:-1]] * 3 + [points[:1]])
    spans = max(4, min((len(points) - 1) // 2, spans))
    knots = np.concatenate([[t3[0]] * 4, np.linspace(t3[0], t3[-1], 3 * spans + 1)[1:-1], [t3[-1]] * 4])
    spline = make_lsq_spline(t3, p3, knots, k=3)
    dense = np.linspace(0, length, 2001)
    curve = spline(dense)
    curve -= np.outer(dense / length, curve[-1] - curve[0])  # closed exactly
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
    at = np.interp(t, dense, arc)
    keep = sorted({0, len(points) - 1, *keep})
    for a, b in zip(keep, keep[1:]):
        at[a: b + 1] = np.linspace(at[a], at[b], b - a + 1)
    return np.array([np.interp(at, arc, curve[:, k]) for k in range(3)]).T, curve, arc, at


def respread(curve, arc, at, keep, moved):
    """Points along a dense curve (`arc` its arc length) at arc positions `at`, the indices in `moved` (index -> new arc
    position) moved and the others spread evenly by arc length between the kept ones again."""
    at = np.array(at, dtype=float)
    for i, a in moved.items():
        at[i] = a
    keep = sorted({0, len(at) - 1, *keep})
    for a, b in zip(keep, keep[1:]):
        at[a: b + 1] = np.linspace(at[a], at[b], b - a + 1)
    return np.array([np.interp(at, arc, curve[:, k]) for k in range(3)]).T


def smooth(mesh, block, parent, ground, quads):
    """The guide mesh made fair before the blocks are cut: every foot one straight line on the ground, every free edge
    and every spine one smooth cubic B-spline with few control points (a span every SPAN metres), every joint straight in plan and a smooth
    cubic in height, the vertices inside each coarse quad spread evenly between them (inferred: B Fig. 9 draws the
    guide mesh as a smooth subdivision surface; the thrust network alone is not fair at the scale of a block)."""
    xyz = {v: np.array(mesh.vertex_coordinates(v)) for v in mesh.vertices()}
    fixed = set()
    # the feet: the ground vertices of every foot evenly on the straight line between its two corners
    feet = []
    for name, rows in block_grids(quads, {c: block[next(f for f, p in parent.items() if p == c)] for c in quads}).items():
        for column in (0, -1):
            line = [row[column] for row in rows]
            if all(v in ground for v in line):
                feet.append(line)
    for line in feet:
        a, b = xyz[line[0]], xyz[line[-1]]
        for k, v in enumerate(line):
            xyz[v] = a + (b - a) * k / (len(line) - 1)
        fixed.update(line)
    # the free edges, then the spines, each one smooth curve between fixed ends
    joint_edges = {}
    for u, v in mesh.edges():
        f, g = mesh.edge_faces((u, v))
        if f is not None and g is not None and block[f] != block[g]:
            joint_edges.setdefault(u, []).append(v)
            joint_edges.setdefault(v, []).append(u)
    edges_dense = []  # (vertices, dense curve, its arc length, arc position of every vertex, joint indices)
    for chain in free_edges(mesh, ground):
        closed = chain[0] == chain[-1]
        points = np.array([xyz[v] for v in chain])
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        for part in [chain]:
            p = np.array([xyz[v] for v in part])
            keep = [i for i, w in enumerate(part) if w in joint_edges]
            out, curve, arc, at = fitted_loop(p, round(length / SPAN), keep) if closed else fitted(p, round(length / SPAN), keep, curve_too=True)
            for v, q in zip(part, out):
                xyz[v] = q
            edges_dense.append((part, curve, arc, at, keep))
        fixed.update(chain)
    spine_edges = {}
    for u, v in mesh.edges():
        f, g = mesh.edge_faces((u, v))
        if f is not None and g is not None and block[f] == block[g] and parent[f] != parent[g]:
            spine_edges.setdefault(u, []).append(v)
            spine_edges.setdefault(v, []).append(u)

    def chains(graph, stop):
        ends = {v for v, around in graph.items() if len(around) != 2 or v in stop}
        done, result = set(), []
        for start in ends:
            for step in graph[start]:
                if frozenset((start, step)) in done:
                    continue
                chain = [start, step]
                done.add(frozenset((start, step)))
                while chain[-1] not in ends:
                    onward = next(w for w in graph[chain[-1]] if w != chain[-2])
                    done.add(frozenset((chain[-1], onward)))
                    chain.append(onward)
                result.append(chain)
        return result

    nodes = {v for v, around in joint_edges.items() if len(around) >= 3}
    spines = chains(spine_edges, fixed | nodes)
    for chain in spines:
        points = np.array([xyz[v] for v in chain])
        length = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
        for v, q in zip(chain, fitted(points, round(length / SPAN), [i for i, w in enumerate(chain) if w in joint_edges])):
            xyz[v] = q
    for chain in spines:
        fixed.update(chain)
    # the joints: each one plane (petras 2026-12-08: every joint section one plane) through its spine vertex (or its
    # node), square to the deck there and running across the walkway: its two ends on the free edges slid along them
    # onto it, the points between straight in plan and a smooth cubic in height first, then slid in plan onto it
    def normal_at(v):
        n = np.zeros(3)
        for f in mesh.vertex_faces(v):
            p = np.array([xyz[w] for w in mesh.face_vertices(f)])
            n += np.sum(np.cross(p - p.mean(axis=0), np.roll(p, -1, axis=0) - p.mean(axis=0)), axis=0)
        return n / np.linalg.norm(n)

    on_edge = {v for part, *_ in edges_dense for v in part}
    joints = {}
    for chain in chains(joint_edges, fixed):
        if chain[-1] in on_edge and chain[0] not in on_edge:
            chain = chain[::-1]
        f, g = mesh.edge_faces((chain[0], chain[1]))
        hub = chain[-1]  # the spine vertex or node (or, inside a ring, the other free edge)
        joints.setdefault((frozenset((block[f], block[g])), hub), []).append(chain)
    planes = []
    for (pair, hub), group in joints.items():
        across = xyz[group[-1][0]] - xyz[group[0][0]] if len(group) == 2 else xyz[hub] - xyz[group[0][0]]
        n = np.cross(across, normal_at(hub))
        n /= np.linalg.norm(n)
        planes.append((n, n @ xyz[hub], group))
    moved_on = {}
    for n, d, group in planes:
        for chain in group:
            if chain[0] in on_edge and chain[0] != chain[-1]:
                moved_on[chain[0]] = (n, d)
    for k, (part, curve, arc, at, keep) in enumerate(edges_dense):
        moves = {}
        for i, v in enumerate(part):
            if v in moved_on and 0 < i < len(part) - 1:
                n, d = moved_on[v]
                side = curve @ n - d
                cross = np.where(np.sign(side[:-1]) != np.sign(side[1:]))[0]
                if len(cross):
                    j = cross[np.argmin(np.abs(arc[cross] - at[i]))]
                    s_ = side[j] / (side[j] - side[j + 1])
                    moves[i] = arc[j] + s_ * (arc[j + 1] - arc[j])
        for v, q in zip(part, respread(curve, arc, at, keep, moves)):
            xyz[v] = q
    for n, d, group in planes:
        for chain in group:
            old = np.array([mesh.vertex_coordinates(v) for v in chain])
            t = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(old[:, :2], axis=0), axis=1))])
            t /= t[-1]
            old[:, 2] = np.interp(np.linspace(0, 1, len(chain)), t, old[:, 2])
            t = np.linspace(0, 1, len(chain))  # evenly along the joint
            a, b = xyz[chain[0]], xyz[chain[-1]]
            z = old[:, 2] + (a[2] - old[0, 2]) * (1 - t) + (b[2] - old[-1, 2]) * t
            if len(chain) >= 4:
                z = np.polyval(np.polyfit(t, z, 3, w=[1e6] + [1] * (len(chain) - 2) + [1e6]), t)
            flat = np.array([n[0], n[1], 0.0])
            for v, s_, h in zip(chain[1:-1], t[1:-1], z[1:-1]):
                p = np.array([*((1 - s_) * a[:2] + s_ * b[:2]), h])
                if abs(n @ flat) > 0.2:
                    p = p - flat * (n @ p - d) / (n @ flat)
                xyz[v] = p
            fixed.update(chain)
    mesh.attributes["joint_planes"] = {key: (n, d) for key, (n, d, _) in zip(joints, planes)}  # for deck()
    # inside: every free vertex the mean of its neighbours, until it settles
    inside = [v for v in mesh.vertices() if v not in fixed and v not in ground]
    for _ in range(200):
        for v in inside:
            xyz[v] = np.mean([xyz[w] for w in mesh.vertex_neighbors(v)], axis=0)
    moved = max(np.linalg.norm(xyz[v] - np.array(mesh.vertex_coordinates(v))) for v in mesh.vertices())
    for v in mesh.vertices():
        mesh.vertex_attributes(v, "xyz", xyz[v].tolist())
    return moved


# ----------------------------------------------------------------------------------------------------------------------
# BReps (laika_py): every block one closed NURBS solid, built from the same points as the meshes
# ----------------------------------------------------------------------------------------------------------------------
MM = 1000.0  # laika works in millimetres


def _greville_inverse(count):
    """The inverse of the collocation matrix of a clamped uniform cubic (or lower) B-spline with `count` control points
    at its Greville abscissae: control points = inverse @ points interpolates the points."""
    from scipy.interpolate import BSpline

    p = min(3, count - 1)
    knots = np.concatenate([[0.0] * (p + 1), np.arange(1, count - p), [float(count - p)] * (p + 1)])
    greville = np.array([knots[k + 1: k + p + 1].mean() for k in range(count)])
    greville[-1] = count - p - 1e-12
    matrix = BSpline.design_matrix(greville, knots, p).toarray()
    return np.linalg.inv(matrix), p


def _point(p):
    from laika_py import Point

    return Point(*(float(x) * MM for x in p))


def _uv(a, b, domain):
    from laika_py import NurbsCurve
    from laika_py import Point

    line = NurbsCurve()
    line.create_clamped_uniform(3, 2, [Point(a[0], a[1], 0.0), Point(b[0], b[1], 0.0)], 1.0)
    line.set_domain(*domain)
    return line


def _knots(count):
    """The full clamped uniform cubic knot vector for `count` control points (or of degree count - 1 when fewer than 4)."""
    p = min(3, count - 1)
    return np.concatenate([[0.0] * (p + 1), np.arange(1, count - p), [float(count - p)] * (p + 1)]), p


def _laika_curve(knots, cvs):
    """A laika NURBS curve from a full knot vector and its control points (metres)."""
    from laika_py import NurbsCurve

    cvs = np.asarray(cvs, dtype=float)
    p = len(knots) - len(cvs) - 1
    curve = NurbsCurve()
    curve.create_curve(3, False, p + 1, len(cvs))
    for i, k in enumerate(knots[1:-1]):
        curve.set_nurbsknot(i, float(k))
    for i, q in enumerate(cvs):
        curve.set_cv(i, _point(q))
    return curve


def _laika_surface(knots_u, knots_v, cvs):
    """A laika NURBS surface from full knot vectors and its control point grid (metres)."""
    from laika_py import NurbsSurface

    cvs = np.asarray(cvs, dtype=float)
    rows, cols = cvs.shape[:2]
    pu, pv = len(knots_u) - rows - 1, len(knots_v) - cols - 1
    surface = NurbsSurface()
    surface.create_raw(3, False, pu + 1, pv + 1, rows, cols)
    for i, k in enumerate(knots_u[1:-1]):
        surface.set_nurbsknot(0, i, float(k))
    for i, k in enumerate(knots_v[1:-1]):
        surface.set_nurbsknot(1, i, float(k))
    for i in range(rows):
        for j in range(cols):
            surface.set_cv(i, j, _point(cvs[i, j]))
    return surface


def _across(points):
    """Control points interpolating `points` with a clamped uniform cubic at its Greville abscissae, and its knots."""
    inverse, _ = _greville_inverse(len(points))
    knots, _ = _knots(len(points))
    return np.einsum("ik,k...->i...", inverse, np.asarray(points, dtype=float)), knots


def _across_spine(points):
    """Control points and knots across the two halves of a block (rows 0 .. last of control points along the spine):
    each half (free edge to spine, spine to free edge) a cubic with a knot at every row, meeting on the spine row. Inside the
    block the halves share the tangent of one spline through all rows there (C1, no crease); on the two joint columns
    each half keeps its own, because a block's joint at a node runs along two different spokes that meet at an angle
    on the spine, and one cubic across both would wave out of the joint plane."""
    from scipy.interpolate import CubicSpline
    from scipy.interpolate import make_interp_spline

    points = np.asarray(points, dtype=float)
    if len(points) <= 2 ** DENSITY + 1:  # one part only
        x = np.arange(len(points), dtype=float)
        own = CubicSpline(x, points, axis=0)
        part = make_interp_spline(x, points, k=3, bc_type=([(1, own(0.0, 1))], [(1, own(x[-1], 1))]), axis=0)
        return [(part.c, part.t)]
    m = (len(points) - 1) // 2
    whole = CubicSpline(np.arange(len(points), dtype=float), points, axis=0)
    shared = whole(float(m), 1)
    x = np.arange(m + 1, dtype=float)
    halves = []
    for half, at in ((points[: m + 1], m), (points[m:], 0)):
        own = CubicSpline(x, half, axis=0)
        tangent = shared.copy()
        tangent[0], tangent[-1] = own(float(at), 1)[0], own(float(at), 1)[-1]
        start, end = (own(0.0, 1), tangent) if at else (tangent, own(float(m), 1))
        halves.append(make_interp_spline(x, half, k=3, bc_type=([(1, start)], [(1, end)]), axis=0))
    return [(half.c, half.t) for half in halves]


def piece(spline, a, b):
    """The span [a, b] of a cubic spline with a knot at every integer (a scipy CubicSpline) as a clamped B-spline over
    [0, |b - a|]: the same curve, so two pieces of one spline meet exactly and smoothly. Reversed when b < a."""
    from scipy.interpolate import make_interp_spline

    lo, hi = min(a, b), max(a, b)
    x = np.arange(lo, hi + 1, dtype=float)
    part = make_interp_spline(x, spline(x), k=3, bc_type=([(1, spline(lo, 1))], [(1, spline(hi, 1))]))
    knots, cvs = part.t - lo, part.c
    if b < a:
        knots, cvs = (hi - lo) - knots[::-1], cvs[::-1]
    return knots, cvs


def row_curve(points, start=None, end=None):
    """A row of a deck block's grid as a cubic spline with a knot at every point (as `piece`), its end tangents given
    (from the free edge it lies on) or its own (not-a-knot)."""
    from scipy.interpolate import CubicSpline
    from scipy.interpolate import make_interp_spline

    points = np.asarray(points, dtype=float)
    x = np.arange(len(points), dtype=float)
    own = CubicSpline(x, points)
    start = own(0, 1) if start is None else start
    end = own(x[-1], 1) if end is None else end
    part = make_interp_spline(x, points, k=3, bc_type=([(1, start)], [(1, end)]))
    return part.t, part.c


class _Solid:
    """A laika BRep assembled from four-sided faces on their full uv rectangles, edges shared by key."""

    def __init__(self, name):
        from laika_py import BRep

        self.brep = BRep()
        self.brep.name = name
        self.vertices, self.edges, self.faces = {}, {}, []

    def vertex(self, key, p):
        if key not in self.vertices:
            self.vertices[key] = self.brep.add_vertex(_point(p))
        return self.vertices[key]

    def edge(self, key, start, end, curve):
        """An edge from vertex `start` to `end` (keys) along `curve`, a laika curve running that way."""
        if key not in self.edges:
            self.edges[key] = (self.brep.add_edge(self.brep.add_curve_3d(curve), self.vertices[start], self.vertices[end]), start)
        return self.edges[key]

    def face(self, surface, sides, outward, probe=(0.5, 0.5)):
        """A face on the whole uv rectangle of `surface`; `sides` are four (edge key, vertex key it is entered from) in
        the order v = v0, u = u1, v = v1, u = u0 (counter-clockwise in uv). Oriented so that its normal at `probe`
        (fractions of the domain) points along `outward`."""
        from laika_py.brep import BRepOrientation
        from laika_py.brep import BRepRef

        b = self.brep
        si = b.add_surface(surface)
        (u0, u1), (v0, v1) = surface.domain(0), surface.domain(1)
        corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
        refs = []
        for k, (key, start) in enumerate(sides):
            ei, first = self.edges[key]
            forward = first == start
            a, c = corners[k], corners[(k + 1) % 4]
            domain = b.m_curves_3d[b.m_edges[ei].curve_3d_index].domain()
            b.add_pcurve(ei, si, b.add_curve_2d(_uv(a, c, domain) if forward else _uv(c, a, domain)))
            refs.append(BRepRef(ei, BRepOrientation.Forward if forward else BRepOrientation.Reversed))
        fi = b.add_face(si, [BRepRef(b.add_wire(refs), BRepOrientation.Forward)])
        normal = surface.normal_at(u0 + probe[0] * (u1 - u0), v0 + probe[1] * (v1 - v0))
        self.faces.append(BRepRef(fi, BRepOrientation.Forward if np.dot([normal[0], normal[1], normal[2]], outward) > 0 else BRepOrientation.Reversed))

    def polygon_face(self, keys, points, outward):
        """A planar face on the polygon `points`, bounded by the edges `keys` ((edge key, vertex key entered from)) in
        the polygon's order, oriented along `outward`."""
        from laika_py import Vector
        from laika_py.brep import BRepOrientation
        from laika_py.brep import BRepRef
        from laika_py.brep import _planar_patch_through
        from laika_py.brep import _project_to_patch

        b = self.brep
        points = np.asarray(points, dtype=float)
        centre = points.mean(axis=0)
        normal = np.sum(np.cross(points - centre, np.roll(points, -1, axis=0) - centre), axis=0)  # Newell: the polygon
        normal /= np.linalg.norm(normal)  # runs counter-clockwise around it
        xa = points[1] - points[0]
        xa = xa - (xa @ normal) * normal
        xa /= np.linalg.norm(xa)
        ya = np.cross(normal, xa)
        patch = _planar_patch_through([_point(p) for p in points], _point(centre), Vector(*xa), Vector(*ya))
        si = b.add_surface(patch)
        refs = []
        for key, start in keys:
            ei, first = self.edges[key]
            b.add_pcurve(ei, si, b.add_curve_2d(_project_to_patch(b.m_curves_3d[b.m_edges[ei].curve_3d_index], patch)))
            refs.append(BRepRef(ei, BRepOrientation.Forward if first == start else BRepOrientation.Reversed))
        fi = b.add_face(si, [BRepRef(b.add_wire(refs), BRepOrientation.Forward)])
        self.faces.append(BRepRef(fi, BRepOrientation.Forward if normal @ outward > 0 else BRepOrientation.Reversed))

    def solid(self):
        from laika_py.brep import BRepOrientation
        from laika_py.brep import BRepRef

        shell = self.brep.add_shell(self.faces)
        self.brep.add_solid([BRepRef(shell, BRepOrientation.Forward)])
        return self.brep


def _box(name, top, bottom, knots_v, grid_top, grid_bottom):
    """A deck block as a solid from its top and bottom surfaces, each given as one or two parts ((control grid, knots
    across), from the free edge to the spine and from the spine to the other free edge; `knots_v` along the spine):
    the top and bottom faces of every part, the two free sides, and the two joints (or foot) of one face per part,
    ruled between their top and bottom curves (the parts of a joint lie in one plane). The parts meet smoothly on the
    spine. A block of one part (inside a ring of the graph, where the skeleton has no quads) ends free on its spine."""
    s = _Solid(name)
    G, H = np.asarray(grid_top), np.asarray(grid_bottom)  # the points, for the outward directions
    n, j = len(top), len(G[0]) // 2
    size = (len(G) - 1) // n  # rows of the grid per part
    for layer, parts in (("t", top), ("b", bottom)):
        for h, (P, ku) in enumerate(parts):
            for r, i in ((h, 0), (h + 1, -1)):
                s.vertex((layer, r, 0), P[i, 0])
                s.vertex((layer, r, 1), P[i, -1])
            s.edge((layer, "c0", h), (layer, h, 0), (layer, h + 1, 0), _laika_curve(ku, P[:, 0]))
            s.edge((layer, "cL", h), (layer, h, 1), (layer, h + 1, 1), _laika_curve(ku, P[:, -1]))
            for r, i in ((h, 0), (h + 1, -1)):
                s.edge((layer, "row", r), (layer, r, 0), (layer, r, 1), _laika_curve(knots_v, P[i, :]))
    for r in range(n + 1):
        for c in (0, 1):
            s.edge(("v", r, c), ("t", r, c), ("b", r, c), _laika_curve([0, 0, 1, 1], [s_top for s_top in (top[min(r, n - 1)][0][0 if r < n else -1, 0 if c == 0 else -1], bottom[min(r, n - 1)][0][0 if r < n else -1, 0 if c == 0 else -1])]))
    for h, ((PT, ku), (PB, _)) in enumerate(zip(top, bottom)):
        i = h * size + size // 2
        up = G[i, j] - H[i, j]
        for layer, P, outward in (("t", PT, up), ("b", PB, -up)):
            s.face(_laika_surface(ku, knots_v, P), [((layer, "c0", h), (layer, h, 0)), ((layer, "row", h + 1), (layer, h + 1, 0)), ((layer, "cL", h), (layer, h + 1, 1)), ((layer, "row", h), (layer, h, 1))], outward)
        for c, key, top_cvs, bottom_cvs, outward in ((0, "c0", PT[:, 0], PB[:, 0], G[i, 0] - G[i, 1]), (1, "cL", PT[:, -1], PB[:, -1], G[i, -1] - G[i, -2])):
            s.face(_laika_surface(ku, [0, 0, 1, 1], np.stack([top_cvs, bottom_cvs], axis=1)), [(("t", key, h), ("t", h, c)), (("v", h + 1, c), ("t", h + 1, c)), (("b", key, h), ("b", h + 1, c)), (("v", h, c), ("b", h, c))], outward)
    for r, i, k, outward in ((0, 0, 0, G[0, j] - G[1, j]), (n, -1, -1, G[-1, j] - G[-2, j])):
        PT, PB = top[k][0], bottom[k][0]
        s.face(_laika_surface(knots_v, [0, 0, 1, 1], np.stack([PT[i, :], PB[i, :]], axis=1)), [(("t", "row", r), ("t", r, 0)), (("v", r, 1), ("t", r, 1)), (("b", "row", r), ("b", r, 1)), (("v", r, 0), ("b", r, 0))], outward)
    return s.solid()


def deck_brep(name, rows, top, bottom, edges):
    """One deck block as a closed NURBS solid of six faces: the top and the bottom one surface each through the block's
    grid (cubic along the spine with a knot at every grid point, cubic across), two free sides and two joint (or foot)
    faces, each ruled between its top and bottom curve. A free side's curves are pieces of the free edge's own spline
    (`edges`: vertex -> (top spline, bottom spline, index along the free edge)), the same curves as the balustrade's
    inner corners, so deck and rail touch exactly; a joint face is planar because both its curves lie in the joint
    plane, and both blocks of a joint build the same curve from the same points."""
    grids = {}
    for layer, side in (("t", top), ("b", bottom)):
        curves = []
        for r, row in enumerate(rows):
            points = [side[v] for v in row]
            if row[0] in edges and row[-1] in edges and r in (0, len(rows) - 1):
                splines, first, last = edges[row[0]], edges[row[0]][2], edges[row[-1]][2]
                spline = splines[0 if layer == "t" else 1]
                if abs(last - first) != len(row) - 1:  # a closed free edge passing its start
                    period = spline.x[-1] - spline.x[0]
                    last = last + period if last < first else last - period
                knots, cvs = piece(spline, first, last)
            else:
                knots, cvs = row_curve(points)
            curves.append(cvs)
        grids[layer] = _across_spine(np.array(curves))
    return _box(f"deck {name}", grids["t"], grids["b"], knots, [[top[v] for v in row] for row in rows], [[bottom[v] for v in row] for row in rows])


def rail_brep(name, splines, a, b):
    """One balustrade block, from section `a` to section `b` of its arch, as a closed NURBS solid: on every edge of the
    profile one face, a piece of the arch's spline through every section along the rail (smooth
    across the block joints too) and straight across between the corners (the viewer draws the sharp ones as edges,
    the others stay smooth); the two end sections are its planar joint faces. `splines` holds one spline per corner."""
    count = len(splines)
    pieces = [piece(spline, a, b) for spline in splines]
    knots = pieces[0][0]
    C = np.stack([cvs for _, cvs in pieces], axis=1)  # along x corners x 3
    first, last = np.array([s(a) for s in splines]), np.array([s(b) for s in splines])
    middle = np.array([s(0.5 * (a + b)) for s in splines])
    turn = np.sum(np.cross(middle - middle.mean(axis=0), np.roll(middle, -1, axis=0) - middle.mean(axis=0)), axis=0)
    s = _Solid(f"rail {name}")
    for end, ring in (("a", first), ("b", last)):
        for k in range(count):
            s.vertex((end, k), ring[k])
    for k in range(count):
        s.edge(("along", k), ("a", k), ("b", k), _laika_curve(knots, C[:, k]))
    strips = [(k, (k + 1) % count) for k in range(count)]  # one face per profile edge (a face across several edges
    # of the profile, straight between them, does not tessellate in the laika viewer)
    span = {a_: [k % count for k in range(a_, (b_ if b_ > a_ else b_ + count) + 1)] for a_, b_ in strips}
    for end, ring in (("a", first), ("b", last)):
        for a_, b_ in strips:
            s.edge(("across", end, a_), (end, a_), (end, b_), _laika_curve(np.concatenate([[0.0], np.arange(len(span[a_])), [len(span[a_]) - 1.0]]), ring[span[a_]]))
    for a_, b_ in strips:
        grid = C[:, span[a_]]
        k0, k1 = span[a_][0], span[a_][1]  # outward: square to the strip's first edge in the section, away from the ring
        outward = np.cross(middle[k1] - middle[k0], turn)
        probe = (0.5, 0.5 / (len(span[a_]) - 1))
        s.face(_laika_surface(knots, np.concatenate([[0.0], np.arange(grid.shape[1]), [grid.shape[1] - 1.0]]), grid), [(("along", a_), ("a", a_)), (("across", "b", a_), ("b", a_)), (("along", b_), ("b", b_)), (("across", "a", a_), ("a", b_))], outward, probe)
    for end, ring, outward in (("a", first, -np.mean([s_(a, 1) for s_ in splines], axis=0)), ("b", last, np.mean([s_(b, 1) for s_ in splines], axis=0))):
        s.polygon_face([(("across", end, a_), (end, a_)) for a_, _ in strips], ring, outward)
    return s.solid()


class _Along:
    """A handrail line as a function of the section index: the point where section x meets the line (its arc length
    sigma, smooth and monotone between the sections), with its derivative, like a scipy spline (s(x), s(x, 1))."""

    def __init__(self, line, x, sigma):
        from scipy.interpolate import PchipInterpolator

        self.line, self.sigma = line, PchipInterpolator(x, sigma)
        self.x = x

    def __call__(self, x, nu=0):
        s = self.sigma(x)
        return self.line(s) if nu == 0 else self.line(s, 1) * np.asarray(self.sigma(x, 1))[..., None]


def arch_splines(sections, closed, guide=None):
    """One curve per profile corner along a balustrade arch, as a function of the section index: the two inner corners
    (the deck's edge) a cubic spline through the sections, a knot at every section (periodic around an opening); the
    others the handrail's own continuous lines (`guide`), met by the sections where they cut them."""
    from scipy.interpolate import CubicSpline

    R = np.asarray(sections, dtype=float)
    n = len(R)
    if closed:
        R = np.concatenate([R, R[:1]])
    x = np.arange(len(R), dtype=float)
    result = [CubicSpline(x, R[:, k], bc_type="periodic" if closed else "not-a-knot") for k in range(R.shape[1])]
    if guide:
        for c, line in guide["lines"].items():
            sig = guide["sigma"][c]
            if closed:  # three turns, so that a rail across the start of the loop finds its line
                L = guide["length"]
                xs = np.arange(-n, 2 * n + 1, dtype=float)
                sg = np.concatenate([sig - L, sig, sig + L, [sig[0] + 2 * L]])
            else:
                xs, sg = np.arange(n, dtype=float), sig
            result[c] = _Along(line, xs, sg)
    return result


def breps(parts):
    """Every block of a bridge as a laika BRep: the deck blocks, then the balustrade blocks."""
    edges = {}
    for arch in parts["arches"]:
        for i, v in enumerate(arch["path"]):
            edges[v] = (arch["splines"][0], arch["splines"][1], i)
    result = [deck_brep(name, rows, parts["top"], parts["bottom"], edges) for name, rows in parts["rows"].items()]
    for k, arch in enumerate(parts["arches"]):
        for r, rail in enumerate(arch["rails"]):
            result.append(rail_brep(f"{k}.{r}", arch["splines"], *rail.attributes["span"]))
    return result


def bridge(lines, half=HALF, length=SEGMENT, rise=RISE, ladder=((0.0, STIFF),), widest=None, foot=FOOT, walk=WALK):
    """The whole chain for one spine graph: guide mesh, thrust network, deck blocks, balustrade arches. `widest`, if
    given, scales the bridge down evenly until its widest foot is that wide, in metres (the rule of the topology slide).
    Returns a dict of everything a check or a view needs."""
    skeleton, block, spine, feet, parent, coarse = guide_mesh(lines, half, length, foot)
    rail = CONCRETE * section_area(RAIL[0] + 0.5 * RAIL[1])  # the balustrades' weight, about 4 kN/m
    edge = walkway(lines, feet, foot, walk) if walk else None
    form, force, scale = thrust(skeleton, lines, feet, half, rise, ladder, rail, edge)
    mesh, ground = middle_surface(skeleton.pattern, form, edge=edge)
    factor = 1.0
    if widest:  # the width of every foot: the spread of the ground vertices nearest to its leaf
        by_foot = {}
        for v in ground:
            xy = np.array(mesh.vertex_coordinates(v)[:2])
            by_foot.setdefault(min(range(len(feet)), key=lambda k: np.linalg.norm(feet[k][0] - xy)), []).append(xy)
        width = max(max(np.linalg.norm(a - b) for a in run for b in run) for run in by_foot.values())
        factor = min(1.0, widest / width)
        mesh, ground = middle_surface(skeleton.pattern, form, factor, edge)
    straighten(mesh, block, spine)
    quads = grids(mesh, coarse, parent)
    block_of = {}
    for f, c in parent.items():
        block_of[c] = block[f]
    moved = smooth(mesh, block, parent, ground, quads)
    crown = max(mesh.vertex_coordinates(v)[2] for v in mesh.vertices())
    blocks, top, bottom, planes, checks = deck(mesh, block, spine, ground, crown)
    checks["smoothed"] = moved
    bow = 0.0  # how far a joint bows in plan from the straight line between its ends (a steep, dished leg bends it)
    for _, chain, _, _, hinge in planes:
        k = chain.index(hinge) if hinge in chain else 0
        for part in (chain[: k + 1], chain[k:]):  # each half, free edge to spine
            if len(part) < 3:
                continue
            p = np.array([mesh.vertex_coordinates(v)[:2] for v in part])
            line = p[-1] - p[0]
            u = line / np.linalg.norm(line)
            bow = max(bow, np.abs(u[0] * (p[:, 1] - p[0, 1]) - u[1] * (p[:, 0] - p[0, 0])).max())
    checks["bow"] = bow
    rows = block_grids(quads, block_of)
    ends = {}  # every foot ends on a plane through its straight line on the ground, square to the leg (inferred: the as-built
    # feet stand on flat steel plates; petras 2026-12-10: foot ends straight): deck and rail end flush on it
    for name, grid in rows.items():
        for column, inner in ((0, 1), (-1, -2)):
            line = [row[column] for row in grid]
            if not all(v in ground for v in line):
                continue
            a, b = np.array(mesh.vertex_coordinates(line[0])), np.array(mesh.vertex_coordinates(line[-1]))
            d = np.mean([np.array(mesh.vertex_coordinates(row[column])) - np.array(mesh.vertex_coordinates(row[inner])) for row in grid], axis=0)
            line_ = (b - a) / np.linalg.norm(b - a)
            n = d - (d @ line_) * line_  # square to the leg, through the straight ground line (tilted with the leg)
            n /= np.linalg.norm(n)
            for v in line:
                for side in (top, bottom):
                    side[v] = side[v] - ((side[v] - a) @ n) / (d @ n) * d
                ends[v] = n
    arches = []
    for chain in free_edges(mesh, ground):
        rails, sections, cuts, turns, height, guide = balustrades(mesh, block, chain, top, bottom, ends)
        closed = chain[0] == chain[-1]
        arches.append({"chain": chain, "path": chain[:-1] if closed else chain, "rails": rails, "sections": sections, "cuts": cuts, "turns": turns, "height": height, "splines": arch_splines(sections, closed, guide)})
    return {
        "lines": lines, "skeleton": skeleton, "form": form, "force": force, "scale": scale, "factor": factor,
        "mesh": mesh, "ground": ground, "block": block, "spine": spine, "deck": blocks, "planes": planes,
        "top": top, "bottom": bottom, "arches": arches, "checks": checks, "rows": rows,
    }


def show(solids, name):
    """The solids in the laika viewer: saved as a laika session (millimetres) in the temp folder and opened with
    `laika-viewer` (on the PATH, or LAIKA_VIEWER); switch its display to arctic (view.display_mode style=arctic)."""
    import shutil
    import subprocess
    import tempfile

    from laika_py import Session

    session = Session(name)
    for solid in solids:
        session.add_brep(solid)
    path = os.path.join(tempfile.gettempdir(), name.replace(" ", "_") + ".pb")
    session.pb_dump(path)
    viewer = os.environ.get("LAIKA_VIEWER") or shutil.which("laika-viewer")
    if viewer:
        subprocess.Popen([viewer, path])
    else:
        print(f"   saved {path}: open it in the laika viewer (github.com/petrasvestartas/laika)")


def report(name, parts):
    """The checks of one bridge, printed."""
    c = parts["checks"]
    rails = sum(len(a["rails"]) for a in parts["arches"])
    turn = max((max(a["turns"]) for a in parts["arches"] if a["turns"]), default=0.0)
    seam = max(np.abs(np.array(a["sections"][i][:2]) - np.array([parts["top"][a["chain"][i]], parts["bottom"][a["chain"][i]]])).max() for a in parts["arches"] for i in range(len(a["sections"])))
    print(f"{name}: {len(parts['deck'])} deck blocks + {rails} balustrade blocks = {len(parts['deck']) + rails} on {len(parts['arches'])} arches")
    print(f"   joints {c['joints']} in {c['halves']} plane halves: off their plane {1000 * c['before']:.0f} mm before, {1000 * c['after']:.2f} mm after; left/right kink {np.median(c['kinks']) if c['kinks'] else 0:.1f} deg median, {max(c['kinks'], default=0):.1f} max")
    print(f"   joints bow at most {100 * c['bow']:.0f} cm in plan; rail turns at most {turn:.1f} deg between sections; rail on deck edge to {1000 * seam:.2f} mm; rail height {min(a['height'].min() for a in parts['arches']):.2f}-{max(a['height'].max() for a in parts['arches']):.2f} m")


# 1. the spine graph of Striatus: three branch nodes and five feet, read off the plan as built (as step 3)
a, b, c = [-5.81, -20.98, 0], [0.82, -18.95, 0], [1.31, -15.75, 0]
feet = [[-8.83, -18.89, 0], [-7.14, -24.42, 0], [4.02, -20.99, 0], [3.66, -14.81, 0], [-0.65, -14.15, 0]]
lines = [Line(a, b), Line(b, c), Line(a, feet[0]), Line(a, feet[1]), Line(b, feet[2]), Line(c, feet[3]), Line(c, feet[4])]

if globals().get("RUN_STRIATUS", True):
    striatus = bridge(lines)
    report("7. Striatus rebuilt", striatus)

    # compared with the model as built: the deck's middle surface (its feet moved to z = 0)
    from scipy.interpolate import LinearNDInterpolator

    data = json.load(open(os.path.join(DATA, "striatus_form_diagram.json")))
    built = np.array(data["vertices"])
    built[:, 2] -= built[data["supports"], 2].mean()
    height = LinearNDInterpolator(built[:, :2], built[:, 2])
    xyz = np.array([striatus["mesh"].vertex_coordinates(v) for v in striatus["mesh"].vertices()])
    dz = xyz[:, 2] - height(xyz[:, :2])
    print(f"   deck {np.sqrt(np.nanmean(dz ** 2)):.2f} m RMS in height from the deck as built where they overlap in plan; crown {xyz[:, 2].max():.2f} m, as built {built[:, 2].max():.2f} m")
    print("   as built: 16 deck + 37 balustrade = 53 blocks (Bhooshan et al. 2022)")

    solids = breps(striatus)
    volume = [solid.volume() / MM ** 3 for solid in solids]
    print(f"   {len(solids)} NURBS solids, {sum(solid.is_valid() and solid.is_solid() for solid in solids)} valid and closed; deck {sum(volume[:16]):.2f} m3, balustrades {sum(volume[16:]):.2f} m3")
    if SHOW:
        show(solids, "Striatus rebuilt")
