"""Step 7 of the Striatus bridge: the bridge reconstructed from its spine graph, block by block, from the evidence.

Steps 3 to 5 grew a bridge from a spine graph, but several of their rules were guesses that the as-built model and the
paper contradict. This script rebuilds the whole chain with one rule per step, each traced to a source
(B = Bhooshan et al. 2022, Architecture, Structures and Construction 2; 3dm = Striatus_Blocks.3dm as built, measured
through data/templates/striatus/striatus_form_diagram.json, which is derived from it):

1. Guide mesh. The spine graph of Striatus (three branch nodes, five feet, read off the plan as built) is cut into
   segments of about SEGMENT; compas_skeleton builds two coarse quads per segment, one either side of the spine
   (B Fig. 9b), and subdivides them twice, so every block has four spine edges (B Fig. 10b, stride 4).
2. Global form. compas_tna: supports on the end edges of the feet, free edges relaxed as cables, horizontal
   equilibrium with the dual force diagram, vertical equilibrium for the rise as built. Loads: the deck's own weight
   and the weight of the balustrade arches hanging on the free edges (they lean on the deck, Dell'Endice et al. 2023).
3. Deck blocks. A block is the faces of one segment's two coarse quads (B Figs. 7c, 10b): a pentagon at a node,
   three in a Y (B Fig. 7a). Thickened along the vertex normals (B Fig. 11b) by a depth that falls from 0.25 m at the
   feet to 0.115 m at the crown (3dm, 1.2 cm RMS). Every joint is split at the spine into a left and a right half,
   each one plane (B Fig. 7d: P_sl, P_sr, P_el, P_er), fitted through the normal at the spine, so the halves of a
   joint meet on the spine and the three spokes of a node meet on the node's normal; every joint vertex is moved onto
   its plane (the planarisation of B Figs. 13-14). Both blocks of a joint share the same points: no gap is modelled
   (the as-built model has none; the neoprene pads of B are not in it).
4. Balustrades. Every free edge, from foot to foot or around an opening, carries a balustrade arch. A section at every
   vertex of the edge (as the as-built sections, one per mesh edge), its plane square to the edge, its up axis plumb
   (3dm: 4 deg from the tangent, 4 deg from plumb, medians over 133 sections). The section is the 14-corner profile
   as built, every corner linear in the height H of the rail above the deck (3dm: 2-7 cm RMS), H rising from 0.71 m at
   the feet to 1.14 m at the top of each arch (3dm: H = 0.706 + 0.431 zeta, zeta the height along the edge from 0 to 1,
   4 cm RMS). Its two inner corners are the top and bottom edge of the deck, so the balustrade's inner face is the
   deck block's side face (3dm: same points). The arches are cut at the middle of every deck block they stand on,
   staggered by half a block against the deck joints (B Fig. 10c: stride offset by two; 3dm: 37 balustrade blocks,
   their joints 0.35-0.83 m from the deck joints). Every cut is one section plane, shared by both blocks.

It prints the checks: block counts against 16 + 37 = 53 as built, the largest distance of a joint point from its plane
before and after planarisation, the kink between the left and right halves of the joints, matching interfaces, the
turn of the rail between sections, and the distance of the rebuilt deck from the deck as built.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 07_reconstruction.py
"""
import json
import os

import numpy as np
from compas.colors import Color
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
    block = {}
    for face, parent in zip(sorted(pattern.faces()), parents):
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
    return skeleton, block, spine, feet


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


def thrust(skeleton, lines, feet, half, rise, ladder=((0.0, STIFF),), rail=None):
    """compas_tna on the pattern: supports on the end edges of the feet, free edges relaxed, horizontal equilibrium
    with the dual force diagram (the form allowed to move a little), vertical equilibrium for `rise`. `ladder` is a
    list of (pull, stiff) tried in turn until horizontal equilibrium holds within 5 degrees. `rail` is the weight of the
    balustrades per metre of free edge, in kN/m. Returns form, force, scale."""
    pattern = skeleton.pattern
    ends = [tuple(np.round(p[:2], 6)) for line in lines for p in (line.start, line.end)]
    nodes = [np.array(p) for p in set(ends) if ends.count(p) >= 3]
    for pull, stiff in ladder:
        form = FormDiagram.from_mesh(pattern)
        for vertex in form.vertices():
            form.vertex_attribute(vertex, "t", 0.16)  # documented (01): the deck's mean equivalent solid thickness
        for vertex in form.vertices_on_boundary():
            xy = np.array(form.vertex_coordinates(vertex)[:2])
            if any(abs((xy - foot) @ d) < 0.05 and np.linalg.norm(xy - foot) < half + 0.15 for foot, d in feet):
                form.vertex_attribute(vertex, "is_support", True)  # on the end edge of a leg, square to it
        form.update_boundaries()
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


def middle_surface(pattern, form, scale=1.0):
    """The deck's middle surface: the pattern with the coordinates of the thrust network. The two corners of every foot,
    which compas_tna leaves out of the form diagram, go on the ground where the line of the foot meets the side edge of
    the leg run on straight, so the free edge reaches the ground without a kink (inferred). The whole is scaled by
    `scale`. Returns the mesh and its vertices on the ground."""
    mesh = pattern.copy()
    ground = set()
    for v in mesh.vertices():
        if form.has_vertex(v):
            mesh.vertex_attributes(v, "xyz", form.vertex_coordinates(v))
            if form.vertex_attribute(v, "is_support"):
                ground.add(v)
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
    # every half one plane: through the normal at its spine end if it has one, else the best fit
    planes, before, kinks = [], 0.0, []
    for pair, chain in halves:
        cloud = np.array([top[v] for v in chain] + [bottom[v] for v in chain])
        hinge = next((v for v in (chain[0], chain[-1]) if v in spine), None)
        if hinge is not None:
            n, d = onto_plane(cloud, 0.5 * (top[hinge] + bottom[hinge]), top[hinge] - bottom[hinge])
        else:
            centre = cloud.mean(axis=0)
            n = np.linalg.svd(cloud - centre)[2][-1]
            d = n @ centre
        before = max(before, np.abs(cloud @ n - d).max())
        planes.append((pair, chain, n, d, hinge))
    # the joint points onto their planes: a point on one plane moves onto it, a point on the spine stays (it lies on
    # all its planes by construction)
    on = {}
    for pair, chain, n, d, hinge in planes:
        for v in chain:
            if v != hinge:
                on.setdefault(v, []).append((n, d))
    for v, around in on.items():
        if v in spine:
            continue
        m = np.array([n for n, _ in around])
        d = np.array([d for _, d in around])
        for side in (top, bottom):
            x = side[v]
            side[v] = x - m.T @ np.linalg.solve(m @ m.T + 1e-12 * np.eye(len(around)), m @ x - d)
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


def balustrades(mesh, block, chain, top, bottom):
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
    sections, turns, previous = [], [], None
    for i, v in enumerate(path):
        a, b = (i - 1) % n if closed else max(i - 1, 0), (i + 1) % n if closed else min(i + 1, n - 1)
        t = p[b] - p[a]
        e = top[v] - bottom[v]
        e /= np.linalg.norm(e)
        t = t - (t @ e) * e  # square to the edge, through the deck's edge line at this vertex
        t /= np.linalg.norm(t)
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
        last = (len(rings) - 1) * count  # its outline: the two end sections and the sharp corners along it
        rail.attributes["outline"] = [(r + k, r + (k + 1) % count) for r in (0, last) for k in range(count)]
        rail.attributes["outline"] += [(r * count + k, (r + 1) * count + k) for k in SHARP for r in range(len(rings) - 1)]
        rails.append(rail)
    return rails, sections, cuts, turns, height


def bridge(lines, half=HALF, length=SEGMENT, rise=RISE, ladder=((0.0, STIFF),), widest=None, foot=FOOT):
    """The whole chain for one spine graph: guide mesh, thrust network, deck blocks, balustrade arches. `widest`, if
    given, scales the bridge down evenly until its widest foot is that wide, in metres (the rule of the topology slide).
    Returns a dict of everything a check or a view needs."""
    skeleton, block, spine, feet = guide_mesh(lines, half, length, foot)
    rail = CONCRETE * section_area(RAIL[0] + 0.5 * RAIL[1])  # the balustrades' weight, about 4 kN/m
    form, force, scale = thrust(skeleton, lines, feet, half, rise, ladder, rail)
    mesh, ground = middle_surface(skeleton.pattern, form)
    factor = 1.0
    if widest:  # the width of every foot: the spread of the ground vertices nearest to its leaf
        by_foot = {}
        for v in ground:
            xy = np.array(mesh.vertex_coordinates(v)[:2])
            by_foot.setdefault(min(range(len(feet)), key=lambda k: np.linalg.norm(feet[k][0] - xy)), []).append(xy)
        width = max(max(np.linalg.norm(a - b) for a in run for b in run) for run in by_foot.values())
        factor = min(1.0, widest / width)
        mesh, ground = middle_surface(skeleton.pattern, form, factor)
    straighten(mesh, block, spine)
    crown = max(mesh.vertex_coordinates(v)[2] for v in mesh.vertices())
    blocks, top, bottom, planes, checks = deck(mesh, block, spine, ground, crown)
    arches = []
    for chain in free_edges(mesh, ground):
        rails, sections, cuts, turns, height = balustrades(mesh, block, chain, top, bottom)
        arches.append({"chain": chain, "rails": rails, "sections": sections, "cuts": cuts, "turns": turns, "height": height})
    return {
        "lines": lines, "skeleton": skeleton, "form": form, "force": force, "scale": scale, "factor": factor,
        "mesh": mesh, "ground": ground, "block": block, "spine": spine, "deck": blocks, "planes": planes,
        "top": top, "bottom": bottom, "arches": arches, "checks": checks,
    }


def report(name, parts):
    """The checks of one bridge, printed."""
    c = parts["checks"]
    rails = sum(len(a["rails"]) for a in parts["arches"])
    turn = max((max(a["turns"]) for a in parts["arches"] if a["turns"]), default=0.0)
    seam = max(np.abs(np.array(a["sections"][i][:2]) - np.array([parts["top"][a["chain"][i]], parts["bottom"][a["chain"][i]]])).max() for a in parts["arches"] for i in range(len(a["sections"])))
    print(f"{name}: {len(parts['deck'])} deck blocks + {rails} balustrade blocks = {len(parts['deck']) + rails} on {len(parts['arches'])} arches")
    print(f"   joints {c['joints']} in {c['halves']} plane halves: off their plane {1000 * c['before']:.0f} mm before, {1000 * c['after']:.2f} mm after; left/right kink {np.median(c['kinks']) if c['kinks'] else 0:.1f} deg median, {max(c['kinks'], default=0):.1f} max")
    print(f"   rail turns at most {turn:.1f} deg between sections; rail on deck edge to {1000 * seam:.2f} mm; rail height {min(a['height'].min() for a in parts['arches']):.2f}-{max(a['height'].max() for a in parts['arches']):.2f} m")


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

    if SHOW:
        from compas_viewer import Viewer

        viewer = Viewer()
        viewer.config.renderer.show_grid = False
        group = viewer.scene.add_group(name="Striatus rebuilt")

        blocks = [(mesh, 70) for mesh in striatus["deck"].values()] + [(mesh, 45) for arch in striatus["arches"] for mesh in arch["rails"]]
        for mesh, shade in blocks:  # grey blocks, darker balustrades, each outlined, no lines inside a block
            group.add(mesh, facecolor=Color.grey().lightened(shade), show_lines=False)
            for u, v in mesh.attributes["outline"]:
                group.add(Line(mesh.vertex_coordinates(u), mesh.vertex_coordinates(v)), linecolor=Color.grey().darkened(50), linewidth=1)
        box = striatus["mesh"].aabb()
        middle = [box.xmin + box.xsize / 2, box.ymin + box.ysize / 2, 1.0]
        viewer.renderer.camera.target = middle
        viewer.renderer.camera.position = [middle[0] - 6, middle[1] - 16, 11]
        viewer.show()
