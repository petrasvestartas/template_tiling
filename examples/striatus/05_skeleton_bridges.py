"""Step 5 of the Striatus bridge: the bridges of step 4 cut into deck and balustrade blocks, as Striatus.

The uneven tree of step 4 becomes a bridge in the way Striatus was materialised (Bhooshan et al. 2022, Fig. 10):

1. Deck blocks are the subdivision zones of the skeleton (Fig. 7b, Fig. 8b). Every bridge is first scaled down evenly
   until its widest foot is 3 m across. compas_skeleton cuts every line into segments about one walkway wide (2.6 m) and
   builds two coarse quads per segment, one on either side of its spine; the pattern subdivides them. Every block is one zone:
   the faces of the pattern that come from the two coarse quads of one segment, so a block spans the walkway and is
   about as long as it is wide, its joints are the edges of the coarse mesh, and the three blocks around a node of
   three lines are pentagons meeting in a Y at the node, as on Striatus. Every joint is made
   straight in the plan between the two corners where it ends, the faces inside the block evened out after it, and
   the blocks are thickened by 0.17 m along the normals, every joint one plane shared by its two blocks (Fig. 16), so
   the blocks meet on flat faces and can be assembled.
2. Balustrades: a wall on every free edge, from foot to foot or around an opening, standing on the edge of the deck,
   wide at the foot and leaning in at the top, as the balustrade arches of Striatus, which lean towards each other and
   are held by the deck (Fig. 5). Their section is the hollow printed profile of Striatus traced from the print paths
   (Bhooshan et al. 2022, Fig. 14f): 1.22 m high, narrow at the top and leaning in, flaring out to a foot 0.6 m wide,
   a ledge under the deck, its walls 25 mm thick with zigzag ribs inside. They are cut on the deck joints along the
   edge, so every wall block matches one deck block of the tiling, and every block is lofted through its sections,
   flat at both ends.
3. Straight outlines, curved sections: the pattern is split in four once more so the deck is curved in section, every
   free edge is a straight line in plan between the corners of its block (Fig. 7), and the profile of the balustrade
   is a smooth curve through the traced points, so the blocks are flat only where they are cut, on their joints. The
   bridges stand on their printed blocks alone: the steel feet, foundations and ties of Striatus are left out.
4. Print sections: the deck blocks are hollow, a top and a bottom skin with six cells between V-shaped webs across
   the walkway, three in each half of the block, traced from the print paths (Bhooshan et al. 2022, Fig. 13f). Shown
   on every joint of the deck blocks taken apart beside the bridge.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 05_skeleton_bridges.py
"""
import os

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Line
from compas.geometry import Translation

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_BRIDGES = globals().get("SHOW", True)
SHOW = False
exec(open(os.path.join(HERE, "04_skeleton_topologies.py")).read())  # leaves graphs and results

DEPTH = 0.17  # the deck's depth, 0.17 m on average as built
# The printed balustrade section of Striatus, traced from the print-path figure of Bhooshan et al. 2022 (Fig. 14f) and
# scaled to the 1.22 m height of the sections as built: out of the deck and up, in metres, from the edge of the deck at
# its middle surface. A narrow top leaning in over the deck, the outer face flaring out to a wide foot, and a ledge
# under the edge of the deck on which the deck rests (Dell'Endice et al. 2023, Fig. 8).
SECTION = np.array([[0.06, 0.952], [0.0, 0.952], [-0.1, 0.852], [-0.04, 0.448], [-0.012, 0.068], [0.008, -0.08], [-0.108, -0.088], [-0.052, -0.268], [0.2, -0.232], [0.34, -0.152], [0.428, -0.048], [0.492, 0.044], [0.212, 0.28]])


def curved(polygon, samples=4):
    """A closed polygon as a smooth closed curve through its points (centripetal Catmull-Rom), `samples` per side."""
    n, out = len(polygon), []
    for i in range(n):
        p0, p1, p2, p3 = (polygon[(i + k) % n] for k in (-1, 0, 1, 2))
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** 0.5
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5
        for t in np.linspace(t1, t2, samples, endpoint=False):
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.array(out)


PROFILE = curved(SECTION)  # the profile as printed: a smooth curve through the traced points, not a polygon
RIBS = np.array([[[-0.068, 0.756], [0.18, 0.42]], [[-0.02, 0.388], [0.192, 0.308]], [[0.052, 0.072], [0.432, 0.052]], [[0.064, -0.104], [0.18, -0.184]]])  # the zigzag ribs inside it (Fig. 14f)
WALL = 0.025  # the thickness of the printed walls of the profile, in metres
LEG = 3.0  # the widest a foot may be, in metres; a wider bridge is scaled down
REFINE = 1  # every face of the pattern split in four once more, so that the blocks are smooth
SMALL = 0.4  # the area of a block too small to stand on its own, in square metres
# The printed section of a deck block across the walkway, traced from Bhooshan et al. 2022, Fig. 13f: a top and a
# bottom skin and six cells between V-shaped webs, three in the left and three in the right half of the block, which
# are printed apart and meet on the spine. Every cell as (u, v): u across the block, 0 at one side and 1 at the other,
# v down through its depth, 0 at the top and 1 at the bottom.
CELLS = [[(a, 0.23), (b, 0.23), (b - 0.2 * (b - a), 0.75), (a + 0.2 * (b - a), 0.75)] for a, b in ((0.054, 0.173), (0.205, 0.333), (0.361, 0.477), (0.523, 0.639), (0.667, 0.795), (0.827, 0.946))]


def surface(skeleton, form, lines):
    """The thrust network as a mesh, and the block of every face.

    The network is scaled down evenly until its widest foot is LEG m across. Every block is a subdivision zone of the
    skeleton (Fig. 8b): the faces of the pattern from the two coarse quads of one segment of a line, left and right of
    its spine. Blocks too small to stand on their own join their neighbour, and every joint is made straight in the
    plan between the two corners where it ends."""
    coarse, pattern = skeleton.mesh, skeleton.pattern
    lines = [Line([*line.start[:2], 0], [*line.end[:2], 0]) for line in lines]  # the graph in plan
    # 1. every face of the pattern: its coarse face and its centre in the (u, v) square of that face
    cells = [(f, [(0, 0), (1, 0), (1, 1), (0, 1)]) for f in coarse.faces()]
    for _ in range(skeleton.density):  # the order in which mesh.subdivided adds the faces
        cells = [(f, [np.mean([c[i - 1], c[i]], axis=0), c[i], np.mean([c[i], c[(i + 1) % len(c)]], axis=0), np.mean(c, axis=0)]) for f, c in cells for i in range(len(c))]
    cell = dict(zip(sorted(pattern.faces()), cells))
    # 2. the mesh of the loaded faces of the form diagram, with the corners of the feet that the form diagram leaves
    # out put back at the height of their foot, so that every foot is a straight edge
    loaded = [face for face in form.faces() if form.face_attribute(face, "_is_loaded")]
    origin = {}
    for face in loaded:
        vertices = set(form.face_vertices(face))
        origin[face] = next(f for f in pattern.vertex_faces(next(iter(vertices))) if vertices <= set(pattern.face_vertices(f)))

    def network(v):
        if form.has_vertex(v):
            return form.vertex_coordinates(v)
        return pattern.vertex_coordinates(v)[:2] + [form.vertex_attribute(next(w for w in pattern.vertex_neighbors(v) if form.has_vertex(w)), "z")]

    # the whole bridge is scaled down evenly until its widest foot is LEG m across, so that the walkways are one block wide
    leaves = [np.array(p[:2]) for line in lines for p in (line.start, line.end) if sum(np.allclose(p[:2], q[:2]) for other in lines for q in (other.start, other.end)) == 1]
    widths = []
    for leaf in leaves:
        foot = [np.array(network(v)[:2]) for v in pattern.vertices() if (not form.has_vertex(v) or form.vertex_attribute(v, "is_support")) and np.linalg.norm(np.array(pattern.vertex_coordinates(v)[:2]) - leaf) < WIDTH + 0.2]
        widths += [max(np.linalg.norm(a - b) for a in foot for b in foot)] if foot else []
    scale = min(1.0, LEG / max(widths)) if widths else 1.0

    def xyz(v):
        return [scale * x for x in network(v)]

    def plan(v):  # a vertex of the pattern in the plan of the thrust network
        return np.array(xyz(v)[:2])

    # 3. the blocks of the skeleton, as on Striatus, where a block holds the faces left and right of its print direction
    # (Fig. 7c): every face lies in a segment of a line, the two coarse quads on either side of its spine, at a place u
    # along that spine, 0 at its lower node and 1 at its upper
    square = np.array([(0, 0), (1, 0), (1, 1), (0, 1)], dtype=float)

    def place(face):
        f, c = cell[origin[face]]
        nodes = [coarse.vertex_attribute(v, "node") for v in coarse.face_vertices(f)]
        i = next(i for i in range(4) if nodes[i] is not None and nodes[(i + 1) % 4] is not None)
        u = (np.mean(c, axis=0) - square[i]) @ (square[(i + 1) % 4] - square[i])
        a, b = nodes[i], nodes[(i + 1) % 4]
        return ((a, b), u) if a < b else ((b, a), 1 - u)

    where_is = {face: place(face) for face in loaded}

    # 4. every subdivision zone is a block (Fig. 8b): the faces of the pattern that come from the two coarse quads of
    # one segment of a line, left and right of its spine, so a block spans the walkway and its joints are the edges
    # of the coarse mesh, the lines across the walkway where one segment meets the next
    pieces = []
    for face in loaded:
        corners = [np.array(xyz(v) + [1.0 if not form.has_vertex(v) or form.vertex_attribute(v, "is_support") else 0.0]) for v in pattern.face_vertices(origin[face])]
        pieces.append((corners, where_is[face][0]))

    # 5. one mesh: the points welded, and every point that lies on an edge of a neighbour put into that edge
    index, points = {}, []
    for polygon, _ in pieces:
        for p in polygon:
            key = tuple(np.round(p[:2], 5))
            if key not in index:
                index[key] = len(points)
                points.append(p)
    points = np.array(points)
    grid = {}
    for i, p in enumerate(points):
        grid.setdefault(tuple((p[:2] // 0.25).astype(int)), []).append(i)
    faces, owner = [], []
    for polygon, label in pieces:
        loop = [index[tuple(np.round(p[:2], 5))] for p in polygon]
        face = []
        for a, b in zip(loop, loop[1:] + loop[:1]):
            face.append(a)
            pa, pb = points[a][:2], points[b][:2]
            lo, hi = (np.minimum(pa, pb) // 0.25).astype(int), (np.maximum(pa, pb) // 0.25).astype(int)
            between = []
            for gx in range(lo[0], hi[0] + 1):
                for gy in range(lo[1], hi[1] + 1):
                    for i in grid.get((gx, gy), []):
                        d = pb - pa
                        t = (points[i][:2] - pa) @ d / (d @ d)
                        if i not in (a, b) and 1e-6 < t < 1 - 1e-6 and np.linalg.norm(pa + t * d - points[i][:2]) < 1e-6:
                            between.append((t, i))
            face += [i for _, i in sorted(between)]
        face = [v for i, v in enumerate(face) if v != face[i - 1]]
        if len(face) > 2:
            faces.append(face)
            owner.append(label)
    mesh = Mesh.from_vertices_and_faces(points[:, :3].tolist(), faces)
    supports = {i for i, p in enumerate(points) if p[3] > 0.999}
    # 6. blocks too small to stand on their own join the neighbour they share the longest joint with
    while True:
        area = {}
        for f, o in zip(mesh.faces(), owner):
            area[o] = area.get(o, 0.0) + mesh.face_area(f)
        small = min(area, key=area.get)
        if area[small] > SMALL or len(area) == 1:
            break
        shared = {}
        for f, o in zip(mesh.faces(), owner):
            if o == small:
                for u, v in mesh.face_halfedges(f):
                    g = mesh.halfedge_face((v, u))
                    if g is not None and owner[g] != small:
                        shared[owner[g]] = shared.get(owner[g], 0.0) + mesh.edge_length((u, v))
        if not shared:
            break
        into = max(shared, key=shared.get)
        owner = [into if o == small else o for o in owner]
    # 7. every face split in four, so that the deck is curved in section, and every free edge straight in plan between
    # the corners of its block, as Fig. 7
    for _ in range(REFINE):
        mesh, owner, supports = refined(mesh, owner, supports)
    # 8. every joint a straight line between the two corners where it ends, in space, the faces around it following
    block_of = dict(zip(mesh.faces(), owner))
    spokes = {}
    for u, v in mesh.edges():
        f, g = mesh.edge_faces((u, v))
        if f is not None and g is not None and block_of[f] != block_of[g]:
            spokes.setdefault(u, []).append(v)
            spokes.setdefault(v, []).append(u)
    ends = {v for v, around in spokes.items() if len(around) != 2 or mesh.is_vertex_on_boundary(v)}
    fixed, done = set(ends), set()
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
                mesh.vertex_attributes(v, "xyz", (1 - s) * xyz[0] + s * xyz[-1])
                fixed.add(v)
    free = [v for v in mesh.vertices() if v not in fixed and not mesh.is_vertex_on_boundary(v)]
    for _ in range(40):  # the faces inside a block evened out between its straight joints and its free edges
        for v in free:
            mesh.vertex_attributes(v, "xyz", np.mean([mesh.vertex_coordinates(w) for w in mesh.vertex_neighbors(v)], axis=0))
    return mesh, owner, supports, scale


def refined(mesh, owner, supports):
    """Every face split into quads at its centre and the middles of its edges, each owned by the block of its face;
    then every free edge made straight in plan between the corners of its block."""
    points = [np.array(mesh.vertex_coordinates(v)) for v in mesh.vertices()]
    index = {v: i for i, v in enumerate(mesh.vertices())}
    middle = {}

    def mid(u, v):
        key = frozenset((u, v))
        if key not in middle:
            middle[key] = len(points)
            points.append(0.5 * (points[index[u]] + points[index[v]]))
        return middle[key]

    faces, owners = [], []
    for f, o in zip(mesh.faces(), owner):
        vs = mesh.face_vertices(f)
        centre = len(points)
        points.append(np.mean([points[index[v]] for v in vs], axis=0))
        for i in range(len(vs)):
            faces.append([mid(vs[i - 1], vs[i]), index[vs[i]], mid(vs[i], vs[(i + 1) % len(vs)]), centre])
            owners.append(o)
    supports = {index[v] for v in supports} | {k for pair, k in middle.items() if pair <= supports}
    fine = Mesh.from_vertices_and_faces([p.tolist() for p in points], faces)
    # every free edge a straight line in plan between the corners of its block (Fig. 7): the corners are where the
    # block along the edge changes and the corners of the feet, which stay where they are; the short edges that turn
    # from a foot up along the leg are part of the straight edge of the last block, so the wall runs on to the foot
    fixed = {v for edge in foot_edges(fine, supports) for v in edge}
    block_of = {}
    for f, o in zip(fine.faces(), owners):
        for u, v in fine.face_halfedges(f):
            block_of[frozenset((u, v))] = o
    for loop in fine.vertices_on_boundaries():
        loop = loop[:-1] if loop[0] == loop[-1] else loop
        count = len(loop)
        along = [block_of[frozenset((loop[i], loop[(i + 1) % count]))] for i in range(count)]
        corners = [i for i in range(count) if loop[i] in fixed or along[i] != along[i - 1]]
        if len(corners) < 2:
            continue
        for a, b in zip(corners, corners[1:] + [corners[0] + count]):
            run = [loop[k % count] for k in range(a, b + 1)]
            xyz = np.array([fine.vertex_coordinates(v) for v in run])
            t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(xyz, axis=0), axis=1))])
            if t[-1] == 0:
                continue
            t /= t[-1]
            for v, u, z in zip(run[1:-1], t[1:-1], xyz[1:-1, 2]):
                if v not in fixed:
                    fine.vertex_attributes(v, "xyz", [*((1 - u) * xyz[0][:2] + u * xyz[-1][:2]), z])
    return fine, owners, supports


def solid(faces, upper, lower):
    """A closed mesh between two copies of a patch of faces: `upper` and `lower` give each vertex its two points."""
    used = sorted({v for face in faces for v in face})
    index = {v: i for i, v in enumerate(used)}
    count = len(used)
    polygons = [[index[v] for v in face] for face in faces] + [[count + index[v] for v in reversed(face)] for face in faces]
    halfedges = {(a, b) for face in faces for a, b in zip(face, face[1:] + face[:1])}
    polygons += [[index[b], index[a], count + index[a], count + index[b]] for a, b in halfedges if (b, a) not in halfedges]
    return Mesh.from_vertices_and_faces([list(upper[v]) for v in used] + [list(lower[v]) for v in used], polygons)


def deck_blocks(mesh, owner):
    """One closed block per patch of faces: the patch thickened by DEPTH along the vertex normals, every joint between
    two blocks one plane (Fig. 16 of Bhooshan et al. 2022), so the blocks meet on flat faces and can be assembled.

    The plane of a joint is fitted to the top and bottom points of all its vertices. A joint vertex of a block is moved
    onto the planes of the joints it lies on, the least it can: onto the one plane in the middle of a joint, onto the
    line where two planes meet at a corner. Both blocks of a joint share its plane, so their faces match."""
    points = np.array(mesh.vertices_attributes("xyz"))
    normals = np.array([mesh.vertex_normal(v) for v in mesh.vertices()])
    top, bottom = points + 0.5 * DEPTH * normals, points - 0.5 * DEPTH * normals
    block_of = dict(zip(mesh.faces(), owner))
    joints = {}  # (block, block) -> the vertices of the joint between them
    for f in mesh.faces():
        for u, v in mesh.face_halfedges(f):
            g = mesh.halfedge_face((v, u))
            if g is not None and block_of[g] != block_of[f]:
                joints.setdefault(frozenset((block_of[f], block_of[g])), set()).update((u, v))
    planes = {}
    for pair, vertices in joints.items():
        cloud = np.concatenate([top[list(vertices)], bottom[list(vertices)]])
        centre = cloud.mean(axis=0)
        normal = np.linalg.svd(cloud - centre)[2][-1]
        planes[pair] = (normal, normal @ centre)

    def onto(x, on):  # the nearest point to x on all the planes `on`
        if not on:
            return x
        m = np.array([n for n, _ in on])
        d = np.array([c for _, c in on])
        return x - m.T @ np.linalg.solve(m @ m.T + 1e-9 * np.eye(len(on)), m @ x - d)

    blocks = []
    for patch in sorted(set(owner), key=str):
        faces = [mesh.face_vertices(f) for f, o in zip(mesh.faces(), owner) if o == patch]
        on = {v: [planes[pair] for pair, vertices in joints.items() if patch in pair and v in vertices] for face in faces for v in face}
        upper = {v: onto(top[v], on[v][:2]) for v in on}
        lower = {v: onto(bottom[v], on[v][:2]) for v in on}
        blocks.append(solid(faces, upper, lower))
    return blocks

def foot_edges(mesh, supports):
    """The edges of the feet: on every run of boundary edges on the ground, the edges along the line of its middle
    edge, the straight line between the two corners of the foot, without the short edges that turn from it up along
    the sides of the leg."""
    edges = set()
    for loop in mesh.vertices_on_boundaries():
        loop = loop[:-1] if loop[0] == loop[-1] else loop
        count = len(loop)
        ground = [loop[i] in supports and loop[(i + 1) % count] in supports for i in range(count)]
        for i in range(count):
            if ground[i] and not ground[i - 1]:
                run = [i]
                while ground[(run[-1] + 1) % count] and len(run) < count:
                    run.append((run[-1] + 1) % count)
                k = run[len(run) // 2]
                direction = mesh.edge_vector((loop[k], loop[(k + 1) % count]))
                for j in run:
                    edge = mesh.edge_vector((loop[j], loop[(j + 1) % count]))
                    if abs(np.dot(edge, direction)) > 0.7 * np.linalg.norm(edge) * np.linalg.norm(direction):
                        edges.add(frozenset((loop[j], loop[(j + 1) % count])))
    return edges


def free_edges(mesh, supports):
    """The free edges of the deck as chains of vertices from foot to foot, or closed loops around openings: every
    edge of the boundary but the edges of the feet, the straight line on the ground between the two corners of a foot.
    The short edges on the ground that turn from a foot up along its sides belong to the free edges, so the walls run
    on to the corners of the foot."""
    chains, on_ground = [], foot_edges(mesh, supports)
    for loop in mesh.vertices_on_boundaries():
        loop = loop[:-1] if loop[0] == loop[-1] else loop
        foot = [frozenset((loop[i], loop[(i + 1) % len(loop)])) in on_ground for i in range(len(loop))]
        if not any(foot):
            chains.append(loop + loop[:1])
            continue
        k = next(i for i in range(len(loop)) if foot[i - 1] and not foot[i])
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


def balustrade_blocks(mesh, chain, owner):
    """The wall on one free edge: a plumb section at every vertex, its tangent averaged over four edges, one side out
    of the deck for the whole edge, cut exactly on the deck joints along it, so that every wall block sits on one deck block,
    every block lofted through its sections."""
    points = np.array(mesh.vertices_attributes("xyz"))
    closed = chain[0] == chain[-1]
    n = len(chain)
    along = []
    for i in range(n):
        j, k = (i - 2, i + 2) if closed else (max(i - 2, 0), min(i + 2, n - 1))
        along.append(points[chain[k % (n - 1) if closed else k]] - points[chain[j % (n - 1) if closed else j]])
    frames = []
    for t in along:  # the walls stand plumb, as on Striatus
        t = t / np.linalg.norm(t)
        z = np.array([0.0, 0.0, 1.0]) - t * t[2]
        z /= np.linalg.norm(z)
        frames.append((np.cross(z, t), z))
    inner = [np.mean([mesh.face_centroid(f) for f in mesh.vertex_faces(v)], axis=0) for v in chain]
    side = 1.0 if sum(out @ (points[v] - c) for (out, _), v, c in zip(frames, chain, inner)) > 0 else -1.0
    frames = [(side * out, z) for out, z in frames]
    # the inner face of the wall is the side face of the deck block, from its bottom to its top edge, so that wall
    # and deck meet on one face and never overlap
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points[chain], axis=0), axis=1))])
    sections = []
    for v, (out, z) in zip(chain, frames):
        sections.append([points[v] + x * out + y * z for x, y in PROFILE])
    # the printed walls of the profile, as on Striatus: one smooth wall WALL thick along its outline, and the zigzag
    # ribs inside, each a thin strip
    ribs = []
    for a, b in RIBS:  # each rib stops at the inside of the walls it joins, so nothing shows through them
        d = (b - a) / np.linalg.norm(b - a)
        ribs.append((a + 0.6 * WALL * d, b - 0.6 * WALL * d))
    strips2d = []
    for a, b in ribs:
        across = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a) * 0.5 * WALL
        strips2d.append([a - across, b - across, b + across, a + across])
    tangent = np.roll(PROFILE, -1, axis=0) - np.roll(PROFILE, 1, axis=0)
    normal = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1) / np.linalg.norm(tangent, axis=1)[:, None]
    normal *= np.sign(np.sum(normal * (PROFILE - PROFILE.mean(axis=0))))  # outward
    rims = [PROFILE + 0.5 * WALL * normal, PROFILE - 0.5 * WALL * normal]
    rims = [[[points[v] + x * out + y * z for x, y in rim] for v, (out, z) in zip(chain, frames)] for rim in rims]
    walls2d = [[[points[v] + x * out + y * z for x, y in strip] for v, (out, z) in zip(chain, frames)] for strip in strips2d]
    # the deck block along every edge of the chain, and the joints where it changes
    face_of = {}
    for f, block in zip(mesh.faces(), owner):
        for a, b in mesh.face_halfedges(f):
            face_of[a, b] = face_of[b, a] = block
    blocks = [face_of[a, b] for a, b in zip(chain, chain[1:])]
    joints = [0] + [i for i in range(1, len(blocks)) if blocks[i] != blocks[i - 1]] + [len(blocks)]
    cuts = sorted({0, n - 1} | {c for c in joints if 0 < c < n - 1})  # on the deck joints, one wall per deck block
    cuts = [c for i, c in enumerate(cuts) if i == 0 or c == n - 1 or s[c] - s[cuts[i - 1]] > 0.3]
    if len(cuts) > 2 and s[cuts[-1]] - s[cuts[-2]] < 0.3:
        cuts.pop(-2)
    walls = []
    for start, end in zip(cuts, cuts[1:]):  # every block flat at both ends, its walls lofted along the edge
        outer, inner = (rim[start : end + 1] for rim in rims)
        wall = joined([shell(outer, inner)] + [loft(strip[start : end + 1]) for strip in walls2d])
        rows, count = len(outer), len(outer[0])  # its outline: the rings of its two flat ends, nothing along it
        rings = [((k * rows + r) * count, count) for k in (0, 1) for r in (0, rows - 1)]
        rings += [(2 * rows * count + (j * rows + r) * 4, 4) for j in range(len(walls2d)) for r in (0, rows - 1)]
        wall.attributes["outline"] = [(a + i, a + (i + 1) % n) for a, n in rings for i in range(n)]
        walls.append(wall)
    return walls

def joint_sections(mesh, owner):
    """The print section of the deck drawn on every joint, as it is seen when the blocks are taken apart: the cells of
    CELLS between the top and the bottom of the joint, and the line where the left and the right half meet. A joint
    across the whole walkway carries the whole section, a joint from a node out to the edge (a spoke of the Y) one
    half, its spine end at the node. Returns {block: [polylines]} for the two blocks of every joint."""
    points = np.array(mesh.vertices_attributes("xyz"))
    normals = np.array([mesh.vertex_normal(v) for v in mesh.vertices()])
    block_of = dict(zip(mesh.faces(), owner))
    spokes = {}
    pairs = {}
    for u, v in mesh.edges():
        f, g = mesh.edge_faces((u, v))
        if f is not None and g is not None and block_of[f] != block_of[g]:
            spokes.setdefault(u, []).append(v)
            spokes.setdefault(v, []).append(u)
            pairs[frozenset((u, v))] = (block_of[f], block_of[g])
    ends = {v for v, around in spokes.items() if len(around) != 2 or mesh.is_vertex_on_boundary(v)}
    result, done = {}, set()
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
            first, last = mesh.is_vertex_on_boundary(chain[0]), mesh.is_vertex_on_boundary(chain[-1])
            if not (first or last):
                continue
            if not last:  # the spine end of a spoke last
                chain = chain[::-1]
            top = points[chain] + 0.5 * DEPTH * normals[chain]
            bottom = points[chain] - 0.5 * DEPTH * normals[chain]
            t = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points[chain], axis=0), axis=1))])
            t /= t[-1]
            span = (0.0, 1.0) if first and mesh.is_vertex_on_boundary(chain[-1]) else (0.5, 1.0)

            def at(u, v):  # a point of the section on the joint
                x = (u - span[0]) / (span[1] - span[0])
                if not 0 <= x <= 1:
                    return None
                p, q = np.array([np.interp(x, t, top[:, i]) for i in range(3)]), np.array([np.interp(x, t, bottom[:, i]) for i in range(3)])
                return p + v * (q - p)

            lines = []
            for cell in CELLS + [[(0.5, 0.0), (0.5, 1.0)]]:
                ring = [at(u, v) for u, v in cell]
                if any(p is None for p in ring):
                    continue
                ring = ring + ring[:1] if len(ring) > 2 else ring
                lines += [Line(a, b) for a, b in zip(ring, ring[1:])]
            for block in pairs[frozenset(chain[:2])]:
                result.setdefault(block, []).extend(lines)
    return result


def loft(rings):
    """A closed mesh through a row of sections with the same number of points, capped at both ends."""
    count = len(rings[0])
    polygons = []
    for r in range(len(rings) - 1):
        p, q = r * count, (r + 1) * count
        polygons += [[p + i, p + (i + 1) % count, q + (i + 1) % count, q + i] for i in range(count)]
    polygons += [list(range(count))[::-1], list(range((len(rings) - 1) * count, len(rings) * count))]
    return Mesh.from_vertices_and_faces([list(map(float, p)) for ring in rings for p in ring], polygons)


def shell(outer, inner):
    """A closed tube with a wall: the loft of the rows of closed rings `outer` and `inner`, joined at both ends."""
    rows, count = len(outer), len(outer[0])
    vertices = [list(map(float, p)) for ring in outer + inner for p in ring]

    def o(r, i):  # the vertex i of the outer ring of row r
        return r * count + i % count

    def n(r, i):  # and of its inner ring
        return (rows + r) * count + i % count

    polygons = []
    for r in range(rows - 1):
        for i in range(count):
            polygons.append([o(r, i), o(r, i + 1), o(r + 1, i + 1), o(r + 1, i)])
            polygons.append([n(r, i), n(r + 1, i), n(r + 1, i + 1), n(r, i + 1)])
    for i in range(count):
        polygons.append([o(0, i), n(0, i), n(0, i + 1), o(0, i + 1)])
        polygons.append([o(rows - 1, i), o(rows - 1, i + 1), n(rows - 1, i + 1), n(rows - 1, i)])
    return Mesh.from_vertices_and_faces(vertices, polygons)


def joined(meshes):
    """One mesh of several."""
    vertices, faces = [], []
    for mesh in meshes:
        index = {v: len(vertices) + i for i, v in enumerate(mesh.vertices())}
        vertices += [mesh.vertex_coordinates(v) for v in mesh.vertices()]
        faces += [[index[v] for v in mesh.face_vertices(f)] for f in mesh.faces()]
    return Mesh.from_vertices_and_faces(vertices, faces)


def materialise(skeleton, form, lines):
    """Deck and balustrade blocks of one thrust network."""
    mesh, owner, supports, scale = surface(skeleton, form, lines)
    walls = [block for chain in free_edges(mesh, supports) for block in balustrade_blocks(mesh, chain, owner)]
    return {
        "deck": deck_blocks(mesh, owner),
        "balustrades": walls,
        "surface": mesh,
        "sections": joint_sections(mesh, owner),
        "owners": sorted(set(owner), key=str),
        "spine": [Line([scale * x for x in line.start[:2]] + [0.0], [scale * x for x in line.end[:2]] + [0.0]) for line in lines],
    }


def exploded(parts, by=1.0):
    """The deck blocks of a bridge taken apart: every block moved away from the middle of the bridge in plan, by `by`
    metres for a block 2 m out, its print section on its joints, without balustrades."""
    middle = np.mean([np.mean(block.vertices_attributes("xyz"), axis=0) for block in parts["deck"]], axis=0)
    deck, lines = [], []
    for block, name in zip(parts["deck"], parts["owners"]):
        away = np.mean(block.vertices_attributes("xyz"), axis=0) - middle
        away[2] = 0.0
        move = Translation.from_vector((by * away / 2.0).tolist())
        deck.append(block.transformed(move))
        lines += [line.transformed(move) for line in parts["sections"].get(name, [])]
    return {"deck": deck, "lines": lines}


def show(bridges, spacing=22.0, columns=3, view=None):
    """The bridges on a grid in compas_viewer: blocks in grey, darker for the balustrades, their
    joints outlined. An orthographic camera; `view` is an optional
    camera target and position, whose distance is half the width in view."""
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.view = "ortho"
    columns = min(columns, len(bridges))
    for k, (name, parts) in enumerate(bridges.items()):
        move = Translation.from_vector([spacing * (k % columns), -spacing * (k // columns), 0])
        group = viewer.scene.add_group(name=name)
        for key, shade in (("deck", 70), ("balustrades", 45), ("floors", 85)):
            for block in parts.get(key, []):
                group.add(block.transformed(move), facecolor=Color.grey().lightened(shade), show_lines=False)
                creases = [edge for edge in block.edges() if None not in block.edge_faces(edge) and abs(np.dot(*[block.face_normal(f) for f in block.edge_faces(edge)])) < 0.5]
                for edge in block.attributes.get("outline", creases):
                    group.add(Line(*block.edge_coordinates(edge)).transformed(move), linecolor=Color.grey().darkened(50), linewidth=1)
        for half in parts.get("lines", []):
            group.add(half.transformed(move), linecolor=Color.grey().darkened(30), linewidth=1)
    rows = (len(bridges) + columns - 1) // columns
    middle = [spacing * (columns - 1) / 2, -spacing * (rows - 1) / 2, 0]
    half = 0.52 * spacing * columns  # half the width in view
    target, position = view or ([middle[0], middle[1] + 0.1 * spacing, 0], [middle[0], middle[1] + 0.1 * spacing - 0.8 * half, 0.6 * half])
    viewer.renderer.camera.target = target
    viewer.renderer.camera.position = position
    viewer.show()


bridges = {name: materialise(skeleton, form, graphs[name]) for name, (skeleton, form, force, scale) in results.items()}
for name, parts in bridges.items():
    print(f"5. {name}: {len(parts['deck'])} deck blocks, {len(parts['balustrades'])} balustrade blocks")

# viewer: the bridge, and its deck blocks taken apart with the print section on their joints
if SHOW_BRIDGES:
    show({**bridges, **{f"{name}, exploded": exploded(parts) for name, parts in bridges.items()}}, spacing=26.0)
