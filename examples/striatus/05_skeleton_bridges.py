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
   a ledge under the deck, its walls 25 mm thick with zigzag ribs inside. They are cut halfway between the deck joints
   along the edge, so the joints are staggered (Fig. 10c, the stride offset by two), and every block is lofted
   through its sections, flat at both ends.
3. Feet and ties (Dell'Endice et al. 2023, Fig. 15, 16): every balustrade that reaches a foot ends in a steel shoe that
   carries the curve of the arch on down to the ground, every foot stands on a flat steel base plate under the end of
   the deck and both shoes, on a concrete pad 0.17 m thick (as Striatus_Foundations), and tension ties on the ground along the lines of the graph from foot to foot take the
   outward thrust of the feet.
4. Print sections: the deck blocks are hollow, a top and a bottom skin with six cells between V-shaped webs across
   the walkway, three in each half of the block, traced from the print paths (Bhooshan et al. 2022, Fig. 13f). Shown
   on every joint of the deck blocks taken apart beside the bridge.
5. Steps (Dell'Endice et al. 2023, Fig. 2): wooden steps on the deck, the top of the deck sliced by horizontal planes
   0.16 m apart, every slice a flat tread and every contour a plumb riser, so the walkways climb in steps and level out
   at the crown.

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
RIBS = np.array([[[-0.068, 0.756], [0.18, 0.42]], [[-0.02, 0.388], [0.192, 0.308]], [[0.052, 0.072], [0.432, 0.052]], [[0.064, -0.104], [0.18, -0.184]]])  # the zigzag ribs inside it (Fig. 14f)
WALL = 0.025  # the thickness of the printed walls of the profile, in metres
LEG = 3.0  # the widest a foot may be, in metres; a wider bridge is scaled down
SMALL = 0.4  # the area of a block too small to stand on its own, in square metres
# The printed section of a deck block across the walkway, traced from Bhooshan et al. 2022, Fig. 13f: a top and a
# bottom skin and six cells between V-shaped webs, three in the left and three in the right half of the block, which
# are printed apart and meet on the spine. Every cell as (u, v): u across the block, 0 at one side and 1 at the other,
# v down through its depth, 0 at the top and 1 at the bottom.
CELLS = [[(a, 0.23), (b, 0.23), (b - 0.2 * (b - a), 0.75), (a + 0.2 * (b - a), 0.75)] for a, b in ((0.054, 0.173), (0.205, 0.333), (0.361, 0.477), (0.523, 0.639), (0.667, 0.795), (0.827, 0.946))]
RISE = 0.16  # the height of a step: the wooden steps are the deck sliced by horizontal planes this far apart
PLATE = 0.04  # the thickness of the steel base plate under every foot, in metres
PAD = 0.17  # the concrete pad under the base plate, 0.3 m wider all round (Striatus_Foundations.3dm)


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
    # 7. every joint a straight line between the two corners where it ends, in space, the faces around it following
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

def free_edges(mesh, supports):
    """The free edges of the deck as chains of vertices from support to support, or closed loops around openings."""
    chains = []
    for loop in mesh.vertices_on_boundaries():
        loop = loop[:-1] if loop[0] == loop[-1] else loop
        if not supports.intersection(loop):
            chains.append(loop + loop[:1])
            continue
        k = next(i for i, v in enumerate(loop) if v in supports and loop[i - 1] not in supports)
        loop = loop[k:] + loop[:k]
        chain = []
        for i, v in enumerate(loop + loop[:1]):
            if v in supports:
                if len(chain) > 1:
                    chains.append(chain + [v])
                chain = []
            else:
                chain = chain or [loop[i - 1]]
                chain.append(v)
    return chains


def balustrade_blocks(mesh, chain, owner):
    """The wall on one free edge: a plumb section at every vertex, its tangent averaged over four edges, one side out
    of the deck for the whole edge, cut halfway between the deck joints along it so that the joints are staggered,
    every block lofted through its sections; and the steel shoes at the feet where the wall ends."""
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
        sections.append([points[v] + x * out + y * z for x, y in SECTION])
    # the printed walls of the profile, as on Striatus: its outline and the zigzag ribs inside, each a thin strip
    ribs = []
    for a, b in RIBS:  # each rib stops at the inside of the walls it joins, so nothing shows through them
        d = (b - a) / np.linalg.norm(b - a)
        ribs.append((a + 0.6 * WALL * d, b - 0.6 * WALL * d))
    strips = [(SECTION[i], SECTION[(i + 1) % len(SECTION)]) for i in range(len(SECTION))] + ribs
    strips2d = []
    for a, b in strips:
        across = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a) * 0.5 * WALL
        strips2d.append([a - across, b - across, b + across, a + across])
    walls2d = [[[points[v] + x * out + y * z for x, y in strip] for v, (out, z) in zip(chain, frames)] for strip in strips2d]
    # the deck block along every edge of the chain, and the joints where it changes
    face_of = {}
    for f, block in zip(mesh.faces(), owner):
        for a, b in mesh.face_halfedges(f):
            face_of[a, b] = face_of[b, a] = block
    blocks = [face_of[a, b] for a, b in zip(chain, chain[1:])]
    joints = [0] + [i for i in range(1, len(blocks)) if blocks[i] != blocks[i - 1]] + [len(blocks)]
    middles = [int(np.argmin(np.abs(s - (s[a] + s[b]) / 2))) for a, b in zip(joints, joints[1:])]
    cuts = sorted({0, n - 1} | {c for c in middles if 0 < c < n - 1})
    cuts = [c for i, c in enumerate(cuts) if i == 0 or c == n - 1 or s[c] - s[cuts[i - 1]] > 0.3]
    if len(cuts) > 2 and s[cuts[-1]] - s[cuts[-2]] < 0.3:
        cuts.pop(-2)
    walls = []
    for start, end in zip(cuts, cuts[1:]):  # every block flat at both ends, its walls lofted along the edge
        walls.append(joined([loft(strip[start : end + 1]) for strip in walls2d]))
    # as on Striatus, a wall that reaches a foot ends in a steel shoe that carries the curve of the arch on to the
    # ground: every point of the end section runs on along the tangent of the wall's edge at the foot, down to the
    # ground in front of the foot
    shoes = []
    if not closed:
        for end, ring in ((0, sections[0]), (-1, sections[-1])):
            last = np.searchsorted(s, 0.6) if end == 0 else np.searchsorted(s, s[-1] - 0.6)
            tangent = points[chain[end]] - points[chain[min(max(last, 1), n - 2)]]
            tangent /= np.linalg.norm(tangent)
            tangent[2] = min(tangent[2], -0.6)  # a flat end still meets the ground within a few metres
            ground = points[chain[end]][2] - 0.5 * DEPTH
            flat = [p + max(p[2] - ground, 0.0) / -tangent[2] * tangent for p in ring]
            shoes.append(loft([ring, flat] if end == -1 else [flat, ring]))
    return walls, shoes


def steps(mesh, owner):
    """The wooden steps on the deck, as on Striatus (Dell'Endice et al. 2023, Fig. 2): the top of the deck sliced by
    horizontal planes RISE apart. Every slice between two planes becomes a flat tread at the height of the upper plane,
    and every contour where the deck crosses a plane a plumb riser up to the next, so the steps run across the walkway
    wherever it climbs and flatten out to one landing at the crown. One mesh per deck block, so that the joints between
    the blocks run through the steps."""
    points = np.array(mesh.vertices_attributes("xyz"))
    top = {v: points[v] + 0.5 * DEPTH * np.array(mesh.vertex_normal(v)) for v in mesh.vertices()}
    base = min(p[2] for p in top.values())
    blocks = {}
    for f, block in zip(mesh.faces(), owner):
        blocks.setdefault(block, []).append(f)
    return [block_steps(mesh, faces, top, base) for faces in blocks.values()]


def block_steps(mesh, faces, top, base):
    """The steps on the faces of one deck block (see steps)."""
    vertices, polygons = [], []
    index = {}

    def add(polygon):  # welded, so the edges of the treads and risers show
        face = []
        for p in polygon:
            key = tuple(np.round(p, 5))
            if key not in index:
                index[key] = len(vertices)
                vertices.append([float(x) for x in p])
            if not face or face[-1] != index[key]:
                face.append(index[key])
        face = face[:-1] if len(face) > 1 and face[0] == face[-1] else face
        if len(face) > 2:
            polygons.append(face)

    def clip(polygon, level, keep_above):  # the part of a polygon above or below a horizontal plane
        out = []
        for a, b in zip(polygon, polygon[1:] + polygon[:1]):
            ina, inb = (a[2] >= level) == keep_above, (b[2] >= level) == keep_above
            if ina:
                out.append(a)
            if ina != inb:
                out.append(a + (level - a[2]) / (b[2] - a[2]) * (b - a))
        return out

    for f in faces:
        corners = [top[v] for v in mesh.face_vertices(f)]
        for k in range(len(corners) - 2):  # a fan of triangles
            triangle = [corners[0], corners[k + 1], corners[k + 2]]
            low, high = min(p[2] for p in triangle), max(p[2] for p in triangle)
            for band in range(int((low - base) // RISE), int((high - base) // RISE) + 1):
                bottom, upper = base + band * RISE, base + (band + 1) * RISE
                piece = clip(clip(triangle, bottom, True), upper, False)
                if len(piece) > 2:
                    add([np.array([p[0], p[1], upper]) for p in piece])
                    for a, b in zip(piece, piece[1:] + piece[:1]):  # the riser where the deck crosses the lower plane
                        if abs(a[2] - bottom) < 1e-9 and abs(b[2] - bottom) < 1e-9 and band > 0:
                            add([a, b, np.array([b[0], b[1], upper]), np.array([a[0], a[1], upper])])
    return Mesh.from_vertices_and_faces(vertices, polygons)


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


def halves(mesh, lines, scale):
    """The spine on the top of the deck: the internal interface of every deck block, which is printed in a left and a
    right half (Bhooshan et al. 2022, Fig. 5b). Short lines along every line of the graph, at the height of the deck."""
    points = np.array(mesh.vertices_attributes("xyz"))
    tops = points + 0.5 * DEPTH * np.array([mesh.vertex_normal(v) for v in mesh.vertices()])
    result = []
    for line in lines:
        a, b = scale * np.array(line.start[:2]), scale * np.array(line.end[:2])
        count = max(2, int(np.linalg.norm(b - a) / 0.25))
        track = []
        for t in np.linspace(0, 1, count + 1):
            p = a + t * (b - a)
            near = np.argsort(np.linalg.norm(tops[:, :2] - p, axis=1))[:3]
            if np.linalg.norm(tops[near[0], :2] - p) < 0.6:
                track.append([*p, float(tops[near, 2].mean()) + 0.005])
        result += [Line(u, v) for u, v in zip(track, track[1:])]
    return result


def plates(mesh, supports, shoes, feet):
    """The steel base plate under every foot (Dell'Endice et al. 2023, Fig. 15): a flat rectangle on the ground, along
    the leg, under the end of the deck and the two steel shoes, PLATE thick, its top at the ground."""
    points = np.array(mesh.vertices_attributes("xyz"))
    ends = [p for shoe in shoes for p in np.array(shoe.vertices_attributes("xyz"))]
    result = []
    for foot, inward in feet:
        near = [points[v] for v in supports if np.linalg.norm(points[v][:2] - foot) < LEG]
        near += [p for p in ends if np.linalg.norm(p[:2] - foot) < LEG and p[2] < min(q[2] for q in near) + 0.05] if near else []
        if not near:
            continue
        ground = min(points[v][2] for v in supports if np.linalg.norm(points[v][:2] - foot) < LEG) - 0.5 * DEPTH
        u = inward / np.linalg.norm(inward)
        w = np.array([-u[1], u[0]])
        xy = np.array([q[:2] - foot for q in near])
        a, b = xy @ u, xy @ w
        lo, hi = np.array([a.min() - 0.15, b.min() - 0.15]), np.array([a.max() + 0.25, b.max() + 0.15])
        corners = [foot + x * u + y * w for x, y in ((lo[0], lo[1]), (hi[0], lo[1]), (hi[0], hi[1]), (lo[0], hi[1]))]
        result.append(loft([[[*c, ground - PLATE] for c in corners], [[*c, ground] for c in corners]]))
        pad = [foot + x * u + y * w for x, y in ((lo[0] - 0.3, lo[1] - 0.3), (hi[0] + 0.3, lo[1] - 0.3), (hi[0] + 0.3, hi[1] + 0.3), (lo[0] - 0.3, hi[1] + 0.3))]
        result.append(loft([[[*c, ground - PLATE - PAD] for c in pad], [[*c, ground - PLATE] for c in pad]]))  # the concrete pad under it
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


def joined(meshes):
    """One mesh of several."""
    vertices, faces = [], []
    for mesh in meshes:
        index = {v: len(vertices) + i for i, v in enumerate(mesh.vertices())}
        vertices += [mesh.vertex_coordinates(v) for v in mesh.vertices()]
        faces += [[index[v] for v in mesh.face_vertices(f)] for f in mesh.faces()]
    return Mesh.from_vertices_and_faces(vertices, faces)


def materialise(skeleton, form, lines):
    """Deck and balustrade blocks of one thrust network, the steel shoes of its balustrades, and its tension ties as
    lines on the ground."""
    mesh, owner, supports, scale = surface(skeleton, form, lines)
    edges = [balustrade_blocks(mesh, chain, owner) for chain in free_edges(mesh, supports)]
    shoes = [shoe for _, pair in edges for shoe in pair]
    ends = [p for line in lines for p in (line.start, line.end)]
    feet = []  # every leaf of the graph in the plan of the bridge, and the direction of its line, inward
    for line in lines:
        for p, q in ((line.start, line.end), (line.end, line.start)):
            if sum(np.allclose(p[:2], e[:2]) for e in ends) == 1:
                feet.append((scale * np.array(p[:2]), scale * (np.array(q[:2]) - np.array(p[:2]))))
    return {
        "steps": steps(mesh, owner),
        "plates": plates(mesh, supports, shoes, feet),
        "deck": deck_blocks(mesh, owner),
        "balustrades": [block for walls, _ in edges for block in walls],
        "shoes": shoes,
        "ties": [Line([scale * x for x in line.start[:2]] + [0.0], [scale * x for x in line.end[:2]] + [0.0]) for line in lines],
        "surface": mesh,
        "halves": halves(mesh, lines, scale),
        "sections": joint_sections(mesh, owner),
        "owners": sorted(set(owner), key=str),
        "spine": [Line([scale * x for x in line.start[:2]] + [0.0], [scale * x for x in line.end[:2]] + [0.0]) for line in lines],
    }


def exploded(parts, by=1.0):
    """The deck blocks of a bridge taken apart: every block moved away from the middle of the bridge in plan, by `by`
    metres for a block 2 m out, its print section on its joints, without balustrades, steps and ties."""
    middle = np.mean([np.mean(block.vertices_attributes("xyz"), axis=0) for block in parts["deck"]], axis=0)
    deck, lines = [], []
    for block, name in zip(parts["deck"], parts["owners"]):
        away = np.mean(block.vertices_attributes("xyz"), axis=0) - middle
        away[2] = 0.0
        move = Translation.from_vector((by * away / 2.0).tolist())
        deck.append(block.transformed(move))
        lines += [line.transformed(move) for line in parts["sections"].get(name, [])]
    return {"deck": deck, "halves": lines, "ties": []}


def show(bridges, spacing=22.0, columns=3, view=None):
    """The bridges on a grid in compas_viewer: blocks in grey, darker for the balustrades, their
    joints outlined, the tension ties as thin black lines on the ground. An orthographic camera; `view` is an optional
    camera target and position, whose distance is half the width in view."""
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.view = "ortho"
    columns = min(columns, len(bridges))
    for k, (name, parts) in enumerate(bridges.items()):
        move = Translation.from_vector([spacing * (k % columns), -spacing * (k // columns), 0])
        group = viewer.scene.add_group(name=name)
        for key, shade in (("deck", 70), ("steps", 80), ("balustrades", 45), ("shoes", 15), ("plates", 25), ("floors", 85)):
            for block in parts.get(key, []):
                group.add(block.transformed(move), facecolor=Color.grey().lightened(shade), show_lines=False)
                for edge in block.edges():
                    faces = block.edge_faces(edge)
                    joint = key == "steps" and None in faces  # the edge of the steps of one deck block: a joint
                    if joint or None not in faces and abs(np.dot(block.face_normal(faces[0]), block.face_normal(faces[1]))) < 0.5:
                        line = Line(*block.edge_coordinates(edge)).transformed(move)
                        group.add(line, linecolor=Color.grey().darkened(80 if joint else 50), linewidth=2 if joint else 1)
        for half in parts.get("halves", []):
            group.add(half.transformed(move), linecolor=Color.grey().darkened(30), linewidth=1)
        for tie in parts["ties"]:
            group.add(tie.transformed(move), linecolor=Color.black(), linewidth=2)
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
