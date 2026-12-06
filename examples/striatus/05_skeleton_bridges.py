"""Step 5 of the Striatus bridge: the bridges of step 4 cut into deck and balustrade blocks, as Striatus.

Each topology of step 4 becomes a bridge in the way Striatus was materialised (Bhooshan et al. 2022, Fig. 10):

1. Deck blocks follow the skeleton (Fig. 7). Every bridge is first scaled down evenly until its widest foot is 3 m
   across. compas_skeleton builds two coarse quads per segment of a line, one on either side of its spine, and the
   blocks hold the faces left and right of the spine, the print direction, so the walkways are one block wide and
   three blocks meet at a node of three lines. Every line from node to node is cut straight across between its rows
   of faces into blocks of about 3 m^2, the cuts chosen so the blocks come as even as they can: a short block in the
   wide fan at a node, a longer one on the narrow walkway, no slivers. Every joint is then made straight in the plan between the
   two corners where it ends, as the planar interfaces of the Striatus blocks, while the free edges keep their curve.
   Where more than three joints would meet, at a node of four or six lines or a node on the edge of an opening, the
   corner opens into a short chain of points that each join three: no key stone, every joint a T or a Y. The faces
   of the network are split exactly on these lines and thickened by 0.16 m along its normals, and every joint is one
   plane shared by its two blocks (Fig. 16), so the blocks meet on flat faces and can be assembled.
2. Balustrades: a wall on every free edge, from foot to foot or around an opening, standing on the edge of the deck,
   wide at the foot and leaning in at the top, as the balustrade arches of Striatus, which lean towards each other and
   are held by the deck (Fig. 5). Their section is the hollow printed profile of Striatus: a wedge 0.45 m wide at the
   foot and 0.95 m high, its walls 25 mm thick with zigzag ribs inside. They are cut halfway between the deck joints
   along the edge, so the joints are staggered (Fig. 10c, the stride offset by two), and every block is lofted
   through its sections, flat at both ends.
3. Shoes and ties: every balustrade that reaches a foot ends in a steel shoe that carries the curve of the arch on down to the ground, as on Striatus,
   and tension ties on the ground along the lines of the graph from foot to foot, which take the outward thrust of
   the feet as on Striatus (Fig. 5e).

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

DEPTH = 0.16
SECTION = np.array([[0.0, -0.08], [0.45, -0.08], [0.06, 0.95], [-0.1, 0.95], [-0.1, 0.08], [0.0, 0.08]])  # out of the deck, up, in metres: the outline of the hollow balustrade profile of Striatus, a wedge wide at the foot


def _outer(y):  # the outer, leaning face of the profile at the height y
    (x0, y0), (x1, y1) = SECTION[1], SECTION[2]
    return x0 + (x1 - x0) * (y - y0) / (y1 - y0)


RIBS = np.array([[[0.0, 0.08], [_outer(0.3), 0.3]], [[_outer(0.3), 0.3], [-0.1, 0.55]], [[-0.1, 0.55], [_outer(0.75), 0.75]]])  # the zigzag ribs inside it
WALL = 0.025  # the thickness of the printed walls of the profile, in metres
LEG = 3.0  # the widest a foot may be, in metres; a wider bridge is scaled down
BLOCK = 3.0  # the plan area of a block, in square metres
SMALL = 0.4  # the area of a block too small to stand on its own, in square metres


def surface(skeleton, form, lines):
    """The thrust network as a mesh cut along the joints of the deck blocks, and the block of every face.

    The network is scaled down evenly until its widest foot is LEG m across. The blocks follow the skeleton: every line
    from node to node, the coarse quads on either side of its spine, is cut straight across into blocks of even size,
    about BLOCK m^2, so three blocks meet at a node of three lines. Every joint between two blocks is then made straight in the plan between the two corners where
    it ends, while the free edges keep their curve; the faces of the network are split exactly on these lines, and
    blocks too small to stand on their own join their neighbour."""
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

    face_of = {}
    for face in loaded:
        vertices = pattern.face_vertices(origin[face])
        for u, v in zip(vertices, vertices[1:] + vertices[:1]):
            face_of[u, v] = face
    edge = {u for u, v in face_of if (v, u) not in face_of} | {v for u, v in face_of if (v, u) not in face_of}

    def hull(points):  # the area of the convex hull of points in the plan
        points = sorted(map(tuple, points))
        lower, upper = [], []
        for chain, ordered in ((lower, points), (upper, points[::-1])):
            for p in ordered:
                while len(chain) > 1 and (chain[-1][0] - chain[-2][0]) * (p[1] - chain[-2][1]) - (chain[-1][1] - chain[-2][1]) * (p[0] - chain[-2][0]) <= 0:
                    chain.pop()
                chain.append(p)
        if len(lower) + len(upper) < 5:
            return 1e-3
        x, y = np.array(lower[:-1] + upper[:-1]).T
        return 0.5 * abs(x @ np.roll(y, -1) - y @ np.roll(x, -1))

    # the segments of a line run in a chain from one node of more or fewer than two lines to the next; every chain is
    # cut straight across between its rows of faces into blocks of about BLOCK m^2, the cuts chosen so that the blocks
    # come closest to it, a sliver costing as much as a giant: the wide fan at a node gets a short block and the narrow
    # walkway a long one, and the blocks of three lines meet at their node in a Y
    keys = sorted({key for key, _ in where_is.values()})
    nodes = {}
    for key in keys:
        for node in key:
            nodes.setdefault(node, []).append(key)
    spine = {coarse.vertex_attribute(v, "node"): v for v in coarse.vertices() if coarse.vertex_attribute(v, "node") is not None}
    seed, done = {}, set()
    for start in sorted(nodes, key=lambda node: (len(nodes[node]) == 2, node)):
        for first in nodes[start]:
            if first in done:
                continue
            chain, node = [], start
            key = first
            while True:  # walk on through nodes of two segments
                chain.append((key, node == key[0]))
                done.add(key)
                node = key[1] if node == key[0] else key[0]
                onward = [other for other in nodes[node] if other != key and other not in done]
                if len(nodes[node]) != 2 or not onward:
                    break
                key = onward[0]
            rows = []
            for key, forward in chain:
                faces = [face for face in loaded if where_is[face][0] == key]
                for u in sorted({where_is[face][1] for face in faces}, reverse=not forward):
                    rows.append([face for face in faces if where_is[face][1] == u])
            # a part is measured as it will be built, its joints straight: the hull of its points on the free edges,
            # and of the node where it meets other lines
            points = [[plan(v) for face in row for v in pattern.face_vertices(origin[face]) if v in edge] for row in rows]
            for k, (key, forward) in ((0, chain[0]), (-1, chain[-1])):
                node = key[0] if forward == (k == 0) else key[1]
                if len(nodes[node]) > 2:
                    points[k] = points[k] + [plan(spine[node])]
            best = {0: (0.0, [])}
            for j in range(1, len(rows) + 1):
                best[j] = min((best[i][0] + np.log(hull(sum(points[i:j], [])) / BLOCK) ** 2, best[i][1] + [i]) for i in range(j))
            cuts = best[len(rows)][1] + [len(rows)]
            for k, (i, j) in enumerate(zip(cuts, cuts[1:])):
                for row in rows[i:j]:
                    for face in row:
                        seed[face] = chain[0][0] + (k,)
    regions = {}  # the blocks around every vertex, the outside of the deck counted as one
    for (u, v), face in face_of.items():
        regions.setdefault(u, set()).add(seed[face])
        if (v, u) not in face_of:
            regions.setdefault(u, set()).add(None)
            regions.setdefault(v, set()).add(None)
    corner = {v for v, around in regions.items() if len(around) > 2}
    # 4. the outline of every block simplified: its free edges kept as they are, every joint with a neighbour a straight
    # line between the two corners where it ends (Fig. 7d: the planar interfaces of a block)
    def box(a, b, margin=0.05):  # the part of the plan where a cut from a to b cuts
        return np.minimum(a, b) - margin, np.maximum(a, b) + margin

    keeps, free = {}, set()
    for block in sorted(set(seed.values())):
        edges = {(u, v) for (u, v), face in face_of.items() if seed[face] == block and ((v, u) not in face_of or seed[face_of[v, u]] != block)}
        after = dict(edges)
        loop = [next(iter(after))]
        while after[loop[-1]] != loop[0]:
            loop.append(after[loop[-1]])
        free |= {(u, v) for u, v in edges if (v, u) not in face_of}
        keeps[block] = [v for v in loop if v in corner or None in regions[v]]
    # 5. where more than three joints meet at a corner, as at a node of four or six lines or a node on the edge of an
    # opening, the corner opens into a short chain of points that each join three: no key stone, only Y's
    where = {v: plan(v) for keep in keeps.values() for v in keep}

    def joint(u, v):
        return (u, v) not in free and (v, u) not in free

    spokes = {}
    for keep in keeps.values():
        for u, v in zip(keep, keep[1:] + keep[:1]):
            if joint(u, v):
                spokes.setdefault(u, set()).add(v)
                spokes.setdefault(v, set()).add(u)
    chains = {}
    for v, ends in spokes.items():
        edge = None in regions[v]
        if len(ends) + 2 * edge <= 3:
            continue
        centre = where[v]
        ends = sorted(ends, key=lambda u: np.arctan2(*(where[u] - centre)[::-1]))
        if edge:  # the edge of the deck counts as one spoke, in the gap the free edges leave
            out = [w for keep in keeps.values() for a, w in zip(keep, keep[1:] + keep[:1]) if a == v and not joint(a, w)]
            out += [w for keep in keeps.values() for w, a in zip(keep, keep[1:] + keep[:1]) if a == v and not joint(w, a)]
            gap = sum((where[w] - centre) / np.linalg.norm(where[w] - centre) for w in out) if out else -sum(where[u] - centre for u in ends)
            ends = sorted(ends + [v], key=lambda u: np.arctan2(*(where[u] - centre if u != v else gap)[::-1]))
            i = ends.index(v)
            ends = ends[i:] + ends[:i]
        n = len(ends)
        link = {u: min(max(k, 1), n - 2) for k, u in enumerate(ends)}  # the point of the chain every spoke joins
        for k in range(1, n - 1):
            attached = [where[u] for u in ends if link[u] == k]
            where[v, k] = centre + 0.35 * (np.mean(attached, axis=0) - centre)
        chains[v] = link
    outlines, cuts, done = {}, [], set()
    for block, keep in keeps.items():
        items = []
        for i, v in enumerate(keep):
            if v not in chains:
                items.append(v)
                continue
            before, after = keep[i - 1], keep[(i + 1) % len(keep)]
            p = chains[v][before] if joint(before, v) else chains[v][v]
            q = chains[v][after] if joint(v, after) else chains[v][v]
            path = [(v, k) for k in (range(p, q + 1) if q >= p else range(p, q - 1, -1))]
            items += ([v] if not joint(before, v) else []) + path + ([v] if not joint(v, after) else [])
        outlines[block] = np.array([where[x] for x in items])
        for x, y in zip(items, items[1:] + items[:1]):
            if (x, y) in free or (y, x) in free or frozenset((x, y)) in done:
                continue
            done.add(frozenset((x, y)))  # every joint a straight line between its two corners
            a, b = where[x], where[y]
            cuts.append(("line", a, np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a), box(a, b)))

    def inside(point, polygon):  # point in polygon in the plan, by the crossing number
        x, y = point
        count = 0
        for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
            if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
                count += 1
        return count % 2 == 1

    def block(polygon, start):  # the block of a piece of a face: the simplified outline it lies in
        middle = np.mean(np.array(polygon)[:, :2], axis=0)
        if inside(middle, outlines[start]):
            return start
        return next((other for other, outline in outlines.items() if inside(middle, outline)), start)

    # 6. the faces split on every cut, as triangles of the thrust network
    def value(cut, p):  # every cut is a line through a point with a normal
        return (p[:2] - cut[1]) @ cut[2]

    def crossing(cut, p, q, gp, gq):
        return p + gp / (gp - gq) * (q - p)

    def halve(polygon, cut):
        g = [value(cut, p) for p in polygon]
        if min(g) > -1e-9 or max(g) < 1e-9:
            return [polygon]
        upper, lower = [], []
        for i, p in enumerate(polygon):
            q, gp, gq = polygon[(i + 1) % len(polygon)], g[i], g[(i + 1) % len(polygon)]
            if gp >= -1e-9:
                upper.append(p)
            if gp <= 1e-9:
                lower.append(p)
            if (gp > 1e-9 and gq < -1e-9) or (gp < -1e-9 and gq > 1e-9):
                x = crossing(cut, p, q, gp, gq)
                upper.append(x)
                lower.append(x)
        return [part for part in (upper, lower) if len(part) > 2]

    pieces = []
    for face in loaded:
        corners = [np.array(xyz(v) + [1.0 if not form.has_vertex(v) or form.vertex_attribute(v, "is_support") else 0.0]) for v in pattern.face_vertices(origin[face])]
        triangles = [[corners[0], corners[i], corners[i + 1]] for i in range(1, len(corners) - 1)]
        for cut in cuts:
            lo, hi = cut[3]
            parts = []
            for polygon in triangles:
                points = np.array(polygon)[:, :2]
                if (points.max(axis=0) >= lo).all() and (points.min(axis=0) <= hi).all():
                    parts += halve(polygon, cut)
                else:
                    parts.append(polygon)
            triangles = parts
        pieces += [(polygon, block(polygon, seed[face])) for polygon in triangles]

    # 7. one mesh: the points welded, and every point that lies on an edge of a neighbour put into that edge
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
    # 8. blocks too small to stand on their own join the neighbour they share the longest joint with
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
            tangent[2] = min(tangent[2], -0.35)  # a flat end still meets the ground within a few metres
            ground = points[chain[end]][2] - 0.5 * DEPTH
            flat = [p + (p[2] - ground) / -tangent[2] * tangent for p in ring]
            shoes.append(loft([ring, flat] if end == -1 else [flat, ring]))
    return walls, shoes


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
    return {
        "deck": deck_blocks(mesh, owner),
        "balustrades": [block for walls, _ in edges for block in walls],
        "shoes": [shoe for _, shoes in edges for shoe in shoes],
        "ties": [Line([scale * x for x in line.start[:2]] + [0.0], [scale * x for x in line.end[:2]] + [0.0]) for line in lines],
        "surface": mesh,
        "spine": [Line([scale * x for x in line.start[:2]] + [0.0], [scale * x for x in line.end[:2]] + [0.0]) for line in lines],
    }


def show(bridges, spacing=22.0, columns=3, view=None):
    """The bridges on a grid in compas_viewer: blocks in grey, darker for the balustrades, their
    joints outlined, the tension ties as thin black lines on the ground. An orthographic camera; `view` is an optional
    camera target and position, whose distance is half the width in view."""
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.view = "ortho"
    for k, (name, parts) in enumerate(bridges.items()):
        move = Translation.from_vector([spacing * (k % columns), -spacing * (k // columns), 0])
        group = viewer.scene.add_group(name=name)
        for key, shade in (("deck", 70), ("steps", 80), ("balustrades", 45), ("shoes", 15), ("floors", 85)):
            for block in parts.get(key, []):
                group.add(block.transformed(move), facecolor=Color.grey().lightened(shade), show_lines=False)
                for edge in block.edges():
                    faces = block.edge_faces(edge)
                    if None not in faces and abs(np.dot(block.face_normal(faces[0]), block.face_normal(faces[1]))) < 0.5:
                        group.add(Line(*block.edge_coordinates(edge)).transformed(move), linecolor=Color.grey().darkened(50), linewidth=1)
        for tie in parts["ties"]:
            group.add(tie.transformed(move), linecolor=Color.black(), linewidth=2)
    rows = (len(bridges) + columns - 1) // columns
    middle = [spacing * (columns - 1) / 2, -spacing * (rows - 1) / 2, 0]
    half = 0.52 * spacing * min(columns, len(bridges))  # half the width in view
    target, position = view or ([middle[0], middle[1] + 0.1 * spacing, 0], [middle[0], middle[1] + 0.1 * spacing - 0.8 * half, 0.6 * half])
    viewer.renderer.camera.target = target
    viewer.renderer.camera.position = position
    viewer.show()


bridges = {name: materialise(skeleton, form, graphs[name]) for name, (skeleton, form, force, scale) in results.items()}
for name, parts in bridges.items():
    print(f"5. {name}: {len(parts['deck'])} deck blocks, {len(parts['balustrades'])} balustrade blocks")

# viewer: the nine bridges on the grid of step 4
if SHOW_BRIDGES:
    show(bridges)
