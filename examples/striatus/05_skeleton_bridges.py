"""Step 5 of the Striatus bridge: the bridges of step 4 cut into deck and balustrade blocks, as Striatus.

Each topology of step 4 becomes a bridge in the way Striatus was materialised (Bhooshan et al. 2022, Fig. 10):

1. Deck blocks of even size. Every bridge is first scaled down evenly until its widest foot is 1.5 m across. The
   joints are drawn in the plan of the thrust network, where the blocks have their size: no key stone, but three
   blocks meeting at every branch, ringed by voussoirs about 1.25 m wide and long, staggered from ring to ring out
   over the fans between the arms; the walkways are one block wide, cut straight across every 1.25 m. Every joint
   meets another in a T, never four at a point. The faces of the network are split exactly on these lines and
   circles, so every joint is smooth, and every block is thickened by 0.16 m along the normals of the network.
2. Balustrades: a wall on every free edge, from foot to foot or around an opening, standing on the edge of the deck,
   wide at the foot and leaning in at the top, as the balustrade arches of Striatus, which lean towards each other and
   are held by the deck (Fig. 5). They are cut halfway between the deck joints along the edge, so the joints are
   staggered (Fig. 10c, the stride offset by two), and every block is lofted through its sections, its two end
   sections being its planar joints.
3. Shoes and ties: every balustrade that reaches a foot ends in a steel shoe that carries the curve of the arch on down to the ground, as on Striatus,
   and tension ties on the ground along the lines of the graph from foot to foot, which take the outward thrust of
   the feet as on Striatus (Fig. 5e).

    pip install compas compas_tna compas_skeleton compas_viewer
    python 05_skeleton_bridges.py
"""
import math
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
SECTION = np.array([[0.0, -0.08], [0.35, -0.08], [0.0, 1.0], [-0.14, 1.0], [-0.1, 0.5], [0.0, 0.08]])  # out of the deck, up, in metres: wide at the foot, leaning in
LEG = 1.5  # the widest a foot may be, in metres; a wider bridge is scaled down
CORE, SIZE = 0.9, 1.25  # the radius of the three blocks that meet at a branch, and the size of the other blocks, in metres


def surface(skeleton, form, lines):
    """The thrust network as a mesh cut along the joints of the deck blocks, and the block of every face.

    The network is scaled down evenly until its widest foot is LEG m across. The joints are drawn in its plan, where
    the blocks have their size. At every branch three blocks meet at the node, in a disc of radius CORE, ringed by
    voussoirs of about SIZE m: rings SIZE m wide, cut by rays into pieces about SIZE m long, each ring turned away from
    the rays inside it and from the arms so that joints meet in T's. The walkways are one block wide, cut straight
    across into pieces of about SIZE m. The faces of the network are split exactly on these lines and circles, so the
    joints are smooth, and blocks too small to stand on their own join their neighbour."""
    coarse, pattern = skeleton.mesh, skeleton.pattern
    lines = [Line([*line.start[:2], 0], [*line.end[:2], 0]) for line in lines]  # the graph in plan
    # 1. every face of the pattern: its coarse face and its centre in the (u, v) square of that face
    cells = [(f, [(0, 0), (1, 0), (1, 1), (0, 1)]) for f in coarse.faces()]
    for _ in range(skeleton.density):  # the order in which mesh.subdivided adds the faces
        cells = [(f, [np.mean([c[i - 1], c[i]], axis=0), c[i], np.mean([c[i], c[(i + 1) % len(c)]], axis=0), np.mean(c, axis=0)]) for f, c in cells for i in range(len(c))]
    cell = dict(zip(sorted(pattern.faces()), cells))
    graph = skeleton.graph

    def node_at(point):
        return next(n for n in graph.nodes() if np.allclose(graph.node_coordinates(n)[:2], point[:2]))

    def line_of(face):  # the line of the graph and the side of it of a face of the pattern
        f, c = cell[face]
        vertices = coarse.face_vertices(f)
        i = next(i for i in range(4) if coarse.vertex_attribute(vertices[i], "node") is not None and coarse.vertex_attribute(vertices[(i + 1) % 4], "node") is not None)
        corner = [(0, 0), (1, 0), (1, 1), (0, 1)]
        p, q = np.array(corner[i], float), np.array(corner[(i + 1) % 4], float)
        u = (np.mean(c, axis=0) - p) @ (q - p)
        a, b = (np.array(graph.node_coordinates(coarse.vertex_attribute(vertices[j % 4], "node"))) for j in (i, i + 1))
        x = a * (1 - u) + b * u
        for k, line in enumerate(lines):
            start, end = np.array(line.start), np.array(line.end)
            t = (x - start) @ (end - start) / ((end - start) @ (end - start))
            if -1e-6 < t < 1 + 1e-6 and np.linalg.norm(start + t * (end - start) - x) < 1e-6:
                d, e = (end - start)[:2], (np.array(pattern.face_centroid(face)) - start)[:2]
                return k, 1 if d[0] * e[1] - d[1] * e[0] > 0 else -1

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
        foot = [np.array(network(v)[:2]) for v in pattern.vertices() if (not form.has_vertex(v) or form.vertex_attribute(v, "is_support")) and np.linalg.norm(np.array(pattern.vertex_coordinates(v)[:2]) - leaf) < 1.5]
        widths += [max(np.linalg.norm(a - b) for a in foot for b in foot)] if foot else []
    scale = min(1.0, LEG / max(widths)) if widths else 1.0

    def xyz(v):
        return [scale * x for x in network(v)]

    def plan(v):  # a vertex of the pattern in the plan of the thrust network
        return np.array(xyz(v)[:2])

    # 3. the chains of lines between branches and feet, their spines in the plan of the thrust network
    ends = [tuple(np.round(p[:2], 6)) for line in lines for p in (line.start, line.end)]
    degree = {p: ends.count(p) for p in ends}
    chains, done = [], set()
    for k0 in range(len(lines)):
        if k0 in done:
            continue
        chain = [(k0, 1)]  # walk both ways from a line through points where only two lines meet
        for direction in (1, -1):
            k, sign = k0, direction
            while True:
                point = ends[2 * k + (1 if sign > 0 else 0)]
                if degree[point] != 2:
                    break
                k = next(j for j in range(len(lines)) if j != k and point in ends[2 * j : 2 * j + 2])
                if k == k0:
                    break
                sign = 1 if ends[2 * k] == point else -1
                chain = chain + [(k, sign)] if direction > 0 else [(k, -sign)] + chain
        done.update(k for k, _ in chain)
        chains.append(chain)
    spines, member = [], {}
    for c, chain in enumerate(chains):
        points = []
        for k, sign in chain:
            line = lines[k]
            on = [n for n in graph.nodes() if np.linalg.norm(np.cross(np.array(graph.node_coordinates(n)) - line.start, line.direction)) < 1e-6 and -1e-6 < (np.array(graph.node_coordinates(n)) - line.start) @ line.direction < line.length + 1e-6]
            on.sort(key=lambda n: sign * ((np.array(graph.node_coordinates(n)) - line.start) @ line.direction))
            spine = [next(v for v in coarse.vertices() if coarse.vertex_attribute(v, "node") == n) for n in on]
            points += [plan(v) for v in spine][1 if points else 0 :]
            member[k] = (c, sign)
        spines.append(np.array(points))

    # 4. the branches: three blocks meeting at the node, and rings of voussoirs out to the walkways; a node on a free
    # edge, as on a ring around an opening, has two blocks meeting at it, their joint running in from the edge
    edge = [plan(v) for v in form.vertices() if form.is_vertex_on_boundary(v) or not all(form.face_attribute(f, "_is_loaded") for f in form.vertex_faces(v))]
    openings = [scale * np.array(form.face_centroid(f)[:2]) for f in form.faces() if not form.face_attribute(f, "_is_loaded")]
    branches, cores = [], {}
    for p, count in degree.items():
        if count > 2:
            spine = next(v for v in coarse.vertices() if coarse.vertex_attribute(v, "node") == node_at(p))
            centre = plan(spine)
            reach = max(np.linalg.norm(plan(v) - centre) for f in coarse.vertex_faces(spine) for v in coarse.face_vertices(f))
            rings = max(1, math.ceil((reach - CORE) / SIZE - 0.25))
            nearest = min(edge, key=lambda q: np.linalg.norm(q - centre))
            if np.linalg.norm(nearest - centre) < 0.5 * CORE:  # the joint of the two blocks points away from the opening
                hole = min(openings, key=lambda q: np.linalg.norm(q - centre))
                cores[len(branches)] = (2, math.atan2(*(hole - centre)[::-1]))
            else:
                cores[len(branches)] = (3, None)
            branches.append((centre, p, rings))
    cuts = []  # lines (point, normal), each with the box of the plan where it cuts

    def box(*points, margin=0.05):
        points = np.array(points)
        return points.min(axis=0) - margin, points.max(axis=0) + margin

    def radius(r):  # the outer radius of ring r around a branch; ring 0 is the core, three blocks meeting at the node
        return CORE + r * SIZE

    def sectors(r, i):
        return cores[i][0] if r == 0 else max(3, math.ceil(2 * math.pi * radius(r) / SIZE))

    turn, rays, outlines = {}, {}, {}  # the rays of every ring are turned to lie as far as possible from the rays of
    # the ring inside it and from the arms, so that every joint meets another in a T and never four at a point
    for i, (centre, p, rings) in enumerate(branches):
        arms = [math.atan2(*(np.array(b[:2]) - p)[::-1]) for line in lines for a, b in ((line.start, line.end), (line.end, line.start)) if np.allclose(a[:2], p)]
        inside = []
        for r in range(rings + 1):
            count = sectors(r, i)
            avoid = inside + arms

            def gap(offset):
                angles = offset + 2 * math.pi * np.arange(count) / count
                return min(abs((ray - a + math.pi) % (2 * math.pi) - math.pi) for ray in angles for a in avoid) if avoid else 0.0

            turn[i, r] = cores[i][1] if r == 0 and cores[i][1] is not None else max((2 * math.pi * k / (36 * count) for k in range(36)), key=gap)
            rays[i, r] = inside = [(turn[i, r] + 2 * math.pi * s / count) % (2 * math.pi) for s in range(count)]
            for angle in inside:
                d = np.array([math.cos(angle), math.sin(angle)])
                cuts.append(("line", centre, np.array([-d[1], d[0]]), box(centre + (radius(r - 1) if r else 0.0) * d, centre + radius(r) * d)))
        # the outline of every ring is a polygon through the ends of the rays on it, so every joint is straight
        for r in range(rings + 1):
            angles = sorted(set(rays[i, r]) | set(rays.get((i, r + 1), [])))
            corners = [centre + radius(r) * np.array([math.cos(a), math.sin(a)]) for a in angles]
            outlines[i, r] = (np.array(angles), corners)
            for j, a in enumerate(corners):
                b = corners[(j + 1) % len(corners)]
                normal = np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a)  # outward, the corners turn anticlockwise
                cuts.append(("line", a, normal, box(a, b)))

    def outside(i, r, points):  # how far points lie outside the outline of ring r of branch i
        angles, corners = outlines[i, r]
        centre = branches[i][0]
        theta = np.arctan2(points[:, 1] - centre[1], points[:, 0] - centre[0]) % (2 * math.pi)
        g = []
        for x, t in zip(points, theta):
            j = (np.searchsorted(angles, t) - 1) % len(angles)
            a, b = corners[j], corners[(j + 1) % len(corners)]
            g.append((x - a) @ np.array([b[1] - a[1], a[0] - b[0]]) / np.linalg.norm(b - a))
        return np.array(g)

    radii = {tuple(p): radius(rings) for _, p, rings in branches}

    def along(c):  # the arc length of the spine of a chain at each of its points, and where its pieces begin and end
        points = spines[c]
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
        first, last = ends[2 * chains[c][0][0] + (0 if chains[c][0][1] > 0 else 1)], ends[2 * chains[c][-1][0] + (1 if chains[c][-1][1] > 0 else 0)]
        return s, radii.get(first, 0.0), s[-1] - radii.get(last, 0.0)

    def at(c, length):  # the point and the tangent of the spine of a chain at an arc length
        points = spines[c]
        s, _, _ = along(c)
        i = min(max(np.searchsorted(s, length) - 1, 0), len(points) - 2)
        t = (points[i + 1] - points[i]) / np.linalg.norm(points[i + 1] - points[i])
        return points[i] + (length - s[i]) * t, t

    joints = {}  # the cuts straight across the walkway of a chain, from free edge to free edge
    for c in range(len(chains)):
        s, lo, hi = along(c)
        count = max(1, round((hi - lo) / SIZE))
        piece = (hi - lo) / count
        joints[c] = []
        for i in range(1, count):
            point, t = at(c, lo + piece * i)
            out = np.array([-t[1], t[0]])
            joints[c].append((point, t))
            cuts.append(("line", point, t, box(point - 2.0 * out, point + 2.0 * out)))

    def block(polygon, k, side):  # the block of a piece of a face of line k on one side of it
        points = np.array(polygon)[:, :2]

        def beyond(g):  # the side of a cut that a piece lies on, from the point of it furthest from the cut
            return g[np.argmax(np.abs(g))] > 0

        near = []
        for i, (centre, p, rings) in enumerate(branches):
            if not beyond(outside(i, rings, points)):
                near.append((np.linalg.norm(points - centre, axis=1).mean(), i))
        if near:
            _, i = min(near)
            centre, _, rings = branches[i]
            d = np.linalg.norm(points - centre, axis=1)
            r = sum(1 for k in range(rings) if beyond(outside(i, k, points)))
            off = points[d > 1e-6]  # the node itself has no angle
            angles = np.arctan2(off[:, 1] - centre[1], off[:, 0] - centre[0])
            angles = angles[0] + (angles - angles[0] + math.pi) % (2 * math.pi) - math.pi
            angle = ((angles.min() + angles.max()) / 2) % (2 * math.pi)
            return ("ring", i, r, math.floor((angle - turn[i, r]) % (2 * math.pi) / (2 * math.pi) * sectors(r, i)) % sectors(r, i))
        c, sign = member[k]
        return ("walk", c, sum(1 for point, t in joints[c] if beyond((points - point) @ t)))

    # 5. the faces split on every cut, as triangles of the thrust network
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
        k, side = line_of(origin[face])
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
        pieces += [(polygon, block(polygon, k, side)) for polygon in triangles]

    # 6. one mesh: the points welded, and every point that lies on an edge of a neighbour put into that edge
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
    # 7. blocks too small to stand on their own join the neighbour they share the longest joint with
    while True:
        area = {}
        for f, o in zip(mesh.faces(), owner):
            area[o] = area.get(o, 0.0) + mesh.face_area(f)
        small = min(area, key=area.get)
        if area[small] > 0.3 * SIZE * SIZE or len(area) == 1:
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
    """One closed block per patch of faces: the patch thickened by DEPTH along the vertex normals."""
    points = np.array(mesh.vertices_attributes("xyz"))
    normals = np.array([mesh.vertex_normal(v) for v in mesh.vertices()])
    top, bottom = points + 0.5 * DEPTH * normals, points - 0.5 * DEPTH * normals
    patches = sorted(set(owner), key=str)
    return [solid([mesh.face_vertices(f) for f, o in zip(mesh.faces(), owner) if o == patch], top, bottom) for patch in patches]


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
        normal = np.array(mesh.vertex_normal(v))
        bottom, top = points[v] - 0.5 * DEPTH * normal, points[v] + 0.5 * DEPTH * normal
        sections.append([bottom, bottom + SECTION[1][0] * out] + [points[v] + x * out + y * z for x, y in SECTION[2:-1]] + [top])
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
    for start, end in zip(cuts, cuts[1:]):
        rings = sections[start : end + 1]
        walls.append(loft(rings))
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
    }


def show(bridges, spacing=22.0, columns=3, view=None):
    """The bridges on a grid in compas_viewer: blocks in grey, darker for the balustrades, their
    joints outlined, the tension ties as thin black lines on the ground. `view` is an optional camera target and
    position."""
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    for k, (name, parts) in enumerate(bridges.items()):
        move = Translation.from_vector([spacing * (k % columns), -spacing * (k // columns), 0])
        group = viewer.scene.add_group(name=name)
        for key, shade in (("deck", 70), ("balustrades", 45), ("shoes", 15)):
            for block in parts[key]:
                group.add(block.transformed(move), facecolor=Color.grey().lightened(shade), show_lines=False)
                for edge in block.edges():
                    faces = block.edge_faces(edge)
                    if None not in faces and abs(np.dot(block.face_normal(faces[0]), block.face_normal(faces[1]))) < 0.5:
                        group.add(Line(*block.edge_coordinates(edge)).transformed(move), linecolor=Color.grey().darkened(50), linewidth=1)
        for tie in parts["ties"]:
            group.add(tie.transformed(move), linecolor=Color.black(), linewidth=2)
    rows = (len(bridges) + columns - 1) // columns
    middle = [spacing * (columns - 1) / 2, -spacing * (rows - 1) / 2, 0]
    target, position = view or (middle, [middle[0], middle[1] - 2.5 * spacing, 2.5 * spacing])
    viewer.renderer.camera.target = target
    viewer.renderer.camera.position = position
    viewer.show()


bridges = {name: materialise(skeleton, form, graphs[name]) for name, (skeleton, form, force, scale) in results.items()}
for name, parts in bridges.items():
    print(f"5. {name}: {len(parts['deck'])} deck blocks, {len(parts['balustrades'])} balustrade blocks")

# viewer: the six bridges on the grid of step 4
if SHOW_BRIDGES:
    show(bridges)
