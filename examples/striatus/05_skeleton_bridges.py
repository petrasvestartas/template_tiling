"""Step 5 of the Striatus bridge: the bridges of step 4 cut into deck and balustrade blocks, as Striatus.

Each topology of step 4 becomes a bridge in the way Striatus was materialised (Bhooshan et al. 2022, Fig. 10):

1. Deck blocks follow the pattern, not distances. compas_skeleton builds two coarse quads per segment of a line and
   subdivides each into 4 x 4 faces whose rows run straight across the walkway; tracing the subdivision back gives
   every face its line and row. The first two rows of every line at a branch form the node block, a polygon with
   straight sides; the rows between nodes and feet are split evenly into blocks of about four rows (1.5 m). Every block
   is thickened by 0.16 m along the normals of the thrust network. The feet are straight edges on the ground.
2. Balustrades: a plumb wall on every free edge, from foot to foot or around an opening, its section wide at the bottom
   and thin at the top, one side out of the deck for the whole edge. The
   walls are cut halfway between the deck joints along the edge, so the joints are staggered, and every block is
   lofted through its sections, its two end sections being its planar joints.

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
SECTION = np.array([[0.0, -0.08], [0.4, -0.08], [0.12, 1.05], [0.0, 1.05]])  # out of the deck, up, in metres: the inner face plumb over the free edge
ROWS = 4  # rows of faces per deck block, about 1.5 m
NODE_ROWS = 2  # rows of faces of every line at a branch in the block of the branch


def surface(skeleton, form, lines):
    """The thrust network as a mesh of the pattern's faces, and the deck block of every face.

    compas_skeleton builds a coarse mesh of two quads per segment of a line, one on each side of it, and subdivides it
    twice, so every quad becomes a grid of 4 x 4 faces with rows straight across the walkway. Following the subdivision
    back gives every face its line and its row along that line. The first NODE_ROWS rows of every line at a branch are
    the block of that branch, a polygon with straight sides, like the pentagons of Striatus; the rows in between are
    split evenly into blocks of about ROWS rows, each one straight across the walkway."""
    coarse, pattern = skeleton.mesh, skeleton.pattern
    # 1. every face of the pattern: its coarse face and its centre in the (u, v) square of that face
    cells = [(f, [(0, 0), (1, 0), (1, 1), (0, 1)]) for f in coarse.faces()]
    for _ in range(skeleton.density):  # the order in which mesh.subdivided adds the faces
        cells = [(f, [np.mean([c[i - 1], c[i]], axis=0), c[i], np.mean([c[i], c[(i + 1) % len(c)]], axis=0), np.mean(c, axis=0)]) for f, c in cells for i in range(len(c))]
    cell = dict(zip(sorted(pattern.faces()), cells))
    # 2. every line of the graph: its points, its rows and whether its ends are branches
    ends = [p for line in lines for p in (line.start, line.end)]
    branch = [[sum(np.allclose(p, q) for q in ends) > 2 for p in (line.start, line.end)] for line in lines]
    nodes = {key: np.array(skeleton.graph.node_coordinates(key)) for key in skeleton.graph.nodes()}

    def place(face):  # line and row of a face of the pattern
        f, c = cell[face]
        vertices = coarse.face_vertices(f)
        i = next(i for i in range(4) if coarse.vertex_attribute(vertices[i], "node") is not None and coarse.vertex_attribute(vertices[(i + 1) % 4], "node") is not None)
        corner = [(0, 0), (1, 0), (1, 1), (0, 1)]
        p, q = np.array(corner[i], float), np.array(corner[(i + 1) % 4], float)
        s = (np.mean(c, axis=0) - p) @ (q - p)  # 0 at the first spine node of the coarse face, 1 at the second
        x = nodes[coarse.vertex_attribute(vertices[i], "node")] * (1 - s) + nodes[coarse.vertex_attribute(vertices[(i + 1) % 4], "node")] * s
        for k, line in enumerate(lines):
            start, end = np.array(line.start), np.array(line.end)
            t = (x - start) @ (end - start) / ((end - start) @ (end - start))
            if -1e-6 < t < 1 + 1e-6 and np.linalg.norm(start + t * (end - start) - x) < 1e-6:
                rows = 4 * max(1, round(line.length / 1.5))
                return k, min(int(t * rows), rows - 1), rows

    def block(face):
        k, r, rows = place(face)
        if branch[k][0] and r < NODE_ROWS:
            return ("node", tuple(np.round(lines[k].start, 3)))
        if branch[k][1] and r >= rows - NODE_ROWS:
            return ("node", tuple(np.round(lines[k].end, 3)))
        lo, hi = NODE_ROWS * branch[k][0], rows - NODE_ROWS * branch[k][1]
        count = max(1, round((hi - lo) / ROWS))
        return ("line", k, (r - lo) * count // (hi - lo))

    # 3. the mesh of the loaded faces of the form diagram, with the corners of the feet that the form diagram leaves
    # out put back on the ground, so that every foot is a straight edge
    loaded = [face for face in form.faces() if form.face_attribute(face, "_is_loaded")]
    origin = {}
    for face in loaded:
        vertices = set(form.face_vertices(face))
        origin[face] = next(f for f in pattern.vertex_faces(next(iter(vertices))) if vertices <= set(pattern.face_vertices(f)))
    keys = sorted({v for face in loaded for v in pattern.face_vertices(origin[face])})
    index = {vertex: i for i, vertex in enumerate(keys)}
    xyz = [form.vertex_coordinates(v) if form.has_vertex(v) else pattern.vertex_coordinates(v)[:2] + [0.0] for v in keys]
    mesh = Mesh.from_vertices_and_faces(xyz, [[index[v] for v in pattern.face_vertices(origin[f])] for f in loaded])
    supports = {index[v] for v in keys if not form.has_vertex(v) or form.vertex_attribute(v, "is_support")}
    return mesh, [block(origin[face]) for face in loaded], supports


def deck_blocks(mesh, owner):
    """One closed block per coarse face: the patch thickened along the vertex normals."""
    points = np.array(mesh.vertices_attributes("xyz"))
    normals = np.array([mesh.vertex_normal(v) for v in mesh.vertices()])
    top, bottom = points + 0.5 * DEPTH * normals, points - 0.5 * DEPTH * normals
    blocks = []
    for patch in sorted(set(owner), key=str):
        faces = [mesh.face_vertices(f) for f, o in zip(mesh.faces(), owner) if o == patch]
        used = sorted({v for face in faces for v in face})
        index = {v: i for i, v in enumerate(used)}
        count = len(used)
        polygons = [[index[v] for v in face] for face in faces] + [[count + index[v] for v in reversed(face)] for face in faces]
        halfedges = {(a, b) for face in faces for a, b in zip(face, face[1:] + face[:1])}
        polygons += [[index[b], index[a], count + index[a], count + index[b]] for a, b in halfedges if (b, a) not in halfedges]
        blocks.append(Mesh.from_vertices_and_faces([top[v].tolist() for v in used] + [bottom[v].tolist() for v in used], polygons))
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
    sections = [[points[v] + x * out + y * z for x, y in SECTION] for v, (out, z) in zip(chain, frames)]
    # the deck block along every edge of the chain, and the joints where it changes
    face_of = {}
    for f, block in zip(mesh.faces(), owner):
        for a, b in mesh.face_halfedges(f):
            face_of[a, b] = face_of[b, a] = block
    blocks = [face_of[a, b] for a, b in zip(chain, chain[1:])]
    joints = [0] + [i for i in range(1, len(blocks)) if blocks[i] != blocks[i - 1]] + [len(blocks)]
    cuts = sorted({0, n - 1} | {(a + b) // 2 for a, b in zip(joints, joints[1:]) if 0 < (a + b) // 2 < n - 1})
    cuts = [c for i, c in enumerate(cuts) if i == 0 or c == n - 1 or c - cuts[i - 1] >= 2]
    if len(cuts) > 2 and cuts[-1] - cuts[-2] < 2:
        cuts.pop(-2)
    walls = []
    for start, end in zip(cuts, cuts[1:]):
        rings = sections[start : end + 1]
        count = len(SECTION)
        polygons = []
        for r in range(len(rings) - 1):
            p, q = r * count, (r + 1) * count
            polygons += [[p + i, p + (i + 1) % count, q + (i + 1) % count, q + i] for i in range(count)]
        polygons += [list(range(count))[::-1], list(range((len(rings) - 1) * count, len(rings) * count))]
        walls.append(Mesh.from_vertices_and_faces([p.tolist() for ring in rings for p in ring], polygons))
    return walls


bridges = {}
for name, (skeleton, form, force, scale) in results.items():
    mesh, owner, supports = surface(skeleton, form, graphs[name])
    deck = deck_blocks(mesh, owner)
    walls = [block for chain in free_edges(mesh, supports) for block in balustrade_blocks(mesh, chain, owner)]
    bridges[name] = deck, walls
    print(f"5. {name}: {len(deck)} deck blocks, {len(walls)} balustrade blocks, {len(deck) + len(walls)} in all")

# viewer: the six bridges on the grid of step 4, deck and balustrade blocks in grey with their joints outlined
if SHOW_BRIDGES:
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    spacing = 22.0
    for k, (name, (deck, walls)) in enumerate(bridges.items()):
        move = Translation.from_vector([spacing * (k % 3), -spacing * (k // 3), 0])
        group = viewer.scene.add_group(name=name)
        for block, shade in [(b, 70) for b in deck] + [(b, 45) for b in walls]:
            group.add(block.transformed(move), facecolor=Color.grey().lightened(shade), show_lines=False)
            for u, v in block.edges():
                if len(block.edge_faces((u, v))) == 2 and block.edge_faces((u, v)) and abs(np.dot(block.face_normal(block.edge_faces((u, v))[0]), block.face_normal(block.edge_faces((u, v))[1]))) < 0.5:
                    group.add(Line(*block.edge_coordinates((u, v))).transformed(move), linecolor=Color.grey().darkened(50), linewidth=1)
    viewer.renderer.camera.target = [spacing, -spacing / 2, 0]
    viewer.renderer.camera.position = [spacing, -3.0 * spacing, 3.0 * spacing]
    viewer.show()
