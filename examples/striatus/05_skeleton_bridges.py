"""Step 5 of the Striatus bridge: the bridges of step 4 cut into deck and balustrade blocks, as Striatus.

Each topology of step 4 becomes a bridge in the way Striatus was materialised (Bhooshan et al. 2022, Fig. 10):

1. Deck blocks: the fan of faces around every branch node and two rings around it are one
   block, and every two rows of faces across the walkway,
   counted from the nearest branch or support, are one block. Each block is thickened by 0.16 m along the normals of the thrust network, its sides along the normals.
2. Balustrades: a wall on every free edge of the deck, from support to support: a cross section in the frame of the
   deck at every edge node, wide at the bottom and thin at the top, leaning out. The walls are cut every 4 edges,
   shifted by 2 so that their joints are staggered against the deck blocks, and every block is lofted through its
   sections, its two end sections being its planar joints.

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
SECTION = np.array([[-0.05, 0.0], [0.5, 0.0], [0.25, 1.05], [0.15, 1.05]])  # b (out of the deck), n (up), in metres
STRIDE, SHIFT = 4, 2  # balustrade blocks every 4 edges, shifted by 2
ROWS = 2  # rows of faces per deck block
NODE_RINGS = 2  # rings of faces around a branch node in its block


def surface(skeleton, form, lines):
    """The thrust network as a mesh of the pattern's faces, and the deck block of every face: the fan of faces around
    every branch node is one block, and the rest are the rows of faces across the walkway, counted from the nearest
    branch block or support, every ROWS rows one block, as the deck of Striatus."""
    pattern = skeleton.pattern
    index = {vertex: i for i, vertex in enumerate(pattern.vertices())}
    faces = [[index[v] for v in pattern.face_vertices(face)] for face in pattern.faces()]
    mesh = Mesh.from_vertices_and_faces([form.vertex_coordinates(v) for v in pattern.vertices()], faces)
    xy = np.array(mesh.vertices_attributes("xy"))
    ends = [np.array(p[:2]) for line in lines for p in (line.start, line.end)]
    branches = [p for p in ends if sum(np.allclose(p, q) for q in ends) > 2]
    supports = {index[v] for v in pattern.vertices() if form.vertex_attribute(v, "is_support")}
    owner, row, front = {}, {}, []
    for k, p in enumerate(branches):  # the fan of faces around the vertex at the branch node
        centre = int(np.argmin(np.linalg.norm(xy - p, axis=1)))
        for face in mesh.vertex_faces(centre):
            owner[face], row[face] = ("node", k), 0
            front.append(face)
    for face in mesh.faces():  # the first row at every foot
        if face not in owner and supports.intersection(mesh.face_vertices(face)):
            foot = int(np.argmin([np.linalg.norm(e - np.array(mesh.face_centroid(face)[:2])) for e in ends]))
            owner[face], row[face] = ("foot", foot), 1
            front.append(face)
    while front:  # rows of faces, one ring of faces at a time
        step = []
        for face in front:
            for other in {f for v in mesh.face_vertices(face) for f in mesh.vertex_faces(v)}:  # across edges and corners
                if other not in owner:
                    owner[other], row[other] = owner[face], row[face] + 1
                    step.append(other)
        front = step
    blocks = []
    for face in mesh.faces():
        kind, k = owner[face]
        near = kind == "node" and row[face] <= NODE_RINGS  # the node block: the fan and the rings around it
        blocks.append((kind, k, 0 if near else (row[face] + 1) // ROWS + 1))
    return mesh, blocks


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


def free_edges(mesh, form):
    """The free edges of the deck as chains of vertices from support to support."""
    supports = {i for i, v in enumerate(form.vertices()) if form.vertex_attribute(v, "is_support")}
    chains = []
    for loop in mesh.vertices_on_boundaries():
        loop = loop[:-1] if loop[0] == loop[-1] else loop
        if not supports.intersection(loop):
            chains.append(loop + loop[:1])
            continue
        k = next(i for i, v in enumerate(loop) if v in supports)
        loop = loop[k:] + loop[:k] + loop[k : k + 1]
        chain = []
        for v in loop:
            chain.append(v)
            if v in supports:
                if len(chain) > 2:
                    chains.append(chain)
                chain = [v]
    return chains


def balustrade_blocks(mesh, chain):
    """The wall on one free edge, cut every STRIDE edges, shifted by SHIFT, each block lofted through its sections."""
    points = np.array(mesh.vertices_attributes("xyz"))
    sections = []
    for i, v in enumerate(chain):
        a, b = points[chain[max(i - 1, 0)]], points[chain[min(i + 1, len(chain) - 1)]]
        t = (b - a) / np.linalg.norm(b - a)
        n = np.array(mesh.vertex_normal(v))
        n -= t * (n @ t)
        n /= np.linalg.norm(n)
        out = np.cross(n, t)
        inner = np.mean([mesh.face_centroid(f) for f in mesh.vertex_faces(v)], axis=0)
        if out @ (points[v] - inner) < 0:
            out = -out
        sections.append([points[v] + x * out + y * n for x, y in SECTION])
    cuts = sorted({0, len(chain) - 1} | set(range(SHIFT, len(chain) - 1, STRIDE)))
    blocks = []
    for start, end in zip(cuts, cuts[1:]):
        rings = sections[start : end + 1]
        count = len(SECTION)
        polygons = []
        for r in range(len(rings) - 1):
            p, q = r * count, (r + 1) * count
            polygons += [[p + i, p + (i + 1) % count, q + (i + 1) % count, q + i] for i in range(count)]
        polygons += [list(range(count))[::-1], list(range((len(rings) - 1) * count, len(rings) * count))]
        blocks.append(Mesh.from_vertices_and_faces([p.tolist() for ring in rings for p in ring], polygons))
    return blocks


bridges = {}
for name, (skeleton, form, force, scale) in results.items():
    mesh, owner = surface(skeleton, form, graphs[name])
    deck = deck_blocks(mesh, owner)
    walls = [block for chain in free_edges(mesh, form) for block in balustrade_blocks(mesh, chain)]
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
                if len(block.edge_faces((u, v))) == 2 and block.edge_faces((u, v)) and abs(np.dot(block.face_normal(block.edge_faces((u, v))[0]), block.face_normal(block.edge_faces((u, v))[1]))) < 0.9:
                    group.add(Line(*block.edge_coordinates((u, v))).transformed(move), linecolor=Color.grey().darkened(50), linewidth=1)
    viewer.renderer.camera.target = [spacing, -spacing / 2, 0]
    viewer.renderer.camera.position = [spacing, -2.6 * spacing, 2.2 * spacing]
    viewer.show()
