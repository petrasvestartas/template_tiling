"""Step 2 of the Striatus bridge: the deck and balustrade blocks rebuilt from the thrust network of step 1.

Bhooshan et al. 2022 cut the deck into blocks on the form-found surface: each block is a patch of faces of the design
mesh, thickened along the surface normals to its extrados and intrados, its side faces running along the normals so
that the joints stand perpendicular to the thrust (stereotomy, Figs. 5 and 6). This script does the same on the thrust
network of step 1: the 16 printed deck blocks of the model as built (64 faces each, data["blocks"]), thickened by the deck's
depth as built (data["depth"], top to bottom of the blocks), and the same blocks cut from the deck's middle surface as
built for comparison. The joints follow the normals and are not planarised, unlike the printed blocks.
The 37 balustrade blocks stand on the free edges of the deck, staggered against the 16 deck blocks: 53 printed blocks
in all, as in the papers. Each is lofted through its cross sections as built (data["balustrades"]: the outlines at
133 deck nodes on the free edges and the chain of nodes of every block, its two ends being its joints) and carried onto
the thrust network by the rigid motion of the deck around each section, so their joints stay planar.
It prints how far the rebuilt blocks are from the blocks as built and whether the thrust network stays inside the deck.

    pip install compas compas_tna compas_viewer
    python 02_blocks.py
"""
import os

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_BLOCKS = globals().get("SHOW", True)
SHOW = False
exec(open(os.path.join(HERE, "01_tna_form_finding.py")).read())  # leaves form, force, data, built, scale, edges

faces = data["faces"]
depth = np.array(data["depth"])

# 1. the thrust surface: step 1's thrust network, its support corners at their height as built
thrust = built.copy()
for vertex in form.vertices():
    thrust[vertex] = form.vertex_coordinates(vertex)


def normals(points):
    """Unit vertex normals of the deck surface through these points."""
    surface = Mesh.from_vertices_and_faces(points.tolist(), faces)
    return np.array([surface.vertex_normal(vertex) for vertex in surface.vertices()])


# 2. extrados and intrados: the surface moved half the depth up and down along its normals
def envelope(points):
    n = normals(points)
    return points + 0.5 * depth[:, None] * n, points - 0.5 * depth[:, None] * n


def block(top, bottom, patch):
    """One closed block: extrados and intrados of a patch of faces, side faces along the normals on its outline.
    Returns the block and its outline on the extrados and the intrados, as pairs of points."""
    used = sorted({vertex for face in patch for vertex in faces[face]})
    index = {vertex: i for i, vertex in enumerate(used)}
    count = len(used)
    vertices = [top[v].tolist() for v in used] + [bottom[v].tolist() for v in used]
    polygons = [[index[v] for v in faces[face]] for face in patch]
    polygons += [[count + index[v] for v in reversed(faces[face])] for face in patch]
    halfedges = {(a, b) for face in patch for a, b in zip(faces[face], faces[face][1:] + faces[face][:1])}
    outline = []
    for a, b in halfedges:
        if (b, a) not in halfedges:  # on the outline of the patch: a joint with the next block or a free edge
            polygons.append([index[b], index[a], count + index[a], count + index[b]])
            outline += [(top[a], top[b]), (bottom[a], bottom[b])]
    return Mesh.from_vertices_and_faces(vertices, polygons), outline


top, bottom = envelope(thrust)
built_top, built_bottom = envelope(built)
rebuilt = [block(top, bottom, patch) for patch in data["blocks"]]
as_built = [block(built_top, built_bottom, patch) for patch in data["blocks"]]

# 3. balustrades: 37 printed blocks on the free edges, staggered against the deck blocks. Each is lofted through its
# cross sections as built, from one planar end joint to the other (3 or 4 segments of the model as built, so 4 or 5
# sections). On the thrust surface every section moves with the deck around it: the rigid motion (rotation and translation) that best maps the
# deck nodes within eight rings of the joint's node as built onto the thrust network, so a joint stays planar and the
# two blocks that share it stay closed.
joints = {int(v): np.array(points) for v, points in data["balustrades"]["joints"].items()}
deck = Mesh.from_vertices_and_faces(built.tolist(), faces)


def motion(vertex, rings=8):
    """Rotation and translation of the deck patch around a node, from the deck as built to the thrust network."""
    near = {vertex}
    for _ in range(rings):
        near |= {u for w in near for u in deck.vertex_neighbors(w)}
    a, b = built[sorted(near)], thrust[sorted(near)]
    u, _, vt = np.linalg.svd((a - a.mean(axis=0)).T @ (b - b.mean(axis=0)))
    rotation = vt.T @ np.diag([1, 1, np.sign(np.linalg.det(vt.T @ u.T))]) @ u.T
    return rotation, b.mean(axis=0) - rotation @ a.mean(axis=0)


def matched(outlines):
    """Joint outlines with the same number of points: each sampled at the corners of all, by length along it."""
    if len({len(p) for p in outlines}) == 1:
        return outlines
    closed = [np.vstack([p, p[:1]]) for p in outlines]
    lengths = [np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))] for c in closed]
    lengths = [s / s[-1] for s in lengths]
    u = np.unique(np.round(np.hstack([s[:-1] for s in lengths]), 6))
    return [np.array([np.interp(u, s, c[:, k]) for k in range(3)]).T for c, s in zip(closed, lengths)]


def balustrade(sections):
    """One printed balustrade block: its cross sections lofted with quads, capped with its two end joints."""
    rings = matched(sections)
    count = len(rings[0])
    polygons = []
    for r in range(len(rings) - 1):
        a, b = r * count, (r + 1) * count
        polygons += [[a + i, a + (i + 1) % count, b + (i + 1) % count, b + i] for i in range(count)]
    polygons += [list(range(count))[::-1], list(range((len(rings) - 1) * count, len(rings) * count))]
    return Mesh.from_vertices_and_faces(np.vstack(rings).tolist(), polygons)


moved = {}
for vertex, points in joints.items():
    rotation, translation = motion(vertex)
    moved[vertex] = points @ rotation.T + translation
chains = data["balustrades"]["blocks"]
rebuilt_balustrades = [balustrade([moved[v] for v in chain]) for chain in chains]
built_balustrades = [balustrade([joints[v] for v in chain]) for chain in chains]


def flatness(meshes):
    """Largest distance of a joint corner to the plane of its joint, over all balustrade blocks, in mm."""
    joint_faces = [np.array(m.face_coordinates(f)) for m in meshes for f in list(m.faces())[-2:]]
    corners = [p - p.mean(axis=0) for p in joint_faces]
    return 1000 * max(np.abs(c @ np.linalg.svd(c)[2][2]).max() for c in corners)


# 4. checks: distance of every rebuilt block corner to the block as built, flat joints, the thrust inside the deck
gap = np.linalg.norm(np.vstack([top - built_top, bottom - built_bottom]), axis=1)
offset = np.abs(np.einsum("ij,ij->i", thrust - built, normals(built)))
inside = offset <= 0.5 * depth + 1e-9
corners = np.vstack([np.array(m.vertices_attributes("xyz")) - np.array(n.vertices_attributes("xyz")) for m, n in zip(rebuilt_balustrades, built_balustrades)])
gap_b = np.linalg.norm(corners, axis=1)
interior = [v for v in range(len(built)) if v not in set(data["supports"])]
print(f"2. blocks: {len(rebuilt)} deck blocks, {sum(m.number_of_faces() for m, _ in rebuilt)} faces")
print(f"   rebuilt from the thrust network: {np.sqrt(np.mean(gap ** 2)):.3f} m RMS ({gap.max():.2f} m at most) from the blocks as built")
print(f"   {len(chains)} balustrade blocks: {np.sqrt(np.mean(gap_b ** 2)):.3f} m RMS ({gap_b.max():.2f} m at most) from the balustrades as built")
print(f"   joints planar to {flatness(rebuilt_balustrades):.1f} mm, as built {flatness(built_balustrades):.1f} mm")
print(f"   thrust network inside the deck as built at {100 * inside[interior].mean():.0f} % of its nodes")

# viewer: the blocks as built above, the blocks rebuilt from the thrust network below, with the thrust network
# coloured by its horizontal force
if SHOW_BLOCKS:
    from compas.geometry import Line
    from compas.geometry import Translation
    from compas_viewer import Viewer

    force_edges = list(force.ordered_edges(form))
    forces = [scale * force.edge_length(edge) for edge in force_edges]
    low, high = min(forces), np.percentile(forces, 99)

    def ramp(i):
        i = min(1.0, i)
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    box = form.aabb()
    shift = Translation.from_vector([0, 0, -(box.zsize + 3.5)])  # the rebuilt blocks under the blocks as built
    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    middle = [box.xmin + box.xsize / 2, box.ymin + box.ysize / 2, box.zmin - 1.0]
    viewer.renderer.camera.target = middle
    viewer.renderer.camera.position = [middle[0] + 0.3 * box.xsize, middle[1] - 1.05 * box.xsize, middle[2] + 0.6 * box.xsize]
    above = viewer.scene.add_group(name="blocks as built")
    below = viewer.scene.add_group(name="blocks from the thrust network")

    for group, blocks, move in ((above, as_built, Translation()), (below, rebuilt, shift)):
        for mesh, outline in blocks:
            group.add(mesh.transformed(move), facecolor=Color.grey().lightened(70), show_lines=False, opacity=0.6)
            for a, b in outline:
                group.add(Line(a, b).transformed(move), linecolor=Color.grey().darkened(40), linewidth=2)
    for group, blocks, move in ((above, built_balustrades, Translation()), (below, rebuilt_balustrades, shift)):
        for mesh in blocks:
            group.add(mesh.transformed(move), facecolor=Color.grey().lightened(50), linecolor=Color.grey().darkened(40), show_lines=False, opacity=0.6)
            for f in list(mesh.faces())[-2:]:  # the two joints of every balustrade block
                points = mesh.face_coordinates(f)
                for a, b in zip(points, points[1:] + points[:1]):
                    group.add(Line(a, b).transformed(move), linecolor=Color.grey().darkened(40), linewidth=2)
    for (u, v), h in zip(edges, forces):
        a, b = form.edge_coordinates((u, v))
        below.add(Line(a, b).transformed(shift), linecolor=ramp((h - low) / (high - low)), linewidth=2)
    viewer.show()
