"""Step 6 of the Striatus bridge: ramps, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z: TNA keeps those supports where they are and finds the compression-only network between
them for a given crown height. The deck becomes a smooth ramp from one level to another at the pitch of an ordinary
stair, 30 to 35 degrees over arms about 6 m long, cut into the deck blocks of step 5. On the deck sit ordinary steps,
17 cm risers straight across the walkway, flat treads and open sides with no balustrades; the terraces take the
thrust of the lifted feet.

- stairwell: flights around an open well, two from the ground and two from the upper floor 3.6 m up.
- Y ramp: two arms on the ground, one arm to a terrace 3.6 m up.
- X spiral: four arms at 0, 1.2, 2.4 and 3.6 m.
- H split level: two feet on the ground, two on a terrace 3 m up.
- ring 3 terraces: three legs at 0, 1.8 and 3.6 m around an opening.
- stairwell spiral: flights around an open well from four levels, 0, 1.2, 2.4 and 3.6 m.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 06_skeleton_ramps.py
"""
import math
import os

from compas.datastructures import Mesh
from compas.geometry import Line

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_RAMPS = globals().get("SHOW", True)
SHOW = False
source = open(os.path.join(HERE, "04_skeleton_topologies.py")).read()
exec(source[: source.index("results = ")])  # the functions of step 4: split, ring, thrust_network
source = open(os.path.join(HERE, "05_skeleton_bridges.py")).read()
exec(source[source.index("DEPTH = ") : source.index("bridges = ")])  # the functions of step 5: materialise, show


def leg(angle, length, height, start=(0, 0)):
    """A line in plan from `start` out at `angle`, its leaf at `height`."""
    end = [start[0] + length * math.cos(math.radians(angle)), start[1] + length * math.sin(math.radians(angle)), height]
    return Line([start[0], start[1], 0], end)


# 1. the ramp graphs: (lines with the height of every foot as the z of its leaf, height of the crown), in metres
corners = [polar(3.5, a) for a in (90, 210, 330)]
square = [[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]]  # a stairwell: flights around an open well
ramps = {  # terraces up to 3.6 m over arms about 6 m long, the 30 to 35 degrees of an ordinary stair
    "stairwell": (ring(square, 2)[:4] + [Line(p, [2 * p[0], 2 * p[1], h]) for p, h in zip(square, (0, 0, 3.6, 3.6))], 4.2),
    "Y ramp": ([leg(90, 6, 3.6), leg(210, 6, 0), leg(330, 6, 0)], 4.2),
    "X spiral": ([leg(45 + 90 * k, 6, 1.2 * k) for k in range(4)], 4.2),
    "H split level": ([Line([-3, 0, 0], [3, 0, 0])] + [Line([3 * s, 0, 0], [6 * s, 4 * t, 1.5 * (1 + s)]) for s in (-1, 1) for t in (-1, 1)], 3.6),
    "ring 3 terraces": (ring(corners, 2.2)[:3] + [Line(p, [2.2 * p[0], 2.2 * p[1], 1.8 * k]) for k, p in enumerate(corners)], 4.2),
    "stairwell spiral": (ring(square, 2)[:4] + [Line(p, [2 * p[0], 2 * p[1], 1.2 * k]) for k, p in enumerate(square)], 4.2),
}

# 2. thrust networks with the feet at their heights, then the blocks of step 5
results = {name: thrust_network(lines, zmax) for name, (lines, zmax) in ramps.items()}
RISER = 0.17  # the height of a step, in metres: an ordinary stair of 17 cm risers


def clip(polygon, level, above):
    """The part of a polygon of (point, key, tag) triples whose key is above or below a level; the cut edge is tagged
    None."""
    out = []
    for (p, k, tag), (q, m, _) in zip(polygon, polygon[1:] + polygon[:1]):
        inside, onward = (k >= level) == above or abs(k - level) < 1e-9, (m >= level) == above or abs(m - level) < 1e-9
        if inside:
            out.append((p, k, tag))
        if inside != onward:
            t = (level - k) / (m - k)
            out.append((p + t * (q - p), level, None if inside else tag))
    return out if len(out) > 2 else []


def stairs(mesh, spine):
    """Ordinary steps on the deck, straight across the walkway: every point of the deck is given the height of the
    deck along the spine where it lies (its key), the deck is cut into bands every RISER of that key, and every band
    is a flat tread, a riser where it meets the band below and a side wall along the free edges of the deck."""
    points = np.array(mesh.vertices_attributes("xyz"))
    top = {v: points[i] + 0.5 * DEPTH * np.array(mesh.vertex_normal(v)) for i, v in enumerate(mesh.vertices())}
    spans = [(np.array(line.start[:2]), np.array(line.end[:2])) for line in spine]

    def place(p):  # the nearest line of the spine and how far along it
        found = [(np.linalg.norm(p[:2] - a - np.clip((p[:2] - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * (b - a)), i, np.clip((p[:2] - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * np.linalg.norm(b - a)) for i, (a, b) in enumerate(spans)]
        return min(found)[1:]

    where = {v: place(p) for v, p in top.items()}
    profile = {}  # the height of the deck along every line of the spine, averaged across the walkway every 0.3 m
    for v, (i, s) in where.items():
        profile.setdefault(i, {}).setdefault(round(s / 0.3), []).append(top[v][2])
    key = {}
    for v, (i, s) in where.items():
        stations = sorted(profile[i])
        key[v] = float(np.interp(s, [0.3 * x for x in stations], [np.mean(profile[i][x]) for x in stations]))
    lift = max(top[v][2] - key[v] for v in top)  # all treads raised evenly so that none dips below the deck
    pieces = {}
    for face in mesh.faces():
        vertices = mesh.face_vertices(face)
        for i in range(1, len(vertices) - 1):  # every face as a fan of triangles, its edges tagged as free or not
            corners = [vertices[0], vertices[i], vertices[i + 1]]
            triangle = []
            for k, (u, v) in enumerate(zip(corners, corners[1:] + corners[:1])):
                inner = (k == 0 and i > 1) or (k == 2 and i < len(vertices) - 2)
                triangle.append((top[u], key[u], "free" if not inner and mesh.is_edge_on_boundary((u, v)) else "inner"))
            keys = [k for _, k, _ in triangle]
            for band in range(int(np.floor(min(keys) / RISER)), int(np.ceil(max(keys) / RISER)) + 1):
                piece = clip(clip(triangle, (band - 1) * RISER, True), band * RISER, False)
                if piece:
                    pieces.setdefault(band, []).append(piece)
    polygons = []
    for band, parts in pieces.items():
        low = (band - 1) * RISER
        level = band * RISER + lift
        for piece in parts:
            flat = [[p[0], p[1], level] for p, _, _ in piece]
            polygons.append(flat)
            for (p, k, tag), (q, m, _), a, b in zip(piece, piece[1:] + piece[:1], flat, flat[1:] + flat[:1]):
                riser = tag is None and abs(k - low) < 1e-6 and abs(m - low) < 1e-6
                if (riser or tag == "free") and max(level - p[2], level - q[2]) > 1e-6:
                    polygons.append([list(p), list(q), b, a])
    index, faces = {}, []  # welded, so the edges between treads and risers are shared and outlined
    for polygon in polygons:
        face = []
        for p in polygon:
            k = tuple(np.round(p, 4))
            index.setdefault(k, len(index))
            if not face or face[-1] != index[k]:
                face.append(index[k])
        face = face[:-1] if len(face) > 1 and face[0] == face[-1] else face
        if len(set(face)) > 2:
            faces.append(face)
    return [Mesh.from_vertices_and_faces([list(map(float, k)) for k in index], faces)]


built = {name: materialise(skeleton, form, ramps[name][0]) for name, (skeleton, form, force, scale) in results.items()}
for parts in built.values():
    parts["ties"] = []  # the terraces take the thrust of the lifted feet, so no ties on the ground
    parts["steps"] = stairs(parts["surface"], parts["spine"])  # ordinary stairs on the deck, open at the sides: no balustrades
    parts["balustrades"], parts["shoes"] = [], []
for name, (skeleton, form, force, scale) in results.items():
    edges = list(form.edges_where(_is_edge=True))
    parts = built[name]
    print(f"6. {name}: largest angle {max(form.edges_attribute('_a', keys=edges)):.2f} deg, {len(parts['deck'])} deck blocks, {sum(steps.number_of_faces() for steps in parts['steps'])} faces of steps")

# viewer: the six ramps on a grid, as the bridges of step 5
if SHOW_RAMPS:
    show(built, view=([22, -11, 1], [22, -72, 34]))  # low, to see the rise of the ramps
