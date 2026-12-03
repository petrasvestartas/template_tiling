"""Step 7 of the Armadillo vault: the fitted thrust network inside the 399 stones of compas_dem, in section.

Step 3 fits the network into the stones and prints how many nodes are inside. Here the stones are cut open so it can be
seen: every stone is sliced by a vertical plane (compas Mesh.slice), the half in front of the plane is left out, and
the network is drawn as in RhinoVAULT, pipes with radius and colour by force. Where the plane cuts, the pipes run
through the thickness of the stones. CUT picks the plane:

- "x": along the leg, through the crown, the touchdown D and the arch between B and C;
- "y": across both openings, from support C to support B;
- "none": all stones, transparent.

    pip install compas compas_dem compas_tna compas_viewer scipy
    python 07_network_in_stones.py
"""
import os
import runpy

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Plane
from compas_viewer import Viewer

HERE = os.path.dirname(os.path.abspath(__file__))
CUT = globals().get("CUT", "x")

# step 3: the fitted network, its force diagram and the stones
step3 = runpy.run_path(os.path.join(HERE, "03_best_fit_tna.py"), init_globals={"SHOW": False})
form, force, stones, edges = step3["form"], step3["force"], step3["stones"], step3["edges"]

STOPS = [(0.0, (0.60, 0.76, 0.92)), (0.25, (0.40, 0.75, 0.85)), (0.45, (0.58, 0.82, 0.18)), (0.65, (0.95, 0.85, 0.08)), (0.85, (0.96, 0.50, 0.10)), (1.0, (0.90, 0.10, 0.15))]

def rhinovault(i):
    """RhinoVAULT force colours: pale blue for the lowest force, through green and yellow to red for the highest."""
    i = float(np.clip(i, 0.0, 1.0))
    for (a, ca), (b, cb) in zip(STOPS, STOPS[1:]):
        if i <= b:
            return Color(*(np.array(ca) + (i - a) / (b - a) * (np.array(cb) - np.array(ca))))

def pipes(lines, radii, sides=10):
    """one mesh of pipes, a cylinder of its own radius around every line."""
    vertices, faces = [], []
    angle = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    for (a, b), r in zip(lines, radii):
        a, b = np.array(a), np.array(b)
        w = (b - a) / np.linalg.norm(b - a)
        u = np.cross(w, [0, 0, 1] if abs(w[2]) < 0.9 else [1, 0, 0])
        u /= np.linalg.norm(u)
        ring = r * (np.outer(np.cos(angle), u) + np.outer(np.sin(angle), np.cross(w, u)))
        n = len(vertices)
        vertices += (a + ring).tolist() + (b + ring).tolist()
        faces += [[n + i, n + (i + 1) % sides, n + sides + (i + 1) % sides, n + sides + i] for i in range(sides)]
        faces += [list(range(n + sides - 1, n - 1, -1)), list(range(n + sides, n + 2 * sides))]
    return Mesh.from_vertices_and_faces(vertices, faces)


# 1. forces: pipe section proportional to the horizontal force, as in step 3
forces = np.array([force.edge_length(edge) for edge in force.ordered_edges(form)])
level = np.sqrt(np.minimum(forces / np.percentile(forces, 99.5), 1.0))
LEVELS = 16
band = np.minimum((level * LEVELS).astype(int), LEVELS - 1)

# 2. the cut: a vertical plane through the middle of the supports, the stones sliced, the near half left out
box = form.aabb()
supports = np.array(form.vertices_attributes("xyz", keys=list(form.vertices_where(is_support=True))))
center = [float(supports[:, 0].mean()), box.ymin + 0.25 * box.ysize, 0.0]
axis = {"x": 0, "y": 1}.get(CUT)
kept, faces_cut = [], []
normal = [0.0, 0.0, 0.0]
if axis is not None:
    normal[axis] = 1.0
    behind = [c + 0.03 * n for c, n in zip(center, normal)]
for stone in stones:
    if axis is None:
        kept.append(stone)
        continue
    side = np.array(stone.vertices_attributes("xyz"))[:, axis] - center[axis]
    if side.min() >= 0:
        kept.append(stone)
    elif side.max() > 0:
        halves = stone.slice(Plane(center, normal))
        if halves:
            kept.append(halves[0])
            slab = halves[0].slice(Plane(behind, normal))     # a 3 cm slab at the cut, drawn dark: the section
            if slab:
                faces_cut.append(slab[1])

# 3. the network behind the plane, its edges clipped at the plane
lines = []
for edge in edges:
    a, b = (np.array(point) for point in form.edge_coordinates(edge))
    if axis is not None:
        da, db = a[axis] - center[axis], b[axis] - center[axis]
        if max(da, db) <= 0:
            lines.append(None)
            continue
        if da < 0:
            a = a + (b - a) * da / (da - db)
        if db < 0:
            b = b + (a - b) * db / (db - da)
    lines.append((a, b))

# viewer: the cut stones in grey, the section dark, the network in RhinoVAULT pipes, seen square onto the cut
viewer = Viewer()
middle = [box.xmin + box.xsize / 2, box.ymin + box.ysize / 2, 1.8]
viewer.renderer.camera.target = middle
viewer.renderer.camera.position = {0: [middle[0] - 24.0, middle[1], 5.0], 1: [middle[0], middle[1] - 24.0, 5.0]}.get(axis, [middle[0], middle[1] - 16.0, 14.0])
group = viewer.scene.add_group(name="stones")
for stone in kept:
    group.add(stone, facecolor=Color.grey().lightened(60), linecolor=Color.grey().lightened(20), opacity=0.35)
section = viewer.scene.add_group(name="section")
for slab in faces_cut:
    section.add(slab, facecolor=Color.grey().darkened(20), show_lines=False)
network = viewer.scene.add_group(name="thrust network")
for n in range(LEVELS):
    members = [(line, i) for line, i, b in zip(lines, level, band) if b == n and line is not None]
    if members:
        network.add(pipes([line for line, _ in members], [max(0.008, 0.035 * i) for _, i in members]), facecolor=rhinovault((n + 0.5) / LEVELS), show_lines=False)
viewer.show()
