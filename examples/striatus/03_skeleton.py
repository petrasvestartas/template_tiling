"""Step 3 of the Striatus bridge: the form diagram designed from scratch with compas_skeleton, then TNA.

Striatus was shaped from a spine graph (Bhooshan et al. 2022, Fig. 9): the lines of the walkway in plan, three branch
nodes and five feet. compas_skeleton turns such a graph into a quad mesh in three moves:

1. SkeletonGraph: the lines, their nodes sorted around each node, and the loops that walk around the graph from leaf to
   leaf. Each loop is offset by `node_width` to the outline of the walkway.
2. SkeletonMesh: one quad between every graph edge and its offset (a coarse mesh of 14 quads here); `leaf_angle` tilts
   the end edges at the feet.
3. pattern: the coarse mesh subdivided `density` times, its outline creased so that it stays sharp: the form diagram.

The pattern goes through TNA as in step 1: supports at the five feet, the free edges relaxed to curves that can be in
equilibrium (relax_boundary_openings), horizontal equilibrium with the dual force diagram, and vertical equilibrium for
the rise of Striatus as built, 2.2 m above the feet. Self-weight only.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 03_skeleton.py
"""
import json
import os

import numpy as np
from compas.colors import Color
from compas.geometry import Line
from compas_skeleton.datastructures import Skeleton
from compas_tna.diagrams import ForceDiagram
from compas_tna.diagrams import FormDiagram
from compas_tna.equilibrium import horizontal_nodal
from compas_tna.equilibrium import relax_boundary_openings
from compas_tna.equilibrium import vertical_from_zmax
from scipy.interpolate import LinearNDInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("STRIATUS_DATA", os.path.join(HERE, "..", "..", "data", "templates", "striatus"))

SHOW = globals().get("SHOW", True)

# 1. the spine graph: three branch nodes and five feet, in metres, read off the plan of Striatus as built
a, b, c = [-5.81, -20.98, 0], [0.82, -18.95, 0], [1.31, -15.75, 0]
feet = [[-8.83, -18.89, 0], [-7.14, -24.42, 0], [4.02, -20.99, 0], [3.66, -14.81, 0], [-0.65, -14.15, 0]]
lines = [Line(a, b), Line(b, c), Line(a, feet[0]), Line(a, feet[1]), Line(b, feet[2]), Line(c, feet[3]), Line(c, feet[4])]

# 2. compas_skeleton: graph, coarse mesh, subdivided pattern
skeleton = Skeleton(lines)
skeleton.node_width = 0.9  # half the width of the walkway at the nodes
skeleton.leaf_angle = 0  # end edges square to the arms
skeleton.density = 2  # two creased subdivisions
coarse = skeleton.mesh
pattern = skeleton.pattern

# 3. form diagram: supports on the end edges at the five feet, loads from a 0.16 m deck at 15 kN/m3
form = FormDiagram.from_mesh(pattern)
for vertex in form.vertices():
    form.vertex_attribute(vertex, "t", 0.16)
for vertex in form.vertices_on_boundary():
    xy = np.array(form.vertex_coordinates(vertex)[:2])
    if min(np.linalg.norm(np.array(foot[:2]) - xy) for foot in feet) < 1.05:
        form.vertex_attribute(vertex, "is_support", True)
form.update_boundaries()  # removes the corners of the end edges, adds the openings along the free edges
supports = list(form.vertices_where(is_support=True))
relax_boundary_openings(form, supports)

# 4. horizontal equilibrium: the dual force diagram, the form diagram allowed to move a little
force = ForceDiagram.from_formdiagram(form)
edges = list(form.edges_where(_is_edge=True))
for edge in edges:
    form.edge_attribute(edge, "lmin", 0.3 * form.edge_length(edge))
for _ in range(40):
    horizontal_nodal(form, force, alpha=95, kmax=200)
angle = max(form.edges_attribute("_a", keys=edges))

# 5. vertical equilibrium: the force scale for a rise of 2.2 m, as built
form, scale = vertical_from_zmax(form, 2.2, density=15.0, kmax=300)

# compared with the deck as built (its feet moved to z = 0)
data = json.load(open(os.path.join(DATA, "striatus_form_diagram.json")))
built = np.array(data["vertices"])
height = LinearNDInterpolator(built[:, :2], built[:, 2] - built[data["supports"], 2].mean())
xyz = np.array(form.vertices_attributes("xyz"))
dz = xyz[:, 2] - height(xyz[:, :2])
print(f"3. skeleton: {len(lines)} lines, coarse mesh {coarse.number_of_faces()} quads, form diagram {pattern.number_of_faces()} quads, {len(supports)} supports")
print(f"   largest angle form / force {angle:.2f} deg, force scale {scale:.2f}")
print(f"   {np.sqrt(np.nanmean(dz ** 2)):.2f} m RMS from the deck as built, where the two overlap in plan")

# viewer: the thrust network; under it the form diagram in plan with the spine graph and the coarse mesh; the force
# diagram beside it; every edge coloured by its horizontal force
if SHOW:
    from compas.geometry import Polyline
    from compas.geometry import Scale
    from compas.geometry import Translation
    from compas_viewer import Viewer

    force_edges = list(force.ordered_edges(form))
    forces = [scale * force.edge_length(edge) for edge in force_edges]
    low, high = min(forces), np.percentile(forces, 99)
    print(f"horizontal forces from {low:.2f} kN (blue) to {high:.2f} kN (red, 99th percentile)")

    def ramp(i):
        i = min(1.0, i)
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    box = form.aabb()
    floor = -3.0
    force_box = force.aabb()
    size = max(box.xsize, box.ysize) / max(force_box.xsize, force_box.ysize)
    to_side = Translation.from_vector([box.xmax + 1.5 - size * force_box.xmin, box.ymin - size * force_box.ymin, floor])
    force = force.transformed(to_side * Scale.from_factors([size, size, size]))

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.camera.target = [box.xmax + 1.0, box.ymin + box.ysize / 2, floor + 1.0]
    viewer.renderer.camera.position = [box.xmax + 1.0, box.ymin - 1.6 * box.xsize, 1.6 * box.xsize]
    graph = viewer.scene.add_group(name="spine graph and coarse mesh")
    for line in lines:
        graph.add(Line([*line.start[:2], floor], [*line.end[:2], floor]), linecolor=Color.black(), linewidth=4)
    for face in coarse.faces():
        points = [[x, y, floor] for x, y, _ in coarse.face_coordinates(face)]
        graph.add(Polyline(points + points[:1]), linecolor=Color.grey().darkened(30), linewidth=2)
    network = viewer.scene.add_group(name="thrust network")
    plan = viewer.scene.add_group(name="form diagram")
    dual = viewer.scene.add_group(name="force diagram")
    for (u, v), (a_, b_), h in zip(edges, force_edges, forces):
        color = ramp((h - low) / (high - low))
        p, q = form.edge_coordinates((u, v))
        network.add(Line(p, q), linecolor=color, linewidth=2)
        plan.add(Line([p[0], p[1], floor], [q[0], q[1], floor]), linecolor=color)
        dual.add(Line(*force.edge_coordinates((a_, b_))), linecolor=color)
    viewer.show()
