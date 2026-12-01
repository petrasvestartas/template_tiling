"""Step 1 of the MADA ribbed tile vault (Block et al., FABRICATE 2014): TNA form finding with compas_tna.

The form diagram is the traced one in data/templates/mada/mada_form_diagram.json: 101 nodes, the closing lines between
supports, 19 supports with their heights, two octagonal openings, the force densities q of the reciprocal pair and the
bounds lmin / hmin. The script runs top to bottom and leaves the thrust network `form` and the force diagram `force`.
Step 2 runs this script for them with SHOW = False, so the viewer stays closed.

    pip install compas compas_tna compas_viewer
    python 01_tna_form_finding.py
"""
import json
import os

import numpy as np
from compas.colors import Color
from compas_tna.diagrams import ForceDiagram
from compas_tna.diagrams import FormDiagram
from compas_tna.equilibrium import horizontal_nodal
from compas_tna.equilibrium import vertical_from_zmax

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("MADA_DATA", os.path.join(HERE, "..", "..", "data", "templates", "mada"))

SHOW = globals().get("SHOW", True)                    # False when a later step runs this script for its result

data = json.load(open(os.path.join(DATA, "mada_form_diagram.json")))
nodes = data["nodes"]

# 1. pattern: the traced edges and the closing lines between neighbouring supports
lines = [[[*nodes[u], 0.0], [*nodes[v], 0.0]] for u, v in data["edges"] + data["support_closing_edges"]]
form = FormDiagram.from_lines(lines)
key = {tuple(round(c, 6) for c in form.vertex_coordinates(v)[:2]): v for v in form.vertices()}
vertex = [key[(round(x, 6), round(y, 6))] for x, y in nodes]
node = {v: i for i, v in enumerate(vertex)}

# 2. supports with their heights; a support on an opening is set after step 3, since update_boundaries
#    drops an opening with exactly one support
on_opening = {i for opening in data["openings"] for i in opening}
for i, support in data["supports"].items():
    if int(i) not in on_opening:
        form.vertex_attributes(vertex[int(i)], ["is_support", "z"], [True, support["z"]])

# 3. openings: the two octagons carry no load
openings = [set(opening) for opening in data["openings"]]
for face in list(form.faces()):
    if {node[v] for v in form.face_vertices(face)} in openings:
        form.face_attribute(face, "_is_loaded", False)
form.update_boundaries()
for i, support in data["supports"].items():
    if int(i) in on_opening:
        form.vertex_attributes(vertex[int(i)], ["is_support", "z"], [True, support["z"]])

# 4. force diagram: the dual, placed from the force densities q of the reciprocal pair
force = ForceDiagram.from_formdiagram(form)
edges = list(form.edges_where(_is_edge=True))
edge_index = {}
for n, (u, v) in enumerate(data["edges"]):
    edge_index[(vertex[u], vertex[v])] = edge_index[(vertex[v], vertex[u])] = n
index = [edge_index[edge] for edge in edges]
k_i = form.vertex_index()
xy = np.array(form.vertices_attributes("xy"))
force_k_i = force.vertex_index()
force_edges = [[force_k_i[a], force_k_i[b]] for a, b in force.ordered_edges(form)]
A = np.zeros((2 * len(force_edges) + 2, 2 * len(force_k_i)))
b = np.zeros(2 * len(force_edges) + 2)
for r, ((i, j), (u, v), n) in enumerate(zip(force_edges, edges, index)):
    du, dv = (xy[k_i[v]] - xy[k_i[u]]) * data["q"][n]
    A[2 * r, 2 * j], A[2 * r, 2 * i], b[2 * r] = 1, -1, du
    A[2 * r + 1, 2 * j + 1], A[2 * r + 1, 2 * i + 1], b[2 * r + 1] = 1, -1, dv
A[-2, 0] = A[-1, 1] = 1
solution = np.linalg.lstsq(A, b, rcond=None)[0].reshape(-1, 2)
for key_, i in force_k_i.items():
    force.vertex_attributes(key_, "xy", [solution[i, 1], -solution[i, 0]])

# 5. bounds: lmin on every form edge and hmin on every force edge, so nothing collapses
for edge, n in zip(edges, index):
    form.edge_attributes(edge, ["lmin", "hmin"], [data["lmin"][n], data["hmin"][n]])

# 6. horizontal equilibrium: every form edge parallel to its force edge
for alpha in (100, 50):
    horizontal_nodal(form, force, alpha=alpha, kmax=500)
angle = max(form.edges_attribute("_a", keys=edges))

# 7. vertical equilibrium: the force scale that lifts the crown to zmax
form, scale = vertical_from_zmax(form, data["zmax"], kmax=300, xtol=1e-4, rtol=1e-6)
force.attributes["scale"] = scale
print(f"1. TNA: largest angle form / force {angle:.3f} deg, crown {max(form.vertices_attribute('z')):.2f} m")

# viewer: thrust network, form diagram in plan and the force diagram beside it
if SHOW:
    from compas.geometry import Line
    from compas.geometry import Scale
    from compas.geometry import Translation
    from compas_viewer import Viewer
    from compas_viewer.scene import Tag

    # colours: one ramp from the lowest to the highest horizontal force, the same on a form edge and its force edge
    edges = list(form.edges_where(_is_edge=True))
    force_edges = list(force.ordered_edges(form))
    scale = force.attributes["scale"]
    forces = [scale * force.edge_length(edge) for edge in force_edges]
    low, high = min(forces), max(forces)
    def ramp(i):
        """compas Color.from_i, blue low to red high, its bright yellow darkened a little so it reads on white."""
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    colors = [ramp((h - low) / (high - low)) for h in forces]
    print(f"horizontal forces from {low:.3f} (blue) to {high:.3f} (red), self-weight density 1")

    box = form.aabb()
    force_box = force.aabb()
    size = max(box.xsize, box.ysize) / max(force_box.xsize, force_box.ysize)
    to_side = Translation.from_vector([box.xmax + 1.0 - size * force_box.xmin, box.ymin - size * force_box.ymin, 0.0])
    force = force.transformed(to_side * Scale.from_factors([size, size, size]))

    viewer = Viewer()
    viewer.renderer.camera.target = [box.xmax + 0.5, box.ymin + box.ysize / 2, 0.0]
    viewer.renderer.camera.position = [box.xmax + 0.5, box.ymin - 1.6 * box.xsize, 1.4 * box.xsize]
    network = viewer.scene.add_group(name="thrust network")
    plan = viewer.scene.add_group(name="form diagram")
    dual = viewer.scene.add_group(name="force diagram")
    for (u, v), (a_, b_), color in zip(edges, force_edges, colors):
        a, b = form.edge_coordinates((u, v))
        network.add(Line(a, b), linecolor=color, linewidth=3)
        plan.add(Line([a[0], a[1], 0.0], [b[0], b[1], 0.0]), linecolor=color)
        dual.add(Line(*force.edge_coordinates((a_, b_))), linecolor=color, linewidth=2)

    # legend: the ramp under the force diagram, with its two ends
    legend = viewer.scene.add_group(name=f"legend {low:.3f} - {high:.3f}")
    x0, y0, width = box.xmax + 1.0, box.ymin - 0.8, 0.6 * box.xsize
    for i in range(20):
        start, end = x0 + width * i / 20, x0 + width * (i + 1) / 20
        legend.add(Line([start, y0, 0.0], [end, y0, 0.0]), linecolor=ramp(i / 19), linewidth=8)
    legend.add(Tag(f"{low:.3f}", [x0 - 1.0, y0, 0.0]))
    legend.add(Tag(f"{high:.3f}", [x0 + width + 0.1, y0, 0.0]))
    viewer.show()
