"""Step 1 of the Striatus bridge (Block Research Group and ZHA CODE, Venice 2021): TNA form finding with compas_tna.

The form diagram is the plan of the deck as built: the middle surface of the 16 deck blocks of Striatus, 256 quads
subdivided once (1173 nodes, 1024 faces), stored in data/templates/striatus/striatus_form_diagram.json with the
as-built heights, the deck thickness and the weight of the 128 balustrade blocks, which hangs on the open edges of the
deck. The five arm ends rest on the steel supports (45 nodes). As in Dell'Endice et al. 2023, the deck is a thrust
network on its own: the balustrades are not part of the network, only their weight.
Horizontal equilibrium starts from the dual force diagram and lets the form diagram move a little, so form and force
edges turn parallel. The force scale of the vertical equilibrium is the least-squares fit to the as-built deck.
The script runs top to bottom and leaves the thrust network `form` and the force diagram `force`.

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
from compas_tna.equilibrium import vertical_from_q
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("STRIATUS_DATA", os.path.join(HERE, "..", "..", "data", "templates", "striatus"))

SHOW = globals().get("SHOW", True)                    # False when a later step runs this script for its result

data = json.load(open(os.path.join(DATA, "striatus_form_diagram.json")))
built = np.array(data["vertices"])                    # the deck's middle surface as built, in metres

# 1. pattern: the deck blocks' quads in plan
form = FormDiagram.from_vertices_and_faces(built.tolist(), data["faces"])

# 2. loads: the deck's own weight from its thickness, the balustrade blocks as point loads on the open edges, in kN
for vertex, t in zip(form.vertices(), data["thickness"]):
    form.vertex_attribute(vertex, "t", t)
for vertex, load in data["balustrade_loads"].items():
    form.vertex_attribute(int(vertex), "pz", load)

# 3. supports: the five arm ends on the steel footings, at their height as built
for vertex in data["supports"]:
    form.vertex_attribute(vertex, "is_support", True)
form.update_boundaries()
edges = list(form.edges_where(_is_edge=True))

# 4. horizontal equilibrium: the dual force diagram, the form diagram allowed to move a little (alpha 95)
force = ForceDiagram.from_formdiagram(form)
for edge in edges:
    form.edge_attribute(edge, "lmin", 0.3 * form.edge_length(edge))
for _ in range(60):
    horizontal_nodal(form, force, alpha=95, kmax=200)
angle = max(form.edges_attribute("_a", keys=edges))
moved = np.linalg.norm(np.array(form.vertices_attributes("xy")) - built[:, :2], axis=1)

# 5. vertical equilibrium: self-weight on the horizontal forces, the force scale fitted to the deck as built
free = [vertex for vertex in form.vertices() if not form.vertex_attribute(vertex, "is_support")]


def deviation(log_scale):
    vertical_from_q(form, scale=np.exp(log_scale), density=data["density"], kmax=300, tol=1e-6)
    z = np.array(form.vertices_attribute("z", keys=free))
    return np.sqrt(np.mean((z - built[free, 2]) ** 2))


fit = minimize_scalar(deviation, bounds=(np.log(0.1), np.log(100.0)), method="bounded")
rms = deviation(fit.x)
force.attributes["scale"] = scale = float(np.exp(fit.x))
z = np.array(form.vertices_attribute("z", keys=free))
print(f"1. TNA: largest angle form / force {angle:.2f} deg, plan moved {moved.max():.2f} m at most")
print(f"   force scale {scale:.2f}, {rms:.3f} m RMS ({np.abs(z - built[free, 2]).max():.2f} m at most) from the deck as built")
print(f"   crown {z.max():.2f} m, as built {built[:, 2].max():.2f} m; reactions {sum(form.vertices_attribute('_rz', keys=data['supports'])):.0f} kN")

# viewer: the deck as built in grey, the thrust network, the form diagram in plan and the force diagram beside it
if SHOW:
    from compas.datastructures import Mesh
    from compas.geometry import Line
    from compas.geometry import Scale
    from compas.geometry import Translation
    from compas_viewer import Viewer
    from compas_viewer.scene import Tag

    # colours: one ramp from the lowest to the highest horizontal force, the same on a form edge and its force edge
    force_edges = list(force.ordered_edges(form))
    forces = [scale * force.edge_length(edge) for edge in force_edges]
    low, high = min(forces), np.percentile(forces, 99)

    def ramp(i):
        """compas Color.from_i, blue low to red high, its bright yellow darkened a little so it reads on white."""
        i = min(1.0, i)
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    colors = [ramp((h - low) / (high - low)) for h in forces]
    print(f"horizontal forces from {low:.2f} kN (blue) to {high:.2f} kN (red, 99th percentile)")

    box = form.aabb()
    floor = box.zmin - 3.0
    force_box = force.aabb()
    size = max(box.xsize, box.ysize) / max(force_box.xsize, force_box.ysize)
    to_side = Translation.from_vector([box.xmax + 1.5 - size * force_box.xmin, box.ymin - size * force_box.ymin, floor])
    force = force.transformed(to_side * Scale.from_factors([size, size, size]))

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.camera.target = [box.xmax + 1.0, box.ymin + box.ysize / 2, floor + 1.0]
    viewer.renderer.camera.position = [box.xmax + 1.0, box.ymin - 1.3 * box.xsize, 1.5 * box.xsize]
    deck = Mesh.from_vertices_and_faces(built.tolist(), data["faces"])
    viewer.scene.add(deck, name="deck as built", facecolor=Color.grey().lightened(50), show_lines=False, opacity=0.5)
    network = viewer.scene.add_group(name="thrust network")
    plan = viewer.scene.add_group(name="form diagram")
    dual = viewer.scene.add_group(name="force diagram")
    for (u, v), (a_, b_), color in zip(edges, force_edges, colors):
        a, b = form.edge_coordinates((u, v))
        network.add(Line(a, b), linecolor=color, linewidth=2)
        plan.add(Line([a[0], a[1], floor], [b[0], b[1], floor]), linecolor=color)
        dual.add(Line(*force.edge_coordinates((a_, b_))), linecolor=color)

    # legend: the ramp under the force diagram, with its two ends in kN
    legend = viewer.scene.add_group(name=f"legend {low:.2f} - {high:.2f} kN")
    x0, y0, width = box.xmax + 1.5, box.ymin - 1.0, 0.6 * box.xsize
    for i in range(20):
        start, end = x0 + width * i / 20, x0 + width * (i + 1) / 20
        legend.add(Line([start, y0, floor], [end, y0, floor]), linecolor=ramp(i / 19), linewidth=8)
    legend.add(Tag(f"{low:.1f} kN", [x0 - 1.2, y0, floor]))
    legend.add(Tag(f"{high:.1f} kN", [x0 + width + 0.1, y0, floor]))
    viewer.show()
