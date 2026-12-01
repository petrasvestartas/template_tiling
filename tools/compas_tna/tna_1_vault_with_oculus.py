"""compas_tna example: a square vault on its four corners with an oculus, form-found with Thrust Network Analysis.

The steps are the RhinoVAULT / compas_tna ones:

  1. pattern        FormDiagram.from_meshgrid, a 10 x 10 m grid of 10 x 10 cells
  2. supports       the four corners, is_support with z = 0
  3. opening        the four middle faces unloaded: an oculus 2 x 2 m
  4. relax          the unsupported boundaries (the four edges and the oculus) pulled inward by relax_boundary_openings
  5. boundaries     update_boundaries: one unloaded face per open boundary segment
  6. force diagram  ForceDiagram.from_formdiagram, the dual of the form
  7. bounds         lmin on every form edge, so no boundary strip collapses
  8. horizontal     horizontal_nodal: form and force made parallel, edge by edge
  9. vertical       vertical_from_zmax: the thrust network 3 m high at its crown

    pip install compas compas_tna matplotlib
    python tna_1_vault_with_oculus.py

It writes tna_1_form.json, tna_1_force.json (open them with compas.json_load) and the picture tna_1_vault_with_oculus.png.
"""
import os

import matplotlib.pyplot as plt
from compas_tna.diagrams import ForceDiagram
from compas_tna.diagrams import FormDiagram
from compas_tna.equilibrium import horizontal_nodal
from compas_tna.equilibrium import relax_boundary_openings
from compas_tna.equilibrium import vertical_from_zmax

HERE = os.path.dirname(os.path.abspath(__file__))
SPAN = 10.0
CELLS = 10
ZMAX = 3.0

# 1. pattern: a square grid
form = FormDiagram.from_meshgrid(dx=SPAN, nx=CELLS)

# 2. supports: the four corners
corners = list(form.vertices_where(vertex_degree=2))
form.vertices_attribute("is_support", True, keys=corners)

# 3. opening: the four faces around the centre carry no load and are removed, the centre vertex with them
centre = [SPAN / 2, SPAN / 2]
for face in list(form.faces()):
    x, y, _ = form.face_centroid(face)
    if abs(x - centre[0]) < SPAN / CELLS and abs(y - centre[1]) < SPAN / CELLS:
        form.delete_face(face)
form.remove_unused_vertices()

# 4. relax: the unsupported boundaries curve inward to carry the thrust to the corners
form.edges_attribute("q", 10.0, keys=form.edges_on_boundary())
relax_boundary_openings(form, corners)

# 5. boundaries: unloaded faces close every open boundary between two supports and the oculus
form.update_boundaries()

# 6. force diagram: the dual of the form
force = ForceDiagram.from_formdiagram(form)

# 7. bounds: no form edge shorter than 10 % of a grid cell
form.edges_attribute("lmin", 0.1 * SPAN / CELLS, keys=list(form.edges_where(_is_edge=True)))

# 8. horizontal equilibrium: every form edge parallel to its force edge
horizontal_nodal(form, force, kmax=500)
angle = max(form.edges_attribute("_a", keys=list(form.edges_where(_is_edge=True))))
print(f"horizontal: largest angle between form and force edges {angle:.4f} deg")

# 9. vertical equilibrium: the scale of the force diagram that lifts the crown to ZMAX
form, scale = vertical_from_zmax(form, ZMAX)
force.attributes["scale"] = scale
z = form.vertices_attribute("z")
print(f"vertical: force scale {scale:.4f}, z from {min(z):.3f} to {max(z):.3f} m")

form.to_json(os.path.join(HERE, "tna_1_form.json"))
force.to_json(os.path.join(HERE, "tna_1_force.json"))

# picture: form diagram, force diagram, thrust network
figure = plt.figure(figsize=(15, 5))
plan = figure.add_subplot(1, 3, 1)
dual = figure.add_subplot(1, 3, 2)
network = figure.add_subplot(1, 3, 3, projection="3d")
for u, v in form.edges_where(_is_edge=True):
    (x0, y0, z0), (x1, y1, z1) = form.edge_coordinates((u, v))
    plan.plot([x0, x1], [y0, y1], color="black", lw=0.8)
    network.plot([x0, x1], [y0, y1], [z0, z1], color="black", lw=0.8)
supports = [form.vertex_coordinates(v) for v in form.supports()]
plan.scatter([p[0] for p in supports], [p[1] for p in supports], color="red", zorder=3)
network.scatter([p[0] for p in supports], [p[1] for p in supports], [p[2] for p in supports], color="red")
for u, v in force.edges():
    (x0, y0, _), (x1, y1, _) = force.edge_coordinates((u, v))
    dual.plot([x0, x1], [y0, y1], color="black", lw=0.8)
plan.set_title("form diagram")
dual.set_title("force diagram")
network.set_title(f"thrust network, crown {max(z):.2f} m")
for axis in (plan, dual):
    axis.set_aspect("equal")
    axis.axis("off")
network.set_box_aspect((1, 1, ZMAX / SPAN))
network.view_init(elev=30, azim=-60)
network.axis("off")
figure.tight_layout(rect=(0, 0, 1, 0.95))
figure.savefig(os.path.join(HERE, "tna_1_vault_with_oculus.png"), dpi=150)
