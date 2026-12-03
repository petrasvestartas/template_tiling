"""Step 1 of the Armadillo vault (Block Research Group, Venice Biennale 2016): TNA form finding with compas_tna.

The form diagram is the published one, read from the vector drawing of Fig. 5a in Rippmann et al., The Armadillo Vault,
Advances in Architectural Geometry 2016, and stored in data/templates/armadillo/armadillo_form_diagram.json: 710 nodes,
1989 edges, 46 supports on three linear supports and the internal touchdown, two openings. The force densities q come
from the published force diagram (Fig. 5b, in kN): the length of every force edge over the length of its form edge.
The heights are fitted to the 399 stones as built (compas_dem): z is measured from the stones' bearing level, and the
springing level of the supports and the force scale are the least-squares fit of the thrust network to the stones'
middle surface.
The script runs top to bottom and leaves the thrust network `form` and the force diagram `force`.
A later step runs this script for them with SHOW = False, so the viewer stays closed.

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

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ARMADILLO_DATA", os.path.join(HERE, "..", "..", "data", "templates", "armadillo"))

SHOW = globals().get("SHOW", True)                    # False when a later step runs this script for its result

data = json.load(open(os.path.join(DATA, "armadillo_form_diagram.json")))
nodes = data["nodes"]

# 1. pattern: the published triangulation, its edges between neighbouring supports included
lines = [[[*nodes[u], 0.0], [*nodes[v], 0.0]] for u, v in data["edges"]]
form = FormDiagram.from_lines(lines)
key = {tuple(round(c, 6) for c in form.vertex_coordinates(v)[:2]): v for v in form.vertices()}
vertex = [key[(round(x, 6), round(y, 6))] for x, y in nodes]
node = {v: i for i, v in enumerate(vertex)}

# 2. supports: the three linear supports and the internal touchdown, all on one springing level above the stone bearing
for i, support in data["supports"].items():
    form.vertex_attributes(vertex[int(i)], ["is_support", "z"], [True, support["z"]])

# 3. openings: the two holes carry no load; the free edges between supports become boundary faces
openings = [set(opening) for opening in data["openings"]]
for face in list(form.faces()):
    if {node[v] for v in form.face_vertices(face)} in openings:
        form.face_attribute(face, "_is_loaded", False)
form.update_boundaries()

# 4. force diagram: the dual, placed from the published force densities q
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

# 5. bounds: lmin on every form edge and hmin on every force edge, so nothing collapses or flips
for edge, n in zip(edges, index):
    length = form.edge_length(edge)
    form.edge_attributes(edge, ["lmin", "hmin"], [data["lmin_factor"] * length, data["hmin_factor"] * data["q"][n] * length])

# 6. horizontal equilibrium: the force diagram turns parallel to the published form diagram, which stays as drawn
for _ in range(10):
    horizontal_nodal(form, force, alpha=100, kmax=500)
angle = max(form.edges_attribute("_a", keys=edges))

# 7. vertical equilibrium: self-weight on the published horizontal forces, at the force scale fitted to the stones
vertical_from_q(form, scale=data["scale"], kmax=300, tol=1e-6)
force.attributes["scale"] = data["scale"]
print(f"1. TNA: largest angle form / force {angle:.3f} deg, crown {max(form.vertices_attribute('z')):.2f} m")

# viewer: as RhinoVAULT shows it: the thrust network as pipes, radius and colour by force, the form diagram under it,
# the force diagram beside it, closed by the support reactions and tilted to the camera so it reads like Fig. 5b
if SHOW:
    from compas.datastructures import Mesh
    from compas.geometry import Line
    from compas.geometry import Rotation
    from compas.geometry import Scale
    from compas.geometry import Translation
    from compas_viewer import Viewer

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

    # one scale from the lowest to the highest horizontal force, the same on a pipe, its form edge and its force edge
    edges = list(form.edges_where(_is_edge=True))
    force_edges = list(force.ordered_edges(form))
    forces = np.array([force.attributes["scale"] * force.edge_length(edge) for edge in force_edges])
    level = np.sqrt(np.minimum(forces / np.percentile(forces, 99.5), 1.0))      # pipe section proportional to force
    LEVELS = 16
    band = np.minimum((level * LEVELS).astype(int), LEVELS - 1)


    # the horizontal reaction of every support closes its force polygon: the outer edges of the force diagram
    fixed_ = set(form.vertices_where(is_support=True))
    reactions = []
    for v in fixed_:
        ends = []
        for n in form.vertex_neighbors(v):
            if n in fixed_ and not form.edge_attribute((v, n), "_is_edge"):
                ends += [f for f in (form.halfedge_face((v, n)), form.halfedge_face((n, v))) if f is not None and force.has_vertex(f)]
        if len(ends) == 2:
            reactions.append(ends)
    lengths = [np.linalg.norm(np.array(force.vertex_coordinates(a)) - np.array(force.vertex_coordinates(b))) for a, b in reactions]

    box = form.aabb()
    force_box = force.aabb()
    size = max(box.xsize, box.ysize) / max(force_box.xsize, force_box.ysize)
    to_side = Translation.from_vector([box.xmax + 1.0 - size * force_box.xmin, box.ymin - size * force_box.ymin, 0.0])
    tilt = Rotation.from_axis_and_angle([1, 0, 0], np.arctan2(1.6, 1.4), point=[0, box.ymin, 0])      # square to the camera
    force = force.transformed(tilt * to_side * Scale.from_factors([size, size, size]))

    viewer = Viewer()
    viewer.renderer.camera.target = [box.xmax + 0.5, box.ymin + box.ysize / 2, 0.0]
    viewer.renderer.camera.position = [box.xmax + 0.5, box.ymin - 1.6 * box.xsize, 1.4 * box.xsize]
    network = viewer.scene.add_group(name="thrust network")
    plan = viewer.scene.add_group(name="form diagram")
    dual = viewer.scene.add_group(name="force diagram")
    for n in range(LEVELS):
        color = rhinovault((n + 0.5) / LEVELS)
        members = [(edge, force_edge, i) for edge, force_edge, i, b in zip(edges, force_edges, level, band) if b == n]
        if members:
            network.add(pipes([form.edge_coordinates(edge) for edge, _, _ in members], [max(0.012, 0.10 * i) for _, _, i in members]), facecolor=color, show_lines=False)
        for edge, force_edge, _ in members:
            a, b = form.edge_coordinates(edge)
            plan.add(Line([a[0], a[1], 0.0], [b[0], b[1], 0.0]), linecolor=color.darkened(15))
            dual.add(Line(*force.edge_coordinates(force_edge)), linecolor=color.darkened(15), linewidth=2)
    for (a, b), length in zip(reactions, lengths):
        color = rhinovault(np.sqrt(min(force.attributes["scale"] * length / np.percentile(forces, 99.5), 1.0)))
        dual.add(Line(force.vertex_coordinates(a), force.vertex_coordinates(b)), linecolor=color.darkened(15), linewidth=2)

    viewer.show()
