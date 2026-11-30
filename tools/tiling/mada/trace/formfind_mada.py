"""Form-find the MADA ribbed tile vault (Block et al., FABRICATE 2014) with compas_tna.

Input: mada_form_diagram.json (same folder), the form diagram traced from the
published figure and scaled to the as-built plan. Units are metres.

    pip install compas compas_tna
    python formfind_mada.py

Outputs mada_thrust_network.json (a compas_tna FormDiagram with x, y, z).
"""
import json
import os

from compas_tna.diagrams import FormDiagram, ForceDiagram
from compas_tna.equilibrium import horizontal_nodal, vertical_from_zmax

HERE = os.path.dirname(os.path.abspath(__file__))
data = json.load(open(os.path.join(HERE, "mada_form_diagram.json")))

xy = data["nodes"]
P = lambda i: [xy[i][0], xy[i][1], 0.0]
lines = [[P(u), P(v)] for u, v in data["edges"] + data["support_closing_edges"]]

form = FormDiagram.from_lines(lines)

# map our node ids to the diagram's vertex keys
key = {tuple(round(c, 4) for c in form.vertex_coordinates(v)[:2]): v for v in form.vertices()}
V = {i: key[(round(x, 4), round(y, 4))] for i, (x, y) in enumerate(xy)}

# supports, with their heights (raised on the walls, z = 0 on the floor)
for i, s in data["supports"].items():
    form.vertex_attributes(V[int(i)], ["is_support", "z"], [True, s["z"]])

# the two openings (one per lobe) are the two 8-sided faces
for f in list(form.faces()):
    if len(form.face_vertices(f)) == 8:
        form.face_attribute(f, "_is_loaded", False)

form.update_boundaries()
force = ForceDiagram.from_formdiagram(form)

# alpha = 100 keeps the form diagram fixed and lets the force diagram adapt.
# Run several rounds and check that no edge of either diagram collapses to zero.
import numpy as np

for k in range(1, 11):
    horizontal_nodal(form, force, alpha=100, kmax=1000)
    E = list(form.edges_where(_is_edge=True))
    L = np.array([form.edge_length(e) for e in E])            # form diagram edge lengths (m)
    H = np.array(form.edges_attribute("q", keys=E)) * L        # horizontal forces = force diagram lengths
    a = max(form.edges_attribute("_a", keys=E))
    print(f"round {k}: max angle {a:.3f} deg | form edge min {L.min():.3f} m | "
          f"force min/median {H.min() / np.median(H):.3f} | forces <= 0: {(H <= 0).sum()}")
    if a < 0.05:
        break

assert L.min() > 0.05, "a form diagram edge has collapsed"
assert H.min() > 0.02 * np.median(H), "a force diagram edge is collapsing to zero"

# scale the horizontal forces so the highest point reaches the measured crown height
form, scale = vertical_from_zmax(form, data["zmax_target"])

edges = list(form.edges_where(_is_edge=True))
print("max angle deviation (deg):", round(max(form.edges_attribute("_a", keys=edges)), 2))
print("force diagram scale:", round(float(scale), 4))
zs = [form.vertex_attribute(v, "z") for v in form.vertices()]
print("z range (m):", round(min(zs), 2), "to", round(max(zs), 2))

form.to_json(os.path.join(HERE, "mada_thrust_network.json"))
