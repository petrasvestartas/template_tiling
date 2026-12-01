"""MADA ribbed tile vault (Block et al., FABRICATE 2014): TNA form finding with compas_tna.

Both diagrams come from the screenshot of figure b: Gamma (form) was traced line by line, Gamma*
(force) was traced node by node, and the force densities q in the data file make the two exactly
reciprocal while staying as close as possible to both pictures. The steps are the RhinoVAULT /
compas_tna ones:

  1. pattern        FormDiagram.from_lines (traced edges + closing lines between neighbouring supports)
  2. supports       vertex attribute is_support with z: 19 supports, heights read from the vector thrust
                    network on page 25 of the FABRICATE paper (Fig. 2b). On the floor: both arms of each
                    lobe, the neck, the east arm and node 91 on the right octagon (a support inside the
                    opening). Raised: facade pair 0.87-0.90 m, wall supports 1.52-1.89 m
  3. boundaries     the two octagonal openings are unloaded faces; update_boundaries()
  4. force diagram  ForceDiagram.from_formdiagram, the dual, placed from q
  5. bounds         lmin on every form edge (80 % of its traced length, so no boundary strip can
                    collapse) and hmin on every edge (50 % of its force in the published Gamma*)
  6. horizontal     horizontal_nodal, repeated until every edge pair is parallel; then repeated with
                    alpha = 50 (form free to move too) to show that nothing moves or collapses
  7. vertical       vertical_from_zmax, crown 2.32 m (fits the published G to 0.6 px with these supports)

    pip install compas compas_tna      (or put your local compas_tna/src on the path)
    python formfind_mada.py
"""
import json
import os

import numpy as np
from compas_tna.diagrams import ForceDiagram, FormDiagram
from compas_tna.equilibrium import horizontal_nodal, vertical_from_zmax

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("MADA_DATA", os.path.join(HERE, "..", "..", "..", "data", "templates", "mada"))
data = json.load(open(os.path.join(DATA, "mada_form_diagram.json")))
xy = data["nodes"]
P = lambda i: [xy[i][0], xy[i][1], 0.0]

# 1. pattern -------------------------------------------------------------------------------
form = FormDiagram.from_lines([[P(u), P(v)] for u, v in data["edges"] + data["support_closing_edges"]])
key = {tuple(round(c, 6) for c in form.vertex_coordinates(v)[:2]): v for v in form.vertices()}
V = [key[(round(x, 6), round(y, 6))] for x, y in xy]
Vi = {v: i for i, v in enumerate(V)}

# 2. supports with their heights -------------------------------------------------------------
# node 91 lies on the right octagon (a support inside the opening). compas_tna's update_boundaries
# drops a hole that has exactly one support, so supports on an opening are set after step 3.
on_opening = {i for o in data["openings"] for i in o}
for i, s in data["supports"].items():
    if int(i) not in on_opening:
        form.vertex_attributes(V[int(i)], ["is_support", "z"], [True, s["z"]])

# 3. openings: unloaded faces; update_boundaries adds one unloaded face per open boundary segment
openings = [set(o) for o in data["openings"]]
for f in list(form.faces()):
    if {Vi[v] for v in form.face_vertices(f)} in openings:
        form.face_attribute(f, "_is_loaded", False)
form.update_boundaries()
for i, s in data["supports"].items():
    if int(i) in on_opening:
        form.vertex_attributes(V[int(i)], ["is_support", "z"], [True, s["z"]])

# 4. force diagram, placed from the force densities q of the reciprocal pair -------------------
force = ForceDiagram.from_formdiagram(form)
edges = list(form.edges_where(_is_edge=True))
eid = {}
for n, (u, v) in enumerate(data["edges"]):
    eid[(V[u], V[v])] = eid[(V[v], V[u])] = n
E = [eid[e] for e in edges]
q = np.array([data["q"][n] for n in E])
k_i = form.vertex_index()
XY = np.array(form.vertices_attributes("xy"))
uv = np.array([XY[k_i[v]] - XY[k_i[u]] for u, v in edges])
_k_i = force.vertex_index()
_edges = [[_k_i[a], _k_i[b]] for a, b in force.ordered_edges(form)]
A = np.zeros((2 * len(_edges) + 2, 2 * len(_k_i)))
b = np.zeros(2 * len(_edges) + 2)
for r, ((i, j), (du, dv), qe) in enumerate(zip(_edges, uv, q)):
    A[2 * r, 2 * j], A[2 * r, 2 * i], b[2 * r] = 1, -1, qe * du
    A[2 * r + 1, 2 * j + 1], A[2 * r + 1, 2 * i + 1], b[2 * r + 1] = 1, -1, qe * dv
A[-2, 0] = A[-1, 1] = 1                                    # pin one force vertex
sol = np.linalg.lstsq(A, b, rcond=None)[0].reshape(-1, 2)
for key_, i in _k_i.items():                               # stored turned 90 deg CW, as compas_tna does
    force.vertex_attributes(key_, "xy", [sol[i, 1], -sol[i, 0]])

# 5. bounds: lmin (form edge length) and hmin (horizontal force) on every edge ----------------
lmin = np.array([data["lmin"][n] for n in E])
hmin = np.array([data["hmin"][n] for n in E])
for e, a, h in zip(edges, lmin, hmin):
    form.edge_attributes(e, ["lmin", "hmin"], [a, h])

# 6. horizontal equilibrium ------------------------------------------------------------------
def state():
    XY = np.array(form.vertices_attributes("xy"))
    L = np.array([np.linalg.norm(XY[k_i[v]] - XY[k_i[u]]) for u, v in edges])
    H = np.array(form.edges_attribute("q", keys=edges)) * L
    return XY, L, H, max(form.edges_attribute("_a", keys=edges))

XY0 = np.array(form.vertices_attributes("xy"))
for alpha in (100, 50):
    for k in range(1, 21):
        horizontal_nodal(form, force, alpha=alpha, kmax=500)
        XY, L, H, a = state()
        if a < 0.05:
            break
    moved = np.linalg.norm(XY - XY0, axis=1).max()
    print(f"alpha {alpha:3d}: {k} round(s), max angle {a:.3f} deg | form moved {moved * 1000:.2f} mm | "
          f"shortest edge / lmin {np.min(L / lmin):.3f} | smallest force / hmin {np.min(H / hmin):.3f} | "
          f"forces <= 0: {(H <= 0).sum()}")
assert np.all(L >= 0.999 * lmin), "a form diagram edge (boundary strip) is collapsing"
assert np.all(H >= 0.999 * hmin), "a force diagram edge is collapsing"

# 7. vertical equilibrium ---------------------------------------------------------------------
form, scale = vertical_from_zmax(form, data["zmax"], kmax=300, xtol=1e-4, rtol=1e-6)
force.attributes["scale"] = scale
z = form.vertices_attribute("z")
print("force diagram scale:", round(float(scale), 4), "| z range:", round(min(z), 3), "to", round(max(z), 3), "m")

form.to_json(os.path.join(DATA, "mada_thrust_network.json"))
force.to_json(os.path.join(DATA, "mada_force_diagram.json"))
