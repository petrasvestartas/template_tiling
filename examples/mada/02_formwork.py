"""Step 2 of the MADA ribbed tile vault: the formwork (falsework) under the ribs, from the thrust network of step 1.

Ribs straightened in plan, one C2-smooth shell surface S aligned with the principal curvature of the main ribs,
the 14 cm rib strips on S, then one planar stud wall per rib segment: studs between two masonite profiles whose top
edges follow the rib underside on S, cut back at the crossings and at the floor and wall supports. The script runs
top to bottom and leaves `M`, `profiles`, `studs` and `camera` for step 3.

    pip install compas compas_tna compas_viewer compas_cgal nanobind numpy scipy matplotlib shapely
    python 02_formwork.py
"""
import json
import os
import runpy
import sys

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
import develop_geometry  # noqa: E402
import surfaces  # noqa: E402

SHOW = globals().get("SHOW", True)

# step 1: the thrust network
step1 = runpy.run_path(os.path.join(HERE, "01_tna_form_finding.py"), init_globals={"SHOW": False})
form = step1["form"]

# network heights at the traced nodes, from step 1 in memory
D = json.load(open(os.path.join(step1["DATA"], "mada_form_diagram.json")))
XY = np.array(D["nodes"], float)
xyz = np.array(form.vertices_attributes("xyz"))
_, index = cKDTree(xyz[:, :2]).query(XY)
Z = xyz[index, 2]

# smooth shell surface S, non-overlapping rib strips, flush infill patches, trimmed top surface and stud walls
M = surfaces.build_model(D, XY, Z)
walls = M["walls"]

# profiles: one mesh per masonite board, between its top edge and its bottom edge
profiles = []
for wall in walls:
    for side, profile in wall["profiles"].items():
        if profile is None or "A" not in wall:
            continue
        offset = (1 if side == "L" else -1) * develop_geometry.E_PROFILE * wall["n"]
        xy = wall["A"] + np.outer(profile["u"], wall["d"]) + offset
        top = [[x, y, z] for (x, y), z in zip(xy, profile["z"])]
        bottom = [[x, y, z] for (x, y), z in zip(xy, profile["zb"])]
        n = len(top)
        faces = [[i, i + 1, n + i + 1, n + i] for i in range(n - 1)]
        profiles.append(Mesh.from_vertices_and_faces(top + bottom, faces))

# studs: one box per stud, its long side along the wall
studs = []
for wall in walls:
    for stud in wall["studs"]:
        xaxis = [wall["d"][0], wall["d"][1], 0.0]
        yaxis = [wall["n"][0], wall["n"][1], 0.0]
        frame = Frame([stud["x"], stud["y"], stud["length"] / 2], xaxis, yaxis)
        studs.append(Box(develop_geometry.STUD_T, develop_geometry.STUD_D, stud["length"], frame=frame))
print(f"2. formwork: {len(walls)} stud walls, {len(studs)} studs, {len(profiles)} masonite profiles")

# camera for steps 2 to 6: the whole vault from the front, slightly from above
X = M["X"]
centre = [X[:, 0].min() + np.ptp(X[:, 0]) / 2, X[:, 1].min() + np.ptp(X[:, 1]) / 2, 0.8]
width = np.ptp(X[:, 0])
camera = dict(target=centre, position=[centre[0], centre[1] - 1.2 * width, 1.0 * width])

if SHOW:
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.renderer.camera.target = camera["target"]
    viewer.renderer.camera.position = camera["position"]
    group = viewer.scene.add_group(name="profiles")
    for profile in profiles:
        group.add(profile, facecolor=Color.from_hex("#c8b48c"), show_lines=False)
    group = viewer.scene.add_group(name="studs")
    for stud in studs:
        group.add(stud, facecolor=Color.from_hex("#a0703c"))
    viewer.show()
