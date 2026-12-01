"""Step 3 of the MADA ribbed tile vault: the shell surface and the rib strips on it, over the formwork of step 2.

S is one smooth B-spline height field over the shell, fitted to the thrust network; every rib is a 14 cm strip on S,
its two edges geodesic parallels of the rib centreline, twisted with the cross slope of S. The formwork profiles of
step 2 carry the rib strips from below. The script runs top to bottom and leaves `patches` and `strips` (and step 2's
`M`); step 4 runs it with SHOW = False.

    pip install compas compas_tna compas_viewer numpy scipy matplotlib
    python 03_rib_surface.py
"""
import os
import runpy

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh

HERE = os.path.dirname(os.path.abspath(__file__))

SHOW = globals().get("SHOW", True)                    # False when a later step runs this script for its result

# step 2: the model M (ribs, shell surface S, stud walls) and the formwork meshes
step2 = runpy.run_path(os.path.join(HERE, "02_formwork.py"), init_globals={"SHOW": False})
M, profiles, studs, camera = step2["M"], step2["profiles"], step2["studs"], step2["camera"]

# the shell: one mesh per patch between the ribs, its heights on S
patches = []
for patch in M["patches"].values():
    patches.append(Mesh.from_vertices_and_faces(patch["V"].tolist(), patch["T"].tolist()))

# the rib strips: between the two edges of every rib on S, drawn 5 mm above S so they are not hidden in it
strips = []
for rib in M["ribs"]:
    left, right = np.asarray(rib["left"]) + [0, 0, 0.005], np.asarray(rib["right"]) + [0, 0, 0.005]
    n = len(left)
    faces = [[i, i + 1, n + i + 1, n + i] for i in range(n - 1)]
    strips.append(Mesh.from_vertices_and_faces(left.tolist() + right.tolist(), faces))
print(f"3. rib surface: {len(patches)} shell patches, {len(strips)} rib strips")

# viewer: the formwork of step 2, the shell patches and the rib strips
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
    group = viewer.scene.add_group(name="shell patches")
    for patch in patches:
        group.add(patch, facecolor=Color.from_hex("#dcdcdc"), show_lines=False)
    group = viewer.scene.add_group(name="rib strips")
    for strip in strips:
        group.add(strip, facecolor=Color.from_hex("#b44632"), show_lines=False)
    viewer.show()
