"""Step 3 of the MADA ribbed tile vault: the shell surface and the rib strips on it, over the formwork of step 2.

S is one smooth B-spline height field over the shell, fitted to the thrust network; every rib is a 14 cm strip on S,
its two edges geodesic parallels of the rib centreline, twisted with the cross slope of S. The formwork profiles of
step 2 carry the rib strips from below.

    pip install compas compas_tna compas_viewer numpy scipy matplotlib
    python 03_rib_surface.py
"""
import importlib
import os
import sys

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
formwork = importlib.import_module("02_formwork")


def rib_surface(M):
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
    return patches, strips


def add_rib_surface(viewer, patches, strips):
    group = viewer.scene.add_group(name="shell patches")
    for patch in patches:
        group.add(patch, facecolor=Color.from_hex("#dcdcdc"), show_lines=False)
    group = viewer.scene.add_group(name="rib strips")
    for strip in strips:
        group.add(strip, facecolor=Color.from_hex("#b44632"), show_lines=False)


if __name__ == "__main__":
    from compas_viewer import Viewer

    form, force = formwork.tna.form_finding()
    M = formwork.formwork(form)
    patches, strips = rib_surface(M)
    viewer = Viewer()
    formwork.look_at_vault(viewer, M)
    formwork.add_formwork(viewer, M["walls"])
    add_rib_surface(viewer, patches, strips)
    viewer.show()
