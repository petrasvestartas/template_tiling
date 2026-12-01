"""Step 2 of the MADA ribbed tile vault: the formwork (falsework) under the ribs, from the thrust network of step 1.

Ribs straightened in plan, one smooth surface over the shell, the 14 cm rib strips on it, then one planar stud wall per
rib segment: studs between two masonite profiles whose top edges are the rib underside, cut back at the crossings and
at the floor and wall supports. The geometry is tools/tiling/mada/develop_geometry.py, fed in memory with step 1.

    pip install compas compas_tna compas_viewer numpy scipy matplotlib
    python 02_formwork.py
"""
import importlib
import os
import sys

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tiling", "mada"))
tna = importlib.import_module("01_tna_form_finding")
import develop_geometry  # noqa: E402


def formwork(form):
    # the network heights at the traced nodes, from step 1 in memory
    def load():
        D = develop_geometry.json.load(open(os.path.join(tna.DATA, "mada_form_diagram.json")))
        XY = np.array(D["nodes"], float)
        xyz = np.array(form.vertices_attributes("xyz"))
        tree = develop_geometry.cKDTree(xyz[:, :2])
        _, index = tree.query(XY)
        return D, XY, xyz[index, 2]

    # ribs, surface, rib strips and the stud walls
    develop_geometry.load = load
    model = develop_geometry.main()

    # profiles: one mesh per masonite board, between its top edge and its bottom edge
    profiles = []
    for wall in model["walls"]:
        for side, profile in wall["profiles"].items():
            if profile is None or "A" not in wall:
                continue
            offset = (1 if side == "L" else -1) * develop_geometry.E_PROFILE * wall["n"]
            xy = wall["A"] + np.outer(profile["u"], wall["d"]) + offset
            top = [[x, y, z] for (x, y), z in zip(xy, profile["z"])]
            bottom = [[x, y, z] for (x, y), z in zip(xy, profile["zb"])]
            vertices = top + bottom
            n = len(top)
            faces = [[i, i + 1, n + i + 1, n + i] for i in range(n - 1)]
            profiles.append(Mesh.from_vertices_and_faces(vertices, faces))

    # studs: one box per stud, its long side along the wall
    studs = []
    for wall in model["walls"]:
        for stud in wall["studs"]:
            xaxis = [wall["d"][0], wall["d"][1], 0.0]
            yaxis = [wall["n"][0], wall["n"][1], 0.0]
            frame = Frame([stud["x"], stud["y"], stud["length"] / 2], xaxis, yaxis)
            studs.append(Box(develop_geometry.STUD_T, develop_geometry.STUD_D, stud["length"], frame=frame))
    return model, profiles, studs


if __name__ == "__main__":
    from compas_viewer import Viewer

    form, force = tna.form_finding()
    model, profiles, studs = formwork(form)
    box = form.aabb()
    viewer = Viewer()
    viewer.renderer.camera.target = [box.xmin + box.xsize / 2, box.ymin + box.ysize / 2, 0.8]
    viewer.renderer.camera.position = [box.xmin + box.xsize / 2, box.ymin - 1.2 * box.xsize, 1.0 * box.xsize]
    group = viewer.scene.add_group(name="profiles")
    for profile in profiles:
        group.add(profile, facecolor=Color.from_hex("#c8b48c"), show_lines=False)
    group = viewer.scene.add_group(name="studs")
    for stud in studs:
        group.add(stud, facecolor=Color.from_hex("#a0703c"))
    viewer.show()
