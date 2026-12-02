"""Step 4 of the MADA ribbed tile vault: signed-distance course fields, stripes, and three-layer masonry tiling.

Tiles 140 x 65 x 20 mm with ~6 mm mortar joints (>= 5 mm everywhere, zero 3D collisions):
  - Layer 1: whole crosswise tiles along the hierarchical rib chains on the formwork, cut only at abutting rib
    outlines, the vault border/wall/openings, and horizontally by the floor plane z = 0 at the feet.
  - Layer 2: two staggered lengthwise rows along the ribs plus running-bond arch courses inside the 16 infill patches,
    climbing level up from each foot, centred between neighbouring Signed Heat course curves (zero interior cuts).
  - Layer 3: one continuous running bond over the whole extrados shell driven by the singularity-free Signed Heat
    course field (level courses up from every foot, zero interior seam cuts, cut only at outlines and z = 0).

After tiling, the masonite falsework profile tops seat cleanly against the underside of the flat Layer 1 rib tiles.

    pip install compas compas_tna compas_viewer compas_cgal nanobind numpy scipy matplotlib shapely
    python 04_tiling.py
"""
import os
import runpy
import sys

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
import develop_geometry  # noqa: E402
import masonry_tiling  # noqa: E402
import signed_distance  # noqa: E402

SHOW = globals().get("SHOW", True)

# step 3: smooth principal-curvature shell S, non-overlapping rib strips, flush infill patches, and trimmed top surface
step3 = runpy.run_path(os.path.join(HERE, "03_rib_surface.py"), init_globals={"SHOW": False})
M, camera = step3["M"], step3["camera"]

# signed-distance course fields, stripes, and collision-free three-layer masonry tiling
fields = masonry_tiling.build_three_layer_tiling(M)

# closed 3D tile meshes for each of the three layers
layers = {}
for layer_id, tlist in sorted(fields["layers"].items()):
    layers[layer_id] = [Mesh.from_vertices_and_faces(t["verts"].tolist(), t["faces"]) for t in tlist]
print("4. tiling: " + ", ".join(f"layer {lid} {len(meshes)} tiles" for lid, meshes in layers.items()))

# course stripes (pitch = 65 + 6 = 71 mm) for inspection in compas_viewer
pitch = develop_geometry.TILE_W + develop_geometry.JOINT
Vt, Tt = M["top_surface"]["V"], M["top_surface"]["T"]
(ev_t, ef_t), (ov_t, of_t) = signed_distance.build_stripe_meshes(Vt, Tt, fields["top_field"]["phi"], pitch)

# formwork seated cleanly under the flat Layer 1 rib tiles
profiles, studs = [], []
for wall in M["walls"]:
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
    for stud in wall["studs"]:
        xaxis = [wall["d"][0], wall["d"][1], 0.0]
        yaxis = [wall["n"][0], wall["n"][1], 0.0]
        frame = Frame([stud["x"], stud["y"], stud["length"] / 2], xaxis, yaxis)
        studs.append(Box(develop_geometry.STUD_T, develop_geometry.STUD_D, stud["length"], frame=frame))

if SHOW:
    from compas_viewer import Viewer

    COLORS = {1: "#b44632", 2: "#b44632", 3: "#b44632"}         # one tile colour for the three layers
    viewer = Viewer()
    viewer.renderer.camera.target = camera["target"]
    viewer.renderer.camera.position = camera["position"]

    group = viewer.scene.add_group(name="profiles")
    for profile in profiles:
        group.add(profile, facecolor=Color.from_hex("#c8b48c"), show_lines=False)
    group = viewer.scene.add_group(name="studs")
    for stud in studs:
        group.add(stud, facecolor=Color.from_hex("#a0703c"))

    g_stripes = viewer.scene.add_group(name="stripes (top)", show=False)
    if ef_t:
        g_stripes.add(Mesh.from_vertices_and_faces(ev_t, ef_t), facecolor=Color.from_hex("#e8dcc4"), show_lines=False)
    if of_t:
        g_stripes.add(Mesh.from_vertices_and_faces(ov_t, of_t), facecolor=Color.from_hex("#3b6e8c"), show_lines=False)

    for layer_id, meshes in layers.items():
        group = viewer.scene.add_group(name=f"layer {layer_id}")
        for mesh in meshes:
            group.add(mesh, facecolor=Color.from_hex(COLORS[layer_id]), linecolor=Color.from_hex("#5a5a5a"))

    viewer.show()
