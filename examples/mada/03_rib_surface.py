"""Step 3 of the MADA ribbed tile vault: smooth rib strips, flush infill surfaces between ribs, and trimmed top surface.

S is one C2-smooth bicubic B-spline height field fitted to the TNA network with principal-curvature alignment along
the main ribs. On S:
  - rib strips (14 cm wide) follow the principal curvature of the main ribs and meet cleanly at nodes with zero overlap;
  - surfaces between ribs lie flush on S (not lifted) with shared boundary vertices and clean vertical cuts along the
    original rib and plan outlines;
  - the top surface sits at the top-layer shell offset and is trimmed vertically by the original plan outline and the
    two octagonal openings.

    pip install compas compas_tna compas_viewer compas_cgal nanobind numpy scipy matplotlib shapely
    python 03_rib_surface.py
"""
import os
import runpy

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Polyline

HERE = os.path.dirname(os.path.abspath(__file__))

SHOW = globals().get("SHOW", True)

# step 2: the model M and the formwork meshes
step2 = runpy.run_path(os.path.join(HERE, "02_formwork.py"), init_globals={"SHOW": False})
M, profiles, studs, camera = step2["M"], step2["profiles"], step2["studs"], step2["camera"]
S = M["S"]

# rib strips on S: smooth, principal-curvature aligned, meeting cleanly at nodes with zero overlaps (flush, no z lift)
strips = []
strip_ranks = []
rib_outlines = []
for rs in M["rib_strips"]:
    strips.append(Mesh.from_vertices_and_faces(rs["V"].tolist(), rs["T"].tolist()))
    strip_ranks.append(rs["rank"])
    ring = np.vstack([rs["outline"], rs["outline"][:1]])
    rib_outlines.append(Polyline(S.point(ring).tolist()))

# surfaces between ribs: flush with the rib strips on S (zero lift), trimmed vertically by the rib and plan outlines
patches = []
for f in sorted(M["patches"]):
    patch = M["patches"][f]
    patches.append(Mesh.from_vertices_and_faces(patch["V"].tolist(), patch["T"].tolist()))

# top surface: smooth normal offset above S, trimmed vertically by the original plan outline and the two openings
top_data = M["top_surface"]
top_mesh = Mesh.from_vertices_and_faces(top_data["V"].tolist(), top_data["T"].tolist())
top_outlines = []
for loop_xy in [top_data["outer"]] + top_data["holes"]:
    ring = np.vstack([loop_xy, loop_xy[:1]])
    top_outlines.append(Polyline(S.offset_point(ring, top_data["offset"]).tolist()))

print(
    f"3. rib surface: {len(strips)} non-overlapping rib strip pieces, "
    f"{len(patches)} flush infill patches, 1 trimmed top surface (2 openings)"
)

if SHOW:
    from compas_viewer import Viewer

    RANK_COLORS = {0: "#b44632", 1: "#d9822b", 2: "#3b7ea1"}
    viewer = Viewer()
    viewer.renderer.camera.target = camera["target"]
    viewer.renderer.camera.position = camera["position"]
    group = viewer.scene.add_group(name="profiles")
    for profile in profiles:
        group.add(profile, facecolor=Color.from_hex("#c8b48c"), show_lines=False)
    group = viewer.scene.add_group(name="studs")
    for stud in studs:
        group.add(stud, facecolor=Color.from_hex("#a0703c"))
    group = viewer.scene.add_group(name="rib strips")
    for strip, rank in zip(strips, strip_ranks):
        group.add(strip, facecolor=Color.from_hex(RANK_COLORS[rank]), show_lines=False)
    for line in rib_outlines:
        group.add(line, linecolor=Color.from_hex("#2d2d2d"), linewidth=1.5)
    group = viewer.scene.add_group(name="surfaces between ribs")
    for patch in patches:
        group.add(patch, facecolor=Color.from_hex("#9ec4a3"), show_lines=False)
    group = viewer.scene.add_group(name="top surface")
    group.add(top_mesh, facecolor=Color.from_hex("#7aa6d8"), opacity=0.38, show_lines=False)
    for line in top_outlines:
        group.add(line, linecolor=Color.from_hex("#1f3b5c"), linewidth=2.0)
    viewer.show()
