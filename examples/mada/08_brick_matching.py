"""Step 8 of the MADA ribbed tile vault: the top layer laid as bricks matched on a quad mesh.

The quad-mesh brick matching of Du, Van Mele & Block (IASS 2023) as a colleague runs it in Grasshopper, automated:
the surface grown past its outline and remeshed at half a brick cell, the adjacency of the quads, `optimal_bricks`
pairing them into bricks with a penalty on head joints in line, and the cells past the outline trimmed. Here on step
4's top layer surface, with the same 140 x 65 x 20 mm tiles (a flat 240 x 115 tile, the size of the prototype's top
layer, does not lie on the small right shell):
  - the layer 3 surface, cleared above layer 2 as step 4 makes it, grown 25 cm past the plan outline and remeshed at
    73 mm (140 + 6 mm head joint, 65 + 8 mm bed joint) by Instant Meshes, its field smoothed on the surface: pure
    quads, a singular point a vertex where three or five quads meet, never a triangle or a pentagon
  - quads paired into bricks by an integer program (HiGHS, windows of 300 quads): bricks along step 4's courses
    preferred, head joints in line penalised, no brick bent round a singular vertex; unpaired quads become half bats
  - the cells relaxed toward their templates on the surface; at the foot on the right opening, where the layer runs
    down into the floor as a cone too tight for any quad mesh, the cells replaced by level rings of tiles round the
    foot, as a mason lays the foot of a column (halves where a whole tile would rock, head joints off those below)
  - one tile laid on each cell, settled into even joints with the tiles beside it turned parallel (the rings held), a
    brick that would rock more than 12 mm on its bed laid as two halves, the tiles round a singular point fitted to
    their cells (laid whole and held where less than 4 % stands out of the cell, else cut to it), everything cut
    exactly at the outline and at step 4's seams on the valley creases, each piece resting on its own bed above layer
    2, a tile that cannot lie left out, fit-cut where still tight, and the pockets left closed by closers cut square
    to their face where a piece of a ninth of a tile fits, the smaller ones left to the mortar
  - measured as step 4 is (collisions, joints, layer 2 bed), by the pairs of tiles lying over each other, and by the
    head joints stacked over the course below

    pip install pynanoinstantmeshes
    python 08_brick_matching.py
"""
import os
import runpy
import sys

import numpy as np
import shapely
from compas.colors import Color
from compas.datastructures import Mesh
from scipy.spatial import cKDTree
from shapely.geometry import Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
import masonry_tiling  # noqa: E402
import quad_bricks  # noqa: E402
from cpp_ext import _mada_cpp  # noqa: E402

SHOW = globals().get("SHOW", True)

# step 4: the three layers laid along their course fields
step4 = runpy.run_path(os.path.join(HERE, "04_tiling.py"), init_globals={"SHOW": False})
M, fields, camera = step4["M"], step4["fields"], step4["camera"]
region = fields["Omega_tiling"]
step4_tiles = {lid: [t["_cpp"] for t in fields["layers"][lid]] for lid in (1, 2, 3)}

# the layer 3 surface, cleared above layer 2 as step 4 makes it
x_min, y_min = M["X"].min(axis=0)
x_max, y_max = M["X"].max(axis=0)
surf = _mada_cpp.SmoothOffsetGridCpp.build_cleared(
    M["S"]._cpp, float(masonry_tiling.OFFSET[3] + 0.0032), step4_tiles[2],
    float(x_min), float(x_max), float(y_min), float(y_max), 0.0060, masonry_tiling.shapely_to_cpp_polys(region),
)

# quad mesh: the surface grown 25 cm past the outline, remeshed at half a brick cell
V, T = quad_bricks.grown_mesh(region, surf)
QV, QP = quad_bricks.instant_meshes(V, T)
print(f"8. quad mesh: {len(QP)} quads, {quad_bricks.singular_vertices(QP, len(QV)).sum()} singular vertices")

# weights: 1 on the layer, 0.25 in a band of two cells past the outline (partners of the bricks cut there), 0 beyond
outlines = [Polygon(QV[q][:, :2]) for q in QP]
band = region.buffer(2.2 * quad_bricks.CELL)
weight = np.where(shapely.intersects(outlines, region), 1.0, np.where(shapely.intersects(outlines, band), 0.25, 0.0))

# courses: along the level lines of step 4's top course field, at every quad
top = fields["top_field"]
centres = np.array([QV[q].mean(0) for q in QP])
nearest = cKDTree(top["V_carrier"][top["T_carrier"]].mean(1)[:, :2]).query(centres[:, :2])[1]
course = np.cross(quad_bricks.normal(surf, centres), top["G"][nearest])
course /= np.linalg.norm(course, axis=1, keepdims=True) + 1e-12

# bricks: quads paired by the integer program, unpaired quads half bats
pairs, stacked = quad_bricks.brick_matching(QV, QP, weight, course=course)
groups = quad_bricks.cells(QV, QP, pairs, weight, course)
count = {kind: sum(len(cl) for k, cl, _ in groups if k == kind) for kind in ("brick", "half")}
print(f"   {count['brick']} bricks, {count['half']} half bats, {stacked} vertices with head joints in line")

# cells relaxed toward their templates on the surface
X = quad_bricks.relax(QV, groups, surf)

# the foot on the right opening (node 91): its cells replaced by level rings, laid from the valley crease
seams = region.difference(fields["Omega_l3"])
zones = []
for foot in M["opening_feet"]:
    X, groups, zone = quad_bricks.foot_rings(X, groups, surf, fields["Omega_l3"], M["X"][foot, :2], seams=seams)
    zones.append(zone)
print(f"   level rings round the feet on openings: {len(zones)}, {shapely.union_all(zones).area:.2f} m2 of the layer")

# tiles, laid in C++: on the cells, settled into even joints (the rings held), cut at the outline and at step 4's seams
# on the valley creases, rested on their bed above layer 2, fit-cut where still tight
tiles, kinds = quad_bricks.lay_tiles(X, groups, fields["Omega_l3"], surf, step4_tiles[2], held=shapely.union_all(zones))
print(f"   {kinds.count('fitted')} tiles cut to their cells at singular points, {kinds.count('closer')} closers")

# measured as step 4 is, beside step 4's own layer 3
for name, layer, size in (("step 4 courses", step4_tiles[3], (masonry_tiling.TILE_L, masonry_tiling.TILE_W)),
                          ("matched bricks", tiles, (quad_bricks.TILE_L, quad_bricks.TILE_W))):
    st = _mada_cpp.evaluate_tile_set_cpp(layer, 0.0)
    bed = _mada_cpp.audit_inter_layer_cpp(step4_tiles[1], step4_tiles[2], layer)
    n_stacked, n_pairs = quad_bricks.stacked_joints(layer, *size)
    n_over = len(quad_bricks.lying_over(layer))
    print(f"   {name}: {st.total} tiles ({st.whole} whole) | joints p10/p50/p90 {st.p10_mm:.1f}/{st.p50_mm:.1f}/"
          f"{st.p90_mm:.1f} mm, min gap {st.min_mm:.2f} mm, collisions {st.collisions}, lying over each other {n_over} | "
          f"layer 2 bed {bed.min_bed_23_mm:.2f} mm ({bed.collisions_23} collisions) | head joints stacked "
          f"{100 * n_stacked / n_pairs:.1f}%")

if SHOW:
    from compas_viewer import Viewer

    COLORS = {"brick": "#b44632", "half": "#d9a441", "fitted": "#6b8f5e", "closer": "#3b6e8c"}
    viewer = Viewer()
    viewer.renderer.camera.target = camera["target"]
    viewer.renderer.camera.position = camera["position"]

    group = viewer.scene.add_group(name="quad mesh", show=False)
    group.add(Mesh.from_vertices_and_faces(X.tolist(), [list(map(int, q)) for q in QP]), facecolor=Color.from_hex("#e8dcc4"))

    for layer_id in (1, 2):
        group = viewer.scene.add_group(name=f"layer {layer_id} (step 4)")
        for t in step4_tiles[layer_id]:
            group.add(Mesh.from_vertices_and_faces(np.asarray(t.verts).tolist(), [list(f) for f in t.faces]),
                      facecolor=Color.from_hex("#bfbfbf"), linecolor=Color.from_hex("#5a5a5a"))

    group = viewer.scene.add_group(name="layer 3 (step 4)", show=False)
    for t in step4_tiles[3]:
        group.add(Mesh.from_vertices_and_faces(np.asarray(t.verts).tolist(), [list(f) for f in t.faces]),
                  facecolor=Color.from_hex("#bfbfbf"), linecolor=Color.from_hex("#5a5a5a"))

    group = viewer.scene.add_group(name="layer 3 (matched bricks)")
    for t, kind in zip(tiles, kinds):
        group.add(Mesh.from_vertices_and_faces(np.asarray(t.verts).tolist(), [list(f) for f in t.faces]),
                  facecolor=Color.from_hex(COLORS[kind]), linecolor=Color.from_hex("#5a5a5a"))

    viewer.show()
