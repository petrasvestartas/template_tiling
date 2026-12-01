"""Step 4 of the MADA ribbed tile vault: the three tile layers on the rib surface of step 3, the formwork under layer 1.

Layer 1 the ribs on the formwork, one tile across each rib; layer 2 the fills between the ribs; layer 3 one running
bond over the whole shell. Tiles 140 x 65 x 20 mm with mortar joints, every neighbouring pair checked for collisions.
After the tiling the formwork profile tops move to the underside of the layer 1 tiles. The tiling is
tools/tiling/mada/tiling.py (still in progress), fed in memory with steps 1 to 3; it takes about 13 minutes. The
script runs top to bottom and leaves `fields` (the tiles per layer) and `layers` (their meshes).

    pip install compas compas_tna compas_viewer numpy scipy matplotlib compas_cgal
    python 04_tiling.py
"""
import os
import runpy
import sys

from compas.colors import Color
from compas.datastructures import Mesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
import export_fabrication  # noqa: E402
import tiling  # noqa: E402

SHOW = globals().get("SHOW", True)                    # False when another script runs this one for its result

# step 3: the model M with its rib surface
step3 = runpy.run_path(os.path.join(HERE, "03_rib_surface.py"), init_globals={"SHOW": False})
M, camera = step3["M"], step3["camera"]

# the fields of the courses on the rib surface of steps 2 and 3, then the tiles of the three layers
tiling.build_geometry = lambda: M
fields = tiling.build_fields()
fields = tiling.lay_tiles(fields)

# tiles: one closed prism per part of a tile (a tile cut round a corner has several parts)
layers = {}
for layer, tiles in fields["tiles"].items():
    meshes = []
    for tile in tiles:
        for prism in tile.part_vertices():
            n = len(prism) // 2
            faces = [list(range(n))[::-1], list(range(n, 2 * n))]
            faces += [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
            meshes.append(Mesh.from_vertices_and_faces(prism.tolist(), faces))
    layers[layer] = meshes
print("4. tiling: " + ", ".join(f"layer {layer} {len(meshes)} tiles" for layer, meshes in layers.items()))

# the formwork after the tiling: its profile tops now follow the underside of the layer 1 tiles
profiles, studs = [], []
for wall in M["walls"]:
    for side in ("L", "R"):
        V, F = export_fabrication.profile_mesh(wall, side)
        if V is not None:
            profiles.append(Mesh.from_vertices_and_faces(V.tolist(), [list(map(int, f)) for f in F]))
    for stud in wall["studs"]:
        V, F = export_fabrication.stud_box(wall, stud)
        studs.append(Mesh.from_vertices_and_faces(V.tolist(), [list(map(int, f)) for f in F]))

# viewer: the formwork and the three layers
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
    for layer, meshes in layers.items():
        group = viewer.scene.add_group(name=f"layer {layer}")
        for mesh in meshes:
            group.add(mesh, facecolor=Color.from_hex(COLORS[layer]), linecolor=Color.from_hex("#5a5a5a"))
    viewer.show()
