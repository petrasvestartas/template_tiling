"""Step 4 of the MADA ribbed tile vault: the three tile layers on the rib surface of step 3, the formwork under layer 1.

Layer 1 the ribs on the formwork, one tile across each rib; layer 2 the fills between the ribs; layer 3 one running
bond over the whole shell. Tiles 140 x 65 x 20 mm with mortar joints, every neighbouring pair checked for collisions.
After the tiling the formwork profile tops move to the underside of the layer 1 tiles. The tiling is
tools/tiling/mada/tiling.py (still in progress), fed in memory with steps 1 to 3; it takes about 13 minutes.

    pip install compas compas_tna compas_viewer numpy scipy matplotlib compas_cgal
    python 04_tiling.py
"""
import importlib
import os
import sys

from compas.colors import Color
from compas.datastructures import Mesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
rib_surface = importlib.import_module("03_rib_surface")
formwork = rib_surface.formwork
tiling = formwork.tiling

COLORS = {1: "#b44632", 2: "#d2875a", 3: "#e6c39b"}


def tile_layers(M):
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
    return fields, layers


if __name__ == "__main__":
    from compas_viewer import Viewer

    form, force = formwork.tna.form_finding()
    M = formwork.formwork(form)
    fields, layers = tile_layers(M)
    viewer = Viewer()
    formwork.look_at_vault(viewer, M)
    formwork.add_formwork(viewer, M["walls"])
    for layer, meshes in layers.items():
        group = viewer.scene.add_group(name=f"layer {layer}")
        for mesh in meshes:
            group.add(mesh, facecolor=Color.from_hex(COLORS[layer]), linecolor=Color.from_hex("#5a5a5a"))
    viewer.show()
