"""Step 5 of the MADA ribbed tile vault: two ways to tile the shell patches of step 3, side by side.

Every patch is filled with 140 x 65 mm tiles in running bond, 6 mm joints, the courses parallel to its lowest side:
  SDF   the course field: level sets of the geodesic distance from the lowest side (carried on past its ends), each tile
        centred on its course line; the bond measured from one line across the courses
  BFF   Boundary First Flattening: the patch flattened conformally with every boundary edge at its length, a regular
        running bond grid laid in the plane, its tiles mapped back onto the surface
The plain offsets of the lowest side and the tile centred between two course lines are measured too. Every layout is
measured the same way (tools/tiling/mada/compare_tiling.py): joint widths, collisions, straight joints, cut tiles, how
far tile corners stand off the surface and the kink between neighbours. Shown: the SDF tiling over the patches, the BFF
tiling beside it. The script leaves `results` (the numbers per method) and `tiles` (the tile meshes per method).

    pip install compas compas_tna compas_viewer numpy scipy matplotlib shapely
    python 05_sdf_vs_bff.py
"""
import os
import runpy
import sys

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
import compare_tiling as ct  # noqa: E402
import tiling  # noqa: E402

SHOW = globals().get("SHOW", True)                    # False when another script runs this one for its result
SHIFT = 9.0                                           # the BFF tiling drawn this far beside the SDF tiling (m)

# step 3: the model M, its shell patches and surface S
step3 = runpy.run_path(os.path.join(HERE, "03_rib_surface.py"), init_globals={"SHOW": False})
M, patches, camera = step3["M"], step3["patches"], step3["camera"]

# the methods: name, how a patch is tiled
METHODS = {
    "SDF plain offsets": lambda patch: ct.sdf_tiles(patch, "curve"),
    "SDF": lambda patch: ct.sdf_tiles(patch, "curve", M["S"], 0.6, "transversal"),
    "SDF between curves": lambda patch: ct.sdf_tiles(patch, "band", M["S"], 0.6, "transversal"),
    "BFF": lambda patch: ct.bff_tiles(patch, straight=False),
}

# every patch tiled by every method, measured the same way; a tile kept as a 20 mm box, cut by the patch outline in plan
results = {name: dict(whole=0, cut=0, collisions=0, straight=0, bed=[], head=[], lift=[]) for name in METHODS}
tiles = {name: [] for name in METHODS}
for f, p in M["patches"].items():
    source = ct.lowest_side(tiling.patch_sides(M, f), p["V"])
    patch = ct.Patch(p["V"], p["T"], p["nb"], source["idx"])
    for name, lay in METHODS.items():
        layout, _ = lay(patch)
        m = ct.measure(patch, layout)
        r = results[name]
        r["whole"] += m["whole"]; r["cut"] += m["cut"]; r["collisions"] += m["collisions"]; r["straight"] += m["straight"]
        r["bed"].append(m["bed"]); r["head"].append(m["head"]); r["lift"].append(m["lift"])
        for t, kept in zip(layout, m["kept"]):
            if not kept:
                continue
            Q = ct.corners(t)
            V = np.vstack([Q - 0.010 * t["n"], Q + 0.010 * t["n"]])
            faces = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
            tiles[name].append(Mesh.from_vertices_and_faces(V.tolist(), faces))

# the table: joints in mm (a negative joint is an overlap), lift = corner stand-off from the surface (p95, mm)
print(f"{'method':20s} {'whole':>6s} {'cut':>5s} {'collide':>8s} {'straight':>9s} {'bed p5-p95':>13s} {'head p5-p95':>13s} {'bed 5-7 mm':>11s} {'lift':>5s}")
for name, r in results.items():
    bed, head, lift = (np.concatenate(r[k]) * 1000 for k in ("bed", "head", "lift"))
    print(f"{name:20s} {r['whole']:6d} {r['cut']:5d} {r['collisions']:8d} {r['straight']:9d} "
          f"{np.percentile(bed, 5):6.1f}{np.percentile(bed, 95):7.1f} {np.percentile(head, 5):6.1f}{np.percentile(head, 95):7.1f} "
          f"{100 * np.mean(np.abs(bed - 6) <= 1):10.0f}% {np.percentile(lift, 95):5.1f}")

# viewer: the patches with the SDF tiling, beside them the patches with the BFF tiling
if SHOW:
    from compas.geometry import Translation
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.renderer.camera.target = [camera["target"][0] + 0.5 * SHIFT, camera["target"][1], camera["target"][2]]
    viewer.renderer.camera.position = [camera["position"][0] + 0.5 * SHIFT, camera["position"][1] - 6.0, camera["position"][2] + 4.0]
    for name, dx in (("SDF", 0.0), ("BFF", SHIFT)):
        move = Translation.from_vector([dx, 0.0, 0.0])
        group = viewer.scene.add_group(name=f"{name} patches")
        for patch in patches:
            group.add(patch.transformed(move), facecolor=Color.from_hex("#dcdcdc"), show_lines=False)
        group = viewer.scene.add_group(name=f"{name} tiles")
        for mesh in tiles[name]:
            group.add(mesh.transformed(move), facecolor=Color.from_hex("#b44632"), linecolor=Color.from_hex("#5a5a5a"))
    viewer.show()
