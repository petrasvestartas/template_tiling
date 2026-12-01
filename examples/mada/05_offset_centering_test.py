"""Step 5 of the MADA ribbed tile vault: plain geodesic offset curves vs Signed Heat courses, and curve centering test.

Tests two geometric questions on the doubly curved MADA shell and its 16 infill patches:
  1. Why plain geodesic offset curves fail on doubly curved surfaces (K != 0):
       - Jacobi focusing d(kappa_g)/du = -kappa_g^2 - K creates cut-locus shocks and sharp C0 medial-axis kinks;
       - Rigid 140 x 65 x 20 mm tiles are Euclidean chords, so geodesic curvature creates sagitta L^2|kappa_g|/8 and
         normal curvature tilts 20 mm thick tiles by T*P|kappa_n|/2, closing nominal 6 mm joints into collisions.
  2. Centred ON a course curve (gamma_k) vs centred BETWEEN two neighbouring curves ([gamma_k, gamma_{k+1}]):
       - Centering on gamma_0 slices the entire starter course at the feet/ribs in half lengthwise (~32.5 mm strips);
       - Centering on gamma_k makes upper/lower mortar joints asymmetric wherever |grad phi| varies and ignores
         secant fan rotation between gamma_k and gamma_{k+1};
       - Centering between [gamma_k, gamma_{k+1}] preserves full whole starter tiles, equalizes bed joints, and
         eliminates interior cuts and 3D collisions.

    pip install compas compas_tna compas_viewer compas_cgal nanobind numpy scipy matplotlib shapely
    python 05_offset_centering_test.py
"""
import os
import runpy
import sys

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Polyline

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
import offset_analysis  # noqa: E402

SHOW = globals().get("SHOW", True)

# step 3: smooth shell S, non-overlapping ribs, flush infill patches, and trimmed top surface
step3 = runpy.run_path(os.path.join(HERE, "03_rib_surface.py"), init_globals={"SHOW": False})
M = step3["M"]

study = offset_analysis.run_offset_and_centering_study(M)

kg = study["kinks_geo_top"]
ks = study["kinks_shm_top"]
tiles_plain, st_plain = study["top_plain"]
tiles_on, st_on = study["top_on_curve"]
tiles_between, st_between = study["top_between"]
p_on = study["patches_on_stats"]
p_bw = study["patches_between_stats"]

print("5. offset & centering test:")
print(
    f"  course contour kinks (top shell): plain geodesic offsets p95={kg['p95_deg']:.1f} deg, max={kg['max_deg']:.1f} deg "
    f"| Signed Heat p95={ks['p95_deg']:.1f} deg, max={ks['max_deg']:.1f} deg"
)
for label, st in (
    ("top: plain geodesic offsets    ", st_plain),
    ("top: centred ON course curve   ", st_on),
    ("top: centred BETWEEN curves    ", st_between),
    ("16 patches: centred ON curve   ", p_on),
    ("16 patches: centred BETWEEN    ", p_bw),
):
    print(
        f"  {label} | tiles={st['total']:4d} (whole={st['whole']:4d}, cut={st['cut']:3d}, "
        f"starter-half-sliced={st['starter_sliced']:3d}) | joints p10/p50/p90={st['p10_mm']:.1f}/{st['p50_mm']:.1f}/{st['p90_mm']:.1f} mm "
        f"| <5mm={st['below_5mm']:3d}, collisions={st['collisions']:3d}"
    )

if SHOW:
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.renderer.camera.target = [13.7, -3.0, 0.9]
    viewer.renderer.camera.position = [13.7, -25.5, 14.5]

    panels = [
        ("1. plain geodesic offsets", 0.0, tiles_plain, st_plain, study["geo_contours_top"]),
        ("2. centred ON course curve", 9.5, tiles_on, st_on, study["shm_contours_top"]),
        ("3. centred BETWEEN curves", 19.0, tiles_between, st_between, study["shm_contours_top"]),
    ]

    for name, dx, tlist, st, contours in panels:
        shift = np.array([dx, 0.0, 0.0])
        group = viewer.scene.add_group(name=name)
        for pts in contours:
            if len(pts) >= 2:
                group.add(Polyline((pts + shift[None, :]).tolist()), linecolor=Color.from_hex("#222222"), linewidth=1.4)
        for idx, t in enumerate(tlist):
            mesh = Mesh.from_vertices_and_faces((t["verts"] + shift[None, :]).tolist(), t["faces"])
            span_v = float(np.ptp((t["verts"] - t["c"][None, :]) @ t["ey"]))
            is_half_starter = t.get("course", -1) == 0 and t["is_cut"] and span_v < 0.042
            if idx in st["clashing_indices"]:
                col = "#d62728"  # crimson: < 5 mm violation or 3D collision
            elif is_half_starter:
                col = "#f28e2b"  # amber: starter course sliced in half along gamma_0
            elif t["is_cut"]:
                col = "#b87a4b"  # darker terracotta: clean outline/floor cut
            else:
                col = "#e6c39b"  # light terracotta: whole 140x65x20 mm tile
            group.add(mesh, facecolor=Color.from_hex(col), linecolor=Color.from_hex("#4a4a4a"))

    viewer.show()
