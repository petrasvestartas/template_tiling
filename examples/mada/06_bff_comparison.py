"""Step 6 of the MADA ribbed tile vault: Boundary First Flattening (BFF, Sawhney & Crane 2017) tiling comparison.

Flattens each of the 16 doubly curved infill patches to 2D with Boundary First Flattening (u|_dM = 0 isometric-boundary
conformal parameterization via Dirichlet-to-Neumann boundary curvature compatibility and Hilbert conjugate extension),
lays a uniform 2D running-bond grid (140 x 65 mm tiles, 6 mm joints) aligned with the mason's upward course direction,
maps the tiles back to 3D as rigid 140 x 65 x 20 mm ceramic prisms, and compares joint spread, cut count, conformal &
area distortion, and 3D GJK collisions against our Signed Heat masonry tiling.

    pip install compas compas_tna compas_viewer compas_cgal nanobind numpy scipy matplotlib shapely
    python 06_bff_comparison.py
"""
import os
import runpy
import sys

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Polyline
import shapely

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
import bff  # noqa: E402
import masonry_tiling as mt  # noqa: E402
import offset_analysis  # noqa: E402
import signed_distance as sd  # noqa: E402

SHOW = globals().get("SHOW", True)

# step 3: smooth shell S, non-overlapping ribs, flush infill patches, and trimmed top surface
step3 = runpy.run_path(os.path.join(HERE, "03_rib_surface.py"), init_globals={"SHOW": False})
M = step3["M"]
S = M["S"]

Omega_tiling = mt.build_tiling_domain(M, foot_ext=0.14)
patch_fields = sd.compute_patch_course_fields(M)
_, rib2_fp = mt.tile_ribs_layer2(M, Omega_tiling)
rib2_excl = rib2_fp.buffer(mt.JOINT + 0.0022, join_style=2)

patch_domains_cmp = {}
for f in sorted(M["patches"]):
    p = M["patches"][f]
    vs = [v for v in p["poly_idx"] if M["cls"][v] in "VS"]
    has_floor_sup = any(M["cls"][v] == "S" and M["Z"][v] < 0.02 for v in vs)
    if has_floor_sup:
        p_dom = p["poly"].buffer(0.14, join_style=2).intersection(Omega_tiling).difference(rib2_excl)
        geoms = [p_dom] if p_dom.geom_type == "Polygon" else list(getattr(p_dom, "geoms", []))
        p_dom = max(geoms, key=lambda g: g.area) if geoms else p["poly"].difference(rib2_excl)
    else:
        p_dom = p["poly"].intersection(Omega_tiling).difference(rib2_excl)
    patch_domains_cmp[f] = p_dom
patch_fields_ext = sd.compute_patch_course_fields(M, Omega_tiling=Omega_tiling, patch_domains=patch_domains_cmp)

bff_patches = {}
bff_tiles_all = []
shm_tiles_all = []
bff_stats_per_patch = []
shm_stats_per_patch = []

qc_weighted_num, qc_area_den, max_qc_all = 0.0, 0.0, 1.0
log_sq_num = 0.0
all_lin_scales = []
total_flips = 0

for f in sorted(M["patches"]):
    p = M["patches"][f]
    p_dom = patch_domains_cmp[f]

    res_bff = bff.tile_patch_via_bff(S, mt.OFFSET[2], p, patch_fields[f], p_dom)
    bff_patches[f] = res_bff
    bff_tiles_all.extend(res_bff["tiles_3d"])
    bff_stats_per_patch.append((f, offset_analysis.evaluate_tile_set(res_bff["tiles_3d"], p_dom)))

    d_info = res_bff["bff"]["distortion"]
    a_3d = res_bff["bff"]["A_3d"]
    p_area = float(a_3d.sum())
    qc_weighted_num += d_info["mean_qc"] * p_area
    qc_area_den += p_area
    max_qc_all = max(max_qc_all, d_info["max_qc"])
    log_sq_num += (d_info["rms_log_scale"] ** 2) * p_area
    all_lin_scales.append(np.exp(d_info["log_scale_face"]))
    total_flips += d_info["flipped_triangles"]

    pf_e = patch_fields_ext[f]
    Vp = S.offset_point(pf_e["V_carrier"][:, :2], mt.OFFSET[2])
    t_shm = mt.tile_field_domain(S, mt.OFFSET[2], Vp, pf_e["T_carrier"], pf_e, p_dom, layer_id=2, group_name=f"patch_{f}")
    shm_tiles_all.extend(t_shm)
    shm_stats_per_patch.append((f, offset_analysis.evaluate_tile_set(t_shm, p_dom)))

bff_global = offset_analysis.evaluate_tile_set(bff_tiles_all)
shm_global = offset_analysis.evaluate_tile_set(shm_tiles_all)
lin_cat = np.concatenate(all_lin_scales)
mean_qc = qc_weighted_num / max(qc_area_den, 1e-12)
rms_log_u = float(np.sqrt(log_sq_num / max(qc_area_den, 1e-12)))
s_p5, s_p95 = np.percentile(lin_cat, [5, 95])

print("6. BFF flattening vs Signed Heat masonry tiling (16 infill patches):")
print(
    f"  BFF parameterization distortion: quasi-conformal Gamma/gamma mean={mean_qc:.4f}, max={max_qc_all:.4f}, "
    f"flipped={total_flips} | log-scale rms={rms_log_u:.4f} (2D/3D length stretch p5..p95 = {s_p5:.3f}..{s_p95:.3f})"
)
print(
    f"  BFF 2D->3D mapped  : tiles={bff_global['total']:4d} (whole={bff_global['whole']:4d}, cut={bff_global['cut']:3d}) | "
    f"joints p10/p50/p90={bff_global['p10_mm']:.1f}/{bff_global['p50_mm']:.1f}/{bff_global['p90_mm']:.1f} mm "
    f"(spread p90-p10={bff_global['p90_mm']-bff_global['p10_mm']:.1f} mm, min={bff_global['min_mm']:.2f} mm) | "
    f"<5mm={bff_global['below_5mm']:3d}, collisions={bff_global['collisions']:3d}"
)
print(
    f"  Signed Heat masonry: tiles={shm_global['total']:4d} (whole={shm_global['whole']:4d}, cut={shm_global['cut']:3d}) | "
    f"joints p10/p50/p90={shm_global['p10_mm']:.1f}/{shm_global['p50_mm']:.1f}/{shm_global['p90_mm']:.1f} mm "
    f"(spread p90-p10={shm_global['p90_mm']-shm_global['p10_mm']:.1f} mm, min={shm_global['min_mm']:.2f} mm) | "
    f"<5mm={shm_global['below_5mm']:3d}, collisions={shm_global['collisions']:3d}"
)

if SHOW:
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.renderer.camera.target = [4.8, -3.0, 0.9]
    viewer.renderer.camera.position = [4.8, -24.5, 14.5]

    # 1. Left (-8.2 m): 16 BFF-flattened 2D UV patches with their 2D running-bond grids on z = 0
    g_uv = viewer.scene.add_group(name="1. BFF 2D flattened patches + grid")
    for idx_p, f in enumerate(sorted(bff_patches)):
        row, col_i = divmod(idx_p, 4)
        origin = np.array([-8.5 + col_i * 1.9, -5.8 + row * 1.85, 0.0])
        UV_al, F_p = bff_patches[f]["uv_mesh"]
        V_uv3 = np.column_stack([UV_al[:, 0] + origin[0], UV_al[:, 1] + origin[1], np.zeros(len(UV_al))])
        g_uv.add(Mesh.from_vertices_and_faces(V_uv3.tolist(), F_p.tolist()), facecolor=Color.from_hex("#dce7eb"), show_lines=False)
        bnd = bff_patches[f]["uv_bnd"]
        bnd3 = np.column_stack([bnd[:, 0] + origin[0], bnd[:, 1] + origin[1], np.full(len(bnd), 0.002)])
        g_uv.add(Polyline(np.vstack([bnd3, bnd3[:1]]).tolist()), linecolor=Color.from_hex("#1f3b5c"), linewidth=1.8)
        for box2, is_cut in bff_patches[f]["uv_tiles"]:
            c2 = np.asarray(box2.exterior.coords, float)[:-1]
            v2_3 = [[x + origin[0], y + origin[1], 0.004] for x, y in c2]
            g_uv.add(
                Mesh.from_vertices_and_faces(v2_3, [[0, 1, 2, 3]]),
                facecolor=Color.from_hex("#b87a4b" if is_cut else "#e6c39b"),
                linecolor=Color.from_hex("#5a5a5a"),
            )

    # 2. Center (0.0 m): BFF 2D grid mapped back to 3D rigid tiles (crimson = < 5 mm or colliding)
    g_bff3 = viewer.scene.add_group(name="2. BFF mapped to 3D")
    for rs in M["rib_strips"]:
        g_bff3.add(Mesh.from_vertices_and_faces(rs["V"].tolist(), rs["T"].tolist()), facecolor=Color.from_hex("#8d5b4c"), show_lines=False)
    for idx_t, t in enumerate(bff_tiles_all):
        col = "#d62728" if idx_t in bff_global["clashing_indices"] else ("#b87a4b" if t["is_cut"] else "#e6c39b")
        g_bff3.add(Mesh.from_vertices_and_faces(t["verts"].tolist(), t["faces"]), facecolor=Color.from_hex(col), linecolor=Color.from_hex("#4a4a4a"))

    # 3. Right (+9.5 m): Signed Heat masonry tiling (0 collisions, uniform ~6 mm joints, whole interior tiles)
    shift_r = np.array([9.5, 0.0, 0.0])
    g_shm3 = viewer.scene.add_group(name="3. Signed Heat masonry 3D")
    for rs in M["rib_strips"]:
        g_shm3.add(Mesh.from_vertices_and_faces((rs["V"] + shift_r[None, :]).tolist(), rs["T"].tolist()), facecolor=Color.from_hex("#8d5b4c"), show_lines=False)
    for idx_t, t in enumerate(shm_tiles_all):
        col = "#d62728" if idx_t in shm_global["clashing_indices"] else ("#b87a4b" if t["is_cut"] else "#e6c39b")
        g_shm3.add(
            Mesh.from_vertices_and_faces((t["verts"] + shift_r[None, :]).tolist(), t["faces"]),
            facecolor=Color.from_hex(col),
            linecolor=Color.from_hex("#4a4a4a"),
        )

    viewer.show()
