"""Step 7: Generalized 3D Rational NURBS Catalan & Guastavino Vaulting Gallery (C++20 `_mada_cpp`).

Demonstrates how the C++20 Signed Heat Method + CGAL trimmed NURBS mesher + 3D GJK masonry tiler generalizes
beyond the MADA ribbed vault to nine historical and contemporary Catalan / Guastavino vault typologies in
authentic architectural scale, rise-to-span ratio, and terracotta / rasilla tile dimensions:

  1. Catalan Segmental Barrel Vault       (Lopez Lopez, Roca, Van Mele & Block 2019; 2.80 x 2.00 m, 280x140x14 mm)
  2. Guastavino Spherical Dome w/ Oculus  (Ochsendorf 2010, Ch. 4; 5.00 m span, 6"x12" = 305x152x20 mm rings)
  3. Catenary Sail Vault on 4 Piers       (Al Asali / IW Lab 2021; 4.20 x 3.30 m, orthogonal cross-ring Layer 2)
  4. Guastavino Pendentive Byzantine Dome (Ochsendorf 2010, St. Paul's Chapel; 4.20 x 4.20 m square bay)
  5. Catalan Cross / Groin Vault          (Ochsendorf 2010, Oyster Bar; 4.00 x 4.00 m, 4 groin-mitred NURBS webs)
  6. Catalan Cloister / Pavilion Vault    (Friar Lorenzo de San Nicolas 1639; 4.00 x 4.00 m, 4 hip-mitred webs)
  7. Gaudi's Undulating Conoid Roof       (Escoles de la Sagrada Familia 1909; 5.60 x 3.40 m ruled conoid shell)
  8. Guastavino Helicoidal Stair Vault    (Ochsendorf 2010, Union Club; true 3D curving NURBS arch-soffit ramp)
  9. Free-Form 3-Leg Funicular Pavilion   (Davis/Block 2012 ETH & Lopez Lopez 2013 Brick-topia; tripod + oculus)

    python 07_catalan_vault_gallery.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, "..", "..", "tools", "tiling", "mada"))
if TOOLS not in sys.path:
    sys.path.insert(0, TOOLS)

SHOW = globals().get("SHOW", True)

import catalan_nurbs as cn

print("7. Catalan & Guastavino 3D NURBS vaulting gallery (9 typologies, C++20 3D GJK verified):")
vaults = cn.build_all_catalan_vaults(log=print)

total_tiles = sum(v["audit"][1]["total"] + v["audit"][2]["total"] for v in vaults)
total_cols = sum(
    v["audit"][1]["collisions"] + v["audit"][2]["collisions"] + v["audit"]["inter_layer"][0]["collisions"]
    for v in vaults
)
print(f"7. summary: {len(vaults)} NURBS vaults, {total_tiles} tiles across 2 layers each, {total_cols} total 3D collisions")

if SHOW:
    import numpy as np
    from compas.colors import Color
    from compas.datastructures import Mesh
    from compas_viewer import Viewer
    from compas_viewer.scene import Tag

    viewer = Viewer()
    viewer.renderer.camera.target = [0.0, 0.0, 0.9]
    viewer.renderer.camera.position = [0.0, -18.5, 13.5]

    pitch_x = 7.4
    pitch_y = 6.8

    c_surf = Color(0.84, 0.88, 0.92)
    c_l1_whole = Color(0.87, 0.68, 0.48)
    c_l1_cut = Color(0.76, 0.36, 0.24)
    c_l2_whole = Color(0.80, 0.46, 0.29)
    c_l2_cut = Color(0.68, 0.22, 0.16)

    for idx, v in enumerate(vaults):
        col = idx % 3
        row = idx // 3
        shift = np.array([(col - 1) * pitch_x, (1 - row) * pitch_y, 0.0])

        grp = viewer.scene.add_group(name=v["key"])
        s_grp = viewer.scene.add_group(name=f"{v['key']}_nurbs")
        for md in v["meshes"]:
            Vm = (np.asarray(md.V) + shift).tolist()
            Fm = np.asarray(md.F, dtype=int).tolist()
            s_grp.add(Mesh.from_vertices_and_faces(Vm, Fm), facecolor=c_surf, opacity=0.25, show_lines=False)

        for lid, c_w, c_c in ((1, c_l1_whole, c_l1_cut), (2, c_l2_whole, c_l2_cut)):
            l_grp = viewer.scene.add_group(name=f"{v['key']}_layer{lid}")
            for t in v["layers"][lid]:
                Vt = (t["verts"] + shift).tolist()
                col_t = c_c if t["is_cut"] else c_w
                l_grp.add(Mesh.from_vertices_and_faces(Vt, t["faces"]), facecolor=col_t, show_lines=True, linewidth=0.6)

        short_label = f"{idx + 1}. " + v["title"].split(" (")[0].replace("Catalan ", "").replace("Guastavino ", "")
        grp.add(Tag(short_label, (shift + np.array([-1.6, -2.8, 0.10])).tolist(), height=18))

    viewer.show()
