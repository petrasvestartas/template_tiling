"""Step 7: Generalized 3D Rational NURBS Catalan & Guastavino Vaulting Gallery (C++20 `_mada_cpp`).

Demonstrates how the C++20 Signed Heat Method + CGAL trimmed NURBS mesher + spine/rib tiler + 3D GJK masonry tiler
generalizes beyond the MADA ribbed vault to fifteen historical and contemporary Catalan / Guastavino vault typologies
in authentic architectural scale, rise-to-span ratio, and terracotta / rasilla tile dimensions:

   1. Catalan Segmental Barrel Vault       (Lopez Lopez, Roca, Van Mele & Block 2019; 2.80 x 2.00 m, 280x140x14 mm)
   2. Guastavino Spherical Dome w/ Oculus  (Ochsendorf 2010, Ch. 4; 5.00 m span, 6"x12" = 305x152x20 mm rings)
   3. Catenary Sail Vault w/ Arch Lips     (Al Asali / IW Lab 2021 & wood SailVault; 4.20 x 3.30 m + 4 arch lips)
   4. Guastavino Pendentive Byzantine Dome (Ochsendorf 2010, St. Paul's Chapel; 4.20 x 4.20 m square bay)
   5. Catalan Cross / Groin Vault          (Ochsendorf 2010, Oyster Bar & wood CrossVault; 4.00 x 4.00 m)
   6. Catalan Cloister / Pavilion Vault    (Friar Lorenzo de San Nicolas 1639; 4.00 x 4.00 m, 4 hip-mitred webs)
   7. Gaudi's Undulating Conoid Roof       (Escoles de la Sagrada Familia 1909; 5.60 x 3.40 m ruled conoid shell)
   8. Guastavino Helicoidal Stair Vault    (Ochsendorf 2010, Union Club; true 3D curving NURBS arch-soffit ramp)
   9. Free-Form 3-Leg Funicular Pavilion   (Lopez Lopez 2013 Map13 Brick-topia; 5.60 m tripod + oculus)
  10. Gothic Quadripartite Ribbed Vault    (1382 Jofre Chapel Valencia & wood GothicRibbed; intrados brick ribs)
  11. Guastavino Banded Herringbone Dome   (Bronx Zoo / Chapel of Our Lady, Du et al. IASS 2023; chevron gores)
  12. ETH 2011 Free-Form Funicular Shell   (Davis, Rippmann & Block 2012, vimeo/60064510; thrust fold + point foot)
  13. Medellin WUF7 Funnel-Column Vault    (Lopez Lopez et al. IASS 2014, vimeo/111505778; central funnel column)
  14. Muncunill / Dieste Gaussian Vault    (Terrassa 1907 & Lopez Lopez SAHC 2016; catenary clerestory S-vault)
  15. Vaulted Floor with Edge Lunettes     (Lopez Lopez et al. IASS 2014, vimeo/193874177; 4 corner piers + lunettes)
  16. Guastavino Parabolic Stair Vault     (US Patent No. 336,047 (1886) / Cassinello Fig. 21; parabolic arch + steps)
  17. Guastavino U-Turn Vaulted Staircase  (St. Paul's Chapel / Carnegie Tech, Ochsendorf Figs. 7.1-7.6; 180 deg turn)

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

print("7. Catalan & Guastavino 3D NURBS vaulting gallery (17 typologies, C++20 3D GJK verified):")
vaults = cn.build_all_catalan_vaults(log=print)

total_tiles = sum(sum(v["audit"][lid]["total"] for lid in v["layers"]) for v in vaults)
total_cols = sum(
    sum(v["audit"][lid]["collisions"] for lid in v["layers"])
    + sum(il["collisions"] for il in v["audit"]["inter_layer"])
    for v in vaults
)
print(f"7. summary: {len(vaults)} NURBS vaults, {total_tiles} tiles across all layers, {total_cols} total 3D collisions")

if SHOW:
    import numpy as np
    from compas.colors import Color
    from compas.datastructures import Mesh
    from compas_viewer import Viewer
    from compas_viewer.scene import Tag

    viewer = Viewer()
    viewer.renderer.camera.fov = 28
    viewer.renderer.camera.target = [0.0, 0.0, 0.8]
    viewer.renderer.camera.position = [0.0, -52.0, 36.0]

    pitch_x = 6.8
    pitch_y = 7.8

    c_surf = Color(0.84, 0.88, 0.92)
    palette = {
        "rib": Color(0.55, 0.27, 0.16),
        "l1_w": Color(0.87, 0.68, 0.48),
        "l1_c": Color(0.76, 0.36, 0.24),
        "l2_w": Color(0.80, 0.46, 0.29),
        "l2_c": Color(0.68, 0.22, 0.16),
        "l3_w": Color(0.86, 0.81, 0.72),   # limestone horizontal treads
        "l3_c": Color(0.70, 0.35, 0.22),   # brick risers & spandrel courses
    }

    for idx, v in enumerate(vaults):
        col = idx % 6
        row = idx // 6
        shift = np.array([(col - 2.5) * pitch_x, (1 - row) * pitch_y, 0.0])

        grp = viewer.scene.add_group(name=v["key"])
        s_grp = viewer.scene.add_group(name=f"{v['key']}_nurbs")
        for md in v["meshes"]:
            Vm = (np.asarray(md.V) + shift).tolist()
            Fm = np.asarray(md.F, dtype=int).tolist()
            s_grp.add(Mesh.from_vertices_and_faces(Vm, Fm), facecolor=c_surf, opacity=0.25, show_lines=False)

        for lid in sorted(v["layers"]):
            l_grp = viewer.scene.add_group(name=f"{v['key']}_layer{lid}")
            buckets = {"rib": ([], []), f"l{lid}_w": ([], []), f"l{lid}_c": ([], [])}
            for t in v["layers"][lid]:
                is_rib = ("rib" in t["group"]) or ("meridian" in t["group"]) or ("lip_" in t["group"]) or ("border_ring" in t["group"])
                if lid == 3:
                    bkey = "l3_w" if ("tread" in t["group"]) else "l3_c"
                else:
                    bkey = "rib" if (is_rib and not t["is_cut"]) else (f"l{lid}_c" if t["is_cut"] else f"l{lid}_w")
                bv, bf = buckets[bkey]
                base = len(bv)
                bv.extend((t["verts"] + shift).tolist())
                for face in t["faces"]:
                    bf.append([base + vi for vi in face])
            for bkey, (bv, bf) in buckets.items():
                if bf:
                    l_grp.add(Mesh.from_vertices_and_faces(bv, bf), facecolor=palette[bkey], show_lines=True, linewidth=0.6)

        short_label = f"{idx + 1}. " + v["title"].split(" (")[0].replace("Catalan ", "").replace("Guastavino ", "")
        grp.add(Tag(short_label, (shift + np.array([-2.2, -2.8, 0.10])).tolist(), height=16))

    viewer.show()
