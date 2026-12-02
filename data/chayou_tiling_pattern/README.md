# Chaoyu Du Tiling Pattern & Materialisation Datasets

Curated shell meshes, T-meshes, MILP matching benchmarks, and Rhino/Grasshopper materialisation models integrated with `tools/tiling/chayou_pattern`.

## Contents

| File | Origin | Geometry & Units | Description |
|------|--------|------------------|-------------|
| `tmesh.json` | [`duchaoyu/Tiling_pattern/data`](https://github.com/duchaoyu/Tiling_pattern/tree/main/data) | `1234` vertices, `1936` raw faces (`1109` deduplicated 2-manifold faces), `mm` (`1.72 x 1.45 x 0.36 m`) | Asymmetric 3-pier freeform funicular Catalan shell T-mesh (`205` `100x50 mm` `deg=6` bricks, `1` monomer `50x50 mm` half-brick, `1` `deg=9` singular brick, `902` mortar joint faces; contracts cleanly to a `413`-quad manifold QuadriFlow shell). |
| `tmesh_out.json` | [`duchaoyu/Tiling_pattern/data`](https://github.com/duchaoyu/Tiling_pattern/tree/main/data) | `1328` vertices, `1210` faces, `mm` (`1.82 x 1.45 x 0.53 m`) | Dynamic-Relaxation (`dr_numpy`) inflated freeform T-mesh (`218` `deg=6` bricks, `5` `deg=4` monomer half-bricks, `987` mortar joint faces; contracts cleanly to a `441`-quad manifold shell). |
| `match_edges.pkl` | [`duchaoyu/Tiling_pattern`](https://github.com/duchaoyu/Tiling_pattern) | `389` matched face-pairs on `830`-quad dual graph | Reference Gurobi MILP optimal pairing solution (`Obj = 339.3`, `1` parallel seam) from `optimal_bricks3.py`. |
| `materialisation_cm.3dm` | BRG Materialisation study | Rhino 3DM (`Centimeters`), `551` vertices, `1009` triangles (`3.00 x 3.00 x 1.219 m`) | Four-corner funicular vault shell with an asymmetric interior funnel opening (`2` boundary loops: `71` outer, `22` inner). |
| `materialisation.3dm` | BRG Materialisation study | Rhino 3DM (`Millimeters`, `290` objects) | `[0]` `10x10` bicubic NURBS `Brep` hypar saddle; `[1]` `64`-vertex `49`-quad (`7x7`) hypar mesh; `[2]` `551`-vertex `1009`-triangle funnel shell; `[3..289]` `287` lofted 3D dual hexagonal/Voronoi voussoir blocks. |
| `materialisation.gh` | BRG Materialisation study | Grasshopper binary deflate archive (`25 KB`) | Parametric Grasshopper + `GhPython` + `compas_cgal.meshing.remesh` + `mesh.dual()` + normal-offset block lofting + EPiC embodied energy/water/GHG & wastage assessment pipeline. |

## Attribution & Reference

- Du, C., Van Mele, T., and Block, P. (2023). *Tile patterning on free-form surfaces that reduces tile cutting*. In **Proceedings of the IASS 2023 Symposium: Integration of Design and Fabrication**, Melbourne, Australia.
- Source repository: <https://github.com/duchaoyu/Tiling_pattern> (MIT License, Copyright (c) 2024 Chaoyu Du).
