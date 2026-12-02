# `chayou_pattern` — MILP Optimal Tile-Patterning & Materialisation

Gurobi-free COMPAS 2.x + `scipy.optimize.milp` (HiGHS) port and extension of [`duchaoyu/Tiling_pattern`](https://github.com/duchaoyu/Tiling_pattern) (Du, Van Mele & Block, IASS 2023: *"Tile patterning on free-form surfaces that reduces tile cutting"*), integrated with `template_tiling`'s Signed-Heat course tiler (`tools/tiling/mada`) and C++23 Laika stereotomy engine (`tools/tiling/stereotomy`).

## 1. Chaoyu Du's T-Mesh Datasets (`data/chayou_tiling_pattern/`)

- **`tmesh.json`**: Asymmetric 3-pier freeform funicular shell (`1.72 x 1.45 x 0.36 m`, stored in `mm` in legacy COMPAS 1.x JSON). Contains `1234` vertices and `1936` raw faces (`827` redundant sub-triangles inside `deg >= 6` bricks; `1109` clean 2-manifold faces: `206` `2:1` bricks of `100 x 50 mm`, `1` `50 x 50 mm` monomer half-brick, `562` `deg=4` mortar strips, and `340` `deg=3` mortar T-junction corner triangles).
  - Union-Find contraction across mortar joints + mid-chord splitting (`load_chayou_tmesh`) recovers the exact underlying **`411`-quad manifold QuadriFlow shell** (`473` vertices, single `123`-vertex boundary loop, interior valence-3/5 singularities, deduplicating 1 legacy overlapping `deg=9` dimer in `tmesh.json`).
- **`tmesh_out.json`**: Dynamic-Relaxation (`dr_numpy`) inflated T-mesh (`1328` vertices, `1210` faces: `218` `deg=6` bricks, `5` `deg=4` monomer half-bricks, `607` mortar strips, `380` mortar triangles), recovering a **`441`-quad manifold shell** (`503` vertices).
- **`match_edges.pkl` / `benchmark_graphs.json`**: Reference Gurobi MILP matching on Chaoyu's `830`-quad dual graph (`389` bricks, `1` parallel seam, `Obj = 339.3000`). `solve_graph_pairing` reproduces the exact global optimum `Obj = 339.3000` in `~0.34 s` via SciPy HiGHS (`391` bricks including border pairs).

## 2. MILP Brick-Pairing Formulations (`milp_pairing.py`)

Given a quad (or triangle/mixed) mesh $M = (V, F)$ with dual adjacency edges $E^* = \{(f_a, f_b)\}$ and binary decision variables $x_e \in \{0, 1\}$ subject to matching constraints $\sum_{e \ni f} x_e \le 1$:

1. **`mode="max_coverage"`** (`optimal_bricks.py`): Maximizes matched interior and boundary faces, minimizing cut/monomer `1:1` half-bricks (`205` bricks + `1` parity-forced monomer = `99.76%` coverage on `tmesh.json`).
2. **`mode="running_bond"`** (`optimal_bricks3.py`): Forbids/penalizes `2x2` parallel stacked seams ($x_{e_1} + x_{e_2} \le 1$ for parallel 4-cycles) and rewards half-brick staggered course transitions (`195` full bricks, `0` parallel seams, `0` interior monomers on DR-regularized `tmesh.json`).
3. **`mode="herringbone"`** (`optimal_bricks3_herringbon.py`): Forbids **both** `2x2` parallel stacked seams **and** collinear end-to-end inline pairs ($x_{e_1} + x_{e_2} \le 1$), uniquely locking regular quad regions into an orthogonal `2:1` herringbone weave (`m = (r - c) mod 4`) that wraps cleanly around singularities (`193` full bricks, `0` interior monomers on DR-regularized `tmesh.json`).

## 3. Decoded `materialisation.3dm`, `materialisation_cm.3dm`, and `materialisation.gh`

Decompressing `materialisation.gh` (`zlib` raw deflate stream, `24,849 -> 88,007` bytes via `decode_materialisation_gh`) reveals a 6-stage Grasshopper + `GhPython` pipeline:

1. **RhinoMesh to COMPAS Mesh**: Converts Rhino surface mesh into `compas.datastructures.Mesh`.
2. **CGAL Isotropic Remeshing**: Calls `compas_cgal.meshing.remesh(mesh_in, target_length)` via `compas_cloud.Proxy`.
3. **Topological Dual**: Applies `mesh_in.dual()` to generate 5-, 6-, and 7-sided hexagonal/Voronoi cells (`287` custom polygonal cells on the 4-corner oculus/funnel shell).
4. **Vertex-Normal Offset**: Offsets vertices by $\pm 0.5 \cdot \text{thickness}$ into `top_mesh` and `bottom_mesh`.
5. **3D Voussoir Lofting**: Lofts closed 3D polyhedral blocks (`Obj[3..289]` in `materialisation.3dm`).
6. **EPiC Environmental Assessment**: Evaluates embodied energy, embodied water, GHG emissions, and **material cutting wastage (%)** from block volumes.

In `02_materialisation_3dm_tiling.py`, we contrast those `287` unique custom-cut dual polygonal blocks against:
- Chaoyu's **MILP Running-Bond (`269` bricks) & Herringbone (`291` bricks) `2:1` brick pairings** with smooth-surface normal tapered extrusion over the exact `3.00 x 3.00 x 1.22 m` funnel shell (`materialisation_cm.3dm`) and `91` whole bricks (`0` cuts) on the subdivided `196`-quad hypar saddle (`materialisation.3dm` `Obj[0..1]`), and
- `template_tiling`'s **Signed-Heat / Exact-Geodesic Continuous Course Tiling** (`tile_shell_signed_heat`, `637` tiles) and **C++23 Laika Stereotomy** (`tile_shell_stereotomy`), all verified with **0 3D collisions**.
