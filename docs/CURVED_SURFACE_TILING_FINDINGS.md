# Curved-Surface Masonry Tiling & Stereotomy Findings

This document records the geometric, algorithmic, and visualization findings implemented in `template_tiling` (`tools/tiling/mada/`, `tools/tiling/stereotomy/`, and `tools/tiling/chayou_pattern/`).

---

## 1. MADA Ribbed Tile Vault — Arm-Edge Geodesic Direction (`TOP_GUIDES`)

On the multi-opening MADA ribbed tile vault (Block et al., *FABRICATE* 2014), the extrados shell (**Layer 3**) has five floor supports, a west wall springing (`x = 0`), and two octagonal openings:

- **Built & optimal masonry direction (`mode="arm_guides"`, default in `signed_distance.py` & `masonry_tiling.py`)**:
  Courses run **along the arms** as exact intrinsic-Delaunay geodesic parallels (`geodesic.heat_idt_far`) of one outer free-edge chain per arm:
  ```python
  TOP_GUIDES = [[7, 12, 20, 23], [27, 30], [45, 41, 37], [17, 9, 0]]
  ```
  Each chain owns its exact Voronoi territory $\Omega_i = \{p \in \Omega : D_i(p) \le \min_{j \ne i} D_j(p)\}$ computed via barycentric triangle half-space clipping (`_clip_bary_halfspace`). Along the crown medial spine where two arm families meet ($D_i = D_j$), the higher-priority arm runs through with whole tiles and the meeting arm is trimmed cleanly at a $6\text{ mm}$ mortar joint (`0` 3D GJK collisions across all `5,907` tiles: Layer 1 `846`, Layer 2 `2,743`, Layer 3 `2,318`; minimum within-layer gap $\ge 5.01\text{ mm}$, minimum inter-layer bed $\ge 5.29\text{ mm}$).
- **Comparison with foot-climbing smooth global fields (`mode="smooth_global"`)**:
  Driving courses upward from narrow floor-foot tips eliminates interior medial seams, but rotates courses $90^\circ$ relative to the perimeter arches and forces steep oblique cuts along the long free edges. Starting from the four outer perimeter arches (`TOP_GUIDES`) aligns every border course flush with the free arch edges and concentrates cuts along a single clean crown ridge seam.

---

## 2. Eliminating Gaps & Shards on Doubly-Curved Shells ($K \ne 0$)

Independent per-brick tangent marching (e.g., stepping each brick separately along its local surface normal) diverges on $K < 0$ saddles (opening triangular inter-course slits) and converges on $K > 0$ domes (causing end-to-end collisions and shattered cut slivers). Ten iterative stereotomy benchmarks (`test_stereotomy_cpp`) established four exact remedies implemented in C++23 (`tools/tiling/stereotomy/cpp/`):

1. **Parallel-Offset Geodesic Strips + Planar-Faced Quad Solids (`stretcher_bond`, `flemish_bond`, `tile_curvature_strips`)**:
   Instead of placing independent rigid boxes that separate or collide when courses bend, adjacent bed curves $(C_r, C_{r+1})$ define a continuous masonry strip. Stepping modular arc-length cuts along the strip midline and constructing exact planar-faced convex hexahedra (`make_planar_quad_solid`) eliminates both inter-course gaps and intra-course overlaps on arbitrary $K > 0$ and $K < 0$ NURBS shells (`0` collisions).
2. **Discrete Chebyshev Net for Curved Herringbone (`herringbone_bond`, `tile_chebyshev`)**:
   Herringbone bonds interlock two orthogonal brick directions, so standard UV or geodesic grids shear or tear on $K \ne 0$ surfaces. Solving the compass condition $\|\partial S/\partial s\| = \|\partial S/\partial t\| = 1$ via Newton projection (`compass_solve`, $\Delta L < 0.9\text{ mm}$) maps a 2D modular herringbone lattice isometrically onto doubly-curved shells with `0` gaps and `0` collisions.
3. **Full-Strip Overshoot & Oblique Closer Preservation at Borders**:
   When courses cross a vault arch boundary at a shallow angle ($10^\circ\text{--}30^\circ$), clamping arc-length cuts near the strip midline or rejecting clipped bricks below $10\%$ nominal volume drops valid triangular closer wedges and produces staircase notches. Extending strip cuts across the full margined surface patch ($[0, s_{\max}]$) and clipping against exact boundary half-spaces with a $1.5\%\text{--}2.0\%$ dust threshold produces razor-flush borders on every arch.
4. **Closed-Ring Dome Stagger Seam (`tile_voussoirs`, `closed_u=True`)**:
   On periodic shells ($u \in [0, 2\pi]$) with half-brick odd-course stagger (`shift = 0.5`), wrapping the upper parameter across $2\pi \to 0$ with tapered radial side planes closes every ring completely (`392/392` blocks, `0` seam gaps, `0` collisions).

---

## 3. Flush Catalan Perimeter Borders & Unified Stair Masonry

- **Catenary Sail Vault (`03_sail_vault_iwlab`) & Gothic Ribbed Vault (`10_gothic_ribbed_catalan`)**:
  External horizontalNURBS lip extensions outside the springing footprint create protruding corner wings. Placing a 2-layer $45^\circ$-mitred perimeter arch border strictly flush inside $[-h_x, +h_x] \times [-h_y, +h_y]$ and tucking Layer 1 webs $6\text{ mm}$ inside intrados ribs yields crisp vertical perimeter faces and `0` collisions.
- **Catalan & Guastavino Stairs (`08`, `16`, `17`, and 9-stair atlas `guastavino_stairs.py`)**:
  Soffit wythes, spandrel ribs, risers, treads, and tile parapets share a unified terracotta/buff clay masonry palette so structural layers and stepped superstructures read as one coherent masonry system.

---

## 4. Architectural Scheme Visualization Standards

For technical masonry schemes and stereotomy diagrams:
1. **Pure Orthographic Projection (`view = "ortho"`)**: Parallel courses, bed joints, and cutting planes remain parallel without perspective foreshortening.
2. **Unshaded Flat Albedo (`rendermode = "shaded"`, `is_lighted = False`)**: Eliminates dark Phong falloff on steeply inclined vault legs and soffits.
3. **Sharp Dihedral Outlines Only (`cos_tol = 0.82` with N-Gon Diagonal Exclusion)**: Excluding internal fan-triangulation diagonals of n-gon faces and suppressing coplanar triangle-fan diagonals prevents foreshortened bricks from turning into dark ink blobs and keeps every joint legible at 4K UHD (`3840 × 2160`).

---

## 5. MILP Optimal Brick-Pairing (`duchaoyu/Tiling_pattern`) & Materialisation Funnel Study

Integrating and extending Du, Van Mele & Block (*IASS* 2023, [`duchaoyu/Tiling_pattern`](https://github.com/duchaoyu/Tiling_pattern)) in `tools/tiling/chayou_pattern/` (`scipy.optimize.milp` / HiGHS, zero proprietary Gurobi dependency) alongside the Rhino/Grasshopper materialisation study (`data/chayou_tiling_pattern/materialisation.{gh,3dm}` and `materialisation_cm.3dm`) established four key findings:

1. **Exact QuadriFlow Shell Recovery & HiGHS Global Optimality (`tmesh.json`, `tmesh_out.json`, `match_edges.pkl`)**:
   - Legacy COMPAS 1.x T-meshes embed `2:1` brick dimers (`deg >= 6`), `1:1` half-brick monomers (`deg = 4`), `deg = 4` mortar strips, and `deg = 3` T-junction triangles (`1,234` vertices and `1,109` clean 2-manifold faces in `tmesh.json` after stripping `827` redundant sub-triangles). Union-Find contraction across mortar joints + collinear mid-chord splitting + duplicate-quad filtering recovers the exact underlying **`411`-quad** (`tmesh.json`) and **`441`-quad** (`tmesh_out.json`) manifold QuadriFlow shells.
   - On Chaoyu's `830`-quad benchmark dual graph (`benchmark_graphs.json`), open-source SciPy HiGHS reproduces the exact Gurobi global optimum **`Obj = 339.3000`** in `~0.34 s`.
   - Across `tmesh.json` (`411` unique quads), `mode="max_coverage"` achieves **`205` `2:1` bricks + `1` parity-forced half-brick (`99.76%` whole-brick coverage, `0` collisions)**; after bug-fixed sparse force-density Dynamic Relaxation (`regularize_quad_shell_dr`), `mode="running_bond"` (`195` bricks) and `mode="herringbone"` (`193` bricks) eliminate **100% of interior half-bricks (`0` interior cuts, `0` parallel stacked seams, `0` collisions)**.
2. **Decoded 6-Stage Grasshopper Pipeline (`materialisation.gh` & `materialisation.3dm`)**:
   Decompressing the raw-deflate `materialisation.gh` archive (`88,007` bytes) reveals a 6-stage `GhPython` workflow:
   `RhinoMesh -> COMPAS Mesh -> compas_cgal.meshing.remesh -> mesh_in.dual() (5/6/7-gon Voronoi cells) -> ±0.5*t vertex-normal offset -> 287 custom polyhedral voussoirs -> EPiC embodied energy, water, GHG & cutting-wastage (%) assessment`.
   Because dual polygonalization (`mesh_in.dual()`) produces `287` unique 5-, 6-, and 7-sided blocks, **100% of blocks require bespoke CNC/robotic cutting**.
3. **Standardized `2:1` MILP Brick-Pairing vs. Custom Dual Voussoirs on `materialisation_cm.3dm`**:
   On the `3.00 × 3.00 × 1.22 m` 4-corner plunging funnel vault (`551` vertices, `1,009` triangles) and the `196`-quad subdivided hypar saddle (`Obj[1]` in `materialisation.3dm`):
   - **Smooth-Surface Normal Tapered Extrusion**: Steeply inclined synclastic shells ($\max\text{ slope} \approx 63^\circ$) have distinct chord sagittas along orthogonal `2:1` brick axes ($L^2 / 8R$ vs. $W^2 / 8R$). Scaling 2D joint insets by $1/n_z$, clipping footprints against the exact outer-arch and inner-funnel loops, and extruding along the smooth surface normal field $\pm \tfrac{1}{2} t\,\mathbf{n}(x,y)$ eliminates chord-sagitta steps and achieves **`0` 3D collisions** (`269` bricks in MILP Running Bond, `291` bricks in MILP Herringbone, `91` whole bricks with `0` cuts on the `196`-quad hypar).
   - **Exact Rim-Vertex Intrinsic Geodesic Field (`tile_shell_signed_heat`)**: Seeding `exact_geodesic_distance_gc` strictly on the 1D boundary-loop vertices of the inner funnel opening guarantees $\phi \equiv 0$ identically on the rim and $\|\nabla\phi\| = 1$ everywhere up to the rim (`0` zero-gradient plateaus, `0` collisions).
