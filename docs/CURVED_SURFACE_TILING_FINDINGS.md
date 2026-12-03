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
  Each chain owns its exact Voronoi territory $\Omega_i = \{p \in \Omega : D_i(p) \le \min_{j \ne i} D_j(p)\}$ computed via barycentric triangle half-space clipping (`_clip_bary_halfspace`). Four exact geometric safeguards guarantee **zero gaps, zero border setbacks, and zero shattered fragments** across all three layers:
  1. **Strict 1D Outer-Perimeter Seeding (`M["outer_loop"]`)**: Seeding `exact_geodesic_distance_gc` strictly on the 1D outer perimeter vertices of each arm's arch (extended tangentially along floor-foot tabs) rather than a 2D distance band around rib centrelines eliminates zero-gradient starter plateaus ($\|\nabla\phi\| \approx 1$ right at the arch edge) and phase-locks Course $k = 0$ flush along every perimeter arch.
  2. **C2 Vector-Diffused Eikonal Polish**: Diffusing raw geodesic gradients across concave reflex caustics (`nodes 84, 95, 91` on the East lobe) via $(M + \ell_{\text{vec}}^2 L_{\cot})\,\mathbf{g}_{\text{sm}} = M\,\nabla d_{\text{raw}}$ ($\ell_{\text{vec}} = 0.30\text{ m}$), renormalizing $\|\mathbf{X}\| \equiv 1$, and integrating $L_{\cot} d_i = \nabla\cdot\mathbf{X}$ with $d_i|_{\text{src}} = 0$ dissolves C0 cut-locus shocks while preserving $\|\nabla d_i\| \in [0.96, 1.05]$ ($p_5\text{--}p_{95}$).
  3. **In-Place Seam Bevel-Trimming & Smooth Rib Corridors**: Morphologically closing Layer 1/2 rib footprints (`_smooth_brick_union`), bevel-trimming seam-cut tiles in place before attempting uphill course nudges, extending course polylines $0.36\text{ m}$ across oblique arch/opening boundaries, and placing GJK-verified Voronoi-junction closer tiles reduces uncovered pockets $> 6\text{ cm}^2$ across the entire two-lobed shell to practically zero (`6,374` total tiles: Layer 1 `842`, Layer 2 `2,754`, Layer 3 `2,778`; `0` 3D GJK collisions, minimum within-layer gap $\ge 5.00\text{ mm}$, minimum inter-layer bed $\ge 5.34\text{ mm}$).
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
   - **Smooth-Surface Normal Tapered Extrusion & Interior-Only Mortar Inset**: Steeply inclined synclastic shells ($\max\text{ slope} \approx 63^\circ$) have distinct chord sagittas along orthogonal `2:1` brick axes ($L^2 / 8R$ vs. $W^2 / 8R$). Insetting **only interior shared mortar half-planes** by $(0.55\cdot j)/\max(n_z, 0.38)$ while leaving boundary-facing edges unshrunk prior to `domain_poly.intersection`, extruding along the smooth surface normal field $\pm \tfrac{1}{2} t\,\mathbf{n}(x,y)$, and resolving residual throat contacts via `cull_bricks(..., mode="bisect")` eliminates both chord-sagitta steps and curved-oculus notches (`272` bricks in MILP Running Bond, `294` bricks in MILP Herringbone, `91` bricks on the `196`-quad hypar, `0` 3D collisions).
   - **Exact Rim-Vertex Intrinsic Geodesic Field (`tile_shell_signed_heat` & `09_funicular_pavilion`)**: Seeding `exact_geodesic_distance_gc` strictly on the 1D boundary-loop vertices of circular/oval oculi (with light boundary-pinned vertex smoothing on discretized polygon holes) guarantees $\phi \equiv 0$ identically on the rim, closed integer-brick compression key-rings, and `0` collisions (`637` tiles on the Rhino funnel shell; `490` L1 + `493` L2 tiles on Funicular Pavilion `#9`).

---

## 6. Parametric Sensitivity Animations (`examples/gifs/generate_parameter_gifs.py`)

Four QHD (`2560 × 1440`) pure-orthographic, dither-free unshaded animated GIFs (`examples/gifs/generate_parameter_gifs.py`) systematically sweep the governing parameters of each tiling family:

1. **C++23 Stereotomy Parameters (`20_gif_cpp_stereotomy_params.gif`)**:
   - **Course yaw $\psi \in [0^\circ, 90^\circ]$**: Rotates geodesic marching frames continuously across $K > 0$ domes while keeping border cuts flush.
   - **Bond grammar, unit scale & mortar $j$**: Transitions between Stretcher, perimeter-framed Flemish, Stack, $45^\circ$ Herringbone, fine Rasilla, and isometric Chebyshev nets.
   - **Streamline family, normal offset $z_{\text{off}}$ & `cull` mode**: Demonstrates `cull="none"` 3D overlaps vs. `cull="priority"` holes vs. `cull="bisect"` zero-gap mitres across parallel, diagonal, principal-curvature $\kappa_1$, and asymptotic hypar courses.
2. **Signed Distance & Signed Heat Sources (`21_gif_sdf_sources_sweep.gif`)**:
   - Sweeps eight Dirichlet / Signed-Heat source topologies on the two-lobed MADA shell (single west wall, single SW foot, both south feet, all 5 floor supports via global Signed Heat, skylight opening rims, full perimeter outline, raw unsmoothed 4-arm guides showing the East concave caustic, and C2 vector-diffused 4-arm guides).
3. **BFF Conformal Flattening Parameters (`22_gif_bff_flattening_params.gif`)**:
   - Continuously interpolates boundary target curvature straightening $\lambda \in [0, 1]$ between natural free-boundary BFF ($u|_{\partial M} = 0$) and rectangular springing straightening ($\tilde{k} = 0$), sweeps 2D UV lattice orientation $\theta_{\text{uv}}$, and compares raw 3D area-compression clashes against priority dropping and 3D GJK bevel trimming.
4. **MILP Pairing, DR Equilibrium & Multi-Wythe Parameters (`23_gif_essential_masonry_milp_params.gif`)**:
   - Sweeps force-density Dynamic Relaxation inflation pressure $p \in [0.0, 1.15]\text{ kN/m}^2$ + MILP objective (`max_coverage` $\to$ soft parallel penalty $\to$ hard `running_bond` $\to$ orthogonal `herringbone` lock), funnel quad cell resolution $h \in [95, 165]\text{ mm}$ & grid orientation $\alpha$, and progressive 3-wythe Catalan assembly (`Layer 1 ribs -> Layer 2 ribs -> 16 crossing infills -> Layer 3 extrados`).

---

## 7. Smooth Rib-Node Stereotomy, One-Way Flush Infill Patches & Seam-Free Layer 3 (`Slide 15–18` Upgrade)

Redesigning all three masonry wythes of the MADA ribbed tile vault (`tools/tiling/mada/surfaces.py`, `signed_distance.py`, `masonry_tiling.py`, and `cpp/tiler_gjk.cpp`) to minimize cut tiles, eliminate rib-node kinks/slivers, and start every infill patch cleanly from one side till the opposite end established four architectural stereotomy principles:

1. **Decoupled Falsework Centerline & C2 Tangent-Frame Fairing + Symmetric Corner/V-Foot Mitres (`tile_ribs_layer1`, `tile_ribs_layer2`)**:
   - Smoothing a piecewise-linear TNA rib polyline aggressively in position ($\sigma_{xy} \gg 15\text{ mm}$) pulls $140\text{ mm}$ rib bricks inward off straight masonite falsework walls at bends, whereas leaving tangent vectors unsmoothed snaps brick frames by $25^\circ\text{--}35^\circ$ across a single joint. Keeping centerline filleting tight ($\sigma_{xy} = 60\text{ mm}$, $< 8\text{ mm}$ corner offset) while smoothing the tangent field over a wider window ($\sigma_{\text{tang}} = 240\text{ mm}$) keeps every brick centered on its masonite profile while fanning orientation gradually ($\approx 3^\circ\text{--}5^\circ$ per brick) with zero wedge cuts along gentle arches ($\le 36^\circ$).
   - Breaking sharp perimeter corners ($> 40^\circ$: `node 50` at $88.4^\circ$, `node 48` at $60.0^\circ$, `node 11` at $55.1^\circ$, `node 66` at $43.2^\circ$, `node 41` at $42.3^\circ$) and all six V-feet (`15–18`, `43–46`, `53–55`, `71–74`, `77–79`, `99–100`) onto **exact symmetric 2D angle-bisector mitre half-planes** (`_RIB_MITRE_PAIRS`), combined with C2 analytical foreshortened rib corridors and span-aware elastic mortar modulation ($j \in [5.5, 9.6]\text{ mm}$ centered symmetrically on each clear span between through-ribs), eliminates asymmetric foot splinters, node pile-ups, and short stub slivers (`826` L1 tiles, `690` whole, `0` collisions, $\ge 5.30\text{ mm}$ min gap).

2. **One-Way Flush-Start Layer 2 Infill Patches (`PATCH_START_RIB` & Half-Plane-Anchored Carrier Buffer)**:
   - Seeding multi-wall opposing boundary conditions on trapezoidal/triangular bays bends courses into S-hooks and slices both the starting course and ending course lengthwise (`1,065` cut tiles on Layer 2 previously, with `Course 0` rip-cut on `13/16` patches).
   - Selecting **one continuous straight long rib side** (`PATCH_START_RIB[f]`, $L = 0.83\text{--}1.78\text{ m}$) per patch, buffering the triangle carrier mesh $9.5\text{ cm}$ outward on the side/end ribs (so final closer contours never truncate) while clipping flush along `p_dom`'s starting rib edge ($\phi \equiv 0$ exact to the millimeter), solving the C2 vector-diffused unit-speed geodesic field ($\|\nabla\phi\| \equiv 1$), phase-locking Course $k = 0$ to $\phi = 0$, and anchoring even-course start phase with a whole brick at perpendicular side ribs cuts patch outline-cuts nearly in half (**Layer 2 `outline_cut` reduced from `1,065` down to `712` (`-353` fewer cut tiles)**, `1,814` whole bricks, `0` dropped-brick holes, `0` collisions).

3. **Opening-Closed Seam-Free Layer 3 Arch Field (`mode="smooth_arch"`)**:
   - Competing multi-arm wavefronts (`min_i D_i`) introduce three interior medial Voronoi seams across the visible crown (`~150+` extra diagonal seam cuts) and diffract around octagonal skylight corners (`node 91`).
   - Solving a single C2 unit-speed geodesic arch field starting flush along the straight West support wall ($x = 0$, $\phi \equiv 0$) over the **opening-closed smooth shell `S`** carries courses level across both octagonal openings without diffraction kinks, eliminates **100% of interior Voronoi seams** (`interior_cut = 0`), and reduces Layer 3 `outline_cut` from **`932` down to `775`** (`1,869` whole uncut tiles, `2,661` total Layer 3 tiles, `0` collisions).

4. **Exact-Polygon-Area Multi-Axis Bevel Trimming, Over-Extended Courses & Concave-Valley Voussoir Tapering (`bevel_trim_cut_tile_against_obstacle`, `close_residual_pocket_cpp`)**:
   - Approximating preserved brick size by axis-aligned bounding-box span $\Delta u \cdot \Delta v$ instead of **exact 2D polygon area** allows a $43^\circ$ diagonal corner chop across a staggered running-bond brick (which still touches all four bounding extremes, $\Delta u \cdot \Delta v = L \cdot W$) to outscore a $1\text{ mm}$ face-parallel bed trim ($L \cdot (W - 0.001)$), leaving small missing corner triangles one row inside oblique boundaries. Computing the **exact 2D convex-hull polygon area** summed over `cand.parts` in $(\mathbf{e}_x, \mathbf{e}_y)$ and weighting face-aligned bed/head normals ($\pm\mathbf{e}_{y,t}, \pm\mathbf{e}_{x,t}, \pm\mathbf{e}_{y,\text{obs}}, \pm\mathbf{e}_{x,\text{obs}}$) above center-to-center vectors eliminates diagonal corner chops completely.
   - **Over-extending tiling courses & rib spans and cutting small closer pieces (`>= 2.0 mm` caliper)**: buffering patch & top-shell field carriers $24\text{--}26\text{ cm}$ past side/closer boundaries, extending course polylines $55\text{ cm}$ along end tangents and $+1.85$ courses past $\phi_{\max}$, over-extending Layer 1 & Layer 2 rib spans by $115\text{--}175\text{ mm}$ into oblique crossings/mitres (scoring mortar elasticity only on core stations while retaining acute tip closer triangles), using actual bevel-trimmed 3D brick footprints for `rib2_excl`, capping concave-valley rigid head-joint slide to $\le 14\text{ mm}$ with 3D voussoir head-joint tapering across the East `node 91` funnel crease, and running `close_residual_pocket_cpp` reduces above-ground uncovered corner triangles from **`200.4 cm²` $\to$ `6.9 cm²` (`99.998%`) on Layer 2** and **`139.9 cm²` $\to$ `1.5 cm²` (`99.9996%`) on Layer 3**, while increasing Layer 3 whole uncut bricks to **`1,905`** (`727` outline-cut; **`6,074` total 3-layer tiles: L1 `848`, L2 `2,582`, L3 `2,644`**, `0` intra-layer and `0` inter-layer 3D GJK collisions, min gaps `5.22 / 5.03 / 5.01 mm`, L1–L2 min bed `5.51 mm`, L2–L3 min bed `5.58 mm`).


