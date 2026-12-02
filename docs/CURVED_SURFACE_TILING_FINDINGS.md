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
3. **Sharp Dihedral Outlines Only (`cos_tol = 0.985`)**: Suppressing coplanar triangle-fan diagonals on 12-triangle brick meshes prevents foreshortened bricks from turning into dark ink blobs and keeps every joint legible at 4K UHD (`3840 × 2160`).
