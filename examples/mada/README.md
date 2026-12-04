# MADA examples

The MADA ribbed tile vault (Block et al., FABRICATE 2014), one Python example per step, numbered in the order they run.
Every example is a plain script read top to bottom: no `main`, no functions to find, the result shown in compas_viewer
at the end, nothing written to disk. A later step runs the one before it with `SHOW = False` (via `runpy`) and takes its
variables, so each file starts where the previous one ends. Heavy geometric, PDE, flattening, and 3D GJK masonry tiling
computations run in the C++20 `nanobind` extension [`tools/tiling/mada/cpp`](../../tools/tiling/mada/cpp) (linking
`geometry-central`, GeometryCollective `boundary-first-flattening`, `CGAL`, and `Eigen`, auto-compiled via CMake on
first import) wrapped by [`tools/tiling/mada`](../../tools/tiling/mada); `compas`, `compas_tna`, `compas_viewer` and
`compas_cgal` come from pip, they are not part of this repository.

```bash
pip install compas compas_tna compas_viewer compas_cgal nanobind numpy scipy matplotlib shapely
cd examples/mada
python 00_tna_basics.py              # TNA on a square vault with an oculus, the steps on a simple case
python 01_tna_form_finding.py        # the MADA thrust network and its force diagram
python 02_formwork.py                # the formwork under the ribs: stud walls with masonite profiles
python 03_rib_surface.py             # smooth principal-curvature shell, non-overlapping rib strips, flush infill patches, trimmed top surface
python 04_tiling.py                  # Signed Heat course fields, stripes, and collision-free three-layer masonry tiling
python 05_offset_centering_test.py   # plain geodesic offsets vs Signed Heat courses, and curve-centering comparison
python 05_sdf_vs_bff.py              # the patches tiled two ways, course field (SDF) and Boundary First Flattening (BFF), measured
python 06_bff_comparison.py          # Boundary First Flattening (Sawhney & Crane 2017) 2D-to-3D tiling comparison
python 07_catalan_vault_gallery.py   # 17 historical & contemporary 3D NURBS Catalan / Guastavino vaults & stairs (0 collisions)
pip install pynanoinstantmeshes
python 08_brick_matching.py          # the top layer as bricks matched on a quad mesh (Instant Meshes + integer program)
```

| example | takes | leaves | what it shows |
|---|---|---|---|
| `00_tna_basics.py` | | | compas_tna on a 10 x 10 m vault on four corners with an oculus: pattern, supports, opening, relax, boundaries, force diagram, lmin bounds, horizontal, vertical to a 3 m crown |
| `01_tna_form_finding.py` | `data/templates/mada/mada_form_diagram.json` | `form`, `force`, `DATA` | the traced form diagram (101 nodes, 19 supports with their heights, two octagonal openings, force densities, lmin / hmin), the force diagram placed from q, `horizontal_nodal`, `vertical_from_zmax` to a 2.33 m crown. Shown: thrust network, form diagram in plan and force diagram beside it, every edge coloured by its horizontal force (blue low, red high), the same colour on a form edge and its force edge |
| `02_formwork.py` | step 1 | `M`, `profiles`, `studs`, `camera` | ribs straight in plan, one C2-smooth principal-curvature shell surface `S` (run on into the floor at node 91, the support at the tip of the right opening, so the floor cuts every layer flat there as at the leg feet), non-overlapping 14 cm rib strips on `S`, and one planar stud wall per rib segment under them: 46 walls, 200 studs, 92 masonite profiles |
| `03_rib_surface.py` | step 2 | `M`, `strips`, `patches`, `top_mesh`, `camera` | smooth rib strips meeting cleanly at nodes (zero overlaps), 16 flush infill patches between ribs (zero lift, shared boundary vertices, clean vertical cuts), and 1 smooth top surface trimmed vertically by the original plan outline and 2 octagonal openings |
| `04_tiling.py` | step 3 | `fields`, `layers`, `profiles`, `studs` | Course fields: one per infill patch from a straight rib (layer 2) and one C2 unit-speed arch field from the west wall over the whole shell (layer 3), cut a joint apart on the two valley creases (east of the node 91 foot and through the waist foot); course stripes and three-layer `140 x 65 x 20 mm` masonry tiling (`~6 mm` joints, beds `>= 5.5 mm`, 0 collisions across 6,771 tiles), with formwork seated under layer 1 |
| `05_offset_centering_test.py` | step 3 | `study`, `tiles_plain`, `tiles_on`, `tiles_between` | side-by-side test of plain geodesic offset curves vs Signed Heat courses, and tiles centred ON a course curve vs centred BETWEEN neighbouring curves |
| `05_sdf_vs_bff.py` | step 3 | `results`, `tiles` | every shell patch filled with 140 x 65 mm tiles in running bond, 6 mm joints, courses parallel to its lowest side, two ways: SDF and BFF (`tools/tiling/mada/bff.py`), measured by `compare_tiling.measure` |
| `06_bff_comparison.py` | step 3 | `bff_patches`, `bff_tiles_all`, `shm_tiles_all` | Boundary First Flattening (Sawhney & Crane 2017) of all 16 infill patches, 2D running-bond grid in UV space, pullback mapping to 3D rigid tiles, and quantitative comparison of joint spread, cut count, distortion, and 3D collisions |
| `07_catalan_vault_gallery.py` | | `vaults`, `total_tiles`, `total_cols` | Generalized 3D rational/bicubic NURBS Catalan & Guastavino vaulting gallery across 17 typologies including 3 authentic Catalan stair topologies (helicoidal Union Club stair, Guastavino 1886 Patent parabolic arch stair, and St. Paul's Chapel 180-deg U-turn stair with horizontal treads, vertical brick risers, and curved-soffit spandrel masonry), tight 5.8 mm groin/hip mitre seams, border-aligned straight courses, 16,295 tiles, 0 collisions |
| `08_brick_matching.py` | step 4 | `tiles`, `kinds`, `pairs` | The quad-mesh brick matching of Du, Van Mele & Block (IASS 2023), automated on the layer 3 surface in step 4's `140 x 65 x 20 mm` tiles: grown 25 cm past the outline, remeshed at 73 mm by Instant Meshes, the quads paired into bricks by an integer program (HiGHS) that prefers bricks along step 4's courses and penalises head joints in line, half bats and closers where no pair fits; at the foot on the right opening, where the layer runs into the floor as a cone too tight for the mesh, level rings of tiles laid round the foot; tiles laid on the cells (a brick that would rock laid as two halves), settled into even joints with the tiles beside them turned parallel, cut at the outline and at step 4's valley seams and rested on their own bed, pockets too small for a closer left to the mortar (0 collisions, 0 tiles lying over each other); measured beside step 4's layer 3 |
