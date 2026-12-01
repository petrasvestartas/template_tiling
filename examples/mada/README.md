# MADA examples

The MADA ribbed tile vault (Block et al., FABRICATE 2014), one Python example per step, numbered in the order they run.
Every example is a plain script read top to bottom: no `main`, no functions to find, the result shown in compas_viewer
at the end, nothing written to disk. A later step runs the one before it with `SHOW = False` (via `runpy`) and takes its
variables, so each file starts where the previous one ends. The library code the steps call is in
[`tools/tiling/mada`](../../tools/tiling/mada); compas_tna and compas_viewer come from pip, they are not part of this
repository.

```bash
pip install compas compas_tna compas_viewer numpy scipy matplotlib compas_cgal shapely
cd examples/mada
python 00_tna_basics.py          # TNA on a square vault with an oculus, the steps on a simple case
python 01_tna_form_finding.py    # the MADA thrust network and its force diagram
python 02_formwork.py            # the formwork under the ribs: stud walls with masonite profiles
python 03_rib_surface.py         # the shell surface and the rib strips on it, over the formwork
python 04_tiling.py              # the three tile layers on the formwork (about 13 minutes)
python 05_sdf_vs_bff.py          # the patches tiled two ways, course field (SDF) and Boundary First Flattening (BFF), measured
```

| example | takes | leaves | what it shows |
|---|---|---|---|
| `00_tna_basics.py` | | | compas_tna on a 10 x 10 m vault on four corners with an oculus: pattern, supports, opening, relax, boundaries, force diagram, lmin bounds, horizontal, vertical to a 3 m crown |
| `01_tna_form_finding.py` | `data/templates/mada/mada_form_diagram.json` | `form`, `force`, `DATA` | the traced form diagram (101 nodes, 19 supports with their heights, two octagonal openings, force densities, lmin / hmin), the force diagram placed from q, `horizontal_nodal`, `vertical_from_zmax` to a 2.33 m crown. Shown: thrust network, form diagram in plan and force diagram beside it, every edge coloured by its horizontal force (blue low, red high), the same colour on a form edge and its force edge |
| `02_formwork.py` | step 1 | `M`, `profiles`, `studs`, `camera` | ribs straight in plan, one smooth shell surface S, the 14 cm rib strips on S, one planar stud wall per rib segment under them: 46 walls, 202 studs, 92 masonite profiles. Shown: profiles and studs |
| `03_rib_surface.py` | step 2 | `patches`, `strips` (and `M`) | the 16 shell patches between the ribs and the 46 rib strips, on S. Shown over the formwork |
| `04_tiling.py` | step 3 | `fields`, `layers` | the tiling of `tools/tiling/mada/tiling.py` (in progress): layer 1 across the ribs, layer 2 the fills, layer 3 the running bond, mortar joints, every neighbouring pair checked; then the profile tops move to the underside of the layer 1 tiles. Shown: the layers over the formwork |
| `05_sdf_vs_bff.py` | step 3 | `results`, `tiles` | every shell patch filled with 140 x 65 mm tiles in running bond, 6 mm joints, courses parallel to its lowest side, two ways: SDF (level sets of the geodesic distance from the lowest side, run on past its ends, bond from one transversal) and BFF (`tools/tiling/mada/bff.py`, a numpy port of Boundary First Flattening, boundary lengths kept, a regular grid mapped back). Plain offsets and tiles between two course lines measured too, all by `compare_tiling.measure`: joints, collisions, straight joints, cut tiles, corner lift. Shown: SDF tiling, BFF tiling beside it |
