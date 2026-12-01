# MADA steps

The MADA ribbed tile vault (Block et al., FABRICATE 2014), one script per step, numbered in the order they run. Each
step imports the one before it and passes its result in memory; each shows its result in compas_viewer and writes
nothing. compas_tna and compas_viewer come from pip, they are not part of this repository.

```bash
pip install compas compas_tna compas_viewer numpy scipy matplotlib
cd tools/mada_steps
python 00_tna_basics.py          # TNA on a square vault with an oculus, the steps on a simple case
python 01_tna_form_finding.py    # the MADA thrust network and its force diagram
python 02_formwork.py            # the formwork under the ribs: stud walls with masonite profiles
```

| step | what it shows |
|---|---|
| `00_tna_basics.py` | compas_tna on a 10 x 10 m vault on four corners with an oculus: pattern, supports, opening, relax, boundaries, force diagram, lmin bounds, horizontal, vertical to a 3 m crown |
| `01_tna_form_finding.py` | `form_finding()`: the traced form diagram in `data/templates/mada/mada_form_diagram.json` (101 nodes, 19 supports with their heights, two octagonal openings, force densities, lmin / hmin), the force diagram placed from q, `horizontal_nodal`, `vertical_from_zmax` to a 2.33 m crown. Shown: thrust network, form diagram in plan and force diagram beside it, every edge coloured by its horizontal force (blue low, red high, the range printed and drawn as a legend), the same colour on a form edge and its force edge |
| `02_formwork.py` | `formwork(form)`: from step 1's thrust network, ribs straight in plan, one smooth surface over the shell, the 14 cm rib strips, one planar stud wall per rib segment. 46 walls, 201 studs (260 m), 92 masonite profiles (14.1 m²). Shown: profiles and studs |

Next, as the tiling settles (`tools/tiling/mada/tiling.py`): `03_rib_surface.py`, the rib strips and the shell surface,
and `04_tiling.py`, the three tile layers, with the profile tops moved to the underside of the layer 1 tiles.
