# compas_tna examples

Form finding of thin tile vaults with Thrust Network Analysis (TNA) in [compas_tna](https://github.com/BlockResearchGroup/compas_tna):
a form diagram in plan, its reciprocal force diagram, and the thrust network that the two give in 3D, the shape a vault
takes to stand in pure compression.

## Run

```bash
pip install compas compas_tna matplotlib
cd tools/compas_tna
python tna_1_vault_with_oculus.py
```

It prints the equilibrium checks and writes `tna_1_form.json` and `tna_1_force.json` (read them back with
`compas.json_load`) and the picture below.

## tna_1_vault_with_oculus.py

A 10 x 10 m vault on its four corners with a 2 x 2 m oculus, its crown 3 m high.

![form diagram, force diagram and thrust network](tna_1_vault_with_oculus.png)

| step | call | what it does |
|---|---|---|
| 1. pattern | `FormDiagram.from_meshgrid(dx=10, nx=10)` | the plan pattern, a grid of 10 x 10 cells |
| 2. supports | `vertices_attribute("is_support", True, keys=corners)` | the four corners carry the vault |
| 3. opening | `delete_face`, `remove_unused_vertices` | the four middle faces removed: the oculus |
| 4. relax | `relax_boundary_openings(form, corners)` | the free edges and the oculus curve inward to carry the thrust to the corners |
| 5. boundaries | `form.update_boundaries()` | one unloaded face closes every open boundary segment and the oculus |
| 6. force diagram | `ForceDiagram.from_formdiagram(form)` | the dual of the form diagram |
| 7. bounds | `edges_attribute("lmin", ...)` | no form edge may shrink below 10 % of a cell, so no boundary strip collapses |
| 8. horizontal | `horizontal_nodal(form, force, kmax=500)` | form and force edges made parallel: largest angle 0.001° |
| 9. vertical | `vertical_from_zmax(form, 3.0)` | the force scale that lifts the crown to 3 m |

`vertical_from_zmax` returns `(form, scale)` in this compas_tna; the scale is stored on the force diagram.

## The MADA ribbed vault

The form finding of the MADA ribbed tile vault (Block et al., FABRICATE 2014), with its traced form and force diagrams,
19 supports at their heights, two octagonal openings and `lmin`/`hmin` bounds, is `tools/tiling/mada/formfind_mada.py`
on the branch [`mada-ribbed-vault`](https://github.com/petrasvestartas/template_tiling/tree/mada-ribbed-vault/tools/tiling/mada)
(pull request #1). It follows the same steps as this example, with `FormDiagram.from_lines` for the pattern.
