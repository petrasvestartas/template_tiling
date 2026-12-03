# Armadillo vault examples

The Armadillo vault (Block Research Group, ETH Zurich, Venice Architecture
Biennale 2016): 399 limestone voussoirs, unreinforced and dry, spanning more than 15 m. One Python example per step,
numbered in the order they run, written like the MADA examples: a plain script read top to bottom, shown in
compas_viewer at the end, nothing written to disk. `compas`, `compas_tna` and `compas_viewer` come from pip.

```bash
pip install compas compas_tna compas_viewer
cd examples/armadillo
python 01_tna_form_finding.py        # the Armadillo thrust network and its force diagram
```

| example | takes | leaves | what it shows |
|---|---|---|---|
| `01_tna_form_finding.py` | `data/templates/armadillo/armadillo_form_diagram.json` | `form`, `force`, `data` | the published form diagram (710 nodes, 1989 edges, 46 supports on three linear supports and the internal touchdown, two openings), the force diagram placed from the published force densities, `horizontal_nodal` with the form held as drawn, `vertical_from_zmax` to a 3.96 m crown above the springing. Shown: thrust network, form diagram in plan and force diagram beside it, every edge coloured by its horizontal force (blue low, red high), the same colour on a form edge and its force edge |

## The data

`armadillo_form_diagram.json` was read from the vector drawing of Fig. 5 in Rippmann, Van Mele, Popescu, Augustynowicz,
Méndez Echenagucia, Calvo Barentin, Frick and Block, *The Armadillo Vault: Computational design and digital fabrication of
a freeform stone shell*, Advances in Architectural Geometry 2016. The figure is not in this repository, only the
coordinates read from it:

- `nodes`: the form diagram in metres (scale bar 1 m = 11.673 pt), `edges`: its 1989 edges, the support reaction ticks left out.
- `supports`: the 46 filled nodes of the figure, all on the springing level (the as-built stones all bear at one level).
- `openings`: the two holes, as node loops.
- `q`: per edge, the published force edge in kN (scale bar 5 kN = 20.975 pt) over the form edge in m; `null` on the edges
  between two supports, which carry no force in compas_tna.
- `lmin_factor`, `hmin_factor`: the bounds as fractions of the published lengths, so no edge collapses or flips.
- `zmax`: 3.96 m, the crown of the as-built middle surface (4.34 m) above the springing (0.38 m), measured on the 399
  stones of `compas_dem/data/armadillo.obj` (Block Research Group, compas_dem on GitHub).

Checks (run the script and compare): every form edge stays as drawn; the largest angle between a form edge and its force
edge is 0.06°; the force edges are within 0.04 kN on average of the published ones; 1938 of the 1955 force edges
of compas_tna are edges of the published force diagram, which also draws the support reactions.
