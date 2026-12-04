# Armadillo vault examples

The Armadillo vault (Block Research Group, ETH Zurich, Venice Architecture
Biennale 2016): 399 limestone voussoirs, unreinforced and dry, spanning more than 15 m. One Python example per step,
numbered in the order they run, written like the MADA examples: a plain script read top to bottom, shown in
compas_viewer at the end, nothing written to disk. `compas`, `compas_tna` and `compas_viewer` come from pip.

```bash
pip install compas compas_dem compas_tna compas_viewer scipy potpourri3d
cd examples/armadillo
python 01_tna_form_finding.py        # the Armadillo thrust network and its force diagram
python 02_as_built_stones.py         # the published network on the 399 as-built stones (about 30 s)
python 03_best_fit_tna.py            # the network fitted into the stones (a few minutes)
python 04_tessellation.py            # the hand-drawn pattern from drawn course lines and head joints, or generated courses (after step 3)
python 05_best_fit_fixed_form.py     # best fit with the published form diagram fixed, as BRG ran it (about 1 min)
python 06_published_vs_fit.py        # the published forces against three best fits, side by side
python 07_network_in_stones.py       # the fitted network inside the stones, cut open (CUT x, y or none)
```

| example | takes | leaves | what it shows |
|---|---|---|---|
| `01_tna_form_finding.py` | `data/templates/armadillo/armadillo_form_diagram.json` | `form`, `force`, `data` | the published form diagram (710 nodes, 1989 edges, 46 supports on three linear supports and the internal touchdown, two openings), the force diagram placed from the published force densities, `horizontal_nodal` with the form held as drawn, `vertical_from_q` at the force scale fitted to the stones as built (crown 4.24 m above the stones' bearing). Shown as in RhinoVAULT: the thrust network as pipes, section and colour by horizontal force (pale blue low, through green and yellow to red high), form diagram in plan and force diagram beside it in the same colours, closed by the horizontal reactions of the supports (the outer edges of Fig. 5b) and tilted square to the camera |
| `02_as_built_stones.py` | step 1, `compas_dem/data/armadillo.obj` (from GitHub, or `ARMADILLO_STONES`) into a compas_dem `BlockModel` as in [dem_armadillo](https://blockresearchgroup.github.io/compas_dem/latest/examples/dem_armadillo.html) | `form`, `force`, `stones`, `ray`, `load` | the plan fitted onto the bearing edges of the stones (turned 180°, scaled 1.051: the drawing of Fig. 5 is 5 % small), every support on the bearing level of the stones on the steel footings (z 0.39 - 0.42 m; footings 330 - 430 mm, The Structural Engineer 2018), self-weight of the stones (vertical thickness x plan area x 22.76 kN/m3 = 222 kN). With the published force densities and the crown on the stones the network hangs 0.25 m below their middle surface, 10 % of the nodes inside. Shown: the stones in grey, the network coloured by its height off their middle surface |
| `03_best_fit_tna.py` | step 2 | `form`, `force`, `reaction`, `groups` | best-fit TNA: the force densities, and with them the plan, fitted so the network runs through the middle of the stones and stays 10 % of the thickness inside them (`BAND` 20) and over them in plan, every force density pulled to the published one times 0.89 (`REG` 0.1), the pull growing with the published force of the edge so the arches along the open edges and the fans at the supports keep their forces, compression only, the touchdown free of horizontal thrust so the force diagram closes around it. In plan the stones as built do not follow the published form diagram: its open edges (three arches, two openings) lie 12 cm (mean) off the edge of the stones, up to 45 cm at the two openings, which are larger as built. So the plan is first corrected to the stones (every node of an open edge onto the edge of the stones, 5 cm in, the others carried along, 8 cm on average; the supports onto the bearing stones) and the fit holds the open edges there, so the arches run along the edge stones (7 cm inside their edge on average). An edge along an open edge is a straight chord of a curved stone edge, so its middle is kept inside the stones too, in plan and in thickness: sampled at 990 points along the 90 open-edge edges, 5 lie beside the stones and 26 outside the thickness, 8 cm at most. No edge may get shorter than half its published length (`SHORT`), or the fit pulls the fans at the touchdowns together into edges of a few millimetres. 4.0 cm rms off the middle surface, 661 of the 664 free nodes inside the stones; in equilibrium (out-of-balance force at every free node below 1e-11 kN) and form and force edges parallel (0.07° at most over all 1955 edges); vertical reactions A 43.2, B 61.5, C 56.5, D 61.2 kN (Van Mele et al. 2016: 40.2, 45.5, 50.9, 53.7), horizontal A 31, B 35, C 37, D 0 kN. Shown as in RhinoVAULT: the stones in grey, the fitted network as pipes, section and colour by force, and its force diagram, closed by the horizontal support reactions, turned half a turn and tilted square to the camera so it reads like Fig. 5b |
| `04_tessellation.py` | step 3 | `blocks`, `polygons`, `phi`, `courses`, `mass` | the course stripes and voussoirs of AAG 2016 §3.2 and Rippmann and Block, *Computational Tessellation of Freeform, Cut-Stone Vaults* (Nexus Network Journal 2018), the stripes made automatically from distance fields as the MADA courses (`tools/tiling/mada/signed_distance.py`): heat-method geodesic distance to the supports, turned square to the free edges within 0.6 m of them, counted in course heights (80 cm at the supports to 40 cm at the top), so the courses are offsets of the supports, rings around the touchdown, meeting at ridges, as in DETAIL 2016 Fig. 10b (drawn partly by hand). Voussoirs 50 cm long, head joints square to the courses, staggered bond, thickness of the stones as built about the thrust surface. 12 courses, 366 voussoirs (399 as built), 30 - 111 kg (as built 18 - 124 kg, 5 - 95 %); 90 % of the joint length of the stones as built runs with or square to the new courses. `FIELD = "force"` follows the principal compression instead. By default (`FIELD = "guides"`) a few course lines given as plain input (`data/templates/armadillo/armadillo_guide_curves.json`: polylines in plan with their course numbers, here every second course line of the vault as built, 27 pieces, 205 points) fix the courses where they pass, and the rules fill in between: 73 % of the bed joints within 10 cm of the stones as built, against 57 % for the rules alone (`FIELD = "edges"`) and 87 % for the courses read from all stones (`FIELD = "built"`). The script measures this centimetre by centimetre. The default `FIELD = "lines"` reproduces the pattern as drawn by hand from lines alone (`data/templates/armadillo/armadillo_joint_lines.json`): 69 course lines, each a polyline on the middle surface with a point where a head joint meets it, and 331 head joints, each one straight line; no stone outline and no vault outline is drawn. Every line is laid on the thrust surface and walked from triangle to triangle, the crossed edges are joints, a line that ends free runs on to the edge, and what hangs together between joints is a voussoir: 399 voussoirs, one under every stone, joints 0.4 cm from the joints of the stones on average and all within 5 cm. `JOINTS = False` cuts along the course lines alone (the course stripes of Fig. 10b). `FIELD = "patches"` takes the course lines from a rough global subdivision (`data/templates/armadillo/armadillo_course_patches.json`): 28 lines, each a few points (93 in all) joined by geodesics on the thrust surface, 15 that bound 11 strips of the vault and 13 at the centre with their corners, meeting in one point at each singular point as in AAG 2016 Fig. 6b; inside a strip a course line is a blend of the distances on the surface to the strip's two ends (a support or a line), and each strip gives only its number of course lines and one grading factor, which generates 39 of the 69 course lines 3.3 cm from the built ones on average, every line outside the centre a smooth spline as in AAG 2016 Fig. 6b; with the drawn head joints: 392 voussoirs, joints 2.1 cm from the stones' on average, 91 % within 5 cm. `FIELD = "built"` gives every triangle the stone above it instead. The thrust surface is refined to triangles of 6 cm at most, longest edges first, and laid onto the Loop subdivision of the network (`LOOP = 4`), so it is smooth as the middle surface of the vault was (AAG 2016 §3.1: "after subdivision and smoothing") instead of the network's flat faces with their folds; the one or two triangles the fit of step 3 leaves turned over are put right first. Shown from above, leg down as in the figures: course lines or stripes (with the guides in blue for `"guides"`), voussoirs, stones as built |
| `05_best_fit_fixed_form.py` | step 2 | `form`, `q`, `ratio` | the best-fit TNA of Van Mele et al. (Shell Structures for Architecture, ch. 13) as described for the Armadillo (AAG 2016 3.1, IASS 2016 2.2 - 2.4): form diagram fixed, optimal force scale, then the force densities in the space of reciprocal force diagrams (every free node and the touchdown in horizontal equilibrium) fitted to the stones. 8.9 cm rms (published: 31.6 cm, scaled: 23.8 cm), 295 of 604 nodes inside the stones: with the plan held as published, the stones cannot be reached, so step 3 lets the plan move. Shown: the network on the stones, the scaled published and the best-fit force diagrams side by side, every edge coloured by fitted / published force (forces near B and C drop to x 0.7 - 0.75, near D x 1.07) |
| `06_published_vs_fit.py` | step 3, four times | `runs` | the published force densities against best fits of growing freedom, left to right: published x 0.89 (no fit), `REG` 0.3, 0.1 (step 3), 0.01: 23.9, 4.7, 4.0 and 3.1 cm rms off the middle of the stones, with 167, 649, 661 and 664 of the 664 free nodes inside them. Each column: the stones with the network above, its force diagram below, all force diagrams at one scale, every edge grey where its force is the published one, red where the fit made it larger, blue where smaller. No group of edges is stiffer as a whole: fitted with one factor per group (arches, fans at the supports, interior) the factors stay 0.97 - 1.00 and the network stays 24 cm off the stones; it takes local changes of 10 - 25 % next to the openings and the supports, with the plan moving 9 - 17 cm |
| `07_network_in_stones.py` | step 3 | `kept`, `lines` | the fit shown in the stones: every stone of the compas_dem `BlockModel` sliced by a vertical plane (`CUT` "x" along the leg through the crown and the touchdown, "y" across both openings, "none" for all stones), the half in front left out, the section drawn dark, the network clipped at the plane and drawn as thin RhinoVAULT pipes: where the plane cuts, the pipes run inside the thickness of the stones |

## The data

`armadillo_form_diagram.json` was read from the vector drawing of Fig. 5 in Rippmann, Van Mele, Popescu, Augustynowicz,
Méndez Echenagucia, Calvo Barentin, Frick and Block, *The Armadillo Vault: Computational design and digital fabrication of
a freeform stone shell*, Advances in Architectural Geometry 2016. The figure is not in this repository, only the
coordinates read from it:

- `nodes`: the form diagram in metres (scale bar 1 m = 11.673 pt), `edges`: its 1989 edges, the support reaction ticks left out.
- `supports`: the 46 filled nodes of the figure, all on one springing level, 0.481 m above the stones' bearing level (fitted, see below).
- `openings`: the two holes, as node loops.
- `q`: per edge, the published force edge in kN (scale bar 5 kN = 20.975 pt) over the form edge in m; `null` on the edges
  between two supports, which carry no force in compas_tna.
- `lmin_factor`, `hmin_factor`: the bounds as fractions of the published lengths, so no edge collapses or flips.
- `scale`: 0.6272, the force scale of the vertical equilibrium (self-weight, unit density).

The springing level and the force scale are the least-squares fit of the thrust network to the middle surface of the 399
stones as built, `compas_dem/data/armadillo.obj` (Block Research Group, compas_dem on GitHub): the stones' plan is the
form diagram turned by 180°, every stone bears at one level (0.376 m in that file), and z here is measured from it. The
network stays 0.16 m RMS (0.43 m at most) from the stones away from the supports. With the supports on the bearing level
and the crown matched instead, it stays 0.40 m RMS below the stones at mid height; letting q depart from the published
force diagram to fit the stones did not do better than 0.19 m, so the published force diagram is kept.

Checks (run the script and compare): every form edge stays as drawn; the largest angle between a form edge and its force
edge is 0.06°; the force edges are within 0.04 kN on average of the published ones; 1938 of the 1955 force edges
of compas_tna are edges of the published force diagram, which also draws the support reactions.

## How the published diagrams were made, and what they show

- Procedure (Rippmann et al. AAG 2016 3.1; Van Mele et al. IASS 2016 2): RhinoVAULT sketches, a refined target mesh,
  a form diagram drawn from the target (patches, quads along the imagined force directions, triangulated for extra
  freedom), self-weight from a thickness field (12 cm at A and D, 8 cm at B and C, 5 cm at the top and the arches),
  then best-fit TNA: form diagram fixed, force distribution optimised. The target was changed several times during the
  fit "to increase local double curvature where needed, and distribute the reaction forces more evenly". The final
  network was subdivided and smoothed into the middle surface, the stones offset from it.
- So the force diagram is not drawn by hand: it is the output of the best fit, and the shape it fits was itself tuned
  for curvature and for even reactions.
- Check of the reading: the published force densities (kN, scale 1) with a self-weight of 190.3 kN (the sum of the
  published vertical reactions) and all supports at z = 0, as in the paper, give horizontal reactions A 25.7, B 30.5,
  C 33.0 kN, against 25.3, 30.0 and 32.2 kN in IASS 2016 Fig. 5 (2 - 3 %), with the same directions within 1°,
  and a crown at 4.35 m, the middle surface of the stones at their top (4.34 m above the floor).
- Check of the loads: with the thickness of Fig. 5c (5 cm at the top and the arches, 8 cm at B and C, 12 cm at A and D,
  read from the colours of the figure) on the surface area of every node, the published force densities give vertical
  reactions A 41.5, B + C 95.8, D 53.1 kN once the total is set to 190.3 kN (paper: 40.2, 96.4, 53.7); the split
  between B and C comes out the other way round (50.9 and 44.9 against 45.5 and 50.9). So Fig. 5a, b and c belong
  together. That network, on any springing level and plan scale, stays 25 - 30 cm off the stones as built: higher
  between the leg and the touchdown, lower along the arch between B and C. The stones are also heavier than Fig. 5c
  (25.3 t against 19.4 t of reactions). So the built shape is not the network of Fig. 5, most likely a later state
  of the design, which is why step 3 fits the forces instead of taking them as published.
