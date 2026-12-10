# Striatus reconstruction note

How `07_reconstruction.py` rebuilds Striatus from its spine graph, and how `08_topology_variants.py` applies the same
rules to the eight topologies on the last content slide of the Striatus deck. Each rule carries one of three labels:

- **documented**: stated in a paper figure or text, or measured on the as-built model.
- **inferred**: chosen to reproduce the as-built model, or to fill a rule the sources leave open.
- **unresolved**: not settled by the sources and not modelled, or modelled only as a placeholder.

## Sources

| tag | source | used for |
|---|---|---|
| B | Bhooshan et al. 2022, *The Striatus bridge*, Architecture, Structures and Construction 2: 521-543 | Fig. 2 plan and elevations (16.6 x 11.7 m, levels 0.0 / 2.5 / 3.5 m); Fig. 7 block b22: left and right faces, the planes P_sl, P_sr, P_el, P_er, P_side and P_internal; Fig. 9 spine graph, coarse mesh, subdivision, balustrade faces extruded from the boundary; Fig. 10 stereotomy, a stride of 4 spine edges for the deck and the same stride offset by 2 for the balustrades; Fig. 11 thickening along vertex normals; Figs. 13-14 interface planarisation; Figs. 15-16 print planes interpolated between the start and end planes, two sets (left and right) per deck block and one per balustrade block; Fig. 18 balustrade print section; the text on neoprene pads, foil and sanding at the joints, and on 53 blocks |
| D | Dell'Endice et al. 2023, *Structural design and engineering of Striatus*, Engineering Structures 292 | the balustrade arches lean on the deck and add their weight to it; concrete density 15 kN/m3 at about 60 % solid |
| 3dm | `Striatus_Blocks.3dm`, the as-built block model (private), measured here through `data/templates/striatus/striatus_form_diagram.json`, which is derived from it | 16 deck and 37 balustrade blocks; joint geometry; deck depth; 133 balustrade sections |
| slide | BRG-teaching/Teaching, `CAS/website/data.js`, Striatus case study, slide `striatus-skeleton-bridges` ("Skeleton topologies as bridges"), the last content slide before the references | the eight variants Y, X, star, H, ring 4, tree, comb, chain, and their layout rules (from `04_skeleton_topologies.py` before f6bbef7) |

The local file names of the paper figures, `striatus_figure_N`, are not the paper's figure numbers. For example, the
local file 14 is the paper's Fig. 18. This note uses the paper's numbers.

## 1. Audit of the earlier model (scripts 03-05)

| # | earlier rule | evidence | correction in 07 |
|---|---|---|---|
| 1 | 05 cuts the balustrades on the deck joints, one wall block per deck block | B Fig. 10c (the balustrade stride is offset by 2). 3dm: 37 balustrade blocks on 16 deck blocks, each balustrade joint 0.35-0.83 m from the nearest deck joint | balustrade joints at the middle of every deck block along the edge, which gives 37 for Striatus (documented). This reverses the earlier request to cut on the deck joints |
| 2 | 05 makes each joint a single plane across the whole walkway | B Fig. 7d (start and end joints are two planes, left and right, meeting on the spine). 3dm: the 4-face joints are 10-16 mm off one plane, and their two halves differ by 0.9-8.9 deg | every joint split at the spine into two flat halves, each through the normal at the spine (documented split, inferred hinge) |
| 3 | 05 uses a constant deck depth of 0.17 m | 3dm: the depth falls from 0.25 m at the feet to 0.115 m at the crown, depth = 0.249 - 0.134 zeta, 1.2 cm RMS. B: the DEM thread updates the thickness of each block | the depth law (documented values, inferred linear law) |
| 4 | 05 traces the balustrade section from Fig. 18 and scales it to 1.22 m. Its inner face overlaps the deck by 0.1 m and its ledge sits under the deck | 3dm: the section lies wholly outside the deck edge. Its inner bottom face is the deck block's side face (same points, 0 mm), it has a 0.16 m kerb at walkway level, and a lip runs below the deck on the outer side | the 14-corner as-built section, each corner linear in the rail height H (fit over 130 sections, 2-7 cm RMS per corner) (documented) |
| 5 | 05 makes the rail grow with absolute height (profile x (1 + 0.5 z / zmax)) | 3dm: on all five arches, including the low one (0.7 m rise), the rail rises from about 0.71 m at the feet to about 1.15 m at the top of its own arch | H = 0.706 + 0.431 zeta, with zeta the normalised height along that arch, 4 cm RMS (documented values, inferred law) |
| 6 | 05 Gaussian-smooths the free edges (1.2 / 1.2 / 2.5 m), straightens the joints and Laplacian-smooths the deck, which moves the deck off its thrust network | B Fig. 9: the edges are the boundary of the form-found subdivision mesh | the free edges stay where compas_tna puts them. Joints are straightened in plan only and put back on the thrust surface in height (3dm: as-built joints bend less than 9 deg in plan) |
| 7 | 03-05 load the deck with self-weight only | D. The data: balustrades 187 kN against 84 kN for the deck, so 2/3 of the weight hangs on the free edges | the balustrade weight goes on the free edges as a line load: section area x 15 kN/m3, about 4 kN/m. Without it the walkway tilted 14 deg across (median) and the joint halves kinked 13 deg; with it, 0.3 deg. compas_tna's `vertices_on_boundary` is not the free edge once openings are added: the free edges are the edges with one loaded face |
| 8 | 04 uses a 3.5 m deck crown "as on Striatus" | B Fig. 2: the 3.5 m level is the top of the balustrades, and the deck crown is at 2.5 m above the ground. 3dm: the middle surface rises 2.2 m above the feet, rail top to lowest point 3.50 m | Striatus: rise 2.2 m (documented). Variants: the slide's 3.5 m is kept because it is the slide's own rule, flagged as unsupported |
| 9 | 04/05 use 2.6 m walkways and scale each bridge so its widest foot is 3 m, "as on Striatus" | 3dm: the deck (balustrades excluded) is 0.85 m wide at every foot and 1.1-1.8 m wide along the spans. Balustrades add about 0.55 m each side | Striatus: half-width 0.9 m at the nodes and 0.43 m at the feet (documented). Variants: the slide's rules are kept and flagged |
| 10 | 03 marks as supports all boundary vertices within 1.05 m of a foot, including vertices up the leg sides | B Fig. 2: square foot lines on the steel supports | supports only on the end edge of each leg, square to it |
| 11 | 05 drops the steel feet, foundations and ties | B, D, Striatus_Foundations.3dm (5 pads of 3.7 x 3.7 x 0.17 m) | still left out, at petras's request (2026-12-08) (unresolved) |

## 2. Modelling sequence (07)

1. **Spine graph** (documented): three branch nodes and five feet, read off the as-built plan (as in step 3).
2. **Segments** (inferred): every line is cut into segments of about 1.7 m, and every leg into at least two segments
   (one node block, one foot block). For Striatus this gives 4 + 2 + 2 + 2 + 2 + 2 + 2 = 16 segments, which is the
   as-built deck block count.
3. **Coarse mesh** (B Fig. 9b): compas_skeleton builds two quads per segment, one either side of the spine. The end
   edges of the legs are narrowed to 0.43 m either side of the leaf. The mesh is subdivided twice, so every block has 4
   spine edges (B Fig. 10b, stride 4).
4. **Thrust network** (compas_tna only): supports on the end edges. The free edges are relaxed as cables of force
   density 7 against 1 inside (inferred: fitted to the as-built plan). Horizontal equilibrium uses the dual force
   diagram with the form diagram free to move a little (alpha 95). Vertical equilibrium is solved for a 2.2 m rise,
   with self-weight (t = 0.16 m equivalent solid, from step 1) plus the balustrade line load.
5. **Fair guide mesh** (B Fig. 9 draws the guide mesh as a smooth subdivision surface; the thrust network alone is not
   fair at the scale of a block):
   - every foot is one straight line on the ground, its vertices evenly spaced;
   - every free edge and every spine is one least-squares cubic B-spline with a span every 5 m, so a few control points
     each: these are the guide curves of B Fig. 8a, from which everything else is built; their vertices respread
     evenly by arc length between the joints;
   - every joint is one plane through its spine vertex (or node), square to the deck there and running across the
     walkway. Its ends slide along the free-edge splines onto the plane, its other points are slid in plan onto it;
   - the vertices inside each block are spread evenly between these lines (Laplacian).
6. **Deck blocks**: a block is the faces of one segment's two coarse quads (B Figs. 7c, 10b): a pentagon at a node,
   three per node (B Fig. 7a). Each block is thickened along the vertex normals by the depth law (B Fig. 11b).
7. **Interfaces**: every joint is one plane (petras 2026-12-08: every joint section one plane), the one the guide mesh
   was made fair on. B Fig. 7d fits two halves hinged at the spine; as built they are 0.9-8.9 deg apart, and one plane
   reads as one clean cut. The top and bottom points of a joint slide along the walkway onto the plane (not square to
   it, which would put kinks into the free edges and so into the balustrades). The top and the bottom edge of every
   joint is then one parabola in its plane between its two ends (petras: few control points, arcs or parabolas): across
   a walkway from free edge to free edge, or a node spoke from the node to the free edge. Both blocks of a joint use
   the same points. A foot ends on the plane through its straight ground line, square to the leg, deck and balustrade flush.
8. **Balustrade guide curves**: the free edges of the deck middle surface, from foot to foot, or a closed loop around
   an opening.
9. **Balustrade sections**: one section at every vertex of the free edge, about 0.4 m apart (the as-built model also has
   one per mesh edge). Each section plane is square to the edge (tangent by central difference, made perpendicular to
   the deck's edge line) and its up axis is plumb. The 14-corner section is evaluated at H(zeta). Corners 0-1 are the
   deck's top and bottom edge points, corners 12-13 (the kerb) sit at the walkway level, and corners 2-3 (the lip) sit
   below the deck's bottom edge.
10. **Balustrade blocks** (petras 2026-12-10: "construct sections in relation to these continuous lines and then cut
    them"): the section frames come from one smooth curve fitted through the edge (a span every 5 m), not from
    neighbouring points. Every outer
    corner of the section is then one least-squares cubic B-spline along the whole arch (a span every 5 m), the inner
    two the deck's edge spline. A cut at the middle vertex of every deck block's run is the section plane there, each
    line met where it crosses it; both neighbours share the cut, and each balustrade block's faces are the lines
    themselves between its two cuts. At a foot the lines run on with the arch and are cut by the foot plane (through
    the straight ground line, square to the leg), so the end section is the same sharp polygon, deck and rail flush.
11. **NURBS solids** (laika_py, petras 2026-12-10: "all blocks must be breps", "contours nurbs, continuous"):
    - a deck block's top and bottom are two NURBS surfaces each, free edge to spine and spine to free edge, cubic
      through the block's 9 x 5 grid, meeting smoothly (C1) on the spine. On the joint columns the two halves keep
      their own tangents, so a joint at a node, which runs along two spokes meeting at an angle, stays in its plane;
    - its free sides are pieces of one cubic spline per free edge (a knot at every section), the same curves as the
      balustrade's inner corners, so deck and balustrade touch along their whole length without a slit;
    - its joint faces are ruled between top and bottom curves that lie in the joint plane (planar);
    - a balustrade block has one face per edge of its 14-corner section, each a piece of one spline per corner along
      the whole arch (smooth across the balustrade joints, sharp along the section corners), and two planar ends.

## 3. Interfaces, exposed faces and print layers

- **Interface faces.** These are the deck-to-deck joint halves, the deck-to-balustrade side faces and the
  balustrade-to-balustrade cut sections.
  - The deck-to-deck halves are planar and shared exactly.
  - The deck-to-balustrade side faces are ruled quads between consecutive sections. The balustrade uses the deck
    block's side points, so no gap and no overlap remain. B Fig. 7d draws P_side as one face per block side; whether
    it was planarised as built is unresolved (the 3dm side faces are the unplanarised mesh).
  - The balustrade-to-balustrade cuts are planar section planes, square to the edge and plumb.
- **Exposed faces**: the deck top (the walkway, extrados), the deck bottom (intrados), and the balustrade's outer, top
  and inner faces above the kerb.
- **Print layers** (documented, not generated): B Figs. 15-16 interpolate print planes along the spine between the
  start and end joint planes of each block. Deck blocks have two sets (left and right halves, joined on the spine,
  P_internal). Balustrade blocks have one set. The layers therefore run across the force flow, at right angles to the
  spine, and turn gradually from one joint plane to the next. The scripts do not generate print paths. The hollow
  print structure inside the blocks (B Figs. 17-18) is not modelled, and the blocks are solid.
- **Gaps and tolerances**: none are modelled, and the as-built model has none either (deck joints coincide to 0.0 mm,
  and the balustrade sits on the deck side faces to 0.0 mm). B describes neoprene pads between blocks, a plastic foil
  under each block and sanding of the top plane. Their thicknesses are not documented (unresolved). These are
  construction tolerances, not modelling errors.

## 4. Handrails

- **Guide curve**: the free edge of the thrust network, made one cubic B-spline (step 5). Its curvature comes from the cable relaxation and horizontal
  equilibrium, which pull the edge into tight fans at the nodes and long, flatter arcs along the spans. The rail turns
  between sections by 4.4 deg (median), 10.4 deg (95th percentile) and 16.2 deg (maximum, in the fans at the nodes).
  The as-built figures are 4.7, 12.6 and 14.9 deg.
- **Relation to the deck edge**: the balustrade stands outside the deck edge.
  - Its inner bottom face is the deck's side face.
  - A 0.16 m kerb continues the walkway.
  - Above the kerb, the inner wall rises within a few degrees of plumb.
  - The top is about 6 cm wide.
  - The outer face flares out to about 0.56 m from the edge at deck level, then returns in a lip below the deck.
  - As H grows, the top moves in toward the walkway, so the rail leans in at the crown and flares at the feet
    (documented through the corner laws).
- **Section orientation**: square to the edge and plumb (3dm: 4 deg median from the tangent, 4 deg median from plumb).
  Near the feet the as-built sections lean up to 45 deg, following the arch. The model reproduces this because the
  plane follows the 3D tangent.
- **At the feet**: the rail ends in the foot's section plane. The as-built end sections (4 of 133) widen to about 1 m
  onto the steel shoes, which are left out (unresolved, see audit 11).

## 5. Topology variants (08)

The eight graphs are those of the slide. Their layout rules are the slide's: walkway half-width 1.3 m at the nodes,
segments 2.6 m, a 3.5 m crown, a pull at the nodes that softens step by step until horizontal equilibrium holds within
5 deg, and scaling until the widest foot is 3 m (no variant needed scaling). Everything after the thrust network is
step 7's. The crown is lowered (2.8, 2.2, 1.8 m) where the blocks would break: where a joint half bows more than 5 cm
in plan (a steep, dished leg bends the joint plane's cut through the deck) or a balustrade turns more than 25 deg from
one section to the next (petras 2026-12-10: "if vertical equilibrium is too big make it low height"). Chosen crowns:
Y 2.2 m, X 2.2 m, star 1.8 m, H 3.5 m, ring 4 2.8 m, tree 2.8 m, comb 2.8 m, chain 3.5 m. Every leg is at least 6 m long
from its node (petras 2026-12-10: short legs cannot ramp). All variants are valid closed solids, every joint one plane to
0.00 mm and within 5 cm of straight in plan, balustrades turning at most 17 deg between sections; the star, at the
lowest crown of the ladder, still turns 32 deg in the tight bays between its six legs (unresolved: a six-way node leaves
too little room between the legs at these walkway widths).

| variant | nodes (valence) | free edges | deck + balustrade blocks | what changes |
|---|---|---|---|---|
| Y | 1 (3) | 3 arches | 8 + 19 = 27 | three pentagons at the node, as Striatus |
| X | 1 (4) | 4 arches | 10 + 24 = 34 | four blocks and four spokes at the node (inferred: B only shows 3-valent nodes) |
| star | 1 (6) | 6 arches | 16 + 38 = 54 | six blocks and six spokes at the node, short arches between the legs (inferred) |
| H | 2 (3) | 4 arches | 12 + 28 = 40 | two Y nodes joined by a span |
| ring 4 | 4 (3) | 4 arches + 1 loop | 19 + 42 = 61 | a closed balustrade ring around the opening, cut all round, its H measured along the loop's own height (inferred) |
| tree | 3 (3) | 5 arches | 14 + 33 = 47 | Striatus's topology with uneven arms |
| comb | 2 (3) | 4 arches | 12 + 28 = 40 | two branches off one spine |
| chain | 3 (3) | 5 arches | 16 + 37 = 53 | three Y nodes in a row, the same block counts as Striatus |

Inferred because the slide gives only one perspective per variant: the spoke layout at 4- and 6-valent nodes, the
closed ring rail, and the block lengths. Inside the ring compas_skeleton meshes only the outer side of each line, so
the ring's blocks are one coarse quad wide and the ring balustrade stands on their spine edge (inferred).

## 6. Verification (Striatus, rebuilt against as built)

| check | rebuilt | as built | label |
|---|---|---|---|
| blocks | 16 deck + 37 balustrade = 53 | 16 + 37 = 53 (B text, 3dm) | documented, matched |
| joints between deck blocks | 18: 9 across a walkway (two halves each) + 9 node spokes | 18: nine 4-face + nine 2-face | documented, matched |
| plan extent (principal axes, blocks) | 15.36 x 9.63 m | 15.69 x 9.88 m (3dm). B gives 16.6 x 11.7 m including the foundation pads | documented, -2 % |
| deck outline in plan | 0.10 m mean distance, 84 % overlap | - | inferred (cable stiffness fitted) |
| deck middle surface in height | 0.11 m RMS where the plans overlap | - | documented comparison |
| deck crown (middle surface above feet) | 2.20 m | 2.21 m (3dm). B: deck crown at 2.5 m above ground | documented |
| rail top above the lowest point | 3.51 m | 3.50 m (3dm). B Fig. 2: 3.5 m | documented, matched |
| deck depth | 0.249 -> 0.115 m | 0.25 -> 0.11 m (3dm) | documented law |
| rail height above the deck | 0.71 -> 1.14 m per arch | 0.6-1.22 m, 4 cm RMS about the law | documented, law inferred |
| joint planarity | one plane per joint, 0.00 mm after (7 mm before, from the top/bottom offsets) | 3dm 0-16 mm (the mesh before planarisation, B Fig. 13a) | documented method |
| left / right kink of joint halves | 0 deg (one plane) | 0.9-8.9 deg | inferred (petras: one plane) |
| joints in plan | bow at most 3 cm from straight | straight polygonal outlines (B Fig. 7) | documented |
| solids | 53 closed NURBS BReps (laika_py), all valid; deck 6.53 m3, balustrades 12.29 m3 | balustrades 12.5 m3 (3dm) | documented, -2 % |
| balustrade on the deck edge | 0.00 mm (the same spline) | 0.0 mm (65 % of the deck side vertices are balustrade vertices) | documented |
| balustrade joints from deck joints | 0.49-0.92 m (median 0.72) | 0.35-0.83 m | documented |
| rail turn between sections | at most 13.5 deg | 4.7 / 12.6 / 14.9 deg (median / p95 / max) | documented |

The comparison views are kept out of this public repository because they include the private model: plan, two
elevations, two perspectives and five sections, as built against rebuilt. They are in the project's shared folder,
`phoenix-striatus/reconstruction-2026-12-10/`.

## 7. Remaining uncertainty

- The global form is found by TNA, not by best-fit TNA to a designed target surface (B's structural thread). The plan
  differs by up to 0.5 m in the fans at the nodes, and the walkway along the middle span is 0.9-1.35 m wide against
  1.1-1.7 m as built.
- The as-built segment lengths along the middle span are uneven. The model cuts them evenly.
- Block print paths, hollow cells and stiffeners (B Figs. 15-18) are not generated.
- Neoprene, foil and sanding tolerances are not documented. Steel shoes, ties and foundations are left out.
- The variants' 2.6 m walkways, 3.5 m crown and 3 m widest foot are the slide's rules, not Striatus's.
- The renders draw each solid 2 mm smaller about its centre so that the shared joint faces do not fight in the depth
  buffer (display only; the model has no gaps).

## Run

```bash
pip install compas compas_tna compas_skeleton scipy git+https://github.com/petrasvestartas/laika_py
cd examples/striatus
python 07_reconstruction.py      # Striatus rebuilt as 53 NURBS solids, checks printed, opened in laika-viewer (about 40 s)
python 08_topology_variants.py   # the eight variants, checks printed, opened on a grid in laika-viewer (about 10 min)
```

Every rule is a named constant at the top of `07_reconstruction.py` (SEGMENT, HALF, FOOT, STIFF, RISE, DEPTH, RAIL,
SECTION) or of `08_topology_variants.py` (WALKWAY, LENGTH, CROWNS, BOW, TURN, WIDEST, LADDER). `bridge(lines, ...)` takes any spine
graph. In 08, `ONLY=H python 08_topology_variants.py` builds a single variant.
