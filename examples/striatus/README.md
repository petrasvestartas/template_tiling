# Striatus bridge examples

Striatus (Block Research Group and ZHA CODE, with incremental3D and Holcim, Venice 2021): an unreinforced, dry-assembled
footbridge of 53 3D-printed concrete blocks, 16 m span, its thrust taken by steel ties. One Python example per step,
numbered in the order they run, written like the Armadillo and MADA examples: a plain script read top to bottom, shown in
compas_viewer at the end, nothing written to disk. `compas`, `compas_tna` and `compas_viewer` come from pip. Steps 7 and 8
build every block as a closed NURBS solid with [laika_py](https://github.com/petrasvestartas/laika_py) and open them
in the [laika viewer](https://github.com/petrasvestartas/laika) (`laika-viewer` on the PATH, or `LAIKA_VIEWER`).

```bash
pip install compas compas_tna compas_skeleton compas_viewer scipy
pip install git+https://github.com/petrasvestartas/laika_py   # for 07, 08 and 09
cd examples/striatus
python 01_tna_form_finding.py        # the Striatus deck's thrust network and its force diagram
python 02_blocks.py                  # the deck and balustrade blocks rebuilt from the thrust network
python 03_skeleton.py                # the form diagram from a spine graph with compas_skeleton
python 04_skeleton_topologies.py     # an open, uneven spine graph through the same skeleton and TNA pipeline
python 05_skeleton_bridges.py        # that bridge cut into deck and balustrade blocks, as Striatus
python 06_skeleton_ramps.py          # a stair zigzagging between floors across a gap
python 07_reconstruction.py          # Striatus rebuilt from its spine graph by the paper's stereotomy, checked against the as-built data
python 08_topology_variants.py       # the eight spine topologies of the slide through 07's routines (ONLY=Y builds one)
python 09_letters.py                 # six bridges that read C, L, A, U, D, E in plan through 07's routines (ONLY=A builds one)
```

| example | takes | leaves | what it shows |
|---|---|---|---|
| `01_tna_form_finding.py` | `data/templates/striatus/striatus_form_diagram.json` | `form`, `force`, `data` | the deck plan as built (1173 nodes, 1024 quads, 45 supports at the five arm ends), the dual force diagram, `horizontal_nodal` with the form diagram allowed to move a little (alpha 95), `vertical_from_q` at the force scale fitted to the deck as built. Shown: the as-built deck in grey, the thrust network, the form diagram in plan and the force diagram beside it, every edge coloured by its horizontal force (blue low, red high; the range is printed) |
| `02_blocks.py` | step 1's `form`, `data["blocks"]`, `data["depth"]`, `data["balustrades"]` | 16 deck and 37 balustrade block meshes (53 printed blocks) | the 16 deck blocks cut from the thrust network as in Bhooshan et al. 2022: each a patch of 64 faces, thickened by the deck's depth along the surface normals, joints along the normals (not planarised). The 37 printed balustrade blocks, staggered against the deck blocks, lofted through their cross sections as built and carried onto the thrust network by the rigid motion of the deck around each section, so their end joints stay planar. Shown: the same blocks cut from the deck as built above, the blocks from the thrust network below with the network coloured by force |
| `03_skeleton.py` | the spine graph (3 branch nodes, 5 feet) | `skeleton`, `form`, `force` | the form diagram designed from scratch with compas_skeleton: lines → SkeletonGraph loops offset by `node_width` → SkeletonMesh of 14 quads → creased subdivision (`density` 2) → 224-quad form diagram; supports at the feet, free edges relaxed, dual force diagram, vertical equilibrium for the 2.2 m rise as built (0.18 m RMS from the deck as built). Shown: spine graph (black) and coarse mesh (grey) under the form diagram, thrust network, force diagram |
| `04_skeleton_topologies.py` | one uneven spine graph in code | its thrust network | step 3's pipeline (compas_skeleton pattern with every line cut into segments one walkway wide (2.6 m), one deck block each, supports at the leaves, free edges relaxed as stiff cables with the faces pulling 25 times harder near the nodes, so the edges run straight along the walkways and turn tightly at a node (no wide fans), softened where equilibrium or a 1 m walkway would fail, `horizontal_nodal`, `vertical_from_zmax` for a 3.5 m rise, high and strongly curved) on an open, uneven tree: a forked Y whose two arms fork again, one soon and one late, three branches and five feet. Shown: the network above its spine graph, every edge coloured by its horizontal force on one ramp |
| `05_skeleton_bridges.py` | step 4's thrust network | deck and balustrade blocks | Striatus's stereotomy on the network: scaled evenly so the widest foot is 3 m, every deck block one subdivision zone of the skeleton (the two coarse quads of a 2.6 m segment, both sides of the spine, as Fig. 8b), three pentagons in a Y at every node, every joint straight between its corners and one plane shared by both blocks, thickened 0.16 m along the normals; a balustrade on every free edge whose inner face is the side face of the deck, wide at the foot and leaning in, cut on the deck joints, one wall block per deck block; the hollow balustrade profile with a lip below the deck (Dell'Endice et al. 2023, Fig. 8) with the sharp corners of the print path; the pattern split once more so the deck is curved in section, every free edge one smooth curve from foot to foot that runs on with the arch down to the corners of the feet (no flat turn on the ground), smoothed longer in height than in plan so it rises and falls without waves, joints straight in plan but lying on the smooth curved deck, every joint one plane through the deck block and the wall blocks beside it, the sharp-cornered balustrade profile (hollow, no ribs) swept smoothly along it and up to 50% deeper at the crown, as on Striatus, walls outlined only at their flat ends and sharp edges; no steel feet, foundations or ties; the deck blocks taken apart beside the bridge, the hollow print section (six cells, two halves, Bhooshan Fig. 13f) on their joints. Shown: the bridge in grey with the joints outlined |
| `07_reconstruction.py` | the Striatus spine graph (3 nodes, 5 feet) and laws measured on the blocks as built | 16 deck + 37 balustrade blocks | the reconstruction: compas_skeleton guide mesh (1.7 m segments, two coarse quads per block, Bhooshan 2022 Fig. 7–8), compas_tna with the balustrade line load on the free edges, the guide mesh made fair (free edges and spines one cubic B-spline each, feet straight lines, every joint one plane square to the deck at the spine), depth 0.249−0.134ζ and rail height 0.706+0.431ζ along the arch, the 14-corner balustrade section with its lip, balustrade joints staggered half a block from the deck joints, every block a closed laika NURBS solid (deck and balustrade sharing one spline per free edge), shown in the laika viewer. Prints block counts, joint planarity, kinks and the height RMS against `striatus_form_diagram.json`. See `RECONSTRUCTION.md` for sources, audit and uncertainty |
| `08_topology_variants.py` | the eight spine graphs of the topology slide | their bridges | 07's routines with shared parameters (2.6 m walkways, 3.5 m crown as on the slide, lowered step by step where joints would bow or balustrades fold): Y, X, star, H, ring 4, tree, comb, chain; block counts per variant printed |
| `09_letters.py` | six letter-shaped spine graphs (C, L, A, U, D, E), each a tree of three-valent nodes | their bridges, side by side | 07's routines with Striatus's own blocks, crown and balustrade and a 3 m walkway: one leg at every corner of a letter so that every node is balanced, a closed stroke left open by a gap between two feet; block counts per letter printed |
| `06_skeleton_ramps.py` | one flight line whose ends carry the heights of their floors | thrust networks, deck blocks and floors | a single stair between two buildings across a 14 m gap, one floor (3.5 m) per flight, each flight one walkway crossing diagonally and the next starting where it lands, so the stair zigzags up without a break; compas_tna alone (form and force diagrams, horizontal and vertical equilibrium), a 0.4 m shell, walkways ending flush on the slab edges, no balustrades yet, every floor of both buildings a flat slab |

## The data

`striatus_form_diagram.json` holds the middle surface of the Striatus deck as built: the 256 top quads of the deck blocks,
halfway down to their bottom quads, subdivided once.

- `vertices`: x, y, z in metres, z the as-built middle surface; `faces`: 1024 quads.
- `thickness`: per node, the equivalent solid thickness (mean 0.16 m), so that the deck's self-weight equals the volume
  of its blocks.
- `balustrade_loads`: per node on the open edges, in kN: the 37 balustrade blocks (12.5 m³) at 15 kN/m³, each spread on
  its two nearest edge nodes. The balustrade arches lean on the deck and add their weight to it (Dell'Endice et al. 2023).
- `supports`: the 45 nodes on the five arm ends that rest on the steel footings.
- `depth`: per node, the deck's depth as built, top to bottom of the blocks (0.17 m mean, 0.26 m at most).
- `blocks`: the 16 printed deck blocks of the model as built, each a list of 64 faces.
- `balustrades`: `joints`, the planar cross sections of the balustrades as built (13 or 14 corners, x, y, z in metres)
  keyed by the deck node on the open edge they stand on (133 nodes); `blocks`, the chain of section nodes of each of the
  37 printed balustrade blocks (4 or 5 sections, the first and last being its joints). With the 16 deck blocks, 53 blocks.
- `density`: 15 kN/m³, 2400 kg/m³ concrete at about 60 % solid (Dell'Endice et al. 2023, §2.4.1).

Self-weight 84 kN for the deck and 187 kN for the balustrades, 27 t in all (the papers give about 25 t).

## Checks

Run the script and compare: the largest angle between a form edge and its force edge is 1.2°; the form diagram moves
0.21 m at most from the plan as built; the thrust network stays 0.11 m RMS (0.30 m at most) from the deck's middle
surface, the crown 1.49 m against 1.53 m as built. The quad form diagram is not in horizontal equilibrium as built (a
quad mesh has fewer free force densities than equations), so the form diagram has to move a little; held fixed, the
best fit is 0.14 m RMS with 5° between form and force edges. The blocks rebuilt from the thrust network are 0.135 m RMS
(0.36 m at most) from the same blocks cut from the deck as built; the thrust network stays inside the deck as built at
55 % of its nodes, since its 0.11 m RMS is more than half the 0.17 m depth. The balustrade blocks carried onto the
thrust network are 0.128 m RMS (0.27 m at most) from the balustrades as built, their joints planar to 0.1 mm.

## References

- Bhooshan et al., *The Striatus bridge: computational design and robotic fabrication of an unreinforced,
  3D-concrete-printed, masonry arch bridge*, Architecture, Structures and Construction, 2022.
- Dell'Endice, Bouten, Van Mele and Block, *Structural design and engineering of Striatus, an unreinforced
  3D-concrete-printed masonry arch bridge*, Engineering Structures 292, 2023.
- Dell'Endice et al., *The Phoenix bridge: improving circularity of 3D-concrete-printed unreinforced masonry
  structures*, FABRICATE 2024.
