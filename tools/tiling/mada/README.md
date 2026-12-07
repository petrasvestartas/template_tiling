# MADA ribbed tile vault

The ribbed tile vault of Block et al., *Ribbed tile vaulting: innovation through two design-build workshops*
(FABRICATE 2014), rebuilt from the thrust network to the tiles: form finding with compas_tna, the fabrication geometry
(ribs straight in plan, the shell, the stud-wall falsework under the ribs), and the three tile layers.

Python, run from this folder. Inputs are read from `data/templates/mada/`, results are written to `build/mada/`
(ignored by git). Set `MADA_DATA` / `MADA_OUT` / `MADA_TILING_OUT` to read or write elsewhere.

```bash
pip install compas compas_tna compas_cgal numpy scipy matplotlib ezdxf
pip install git+https://github.com/petrasvestartas/laika_py.git   # the viewer scene
python formfind_mada.py        # 1. thrust network            -> data/templates/mada/mada_thrust_network.json
python develop_geometry.py     # 2. ribs, shell, falsework     -> build/mada/fabrication/ (DXF, OBJ, CSV, JSON, PNG)
python tiling.py               # 3. the three tile layers      -> build/mada/tiling/ (DXF, OBJ, CSV, IGES, JSON, PNG)
                               #    and the viewer scene       -> build/mada/tiling/viewer/ (mada_vault.pb, .yaml)
```

| File | What it does |
|---|---|
| `formfind_mada.py` | TNA form finding (compas_tna): pattern, 19 supports, openings, force diagram, `horizontal_nodal`, `vertical_from_zmax` |
| `develop_geometry.py` | From the thrust network to the built geometry: ribs straightened in plan, rib curves, the shell surface, rib strips twisted to the surface, one planar stud wall per rib segment with two masonite profiles |
| `export_fabrication.py`, `pictures.py` | The fabrication exports and pictures of step 2 |
| `tiling.py` | The three tile layers of the paper and Fig. 2b: rib layer (one tile across each rib, on the falsework), fill layer (each patch from its lowest side, two rows along the border ribs), top layer (one running bond along the free edges, seams where they meet). Tiles 140 x 65 x 20 mm, 10 mm joints and beds, every tile pair checked for collisions |
| `export_tiling.py`, `iges.py` | The tiling exports: tiles as 3D DXF (layers TILES_RIB/PATCH/TOP, cut tiles on *_CUT) and OBJ, the tile list with every cut outline (CSV), the faired surface as a bicubic NURBS (IGES, with its outline and openings as trim polylines), the exploded view and the layer plans |
| `export_viewer.py` | The scene for the laika web viewer, written at the end of every tiling run: `mada_vault.pb` with the groups `tna` (form diagram, thrust network, force diagram), `falsework` (profiles, studs) and `tiling` (`layer_1`, `layer_2`, `layer_3`, each split by kind into `ribs`, `knots`, `fills`, `top`, one mesh per tile), in millimetres, and its manifest `mada_vault.yaml`. With the `[r2]` profile in `~/.aws/credentials` and the laika checkout beside this repository (or `LAIKA=<dir>`), it is published as the viewer's live scene by `laika/bash/view_live.sh`; `MADA_VIEWER_PUBLISH=0` keeps it local. `python export_viewer.py [tiling_out]` rewrites it from the last run's files |
| `geodesic.py` | Geodesic distance for the courses: the heat method on the intrinsic Delaunay triangulation (CGAL's robust mode), and a Steiner-graph shortest-path solver that checks it |
| `fig2b/` | Measurements of the tile layers on Fig. 2b of the paper (tile size, rib pitch, course directions). They read the page-25 vector drawing, extracted from the paper with pdfplumber; the paper is not part of this repository |
| `trace/` | The scripts used while tracing the form and force diagrams from the published figures, kept as run (they read pictures and intermediate files that are not part of this repository) |

## Data (`data/templates/mada/`)

| File | What it is |
|---|---|
| `mada_form_diagram.json` | The form diagram in metres: 101 nodes, 155 edges, 11 closing lines between supports, 2 openings, 19 supports with z, force densities, `lmin`, `hmin`, `zmax` |
| `mada_thrust_network.json`, `mada_force_diagram.json` | The compas_tna FormDiagram and ForceDiagram after form finding |

## Methods

**Surface.** One smooth surface over the whole shell instead of one surface per patch (those creased at every rib).
Its heights minimise the thin-plate (Hessian) energy in plan, discretised with mixed finite elements and natural
boundary conditions (Stein et al. 2018), plus a weighted misfit to the heights of all network nodes; supports and the
lines between them are held. The cotan form L'M^-1 L was tried first and rejected: it forces dz/dn = 0 at free
boundaries and lifted the edge arches by up to 0.3 m. The ribs become curves on the surface, as in the paper. Nodes
stay within 4 mm rms (19 mm at most) of the thrust network. Every tile is bedded on the least-squares plane of the
surface under its footprint; the remaining departure (p50 under 2 mm, p90 about 5 mm) is taken up by the 10 mm bed.

**Layers.** In the order the builders laid them: 1 ribs on the falsework, one tile across the rib; 2 the fills,
each patch filled in one direction from its lowest side upward, rib to rib, and on the border ribs two rows of tiles
along the rib (turned 90 degrees to layer 1); 3 one continuous running bond over the whole shell, its courses following
the free edges from the legs over the crown, with a seam where courses from two edges meet. Where an edge turns away
from the shell (an opening corner, a notch of the outline) each side's courses run straight on past the corner and meet
the other side's on the mitre line, like the offsets of a polygon with mitre joins (the straight skeleton), instead of
fanning around the corner. A seam that runs along the courses is closed the mason's way: one side's tiles stay whole
and the other side's last course is cut lengthwise against them. Border ribs so carry three
layers (across, along, top) and inner ribs two (across, top); over an inner rib the fills of its two patches meet at
the rib centreline.

**Cuts and joints.** Every cut is a straight saw cut square to the tile face, placed with the tile's thickness so the
whole prism stays on the kept side. Joints between tiles of one layer and beds between layers are 10 mm; after
placement no pair may be closer than 5 mm in a layer or 5 mm between layers.

**Courses.** The courses of the patch and top layers are level sets of the geodesic distance from a source curve
(a rib, the shell edge or the wall), spaced one tile width plus a joint apart, so neighbouring courses are parallel
offsets on the curved surface. The distance comes from the heat method (Crane et al.) on the intrinsic Delaunay
triangulation of a CGAL mesh of each region (Mesh_2 refinement in plan, then isotropic remeshing in 3D). The heat
decays like exp(-d / h) and underflows about 380 edge lengths from the source (7 m on the 20 mm top mesh), so the top
field is restarted there from the region already reached (1.7 mm rms misfit in the overlap). Along a course each next
tile is pushed until its exact distance to the previous one is the joint at the tightest point, so head joints open
into wedges where the course or the surface curves.

**Collisions.** Every tile pair that could touch is measured exactly with GJK on the two prisms (checked against a
small quadratic programme); a pair too close in one layer is cut, a pair too close between layers is lifted, until no
pair fails.

## The C++ engine (`_mada_cpp`)

Every heavy loop runs in C++ (`cpp/`), exposed to Python through nanobind only as its final result. `import cpp_ext`
builds the module with CMake on first use, and again when a file in `cpp/` is newer than the built module; the build
also writes `_mada_cpp.pyi`, the typed signatures (numpy shapes and dtypes) and docstrings for editors and `help()`.
CGAL needs the Boost headers (`apt install libboost-dev`, `brew install boost`).

| header | binding | what it holds |
|---|---|---|
| `shell_cgal.hpp` | `bind_shell.cpp` | `SmoothShellCpp` (z = f(x, y) as a cubic B-spline), `mesh_polygon_cgal` |
| `shm_bff_bridge.hpp` | `bind_fields.cpp` | Signed Heat course fields, exact geodesics, course curves, stripes, BFF |
| `tiler_gjk.hpp` | `bind_tiles.cpp` | `TileCpp`, layer surfaces (`SmoothOffsetGridCpp`), course tilers, exact GJK measures |
| `nurbs_catalan.hpp` | `bind_nurbs.cpp` | `NurbsSurface3DCpp` and the Catalan NURBS tilers |
| `quad_brick_layer.hpp` | `bind_quad_bricks.cpp` | `QuadBrickLayer`: the top layer laid on a quad mesh paired into bricks |

A class that computes something does it in its constructor and is read afterwards (`QuadBrickLayer(...).tiles`,
`.kinds`); the GIL is released while it runs. `tests/test_mada_cpp.py` checks the API from Python.
