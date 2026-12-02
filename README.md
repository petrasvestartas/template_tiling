# template_tiling

Tiling: thin tile vaults, a sail vault filled in rings from its edge arches and a barrel. A template of [wood](https://github.com/petrasvestartas/wood), the timber joinery library: its code
lives here, its documentation in wood's docs: [Tiling](https://petrasvestartas.github.io/wood/templates_tiling.html).

## Build and run on its own

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel 6
ctest --test-dir build -C Release --output-on-failure
./build/templates_tiling_1_sail_vault
```

On Windows with Visual Studio the programs are `build\Release\<name>.exe`. They write their scenes to wood's
`data/output/pb/`, which the viewer opens. wood comes from `WOOD_LOCAL` (cache or environment), else `../wood` beside this checkout, else a clone of wood main;
laika_cpp from wood's own rules (`LAIKA_CPP_LOCAL`, a checkout beside wood, or a clone).

## Inside wood

wood holds this repository as the submodule `templates/tiling` and builds it with everything else:

```bash
git clone --recursive https://github.com/petrasvestartas/wood.git
cd wood
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target templates_tiling_1_sail_vault --parallel 6 && ./build/templates_tiling_1_sail_vault
```

## Layout

The paths are wood's, so a header is included the same way in both builds (`#include "src/templates/tiling/...`):

- `src/templates/tiling/`: the template's classes, guides and their sources
- `examples/`: one program per docs case, `templates_<family>_<n>_<name>.cpp`
- `tests/`: the template's tests, run by ctest
- `data/templates/`: the template's input data, read through `config::template_data_dir(__FILE__)`

The house style, the class constructor pattern and the floor pattern every template follows are wood's
[CLAUDE.md](https://github.com/petrasvestartas/wood/blob/main/CLAUDE.md).

## MADA steps & curved-surface stereotomy in Python / C++

The MADA ribbed tile vault step by step, one plain script per step in [`examples/mada`](examples/mada), each shown in
compas_viewer (`00_tna_basics.py` to `07_catalan_vault_gallery.py`); the library code they call is in `tools/tiling/mada`,
`tools/tiling/stereotomy` (C++23 Laika stereotomy family), and `tools/tiling/chayou_pattern` (MILP optimal brick-pairing).
Detailed geometric, stereotomy, and visualization findings are documented in
[`docs/CURVED_SURFACE_TILING_FINDINGS.md`](docs/CURVED_SURFACE_TILING_FINDINGS.md).
