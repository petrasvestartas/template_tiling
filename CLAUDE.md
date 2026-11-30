# template_tiling — Agent Instructions

This repository is a template of wood. wood's
[CLAUDE.md](https://github.com/petrasvestartas/wood/blob/main/CLAUDE.md) applies here in full: the house style, the class
constructors, the joint-as-element pattern, the floor pattern, round means BRep and kernel first. Inside wood
(`wood/templates/tiling`) it is loaded from the parent folder; on its own, read it there.

- Build on its own: `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --parallel 6`, then
  `ctest --test-dir build --output-on-failure`. Set `WOOD_LOCAL` to work against a local wood checkout.
- The docs pages and their pictures stay in wood (`docs/templates/`); a change to an example or a picture here is
  followed by wood's docs, which `\include` the examples from `templates/tiling/examples`.
- Code shared by several templates lives in wood (`src/templates/*.h`: chamfers, developments, cavity borders, module
  contacts), never copied here.
- Before pushing: build, run the tests and every example; after pushing, watch the CI on Linux, macOS and Windows.
  When wood's pointer should follow, bump `templates/tiling` in wood.
