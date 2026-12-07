#include "bindings.hpp"
#include "quad_brick_layer.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace mada_bindings {

void bind_quad_bricks(nb::module_& m) {
    using Polys = std::vector<mada::PolyWithHoles2D>;
    const mada::QuadBrickSizes d;

    nb::class_<mada::QuadBrickSizes>(m, "QuadBrickSizes", "The tile of a quad-brick layer and its limits (m, degrees).")
        .def("__init__", [](mada::QuadBrickSizes* t, double tile_l, double tile_w, double tile_t, double half_l,
                            double cell, double rock, double fit_cut, double closer_width, double edge_width,
                            double lie_tilt, double lie_lift) {
            new (t) mada::QuadBrickSizes{tile_l, tile_w, tile_t, half_l, cell, rock, fit_cut, closer_width,
                                         edge_width, lie_tilt, lie_lift};
        }, "tile_l"_a = d.tile_l, "tile_w"_a = d.tile_w, "tile_t"_a = d.tile_t, "half_l"_a = d.half_l,
           "cell"_a = d.cell, "rock"_a = d.rock, "fit_cut"_a = d.fit_cut, "closer_width"_a = d.closer_width,
           "edge_width"_a = d.edge_width, "lie_tilt"_a = d.lie_tilt, "lie_lift"_a = d.lie_lift)
        .def_rw("tile_l", &mada::QuadBrickSizes::tile_l, "the tile's length")
        .def_rw("tile_w", &mada::QuadBrickSizes::tile_w, "its width")
        .def_rw("tile_t", &mada::QuadBrickSizes::tile_t, "its thickness")
        .def_rw("half_l", &mada::QuadBrickSizes::half_l, "a half bat's length: half a tile less half a head joint")
        .def_rw("cell", &mada::QuadBrickSizes::cell, "half a brick cell: (tile + head joint) / 2")
        .def_rw("rock", &mada::QuadBrickSizes::rock, "a brick leaving the surface by more is laid as two halves")
        .def_rw("fit_cut", &mada::QuadBrickSizes::fit_cut, "a tile at a singular point standing out of its cell by "
                                                            "more than this share is cut to it")
        .def_rw("closer_width", &mada::QuadBrickSizes::closer_width, "the narrowest closer cut inside")
        .def_rw("edge_width", &mada::QuadBrickSizes::edge_width, "the narrowest piece kept at the outline")
        .def_rw("lie_tilt", &mada::QuadBrickSizes::lie_tilt, "a tile turned more (degrees) to rest is left out")
        .def_rw("lie_lift", &mada::QuadBrickSizes::lie_lift, "a tile lifted more to rest is left out")
        .def("__repr__", [](const mada::QuadBrickSizes& s) {
            return "QuadBrickSizes(tile_l=" + std::to_string(s.tile_l) + ", tile_w=" + std::to_string(s.tile_w) +
                   ", tile_t=" + std::to_string(s.tile_t) + ", cell=" + std::to_string(s.cell) + ")";
        });

    nb::class_<mada::QuadBrickCells>(m, "QuadBrickCells",
                                     "One family of cells: kind ('brick': six vertices, the shared edge first; 'half': "
                                     "a quad; 'closer': a triangle or pentagon), cells (m, k) int32 vertex indices and "
                                     "tmpl (k, 2) the ideal cell shape, joints included.")
        .def("__init__", [](mada::QuadBrickCells* t, const std::string& kind, const Eigen::MatrixXi& cells,
                            const Eigen::MatrixXd& tmpl) {
            new (t) mada::QuadBrickCells{kind, cells, tmpl};
        }, "kind"_a, "cells"_a, "tmpl"_a)
        .def_ro("kind", &mada::QuadBrickCells::kind)
        .def_ro("cells", &mada::QuadBrickCells::cells)
        .def_ro("tmpl", &mada::QuadBrickCells::tmpl);

    nb::class_<mada::QuadBrickLayer>(m, "QuadBrickLayer",
                                     "Flat tiles laid on the cells of a quad mesh paired into bricks, on the layer "
                                     "surface `surf` above the tiles `lower`: settled into even joints of `gap`, the "
                                     "tiles at singular points fitted to their cells, closers cut, every tile cut at "
                                     "the outline of `region`, rested on its bed, cut back where tight and the "
                                     "pockets closed piece by piece. The whole layer is laid in the constructor, "
                                     "without the GIL; read the result from `tiles` and `kinds`.")
        .def(nb::init<const Eigen::MatrixXd&, const std::vector<mada::QuadBrickCells>&, const Polys&,
                      const mada::SmoothOffsetGridCpp&, const std::vector<mada::TileCpp>&, double, int, const Polys&,
                      const mada::QuadBrickSizes&>(),
             "X"_a, "groups"_a, "region"_a, "surf"_a, "lower"_a, "gap"_a = 0.005, "iters"_a = 400,
             "held"_a = Polys{}, "sizes"_a = mada::QuadBrickSizes(), nb::keep_alive<1, 5>(), nb::call_guard<nb::gil_scoped_release>())
        .def_prop_ro("tiles", &mada::QuadBrickLayer::tiles, "The tiles laid (a list of TileCpp).")
        .def_prop_ro("kinds", &mada::QuadBrickLayer::kinds,
                     "The kind of every tile: 'brick', 'half', 'fitted' or 'closer'.");
}

}  // namespace mada_bindings
