#include "bindings.hpp"
#include "tiler_gjk.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <string>

namespace nb = nanobind;
using namespace nb::literals;

namespace mada_bindings {

void bind_tiles(nb::module_& m) {
    using GilFree = nb::call_guard<nb::gil_scoped_release>;
    using Polys = std::vector<mada::PolyWithHoles2D>;
    using Tiles = std::vector<mada::TileCpp>;

    // tiles and their measures
    nb::class_<mada::TileCpp>(m, "TileCpp",
                              "A flat tile, or a piece cut from one, as a closed polyhedron with the frame it was laid in.")
        .def(nb::init<>())
        .def_rw("c", &mada::TileCpp::c, "the middle of the whole tile")
        .def_rw("ex", &mada::TileCpp::ex, "along the tile's length")
        .def_rw("ey", &mada::TileCpp::ey, "along its width")
        .def_rw("ez", &mada::TileCpp::ez, "its face normal, out of the surface")
        .def_rw("center", &mada::TileCpp::center, "the middle of its bounding sphere")
        .def_rw("radius", &mada::TileCpp::radius, "the bounding sphere's radius")
        .def_rw("verts", &mada::TileCpp::verts, "(m, 3) the polyhedron's vertices")
        .def_rw("faces", &mada::TileCpp::faces, "its closed faces as vertex indices")
        .def_rw("parts", &mada::TileCpp::parts, "its convex prisms, each (k, 3), for exact GJK distances")
        .def_rw("is_cut", &mada::TileCpp::is_cut, "cut anywhere")
        .def_rw("outline_cut", &mada::TileCpp::outline_cut, "cut at the plan outline")
        .def_rw("floor_cut", &mada::TileCpp::floor_cut, "cut at the floor z = 0")
        .def_rw("layer", &mada::TileCpp::layer, "its layer, from 1 at the bottom")
        .def_rw("course", &mada::TileCpp::course, "its course, -1 when not laid in courses")
        .def_rw("s_course", &mada::TileCpp::s_course, "its position along the course (m)")
        .def_rw("group", &mada::TileCpp::group, "the family or patch it was laid in")
        .def("__repr__", [](const mada::TileCpp& t) {
            return "TileCpp(layer=" + std::to_string(t.layer) + ", group='" + t.group + "', course=" +
                   std::to_string(t.course) + ", is_cut=" + (t.is_cut ? "True" : "False") +
                   ", verts=" + std::to_string(t.verts.rows()) + ")";
        });

    nb::class_<mada::TileEvalStatsCpp>(m, "TileEvalStatsCpp",
                                       "A tile set measured: counts, nearest-neighbour gaps (mm) and clashes.")
        .def_ro("total", &mada::TileEvalStatsCpp::total)
        .def_ro("whole", &mada::TileEvalStatsCpp::whole)
        .def_ro("cut", &mada::TileEvalStatsCpp::cut)
        .def_ro("outline_cut", &mada::TileEvalStatsCpp::outline_cut)
        .def_ro("floor_cut", &mada::TileEvalStatsCpp::floor_cut)
        .def_ro("interior_cut", &mada::TileEvalStatsCpp::interior_cut)
        .def_ro("starter_sliced", &mada::TileEvalStatsCpp::starter_sliced)
        .def_ro("collisions", &mada::TileEvalStatsCpp::collisions)
        .def_ro("below_5mm", &mada::TileEvalStatsCpp::below_5mm)
        .def_ro("min_mm", &mada::TileEvalStatsCpp::min_mm)
        .def_ro("p10_mm", &mada::TileEvalStatsCpp::p10_mm)
        .def_ro("p50_mm", &mada::TileEvalStatsCpp::p50_mm)
        .def_ro("p90_mm", &mada::TileEvalStatsCpp::p90_mm)
        .def_ro("max_mm", &mada::TileEvalStatsCpp::max_mm)
        .def_ro("z_min_mm", &mada::TileEvalStatsCpp::z_min_mm)
        .def_ro("coverage_pct", &mada::TileEvalStatsCpp::coverage_pct)
        .def_ro("clashing_indices", &mada::TileEvalStatsCpp::clashing_indices)
        .def("__repr__", [](const mada::TileEvalStatsCpp& s) {
            return "TileEvalStatsCpp(total=" + std::to_string(s.total) + ", whole=" + std::to_string(s.whole) +
                   ", collisions=" + std::to_string(s.collisions) + ", min_mm=" + std::to_string(s.min_mm) + ")";
        });

    nb::class_<mada::InterLayerAuditCpp>(m, "InterLayerAuditCpp",
                                         "The beds between three layers: smallest distances (mm) and clashes.")
        .def_ro("min_bed_12_mm", &mada::InterLayerAuditCpp::min_bed_12_mm)
        .def_ro("collisions_12", &mada::InterLayerAuditCpp::collisions_12)
        .def_ro("min_bed_23_mm", &mada::InterLayerAuditCpp::min_bed_23_mm)
        .def_ro("collisions_23", &mada::InterLayerAuditCpp::collisions_23);

    // layer surfaces
    nb::class_<mada::SmoothOffsetGridCpp>(m, "SmoothOffsetGridCpp",
                                          "A layer surface: the shell offset by h_base plus a smooth lift on a plan "
                                          "grid, optionally lowered by a sink grid. Keeps its shell alive.")
        .def("__init__", [](mada::SmoothOffsetGridCpp* t, const mada::SmoothShellCpp& s, double h) {
            new (t) mada::SmoothOffsetGridCpp(&s, h);
        }, "shell"_a, "h"_a, nb::keep_alive<1, 2>(), "The shell offset by h along its normal.")
        .def_static("build_cleared", &mada::SmoothOffsetGridCpp::build_cleared,
                    "shell"_a, "h_nominal"_a, "lower_tiles"_a, "x_min"_a, "x_max"_a, "y_min"_a, "y_max"_a,
                    "min_bed"_a = 0.0060, "domain_polys"_a = Polys{}, nb::keep_alive<0, 1>(), GilFree(),
                    "The shell offset by h_nominal, lifted where needed to stay min_bed above lower_tiles inside the "
                    "plan box, or inside domain_polys when given.")
        .def_ro("h_base", &mada::SmoothOffsetGridCpp::h_base, "the nominal offset (m)")
        .def_ro("lift_grid", &mada::SmoothOffsetGridCpp::lift_grid, "(nx, ny) the extra offset on the plan grid (m)")
        .def("h_at", &mada::SmoothOffsetGridCpp::h_at, "x"_a, "y"_a, "The offset at plan point (x, y).")
        .def("offset_point", &mada::SmoothOffsetGridCpp::offset_point, "xy"_a,
             "The surface points (n, 3) above plan points xy (n, 2).")
        .def("offset_normal", &mada::SmoothOffsetGridCpp::offset_normal, "xy"_a,
             "The unit normals (n, 3) above plan points xy (n, 2).")
        .def("with_sink", &mada::SmoothOffsetGridCpp::with_sink, "x0"_a, "y0"_a, "dx"_a, "dy"_a, "sink"_a,
             nb::keep_alive<0, 1>(),
             "This surface lowered in z by `sink` (m), sampled on the plan grid from (x0, y0) in steps dx, dy.");

    // exact 3D distances and single tiles
    m.def("gjk_distance_3d", &mada::gjk_distance_3d, "P"_a, "Q"_a,
          "The exact 3D distance between the convex hulls of P (m, 3) and Q (n, 3); 0 where they overlap.");
    m.def("tile_distance_3d", &mada::tile_distance_3d, "a"_a, "b"_a,
          "The exact 3D distance between two tiles (their nearest convex parts).");
    m.def("make_tile_cpp", &mada::make_tile_cpp,
          "c"_a, "ex"_a, "ey"_a, "ez"_a, "domain_polys"_a, "L"_a = 0.140, "W"_a = 0.065, "T"_a = 0.020,
          "min_area_frac"_a = 0.06, "clip_wall"_a = true,
          "The L x W x T tile at frame (c, ex, ey, ez), cut by the plan polygons, the floor z = 0 and (clip_wall) the "
          "wall x = 0; pieces under min_area_frac of a tile are left out. Returns the pieces.");

    // course tilers
    m.def("tile_rib_chain_layer1_cpp", &mada::tile_rib_chain_layer1_cpp,
          "shell"_a, "h_off"_a, "xy_uni"_a, "tang_uni"_a, "domain_polys"_a, "prior_tiles"_a, "chain_id"_a, GilFree(),
          "Layer 1 tiles laid crosswise along the rib spine (xy_uni, tang_uni), clear of prior_tiles.");
    m.def("tile_rib_chain_layer2_cpp", &mada::tile_rib_chain_layer2_cpp,
          "surf"_a, "xy_uni"_a, "tang_uni"_a, "domain_polys"_a, "prior_tiles"_a, "chain_id"_a,
          "lower_tiles"_a = Tiles{}, GilFree(),
          "Layer 2 tiles in two staggered lengthwise rows along the rib spine, on the layer surface surf.");
    m.def("tile_field_domain_cpp", &mada::tile_field_domain_cpp,
          "surf"_a, "V_mesh"_a, "F_mesh"_a, "field"_a, "domain_polys"_a, "hard_obstacles"_a, "layer_id"_a,
          "group_name"_a, "lower_tiles"_a = Tiles{}, GilFree(),
          "Running-bond courses along the field's level lines over the domain, without holes or clashes.");
    m.def("close_residual_pocket_cpp", &mada::close_residual_pocket_cpp,
          "surf"_a, "c"_a, "ex"_a, "ey"_a, "ez"_a, "domain_polys"_a, "same_layer_tiles"_a, "lower_tiles"_a,
          "layer_id"_a, "group_name"_a, "L"_a = 0.155, "W"_a = 0.075, GilFree(),
          "A closer at frame (c, ex, ey, ez), cut back in 3D to the tiles around it, over a pocket left open.");
    m.def("lay_naive_along_curves_cpp", &mada::lay_naive_along_curves_cpp,
          "shell"_a, "h_off"_a, "V_mesh"_a, "F_mesh"_a, "field"_a, "domain_polys"_a, "mode"_a, GilFree(),
          "Tiles laid at a fixed step along the field's curves, mode 'on_curve' or 'plain_offset_between' (a test).");
    m.def("map_bff_grid_to_3d_cpp", [](const mada::SmoothShellCpp& shell, double h_off, const Eigen::MatrixXd& UV_aligned,
                                       const Eigen::MatrixXi& F_mesh, const Eigen::MatrixXd& V2_target,
                                       const Eigen::MatrixXd& cand_uv, const Polys& domain_polys) {
        std::vector<int> kept;
        Tiles tiles = mada::map_bff_grid_to_3d_cpp(shell, h_off, UV_aligned, F_mesh, V2_target, cand_uv, domain_polys, kept);
        return std::make_pair(std::move(tiles), std::move(kept));
    }, "shell"_a, "h_off"_a, "UV_aligned"_a, "F_mesh"_a, "V2_target"_a, "cand_uv"_a, "domain_polys"_a, GilFree(),
          "The flat grid points cand_uv of a BFF patch mapped back onto the shell as tiles. Returns (tiles, the "
          "indices of the points kept).");

    // measures
    m.def("evaluate_tile_set_cpp", &mada::evaluate_tile_set_cpp, "tiles"_a, "domain_area"_a = 0.0, GilFree(),
          "The tile set measured by exact 3D GJK. Returns a TileEvalStatsCpp.");
    m.def("audit_inter_layer_cpp", &mada::audit_inter_layer_cpp, "l1"_a, "l2"_a, "l3"_a, GilFree(),
          "The beds between layers l1-l2 and l2-l3. Returns an InterLayerAuditCpp.");
}

}  // namespace mada_bindings
