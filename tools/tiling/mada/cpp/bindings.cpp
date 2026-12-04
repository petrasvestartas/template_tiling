#include <nanobind/nanobind.h>
#include <nanobind/eigen/dense.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "shell_cgal.hpp"
#include "shm_bff_bridge.hpp"
#include "tiler_gjk.hpp"
#include "nurbs_catalan.hpp"
#include "quad_brick_layer.hpp"

namespace nb = nanobind;
using namespace nb::literals;

NB_MODULE(_mada_cpp, m) {
    m.doc() = "C++20 high-performance geometry, Signed Heat, BFF, CGAL & 3D GJK masonry tiling engine for MADA vault";

    // 1. Shell & CGAL polygon mesher
    nb::class_<mada::MeshData>(m, "MeshData")
        .def_ro("V", &mada::MeshData::V)
        .def_ro("F", &mada::MeshData::F)
        .def_ro("outer_resampled", &mada::MeshData::outer_resampled)
        .def_ro("holes_resampled", &mada::MeshData::holes_resampled);

    nb::class_<mada::SmoothShellCpp>(m, "SmoothShellCpp")
        .def(nb::init<const Eigen::VectorXd&, const Eigen::VectorXd&, const Eigen::MatrixXd&>(),
             "ku"_a, "kv"_a, "C"_a)
        .def_ro("ku", &mada::SmoothShellCpp::ku)
        .def_ro("kv", &mada::SmoothShellCpp::kv)
        .def_ro("C", &mada::SmoothShellCpp::C)
        .def_static("fit", &mada::SmoothShellCpp::fit,
             "sup_xy"_a, "sup_z"_a, "close_xy"_a, "close_z"_a,
             "int_xy"_a, "int_z"_a, "rib_xy"_a, "rib_z"_a,
             "prin_xy"_a, "prin_d"_a, "prin_n"_a, "all_X"_a,
             "h_knot"_a = 0.14, "w_sup"_a = 2e4, "w_node"_a = 4e2,
             "w_rib"_a = 25.0, "w_bend"_a = 0.06, "w_prin"_a = 0.35)
        .def("f", &mada::SmoothShellCpp::f, "xy"_a, "du"_a = 0, "dv"_a = 0)
        .def("point", &mada::SmoothShellCpp::point, "xy"_a)
        .def("grad", &mada::SmoothShellCpp::grad, "xy"_a)
        .def("normal", &mada::SmoothShellCpp::normal, "xy"_a)
        .def("offset_point", &mada::SmoothShellCpp::offset_point, "xy"_a, "h"_a)
        .def("offset_normal", &mada::SmoothShellCpp::offset_normal, "xy"_a, "h"_a)
        .def("geodesic_torsion", &mada::SmoothShellCpp::geodesic_torsion, "xy"_a, "d2"_a);

    m.def("mesh_polygon_cgal", &mada::mesh_polygon_cgal,
          "outer_xy"_a, "holes_xy"_a, "shell"_a,
          "offset"_a = 0.0, "h_mesh"_a = 0.03, "h_edge"_a = 0.02);

    // 2. geometry-central Signed Heat Method, MMP Exact Geodesics, Contours, Stripes & BFF
    nb::class_<mada::SignedHeatFieldCpp>(m, "SignedHeatFieldCpp")
        .def_ro("phi", &mada::SignedHeatFieldCpp::phi)
        .def_ro("G", &mada::SignedHeatFieldCpp::G)
        .def_ro("N_f", &mada::SignedHeatFieldCpp::N_f)
        .def_ro("A_f", &mada::SignedHeatFieldCpp::A_f)
        .def_ro("grad_norm", &mada::SignedHeatFieldCpp::grad_norm);

    nb::class_<mada::StripeMeshesCpp>(m, "StripeMeshesCpp")
        .def_ro("even_V", &mada::StripeMeshesCpp::even_V)
        .def_ro("even_F", &mada::StripeMeshesCpp::even_F)
        .def_ro("odd_V", &mada::StripeMeshesCpp::odd_V)
        .def_ro("odd_F", &mada::StripeMeshesCpp::odd_F);

    nb::class_<mada::BffResultCpp>(m, "BffResultCpp")
        .def_ro("UV", &mada::BffResultCpp::UV)
        .def_ro("b_verts", &mada::BffResultCpp::b_verts)
        .def_ro("A_3d", &mada::BffResultCpp::A_3d)
        .def_ro("qc_face", &mada::BffResultCpp::qc_face)
        .def_ro("log_scale_face", &mada::BffResultCpp::log_scale_face)
        .def_ro("mean_qc", &mada::BffResultCpp::mean_qc)
        .def_ro("max_qc", &mada::BffResultCpp::max_qc)
        .def_ro("rms_log_scale", &mada::BffResultCpp::rms_log_scale)
        .def_ro("linear_scale_p5", &mada::BffResultCpp::linear_scale_p5)
        .def_ro("linear_scale_p95", &mada::BffResultCpp::linear_scale_p95)
        .def_ro("flipped_triangles", &mada::BffResultCpp::flipped_triangles);

    m.def("solve_signed_heat_curves_gc", &mada::solve_signed_heat_curves_gc,
          "V"_a, "F"_a, "signed_vertex_chains"_a,
          "t_coef"_a = 2.0, "preserve_normals"_a = true,
          "multiple_level_sets"_a = true, "eikonal_iters"_a = 3);

    m.def("solve_guided_signed_heat_gc", &mada::solve_guided_signed_heat_gc,
          "V"_a, "F"_a, "edge_u"_a, "edge_v"_a, "edge_g3"_a, "edge_weights"_a,
          "level_chains"_a, "t_mult"_a = 2.4, "iso_weight"_a = 8.0, "eikonal_iters"_a = 4);

    m.def("exact_geodesic_distance_gc", &mada::exact_geodesic_distance_gc,
          "V"_a, "F"_a, "source_verts"_a);

    m.def("evaluate_scalar_field_gradients", &mada::evaluate_scalar_field_gradients,
          "V"_a, "F"_a, "phi"_a);

    m.def("extract_course_curves_cpp", &mada::extract_course_curves_cpp,
          "V"_a, "F"_a, "phi"_a, "level"_a, "G_face"_a, "N_face"_a);

    m.def("build_stripe_meshes_cpp", &mada::build_stripe_meshes_cpp,
          "V"_a, "F"_a, "phi"_a, "pitch"_a);

    m.def("flatten_patch_bff_cpp", &mada::flatten_patch_bff_cpp,
          "V"_a, "F"_a);

    // 3. 3D GJK Masonry Tiler & Auditor
    nb::class_<mada::TileCpp>(m, "TileCpp")
        .def(nb::init<>())
        .def_rw("c", &mada::TileCpp::c)
        .def_rw("ex", &mada::TileCpp::ex)
        .def_rw("ey", &mada::TileCpp::ey)
        .def_rw("ez", &mada::TileCpp::ez)
        .def_rw("center", &mada::TileCpp::center)
        .def_rw("radius", &mada::TileCpp::radius)
        .def_rw("verts", &mada::TileCpp::verts)
        .def_rw("faces", &mada::TileCpp::faces)
        .def_rw("parts", &mada::TileCpp::parts)
        .def_rw("is_cut", &mada::TileCpp::is_cut)
        .def_rw("outline_cut", &mada::TileCpp::outline_cut)
        .def_rw("floor_cut", &mada::TileCpp::floor_cut)
        .def_rw("layer", &mada::TileCpp::layer)
        .def_rw("course", &mada::TileCpp::course)
        .def_rw("s_course", &mada::TileCpp::s_course)
        .def_rw("group", &mada::TileCpp::group);

    nb::class_<mada::TileEvalStatsCpp>(m, "TileEvalStatsCpp")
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
        .def_ro("clashing_indices", &mada::TileEvalStatsCpp::clashing_indices);

    nb::class_<mada::InterLayerAuditCpp>(m, "InterLayerAuditCpp")
        .def_ro("min_bed_12_mm", &mada::InterLayerAuditCpp::min_bed_12_mm)
        .def_ro("collisions_12", &mada::InterLayerAuditCpp::collisions_12)
        .def_ro("min_bed_23_mm", &mada::InterLayerAuditCpp::min_bed_23_mm)
        .def_ro("collisions_23", &mada::InterLayerAuditCpp::collisions_23);

    nb::class_<mada::SmoothOffsetGridCpp>(m, "SmoothOffsetGridCpp")
        .def("__init__", [](mada::SmoothOffsetGridCpp* t, const mada::SmoothShellCpp& s, double h) {
            new (t) mada::SmoothOffsetGridCpp(&s, h);
        }, "shell"_a, "h"_a, nb::keep_alive<1, 2>())
        .def_static("build_cleared", &mada::SmoothOffsetGridCpp::build_cleared,
             "shell"_a, "h_nominal"_a, "lower_tiles"_a,
             "x_min"_a, "x_max"_a, "y_min"_a, "y_max"_a, "min_bed"_a = 0.0060,
             "domain_polys"_a = std::vector<mada::PolyWithHoles2D>{},
             nb::keep_alive<0, 1>())
        .def_ro("h_base", &mada::SmoothOffsetGridCpp::h_base)
        .def_ro("lift_grid", &mada::SmoothOffsetGridCpp::lift_grid)
        .def("h_at", &mada::SmoothOffsetGridCpp::h_at, "x"_a, "y"_a)
        .def("offset_point", &mada::SmoothOffsetGridCpp::offset_point, "xy"_a)
        .def("offset_normal", &mada::SmoothOffsetGridCpp::offset_normal, "xy"_a)
        .def("with_sink", &mada::SmoothOffsetGridCpp::with_sink, "x0"_a, "y0"_a, "dx"_a, "dy"_a, "sink"_a,
             nb::keep_alive<0, 1>());

    m.def("gjk_distance_3d", &mada::gjk_distance_3d, "P"_a, "Q"_a);
    m.def("tile_distance_3d", &mada::tile_distance_3d, "a"_a, "b"_a);
    m.def("make_tile_cpp", &mada::make_tile_cpp,
          "c"_a, "ex"_a, "ey"_a, "ez"_a, "domain_polys"_a,
          "L"_a = 0.140, "W"_a = 0.065, "T"_a = 0.020,
          "min_area_frac"_a = 0.06, "clip_wall"_a = true);

    m.def("tile_rib_chain_layer1_cpp", &mada::tile_rib_chain_layer1_cpp,
          "shell"_a, "h_off"_a, "xy_uni"_a, "tang_uni"_a,
          "domain_polys"_a, "prior_tiles"_a, "chain_id"_a);

    m.def("tile_rib_chain_layer2_cpp", &mada::tile_rib_chain_layer2_cpp,
          "surf"_a, "xy_uni"_a, "tang_uni"_a,
          "domain_polys"_a, "prior_tiles"_a, "chain_id"_a,
          "lower_tiles"_a = std::vector<mada::TileCpp>{});

    m.def("tile_field_domain_cpp", &mada::tile_field_domain_cpp,
          "surf"_a, "V_mesh"_a, "F_mesh"_a, "field"_a,
          "domain_polys"_a, "hard_obstacles"_a, "layer_id"_a, "group_name"_a,
          "lower_tiles"_a = std::vector<mada::TileCpp>{});

    m.def("close_residual_pocket_cpp", &mada::close_residual_pocket_cpp,
          "surf"_a, "c"_a, "ex"_a, "ey"_a, "ez"_a,
          "domain_polys"_a, "same_layer_tiles"_a, "lower_tiles"_a,
          "layer_id"_a, "group_name"_a,
          "L"_a = 0.155, "W"_a = 0.075);

    m.def("lay_naive_along_curves_cpp", &mada::lay_naive_along_curves_cpp,
          "shell"_a, "h_off"_a, "V_mesh"_a, "F_mesh"_a,
          "field"_a, "domain_polys"_a, "mode"_a);

    m.def("map_bff_grid_to_3d_cpp", [](
        const mada::SmoothShellCpp& shell,
        double h_off,
        const Eigen::MatrixXd& UV_aligned,
        const Eigen::MatrixXi& F_mesh,
        const Eigen::MatrixXd& V2_target,
        const Eigen::MatrixXd& cand_uv,
        const std::vector<mada::PolyWithHoles2D>& domain_polys
    ) {
        std::vector<int> kept;
        auto tiles = mada::map_bff_grid_to_3d_cpp(shell, h_off, UV_aligned, F_mesh, V2_target, cand_uv, domain_polys, kept);
        return std::make_pair(std::move(tiles), std::move(kept));
    }, "shell"_a, "h_off"_a, "UV_aligned"_a, "F_mesh"_a, "V2_target"_a, "cand_uv"_a, "domain_polys"_a);

    m.def("evaluate_tile_set_cpp", &mada::evaluate_tile_set_cpp,
          "tiles"_a, "domain_area"_a = 0.0);

    m.def("audit_inter_layer_cpp", &mada::audit_inter_layer_cpp,
          "l1"_a, "l2"_a, "l3"_a);

    // 4. General 3D Rational NURBS Catalan / Guastavino Vaulting Engine
    nb::class_<mada::NurbsMeshData>(m, "NurbsMeshData")
        .def_ro("V", &mada::NurbsMeshData::V)
        .def_ro("UV", &mada::NurbsMeshData::UV)
        .def_ro("F", &mada::NurbsMeshData::F)
        .def_ro("outer_uv", &mada::NurbsMeshData::outer_uv)
        .def_ro("holes_uv", &mada::NurbsMeshData::holes_uv);

    nb::class_<mada::NurbsSurface3DCpp>(m, "NurbsSurface3DCpp")
        .def(nb::init<int, int, const Eigen::VectorXd&, const Eigen::VectorXd&,
                      const Eigen::MatrixXd&, const Eigen::MatrixXd&,
                      const Eigen::MatrixXd&, const Eigen::MatrixXd&>(),
             "p"_a, "q"_a, "ku"_a, "kv"_a, "Px"_a, "Py"_a, "Pz"_a, "W"_a)
        .def_ro("p", &mada::NurbsSurface3DCpp::p)
        .def_ro("q", &mada::NurbsSurface3DCpp::q)
        .def_ro("ku", &mada::NurbsSurface3DCpp::ku)
        .def_ro("kv", &mada::NurbsSurface3DCpp::kv)
        .def_ro("Px", &mada::NurbsSurface3DCpp::Px)
        .def_ro("Py", &mada::NurbsSurface3DCpp::Py)
        .def_ro("Pz", &mada::NurbsSurface3DCpp::Pz)
        .def_ro("W", &mada::NurbsSurface3DCpp::W)
        .def("eval_points", &mada::NurbsSurface3DCpp::eval_points, "uv"_a)
        .def("eval_normals", &mada::NurbsSurface3DCpp::eval_normals, "uv"_a)
        .def("eval_offset_points", &mada::NurbsSurface3DCpp::eval_offset_points, "uv"_a, "h"_a)
        .def("eval_offset_normals", &mada::NurbsSurface3DCpp::eval_offset_normals, "uv"_a, "h"_a);

    m.def("mesh_nurbs_uv_cgal", &mada::mesh_nurbs_uv_cgal,
          "surf"_a, "outer_uv"_a, "holes_uv"_a,
          "offset"_a = 0.0, "h_uv"_a = 0.03, "h_edge_uv"_a = 0.02);

    m.def("tile_nurbs_courses_cpp", &mada::tile_nurbs_courses_cpp,
          "surf"_a, "h_off"_a, "V_mesh"_a, "UV_mesh"_a, "F_mesh"_a, "field"_a,
          "uv_domain_polys"_a, "clip_planes_3d"_a,
          "tile_L"_a, "tile_W"_a, "tile_T"_a,
          "joint_nom"_a = 0.007, "joint_min"_a = 0.005,
          "course_phase"_a = 0.0, "cross_oriented"_a = false,
          "hard_obstacles"_a = std::vector<mada::TileCpp>{},
          "lower_tiles"_a = std::vector<mada::TileCpp>{},
          "min_bed"_a = 0.005, "layer_id"_a = 1, "group_name"_a = "catalan_nurbs");

    m.def("tile_nurbs_spine_rib_cpp", &mada::tile_nurbs_spine_rib_cpp,
          "surf"_a, "h_off"_a, "uv_spine"_a, "uv_domain_polys"_a, "clip_planes_3d"_a,
          "tile_along"_a, "tile_across"_a, "tile_T"_a,
          "joint_nom"_a = 0.007, "joint_min"_a = 0.005,
          "phase_shift"_a = 0.0, "lateral_offset"_a = 0.0,
          "prior_tiles"_a = std::vector<mada::TileCpp>{},
          "lower_tiles"_a = std::vector<mada::TileCpp>{},
          "min_bed"_a = 0.005, "layer_id"_a = 1, "group_name"_a = "nurbs_rib");

    m.def("build_clipped_masonry_blocks_cpp", &mada::build_clipped_masonry_blocks_cpp,
          "centers"_a, "exs"_a, "eys"_a, "ezs"_a, "dims"_a, "block_planes"_a,
          "prior_tiles"_a = std::vector<mada::TileCpp>{},
          "lower_tiles"_a = std::vector<mada::TileCpp>{},
          "joint_min"_a = 0.005, "min_bed"_a = 0.005,
          "layer_id"_a = 3, "group_name"_a = "stair_masonry");

    m.def("audit_multi_layers_cpp", &mada::audit_multi_layers_cpp, "layers"_a);

    // 5. Flat tiles laid on a quad mesh paired into bricks (quad_bricks.lay_tiles)
    nb::class_<mada::QuadBrickSizes>(m, "QuadBrickSizes")
        .def(nb::init<>())
        .def_rw("tile_l", &mada::QuadBrickSizes::tile_l)
        .def_rw("tile_w", &mada::QuadBrickSizes::tile_w)
        .def_rw("tile_t", &mada::QuadBrickSizes::tile_t)
        .def_rw("half_l", &mada::QuadBrickSizes::half_l)
        .def_rw("cell", &mada::QuadBrickSizes::cell)
        .def_rw("rock", &mada::QuadBrickSizes::rock)
        .def_rw("fit_cut", &mada::QuadBrickSizes::fit_cut)
        .def_rw("closer_width", &mada::QuadBrickSizes::closer_width)
        .def_rw("edge_width", &mada::QuadBrickSizes::edge_width)
        .def_rw("lie_tilt", &mada::QuadBrickSizes::lie_tilt)
        .def_rw("lie_lift", &mada::QuadBrickSizes::lie_lift);

    nb::class_<mada::QuadBrickCells>(m, "QuadBrickCells")
        .def("__init__", [](mada::QuadBrickCells* t, const std::string& kind, const Eigen::MatrixXi& cells,
                            const Eigen::MatrixXd& tmpl) {
            new (t) mada::QuadBrickCells{kind, cells, tmpl};
        }, "kind"_a, "cells"_a, "tmpl"_a)
        .def_ro("kind", &mada::QuadBrickCells::kind)
        .def_ro("cells", &mada::QuadBrickCells::cells)
        .def_ro("tmpl", &mada::QuadBrickCells::tmpl);

    m.def("lay_quad_bricks_cpp", &mada::lay_quad_bricks_cpp,
          "X"_a, "groups"_a, "region"_a, "surf"_a, "lower"_a, "gap"_a = 0.005, "iters"_a = 400,
          "held"_a = std::vector<mada::PolyWithHoles2D>{}, "sizes"_a = mada::QuadBrickSizes(),
          nb::call_guard<nb::gil_scoped_release>());
}
