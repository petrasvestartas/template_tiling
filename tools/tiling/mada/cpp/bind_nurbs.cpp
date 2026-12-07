#include "bindings.hpp"
#include "nurbs_catalan.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace mada_bindings {

void bind_nurbs(nb::module_& m) {
    using GilFree = nb::call_guard<nb::gil_scoped_release>;
    using Tiles = std::vector<mada::TileCpp>;

    nb::class_<mada::NurbsMeshData>(m, "NurbsMeshData", "A triangle mesh of a NURBS surface region, in 3D and in (u, v).")
        .def_ro("V", &mada::NurbsMeshData::V, "(n, 3) vertices at the normal offset")
        .def_ro("UV", &mada::NurbsMeshData::UV, "(n, 2) their parameters")
        .def_ro("F", &mada::NurbsMeshData::F, "(m, 3) triangles")
        .def_ro("outer_uv", &mada::NurbsMeshData::outer_uv, "(k, 2) the outline resampled in (u, v)")
        .def_ro("holes_uv", &mada::NurbsMeshData::holes_uv, "the holes resampled in (u, v), each (k, 2)");

    nb::class_<mada::NurbsSurface3DCpp>(m, "NurbsSurface3DCpp",
                                        "A rational tensor-product NURBS surface S(u, v) of degrees (p, q): knots ku, "
                                        "kv, control point coordinates Px, Py, Pz and weights W, each (nu, nv).")
        .def(nb::init<int, int, const Eigen::VectorXd&, const Eigen::VectorXd&, const Eigen::MatrixXd&,
                      const Eigen::MatrixXd&, const Eigen::MatrixXd&, const Eigen::MatrixXd&>(),
             "p"_a, "q"_a, "ku"_a, "kv"_a, "Px"_a, "Py"_a, "Pz"_a, "W"_a)
        .def_ro("p", &mada::NurbsSurface3DCpp::p)
        .def_ro("q", &mada::NurbsSurface3DCpp::q)
        .def_ro("ku", &mada::NurbsSurface3DCpp::ku)
        .def_ro("kv", &mada::NurbsSurface3DCpp::kv)
        .def_ro("Px", &mada::NurbsSurface3DCpp::Px)
        .def_ro("Py", &mada::NurbsSurface3DCpp::Py)
        .def_ro("Pz", &mada::NurbsSurface3DCpp::Pz)
        .def_ro("W", &mada::NurbsSurface3DCpp::W)
        .def("eval_points", &mada::NurbsSurface3DCpp::eval_points, "uv"_a, "The points (n, 3) at parameters uv (n, 2).")
        .def("eval_normals", &mada::NurbsSurface3DCpp::eval_normals, "uv"_a, "The unit normals (n, 3) at uv (n, 2).")
        .def("eval_offset_points", &mada::NurbsSurface3DCpp::eval_offset_points, "uv"_a, "h"_a,
             "The points (n, 3) of the surface offset by h along its normal, at uv (n, 2).")
        .def("eval_offset_normals", &mada::NurbsSurface3DCpp::eval_offset_normals, "uv"_a, "h"_a,
             "The unit normals (n, 3) of the surface offset by h, at uv (n, 2).");

    m.def("mesh_nurbs_uv_cgal", &mada::mesh_nurbs_uv_cgal,
          "surf"_a, "outer_uv"_a, "holes_uv"_a, "offset"_a = 0.0, "h_uv"_a = 0.03, "h_edge_uv"_a = 0.02, GilFree(),
          "A CGAL Delaunay mesh of the parameter polygon (outer_uv, holes_uv), mapped onto the surface offset by "
          "`offset`. Returns a NurbsMeshData.");

    m.def("tile_nurbs_courses_cpp", &mada::tile_nurbs_courses_cpp,
          "surf"_a, "h_off"_a, "V_mesh"_a, "UV_mesh"_a, "F_mesh"_a, "field"_a, "uv_domain_polys"_a, "clip_planes_3d"_a,
          "tile_L"_a, "tile_W"_a, "tile_T"_a, "joint_nom"_a = 0.007, "joint_min"_a = 0.005, "course_phase"_a = 0.0,
          "cross_oriented"_a = false, "hard_obstacles"_a = Tiles{}, "lower_tiles"_a = Tiles{}, "min_bed"_a = 0.005,
          "layer_id"_a = 1, "group_name"_a = "catalan_nurbs", GilFree(),
          "Running-bond courses of tile_L x tile_W x tile_T tiles along the field's level lines on the NURBS surface, "
          "cut by the parameter polygons and the clip planes (rows a, b, c, d), clear of the obstacles and min_bed "
          "above lower_tiles.");

    m.def("tile_nurbs_spine_rib_cpp", &mada::tile_nurbs_spine_rib_cpp,
          "surf"_a, "h_off"_a, "uv_spine"_a, "uv_domain_polys"_a, "clip_planes_3d"_a, "tile_along"_a, "tile_across"_a,
          "tile_T"_a, "joint_nom"_a = 0.007, "joint_min"_a = 0.005, "phase_shift"_a = 0.0, "lateral_offset"_a = 0.0,
          "prior_tiles"_a = Tiles{}, "lower_tiles"_a = Tiles{}, "min_bed"_a = 0.005, "layer_id"_a = 1,
          "group_name"_a = "nurbs_rib", GilFree(),
          "Tiles laid along the parameter spine uv_spine (ribs, arch lips, collars) on the NURBS surface.");

    m.def("build_clipped_masonry_blocks_cpp", &mada::build_clipped_masonry_blocks_cpp,
          "centers"_a, "exs"_a, "eys"_a, "ezs"_a, "dims"_a, "block_planes"_a, "prior_tiles"_a = Tiles{},
          "lower_tiles"_a = Tiles{}, "joint_min"_a = 0.005, "min_bed"_a = 0.005, "layer_id"_a = 3,
          "group_name"_a = "stair_masonry", GilFree(),
          "Boxes at the given frames and sizes (n rows each), cut by their planes, clear of prior and lower tiles "
          "(stair treads, risers, spandrel bricks).");

    m.def("audit_multi_layers_cpp", &mada::audit_multi_layers_cpp, "layers"_a, GilFree(),
          "Between every two neighbouring layers: (the smallest distance in mm, the clashes).");
}

}  // namespace mada_bindings
