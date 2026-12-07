#include "bindings.hpp"
#include "shell_cgal.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace mada_bindings {

void bind_shell(nb::module_& m) {
    using GilFree = nb::call_guard<nb::gil_scoped_release>;

    nb::class_<mada::MeshData>(m, "MeshData", "A triangle mesh of a plan region lifted onto a shell.")
        .def_ro("V", &mada::MeshData::V, "(n, 3) vertices")
        .def_ro("F", &mada::MeshData::F, "(m, 3) triangles")
        .def_ro("outer_resampled", &mada::MeshData::outer_resampled, "(k, 2) the outline resampled at the mesh size")
        .def_ro("holes_resampled", &mada::MeshData::holes_resampled, "the holes resampled, each (k, 2)");

    nb::class_<mada::SmoothShellCpp>(m, "SmoothShellCpp",
                                     "The shell surface z = f(x, y): a clamped cubic B-spline with knots ku, kv and "
                                     "control heights C (nu, nv).")
        .def(nb::init<const Eigen::VectorXd&, const Eigen::VectorXd&, const Eigen::MatrixXd&>(), "ku"_a, "kv"_a, "C"_a)
        .def_ro("ku", &mada::SmoothShellCpp::ku, "knots along x")
        .def_ro("kv", &mada::SmoothShellCpp::kv, "knots along y")
        .def_ro("C", &mada::SmoothShellCpp::C, "(nu, nv) control heights")
        .def_static("fit", &mada::SmoothShellCpp::fit,
                    "sup_xy"_a, "sup_z"_a, "close_xy"_a, "close_z"_a, "int_xy"_a, "int_z"_a, "rib_xy"_a, "rib_z"_a,
                    "prin_xy"_a, "prin_d"_a, "prin_n"_a, "all_X"_a, "h_knot"_a = 0.14, "w_sup"_a = 2e4,
                    "w_node"_a = 4e2, "w_rib"_a = 25.0, "w_bend"_a = 0.06, "w_prin"_a = 0.35, GilFree(),
                    "The shell fitted by least squares to the supports, closed edges, interior nodes and ribs, bent "
                    "along the principal directions prin_d at prin_xy, on knots h_knot apart over all_X padded 0.5 m.")
        .def("f", &mada::SmoothShellCpp::f, "xy"_a, "du"_a = 0, "dv"_a = 0,
             "The height (or its derivative du, dv times along x, y) at plan points xy (n, 2).")
        .def("point", &mada::SmoothShellCpp::point, "xy"_a, "The surface points (n, 3) above xy (n, 2).")
        .def("grad", &mada::SmoothShellCpp::grad, "xy"_a, "The height gradients (n, 2) at xy (n, 2).")
        .def("normal", &mada::SmoothShellCpp::normal, "xy"_a, "The unit normals (n, 3) above xy (n, 2).")
        .def("offset_point", &mada::SmoothShellCpp::offset_point, "xy"_a, "h"_a,
             "The points (n, 3) of the surface offset by h along its normal, above xy (n, 2).")
        .def("offset_normal", &mada::SmoothShellCpp::offset_normal, "xy"_a, "h"_a,
             "The unit normals (n, 3) of the surface offset by h, above xy (n, 2).")
        .def("geodesic_torsion", &mada::SmoothShellCpp::geodesic_torsion, "xy"_a, "d2"_a,
             "The geodesic torsion (n,) along the plan directions d2 (n, 2) at xy (n, 2).");

    m.def("mesh_polygon_cgal", &mada::mesh_polygon_cgal,
          "outer_xy"_a, "holes_xy"_a, "shell"_a, "offset"_a = 0.0, "h_mesh"_a = 0.03, "h_edge"_a = 0.02, GilFree(),
          "A CGAL Delaunay mesh of the plan polygon (outer_xy, holes_xy) at size h_mesh (h_edge along the outline), "
          "lifted onto the shell offset by `offset`. Returns a MeshData.");
}

}  // namespace mada_bindings
