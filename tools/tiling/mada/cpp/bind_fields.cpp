#include "bindings.hpp"
#include "shm_bff_bridge.hpp"

#include <nanobind/eigen/dense.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace nb::literals;

namespace mada_bindings {

void bind_fields(nb::module_& m) {
    using GilFree = nb::call_guard<nb::gil_scoped_release>;

    nb::class_<mada::SignedHeatFieldCpp>(m, "SignedHeatFieldCpp",
                                         "A scalar course field on a triangle mesh with its per-face gradient.")
        .def_ro("phi", &mada::SignedHeatFieldCpp::phi, "(nV,) the field at the vertices")
        .def_ro("G", &mada::SignedHeatFieldCpp::G, "(nF, 3) the 3D tangent gradient per face")
        .def_ro("N_f", &mada::SignedHeatFieldCpp::N_f, "(nF, 3) the unit face normals")
        .def_ro("A_f", &mada::SignedHeatFieldCpp::A_f, "(nF,) the face areas")
        .def_ro("grad_norm", &mada::SignedHeatFieldCpp::grad_norm, "(nF,) the gradient lengths");

    nb::class_<mada::StripeMeshesCpp>(m, "StripeMeshesCpp", "A mesh split along its course lines into even and odd stripes.")
        .def_ro("even_V", &mada::StripeMeshesCpp::even_V, "(n, 3) vertices of the even stripes")
        .def_ro("even_F", &mada::StripeMeshesCpp::even_F, "(m, 3) triangles of the even stripes")
        .def_ro("odd_V", &mada::StripeMeshesCpp::odd_V, "(n, 3) vertices of the odd stripes")
        .def_ro("odd_F", &mada::StripeMeshesCpp::odd_F, "(m, 3) triangles of the odd stripes");

    nb::class_<mada::BffResultCpp>(m, "BffResultCpp", "A patch flattened by Boundary First Flattening, and its distortion.")
        .def_ro("UV", &mada::BffResultCpp::UV, "(nV, 2) the flat positions (m)")
        .def_ro("b_verts", &mada::BffResultCpp::b_verts, "the boundary vertices, counter-clockwise")
        .def_ro("A_3d", &mada::BffResultCpp::A_3d, "(nF,) the 3D face areas")
        .def_ro("qc_face", &mada::BffResultCpp::qc_face, "(nF,) the quasi-conformal error per face")
        .def_ro("log_scale_face", &mada::BffResultCpp::log_scale_face, "(nF,) half the log of the area scale per face")
        .def_ro("mean_qc", &mada::BffResultCpp::mean_qc)
        .def_ro("max_qc", &mada::BffResultCpp::max_qc)
        .def_ro("rms_log_scale", &mada::BffResultCpp::rms_log_scale)
        .def_ro("linear_scale_p5", &mada::BffResultCpp::linear_scale_p5)
        .def_ro("linear_scale_p95", &mada::BffResultCpp::linear_scale_p95)
        .def_ro("flipped_triangles", &mada::BffResultCpp::flipped_triangles);

    m.def("solve_signed_heat_curves_gc", &mada::solve_signed_heat_curves_gc,
          "V"_a, "F"_a, "signed_vertex_chains"_a, "t_coef"_a = 2.0, "preserve_normals"_a = true,
          "multiple_level_sets"_a = true, "eikonal_iters"_a = 3, GilFree(),
          "The signed distance to the vertex chains on the mesh (V, F) by geometry-central's Signed Heat Method, "
          "polished by screened-eikonal steps. Returns a SignedHeatFieldCpp.");

    m.def("solve_guided_signed_heat_gc", &mada::solve_guided_signed_heat_gc,
          "V"_a, "F"_a, "edge_u"_a, "edge_v"_a, "edge_g3"_a, "edge_weights"_a, "level_chains"_a, "t_mult"_a = 2.4,
          "iso_weight"_a = 8.0, "eikonal_iters"_a = 4, GilFree(),
          "A course field guided by 3D directions edge_g3 on the edges (edge_u, edge_v), level along the vertex chains "
          "`level_chains`. Returns a SignedHeatFieldCpp.");

    m.def("exact_geodesic_distance_gc", &mada::exact_geodesic_distance_gc, "V"_a, "F"_a, "source_verts"_a, GilFree(),
          "The exact polyhedral geodesic distance (nV,) from the source vertices (MMP).");

    m.def("evaluate_scalar_field_gradients", &mada::evaluate_scalar_field_gradients, "V"_a, "F"_a, "phi"_a, GilFree(),
          "The per-face gradient, normal and area of the vertex field phi. Returns a SignedHeatFieldCpp.");

    m.def("extract_course_curves_cpp", &mada::extract_course_curves_cpp,
          "V"_a, "F"_a, "phi"_a, "level"_a, "G_face"_a, "N_face"_a, GilFree(),
          "The polylines (each (k, 3)) where phi = level, ordered along N_face x G_face.");

    m.def("build_stripe_meshes_cpp", &mada::build_stripe_meshes_cpp, "V"_a, "F"_a, "phi"_a, "pitch"_a, GilFree(),
          "The mesh split along phi = k * pitch into even and odd stripes. Returns a StripeMeshesCpp.");

    m.def("flatten_patch_bff_cpp", &mada::flatten_patch_bff_cpp, "V"_a, "F"_a, GilFree(),
          "The patch (V, F) flattened by Boundary First Flattening. Returns a BffResultCpp.");
}

}  // namespace mada_bindings
