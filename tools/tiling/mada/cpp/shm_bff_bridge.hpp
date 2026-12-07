#pragma once

#include <Eigen/Dense>
#include <utility>
#include <vector>

namespace mada {

/// A scalar course field on a triangle mesh: its vertex values and per-face gradient, normal and area.
struct SignedHeatFieldCpp {
    Eigen::VectorXd phi;        // (nV)
    Eigen::MatrixXd G;          // (nF, 3) 3D tangent gradient per face
    Eigen::MatrixXd N_f;        // (nF, 3) unit face normal
    Eigen::VectorXd A_f;        // (nF) face area
    Eigen::VectorXd grad_norm;  // (nF) ||G||
};

/// A mesh split along the course lines into its even and odd stripes.
struct StripeMeshesCpp {
    Eigen::MatrixXd even_V;
    Eigen::MatrixXi even_F;
    Eigen::MatrixXd odd_V;
    Eigen::MatrixXi odd_F;
};

/// A patch flattened by Boundary First Flattening, with its distortion per face and in summary.
struct BffResultCpp {
    Eigen::MatrixXd UV;               // (nV, 2) physical metres (u|_dM = 0)
    Eigen::VectorXi b_verts;          // ordered CCW boundary vertex indices
    Eigen::VectorXd A_3d;             // (nF) 3D face areas
    Eigen::VectorXd qc_face;          // (nF) quasi-conformal error Gamma/gamma
    Eigen::VectorXd log_scale_face;   // (nF) 0.5 * log(area_2d / area_3d)
    double mean_qc = 1.0;
    double max_qc = 1.0;
    double rms_log_scale = 0.0;
    double linear_scale_p5 = 1.0;
    double linear_scale_p95 = 1.0;
    int flipped_triangles = 0;
};

/// Direct wrapper around geometry-central's SignedHeatSolver (Feng & Crane, ACM TOG 2024)
/// + optional Crouzeix-Raviart screened-eikonal curl polishing on ManifoldSurfaceMesh.
SignedHeatFieldCpp solve_signed_heat_curves_gc(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::vector<std::vector<int>>& signed_vertex_chains,
    double t_coef = 2.0,
    bool preserve_normals = true,
    bool multiple_level_sets = true,
    int eikonal_iters = 3
);

/// Guided Signed Heat Method using geometry-central's Crouzeix-Raviart connection Laplacian,
/// mass matrix, and cotan Laplacian with arbitrary 3D guide vectors on boundary/interior edges
/// (supports V-tip foot springings and transverse ribs cleanly).
SignedHeatFieldCpp solve_guided_signed_heat_gc(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXi& edge_u,
    const Eigen::VectorXi& edge_v,
    const Eigen::MatrixXd& edge_g3,
    const Eigen::VectorXd& edge_weights,
    const std::vector<std::vector<int>>& level_chains,
    double t_mult = 2.4,
    double iso_weight = 8.0,
    int eikonal_iters = 4
);

/// Exact polyhedral MMP geodesic distance via geometry-central's GeodesicAlgorithmExact.
Eigen::VectorXd exact_geodesic_distance_gc(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::vector<int>& source_verts
);

/// Compute per-face 3D tangent gradient & normals for any vertex scalar field phi.
SignedHeatFieldCpp evaluate_scalar_field_gradients(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXd& phi
);

/// Exact ordered 3D iso-contour polylines {phi = level} oriented along (N_f x G_f).
std::vector<Eigen::MatrixXd> extract_course_curves_cpp(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXd& phi,
    double level,
    const Eigen::MatrixXd& G_face,
    const Eigen::MatrixXd& N_face
);

/// Split triangle mesh along {phi = k * pitch} into even and odd course stripe meshes.
StripeMeshesCpp build_stripe_meshes_cpp(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXd& phi,
    double pitch
);

/// Boundary First Flattening via upstream GeometryCollective C++ BFF + Distortion.
BffResultCpp flatten_patch_bff_cpp(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F
);

} // namespace mada
