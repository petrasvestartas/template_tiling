#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <vector>

namespace mada {

/// A triangle mesh of a plan region lifted onto a shell, with the outline and holes resampled at the mesh size.
struct MeshData {
    Eigen::MatrixXd V;              // (nV, 3)
    Eigen::MatrixXi F;              // (nF, 3)
    Eigen::MatrixXd outer_resampled;
    std::vector<Eigen::MatrixXd> holes_resampled;
};

/// The shell surface z = f(x, y) as a clamped cubic tensor-product B-spline: knots ku, kv and control heights C.
class SmoothShellCpp {
public:
    Eigen::VectorXd ku;
    Eigen::VectorXd kv;
    Eigen::MatrixXd C;  // (nu, nv)

    SmoothShellCpp() = default;
    SmoothShellCpp(const Eigen::VectorXd& ku_, const Eigen::VectorXd& kv_, const Eigen::MatrixXd& C_);

    /// The shell fitted by least squares to the supports, the closed edges, the interior nodes and the ribs, bent
    /// along the principal directions `prin_d` given at `prin_xy`, on knots `h_knot` apart over `all_X` padded 0.5 m.
    static SmoothShellCpp fit(
        const Eigen::MatrixXd& sup_xy, const Eigen::VectorXd& sup_z,
        const Eigen::MatrixXd& close_xy, const Eigen::VectorXd& close_z,
        const Eigen::MatrixXd& int_xy, const Eigen::VectorXd& int_z,
        const Eigen::MatrixXd& rib_xy, const Eigen::VectorXd& rib_z,
        const Eigen::MatrixXd& prin_xy, const Eigen::MatrixXd& prin_d, const Eigen::MatrixXd& prin_n,
        const Eigen::MatrixXd& all_X,
        double h_knot = 0.14,
        double w_sup = 2e4,
        double w_node = 4e2,
        double w_rib = 25.0,
        double w_bend = 0.06,
        double w_prin = 0.35
    );

    void eval_jet_single(double x, double y, double& f, double& fx, double& fy, double& fxx, double& fxy, double& fyy) const;
    double eval_f_single(double x, double y) const;
    Eigen::Vector3d normal_single(double x, double y) const;
    void offset_single(double x, double y, double h, Eigen::Vector3d& pt, Eigen::Vector3d& nrm) const;

    Eigen::VectorXd f(const Eigen::MatrixXd& xy, int du = 0, int dv = 0) const;
    Eigen::MatrixXd point(const Eigen::MatrixXd& xy) const;
    Eigen::MatrixXd grad(const Eigen::MatrixXd& xy) const;
    Eigen::MatrixXd normal(const Eigen::MatrixXd& xy) const;
    Eigen::MatrixXd offset_point(const Eigen::MatrixXd& xy, double h) const;
    Eigen::MatrixXd offset_normal(const Eigen::MatrixXd& xy, double h) const;
    Eigen::VectorXd geodesic_torsion(const Eigen::MatrixXd& xy, const Eigen::MatrixXd& d2) const;
};

/// A CGAL Delaunay mesh of the plan polygon (outer_xy, holes_xy) at size h_mesh (h_edge along the outline), lifted
/// onto the shell offset by `offset` along its normal.
MeshData mesh_polygon_cgal(
    const Eigen::MatrixXd& outer_xy,
    const std::vector<Eigen::MatrixXd>& holes_xy,
    const SmoothShellCpp& shell,
    double offset = 0.0,
    double h_mesh = 0.03,
    double h_edge = 0.02
);

} // namespace mada
