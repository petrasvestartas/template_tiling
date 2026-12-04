#pragma once

#include "shell_cgal.hpp"
#include "shm_bff_bridge.hpp"
#include <Eigen/Dense>
#include <string>
#include <utility>
#include <vector>

namespace mada {

// Polygon component in 2D: (outer_ring_xy, list_of_hole_rings_xy)
using PolyWithHoles2D = std::pair<Eigen::MatrixXd, std::vector<Eigen::MatrixXd>>;

struct TileCpp {
    Eigen::Vector3d c = Eigen::Vector3d::Zero();
    Eigen::Vector3d ex = Eigen::Vector3d::UnitX();
    Eigen::Vector3d ey = Eigen::Vector3d::UnitY();
    Eigen::Vector3d ez = Eigen::Vector3d::UnitZ();
    Eigen::Vector3d center = Eigen::Vector3d::Zero();
    double radius = 0.0;

    Eigen::MatrixXd verts;                   // (m, 3)
    std::vector<std::vector<int>> faces;     // closed polyhedron faces
    std::vector<Eigen::MatrixXd> parts;      // convex prism parts for exact 3D GJK

    bool is_cut = false;
    bool outline_cut = false;
    bool floor_cut = false;
    int layer = 0;
    int course = -1;
    double s_course = 0.0;
    std::string group;
};

struct TileEvalStatsCpp {
    int total = 0;
    int whole = 0;
    int cut = 0;
    int outline_cut = 0;
    int floor_cut = 0;
    int interior_cut = 0;
    int starter_sliced = 0;
    int collisions = 0;
    int below_5mm = 0;
    double min_mm = 0.0;
    double p10_mm = 0.0;
    double p50_mm = 0.0;
    double p90_mm = 0.0;
    double max_mm = 0.0;
    double z_min_mm = 0.0;
    double coverage_pct = 100.0;
    std::vector<int> clashing_indices;
};

struct InterLayerAuditCpp {
    double min_bed_12_mm = 0.0;
    int collisions_12 = 0;
    double min_bed_23_mm = 0.0;
    int collisions_23 = 0;
};

class SmoothOffsetGridCpp {
public:
    const SmoothShellCpp* shell = nullptr;
    double h_base = 0.0;
    double x0 = 0.0, y0 = 0.0, dx = 0.05, dy = 0.05;
    int nx = 0, ny = 0;
    Eigen::MatrixXd lift_grid;  // (nx, ny) smooth non-negative extra normal clearance
    double sx0 = 0.0, sy0 = 0.0, sdx = 0.01, sdy = 0.01;
    Eigen::MatrixXd sink_grid;  // (snx, sny) how far the surface is lowered in z, such as a foot carried into the floor

    SmoothOffsetGridCpp() = default;
    SmoothOffsetGridCpp(const SmoothShellCpp* s, double h) : shell(s), h_base(h) {}

    /// This surface lowered in z by `sink` (m), sampled on the plan grid from (x0, y0) in steps dx, dy; zero outside.
    SmoothOffsetGridCpp with_sink(double x0, double y0, double dx, double dy, const Eigen::MatrixXd& sink) const;

    static SmoothOffsetGridCpp build_cleared(
        const SmoothShellCpp& shell,
        double h_nominal,
        const std::vector<TileCpp>& lower_tiles,
        double x_min, double x_max, double y_min, double y_max,
        double min_bed = 0.0060,
        const std::vector<PolyWithHoles2D>& domain_polys = {}
    );

    double h_at(double x, double y) const;
    void eval_point_and_normal(double x, double y, Eigen::Vector3d& pt, Eigen::Vector3d& nrm) const;
    Eigen::MatrixXd offset_point(const Eigen::MatrixXd& xy) const;
    Eigen::MatrixXd offset_normal(const Eigen::MatrixXd& xy) const;
};

// Exact 3D GJK distance between two convex point clouds P (m, 3) and Q (n, 3)
double gjk_distance_3d(const Eigen::MatrixXd& P, const Eigen::MatrixXd& Q);
double tile_distance_3d(const TileCpp& a, const TileCpp& b);

// Create 3D tile(s) at (c, ex, ey, ez) clipped against 2D domain polygons, z >= 0 floor, and x >= 0 wall
std::vector<TileCpp> make_tile_cpp(
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& ex,
    const Eigen::Vector3d& ey,
    const Eigen::Vector3d& ez,
    const std::vector<PolyWithHoles2D>& domain_polys,
    double L = 0.140,
    double W = 0.065,
    double T = 0.020,
    double min_area_frac = 0.06,
    bool clip_wall = true
);

// Layer 1 crosswise rib tiling along a spine (xy_uni, tang_uni)
std::vector<TileCpp> tile_rib_chain_layer1_cpp(
    const SmoothShellCpp& shell,
    double h_off,
    const Eigen::MatrixXd& xy_uni,
    const Eigen::MatrixXd& tang_uni,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& prior_tiles,
    int chain_id
);

// Layer 2 two staggered lengthwise rib rows along a spine (xy_uni, tang_uni) on SmoothOffsetGridCpp
std::vector<TileCpp> tile_rib_chain_layer2_cpp(
    const SmoothOffsetGridCpp& surf,
    const Eigen::MatrixXd& xy_uni,
    const Eigen::MatrixXd& tang_uni,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& prior_tiles,
    int chain_id,
    const std::vector<TileCpp>& lower_tiles = {}
);

// Hole-free, collision-free Signed Heat course-band running-bond tiler (Layers 2 & 3)
std::vector<TileCpp> tile_field_domain_cpp(
    const SmoothOffsetGridCpp& surf,
    const Eigen::MatrixXd& V_mesh,
    const Eigen::MatrixXi& F_mesh,
    const SignedHeatFieldCpp& field,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& hard_obstacles,
    int layer_id,
    const std::string& group_name,
    const std::vector<TileCpp>& lower_tiles = {}
);

// Place and 3D-bevel-trim a course-aligned closer tile over any small residual boundary/funnel pocket
std::vector<TileCpp> close_residual_pocket_cpp(
    const SmoothOffsetGridCpp& surf,
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& ex,
    const Eigen::Vector3d& ey,
    const Eigen::Vector3d& ez,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& same_layer_tiles,
    const std::vector<TileCpp>& lower_tiles,
    int layer_id,
    const std::string& group_name,
    double L = 0.155,
    double W = 0.075
);

// Naive fixed-step curve tiler for Deliverable 5 controlled test ('on_curve' vs 'plain_offset_between')
std::vector<TileCpp> lay_naive_along_curves_cpp(
    const SmoothShellCpp& shell,
    double h_off,
    const Eigen::MatrixXd& V_mesh,
    const Eigen::MatrixXi& F_mesh,
    const SignedHeatFieldCpp& field,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::string& mode
);

// Map 2D BFF UV points + Jacobians back to 3D tiles for Deliverable 6
std::vector<TileCpp> map_bff_grid_to_3d_cpp(
    const SmoothShellCpp& shell,
    double h_off,
    const Eigen::MatrixXd& UV_aligned,
    const Eigen::MatrixXi& F_mesh,
    const Eigen::MatrixXd& V2_target,
    const Eigen::MatrixXd& cand_uv,
    const std::vector<PolyWithHoles2D>& domain_polys,
    std::vector<int>& kept_cand_indices
);

// Exact 3D GJK evaluation & inter-layer audit
TileEvalStatsCpp evaluate_tile_set_cpp(
    const std::vector<TileCpp>& tiles,
    double domain_area = 0.0
);

InterLayerAuditCpp audit_inter_layer_cpp(
    const std::vector<TileCpp>& l1,
    const std::vector<TileCpp>& l2,
    const std::vector<TileCpp>& l3
);

} // namespace mada
