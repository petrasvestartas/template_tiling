#pragma once

#include "shell_cgal.hpp"
#include "shm_bff_bridge.hpp"
#include <Eigen/Dense>
#include <string>
#include <utility>
#include <vector>

namespace mada {

/// A plan polygon: its outer ring (k, 2) and its hole rings, each (k, 2), in metres.
using PolyWithHoles2D = std::pair<Eigen::MatrixXd, std::vector<Eigen::MatrixXd>>;

/// One flat tile (or a piece cut from one) as a closed polyhedron, with the frame it was laid in.
struct TileCpp {
    Eigen::Vector3d c = Eigen::Vector3d::Zero();        // the middle of the whole tile, half its thickness up
    Eigen::Vector3d ex = Eigen::Vector3d::UnitX();      // along the tile's length
    Eigen::Vector3d ey = Eigen::Vector3d::UnitY();      // along its width
    Eigen::Vector3d ez = Eigen::Vector3d::UnitZ();      // its face normal, out of the surface
    Eigen::Vector3d center = Eigen::Vector3d::Zero();   // the middle of its bounding sphere
    double radius = 0.0;                                // the bounding sphere's radius

    Eigen::MatrixXd verts;                   // (m, 3) the polyhedron's vertices
    std::vector<std::vector<int>> faces;     // its faces, closed, as vertex indices
    std::vector<Eigen::MatrixXd> parts;      // its convex prisms (each (k, 3)), for exact 3D GJK distances

    bool is_cut = false;                     // cut anywhere (not a whole tile)
    bool outline_cut = false;                // cut at the plan outline
    bool floor_cut = false;                  // cut at the floor plane z = 0
    int layer = 0;                           // the layer it belongs to, from 1 at the bottom
    int course = -1;                         // its course, -1 when not laid in courses
    double s_course = 0.0;                   // its position along the course (m)
    std::string group;                       // the family or patch it was laid in
};

/// A tile set measured: its counts, the 3D gaps to the nearest neighbour (mm) and the clashes.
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

/// The beds between three layers: the smallest 3D distance between layers 1-2 and 2-3 (mm) and their clashes.
struct InterLayerAuditCpp {
    double min_bed_12_mm = 0.0;
    int collisions_12 = 0;
    double min_bed_23_mm = 0.0;
    int collisions_23 = 0;
};

/// A layer surface: the shell offset along its normal by `h_base` plus a smooth lift sampled on a plan grid (so it
/// clears the tiles of the layer below), optionally lowered in z by a sink grid.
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

    /// The shell offset by `h_nominal`, lifted where needed so it stays `min_bed` above `lower_tiles` inside the plan
    /// box (x_min, x_max, y_min, y_max), or inside `domain_polys` when given.
    static SmoothOffsetGridCpp build_cleared(
        const SmoothShellCpp& shell,
        double h_nominal,
        const std::vector<TileCpp>& lower_tiles,
        double x_min, double x_max, double y_min, double y_max,
        double min_bed = 0.0060,
        const std::vector<PolyWithHoles2D>& domain_polys = {}
    );

    /// The offset at plan point (x, y): h_base plus the lift there.
    double h_at(double x, double y) const;
    /// The surface point and unit normal above plan point (x, y).
    void eval_point_and_normal(double x, double y, Eigen::Vector3d& pt, Eigen::Vector3d& nrm) const;
    /// The surface points (n, 3) above plan points xy (n, 2).
    Eigen::MatrixXd offset_point(const Eigen::MatrixXd& xy) const;
    /// The unit normals (n, 3) above plan points xy (n, 2).
    Eigen::MatrixXd offset_normal(const Eigen::MatrixXd& xy) const;
};

/// The exact 3D distance between the convex hulls of P (m, 3) and Q (n, 3), by GJK; 0 where they overlap.
double gjk_distance_3d(const Eigen::MatrixXd& P, const Eigen::MatrixXd& Q);
/// The exact 3D distance between two tiles: the smallest GJK distance between their convex parts.
double tile_distance_3d(const TileCpp& a, const TileCpp& b);

/// Create 3D tile(s) at (c, ex, ey, ez) clipped against 2D domain polygons, z >= 0 floor, and x >= 0 wall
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

/// Layer 1 crosswise rib tiling along a spine (xy_uni, tang_uni)
std::vector<TileCpp> tile_rib_chain_layer1_cpp(
    const SmoothShellCpp& shell,
    double h_off,
    const Eigen::MatrixXd& xy_uni,
    const Eigen::MatrixXd& tang_uni,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& prior_tiles,
    int chain_id
);

/// Layer 2 two staggered lengthwise rib rows along a spine (xy_uni, tang_uni) on SmoothOffsetGridCpp
std::vector<TileCpp> tile_rib_chain_layer2_cpp(
    const SmoothOffsetGridCpp& surf,
    const Eigen::MatrixXd& xy_uni,
    const Eigen::MatrixXd& tang_uni,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& prior_tiles,
    int chain_id,
    const std::vector<TileCpp>& lower_tiles = {}
);

/// Hole-free, collision-free Signed Heat course-band running-bond tiler (Layers 2 & 3)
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

/// Place and 3D-bevel-trim a course-aligned closer tile over any small residual boundary/funnel pocket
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

/// Naive fixed-step curve tiler for Deliverable 5 controlled test ('on_curve' vs 'plain_offset_between')
std::vector<TileCpp> lay_naive_along_curves_cpp(
    const SmoothShellCpp& shell,
    double h_off,
    const Eigen::MatrixXd& V_mesh,
    const Eigen::MatrixXi& F_mesh,
    const SignedHeatFieldCpp& field,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::string& mode
);

/// Map 2D BFF UV points + Jacobians back to 3D tiles for Deliverable 6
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

/// A tile set measured by exact 3D GJK: counts, nearest-neighbour gaps and clashes; coverage of `domain_area` (m2)
/// when given.
TileEvalStatsCpp evaluate_tile_set_cpp(
    const std::vector<TileCpp>& tiles,
    double domain_area = 0.0
);

/// The beds between layers l1-l2 and l2-l3, by exact 3D GJK.
InterLayerAuditCpp audit_inter_layer_cpp(
    const std::vector<TileCpp>& l1,
    const std::vector<TileCpp>& l2,
    const std::vector<TileCpp>& l3
);

} // namespace mada
