#pragma once

#include "shm_bff_bridge.hpp"
#include "tiler_gjk.hpp"
#include <Eigen/Dense>
#include <string>
#include <vector>

namespace mada {

/// A triangle mesh of a NURBS surface region, in 3D and in its parameter space.
struct NurbsMeshData {
    Eigen::MatrixXd V;              // (nV, 3) in 3D at normal offset
    Eigen::MatrixXd UV;             // (nV, 2) in parameter space
    Eigen::MatrixXi F;              // (nF, 3)
    Eigen::MatrixXd outer_uv;
    std::vector<Eigen::MatrixXd> holes_uv;
};

/// General 3D rational tensor-product NURBS surface S(u, v) of arbitrary degrees (p, q)
class NurbsSurface3DCpp {
public:
    int p = 3;
    int q = 3;
    Eigen::VectorXd ku;
    Eigen::VectorXd kv;
    Eigen::MatrixXd Px;
    Eigen::MatrixXd Py;
    Eigen::MatrixXd Pz;
    Eigen::MatrixXd W;

    NurbsSurface3DCpp() = default;
    NurbsSurface3DCpp(
        int p_, int q_,
        const Eigen::VectorXd& ku_, const Eigen::VectorXd& kv_,
        const Eigen::MatrixXd& Px_, const Eigen::MatrixXd& Py_,
        const Eigen::MatrixXd& Pz_, const Eigen::MatrixXd& W_
    );

    void eval_jet_single(
        double u, double v,
        Eigen::Vector3d& S,
        Eigen::Vector3d& Su,
        Eigen::Vector3d& Sv,
        Eigen::Vector3d& N
    ) const;

    void offset_single(double u, double v, double h, Eigen::Vector3d& pt, Eigen::Vector3d& nrm) const;

    Eigen::MatrixXd eval_points(const Eigen::MatrixXd& uv) const;
    Eigen::MatrixXd eval_normals(const Eigen::MatrixXd& uv) const;
    Eigen::MatrixXd eval_offset_points(const Eigen::MatrixXd& uv, double h) const;
    Eigen::MatrixXd eval_offset_normals(const Eigen::MatrixXd& uv, double h) const;
};

/// A CGAL Delaunay mesh of the parameter polygon (outer_uv, holes_uv) at size h_uv (h_edge_uv along the outline),
/// mapped onto the surface offset by `offset` along its normal.
NurbsMeshData mesh_nurbs_uv_cgal(
    const NurbsSurface3DCpp& surf,
    const Eigen::MatrixXd& outer_uv,
    const std::vector<Eigen::MatrixXd>& holes_uv,
    double offset = 0.0,
    double h_uv = 0.03,
    double h_edge_uv = 0.02
);

/// General C++20 Catalan / Guastavino masonry tiler on arbitrary 3D rational NURBS surfaces
std::vector<TileCpp> tile_nurbs_courses_cpp(
    const NurbsSurface3DCpp& surf,
    double h_off,
    const Eigen::MatrixXd& V_mesh,
    const Eigen::MatrixXd& UV_mesh,
    const Eigen::MatrixXi& F_mesh,
    const SignedHeatFieldCpp& field,
    const std::vector<PolyWithHoles2D>& uv_domain_polys,
    const Eigen::MatrixXd& clip_planes_3d,
    double tile_L,
    double tile_W,
    double tile_T,
    double joint_nom = 0.007,
    double joint_min = 0.005,
    double course_phase = 0.0,
    bool cross_oriented = false,
    const std::vector<TileCpp>& hard_obstacles = {},
    const std::vector<TileCpp>& lower_tiles = {},
    double min_bed = 0.005,
    int layer_id = 1,
    const std::string& group_name = "catalan_nurbs"
);

/// Lay crosswise or lengthwise tiles along a 2D UV spine curve on a 3D NURBS surface (ribs, arch lips, collars)
std::vector<TileCpp> tile_nurbs_spine_rib_cpp(
    const NurbsSurface3DCpp& surf,
    double h_off,
    const Eigen::MatrixXd& uv_spine,
    const std::vector<PolyWithHoles2D>& uv_domain_polys,
    const Eigen::MatrixXd& clip_planes_3d,
    double tile_along,
    double tile_across,
    double tile_T,
    double joint_nom = 0.007,
    double joint_min = 0.005,
    double phase_shift = 0.0,
    double lateral_offset = 0.0,
    const std::vector<TileCpp>& prior_tiles = {},
    const std::vector<TileCpp>& lower_tiles = {},
    double min_bed = 0.005,
    int layer_id = 1,
    const std::string& group_name = "nurbs_rib"
);

/// Build exact 3D clipped masonry blocks (horizontal treads, vertical risers, curved-soffit spandrel bricks)
/// with exact 3D GJK collision clearance against prior same-layer blocks and lower vault layers
std::vector<TileCpp> build_clipped_masonry_blocks_cpp(
    const Eigen::MatrixXd& centers,
    const Eigen::MatrixXd& exs,
    const Eigen::MatrixXd& eys,
    const Eigen::MatrixXd& ezs,
    const Eigen::MatrixXd& dims,
    const std::vector<Eigen::MatrixXd>& block_planes,
    const std::vector<TileCpp>& prior_tiles = {},
    const std::vector<TileCpp>& lower_tiles = {},
    double joint_min = 0.005,
    double min_bed = 0.005,
    int layer_id = 3,
    const std::string& group_name = "stair_masonry"
);

/// Audit arbitrary multi-layer tile lists via exact 3D GJK
std::vector<std::pair<double, int>> audit_multi_layers_cpp(
    const std::vector<std::vector<TileCpp>>& layers
);

} // namespace mada
