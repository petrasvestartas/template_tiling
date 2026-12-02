#pragma once

#include "polyhedron.hpp"
#include "stereotomy_types.hpp"

#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace stereotomy {

struct NeighborOffset {
    int id = 1;       // 1..16 (Rajabzadeh & Sassone 2017, Table 1 & Fig. 7)
    double dx = 0.0;
    double dy = 0.0;
    double rel_yaw_deg = 0.0;
};

/// Rajabzadeh & Sassone (2017) Table 1 & Fig. 7: all 16 neighbor offsets.
std::array<NeighborOffset, 16> neighbor_offset_table(double a, double b, double d);

/// Rajabzadeh & Sassone (2017) Fig. 9: projecting-plane parallel transport onto output tangent plane.
Vector project_direction_to_tangent_plane(const Vector& dir_in, const Vector& n_out);

/// Build surface-aligned brick frame via normal alignment & yaw rotation.
Xform make_surface_brick_frame(
    const SurfacePatch& patch,
    double u,
    double v,
    const Vector& dir_hint,
    double yaw_deg = 0.0,
    double z_offset = 0.0
);

/// March one Table-1 neighbor step on a Laika NURBS surface using Closest::surface_point + refinement.
std::optional<std::pair<Xform, std::pair<double, double>>> step_to_neighbor(
    const SurfacePatch& patch,
    const Xform& prev_frame,
    std::pair<double, double> prev_uv,
    double dx_local,
    double dy_local,
    double rel_yaw_deg = 0.0,
    double z_offset = 0.0
);

/// Rajabzadeh & Sassone (2017) Fig. 10 & Fig. 13: Special Bricks cut.
std::optional<BrickSolid> special_brick_cut(
    const BrickSolid& keeper,
    const BrickSolid& victim,
    double mortar
);

struct MarchingReport {
    int placed = 0;
    int special_cuts = 0;
    int culled_overlaps = 0;
    int remaining_collisions = 0;
};

/// Automated geodesic surface marching engine (Rajabzadeh & Sassone 2017) backed by Laika SpatialRTree.
class BrickPatternMarcher {
public:
    const SurfacePatch& patch;
    std::array<double, 3> dims;
    double mortar;
    int layer;
    double z_offset;
    std::array<NeighborOffset, 16> table;

    BrickPatternMarcher(
        const SurfacePatch& patch,
        const std::array<double, 3>& brick_dims = {0.24, 0.115, 0.025},
        double mortar = 0.010,
        int layer = 0,
        double z_offset = 0.0
    );

    std::vector<BrickSolid> brick_line(
        std::pair<double, double> start_uv,
        double yaw_deg = 0.0,
        int n_forward = 8,
        int n_backward = 0,
        int course_idx = 0,
        bool auto_cut = true
    ) const;

    std::pair<std::vector<BrickSolid>, MarchingReport> stretcher_bond(
        std::pair<double, double> start_uv = {0.5, 0.5},
        double yaw_deg = 0.0,
        int courses_pos = 6,
        int courses_neg = 5,
        int bricks_pos = 6,
        int bricks_neg = 5,
        bool auto_cut = true
    ) const;

    std::pair<std::vector<BrickSolid>, MarchingReport> herringbone_bond(
        std::pair<double, double> start_uv = {0.5, 0.5},
        double yaw_deg = 45.0,
        int n_rows = 8,
        int n_cols = 8,
        bool auto_cut = true
    ) const;
};

} // namespace stereotomy
