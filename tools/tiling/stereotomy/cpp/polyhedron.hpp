#pragma once

#include "stereotomy_types.hpp"

#include <optional>
#include <vector>

namespace stereotomy {

struct SATResult {
    bool hit = false;
    double penetration = 0.0;
    Vector axis{1.0, 0.0, 0.0}; // points from brick A toward brick B
};

/// Build a 3D oriented box brick from a Laika Xform frame and (u, v, w) dimensions.
BrickSolid make_box_brick(
    const Xform& frame,
    const std::array<double, 3>& dims,
    double mortar = 0.010,
    const std::string& brick_type = "A",
    int layer = 0,
    int course_idx = 0,
    int brick_idx = 0,
    const Vector& surface_normal = Vector(0.0, 0.0, 1.0),
    bool z_centered = false
);

/// Exact 3D convex polyhedron clipping against half-space (p - origin) . outward_normal <= 0.
std::optional<BrickSolid> clip_brick_halfspace(
    const BrickSolid& brick,
    const Point& plane_origin,
    const Vector& outward_normal,
    double eps = 1e-7
);

/// Exact 3D convex solid intersection B1 ∩ B2 (PoliBrick Figs. 3-6, Eq. 11).
std::optional<BrickSolid> intersect_convex_bricks(
    const BrickSolid& b1,
    const BrickSolid& b2,
    double eps = 1e-7
);

/// Exact 3D Separating Axis Theorem penetration test between two convex bricks.
SATResult sat_penetration(
    const BrickSolid& a,
    const BrickSolid& b,
    double clearance = 0.0
);

/// Count strictly colliding brick pairs using Laika's SpatialRTree (O(n log n)).
int count_collisions_rtree(
    const std::vector<BrickSolid>& bricks,
    bool same_layer_only = true,
    double tol = 1e-4
);

} // namespace stereotomy
