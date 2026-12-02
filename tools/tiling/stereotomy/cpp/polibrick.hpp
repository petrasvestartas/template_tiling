#pragma once

#include "polyhedron.hpp"
#include "stereotomy_types.hpp"

#include <string>
#include <unordered_map>
#include <vector>

namespace stereotomy {

/// Component 1: CrvOnSrf — Base curves on Laika NURBS surfaces (Section 2.1.1, Eqs. 5-7, Figs. 1, 9, 21, 27).
class CrvOnSrf {
public:
    /// PoliBrick Eq. (6)-(7): cubic B-spline curve along v = slope * u + intercept clipped to domain & trim.
    static std::vector<SurfaceCurve> linear_uv(
        const SurfacePatch& patch,
        double slope,
        double intercept,
        int n_samples = 120,
        int course_idx = 0
    );

    /// Parallel base courses along 'u' or 'v' with true 3D arc-length or UV spacing.
    static std::vector<SurfaceCurve> parallel_courses(
        const SurfacePatch& patch,
        char direction = 'u',
        double spacing = 0.13,
        bool arclength_spacing = true,
        double start_margin = 0.5,
        int n_samples = 140,
        bool closed = false
    );

    /// 45-degree / oblique courses (Fig. 1b) or connected concentric rhombus loops (Fig. 21c).
    static std::vector<SurfaceCurve> diagonal_courses(
        const SurfacePatch& patch,
        double angle_deg = 45.0,
        double spacing = 0.13,
        bool rhombus = false,
        int n_samples = 160
    );

    /// Helicoidal skew-arch spiral curves perpendicular to skew thrust line (Fig. 27).
    static std::vector<SurfaceCurve> helicoidal_twin_curves(
        const SurfacePatch& patch,
        double spacing = 0.13,
        double skew_deg = 32.0,
        int n_samples = 120
    );
};

/// Component 2: PattGenerator — Alphabetic shorthand grammar expander (Fig. 12, Figs. 19-20, 23, 26).
class PattGenerator {
public:
    /// Expand shorthand like "((A*2 + B)*5 + AA)*2" or "AB2 + S2 + A" -> "ABABSSA".
    static std::string expand(const std::string& expr, int repeat = 1, const std::string& plus = "");
};

/// Component 4: Solver — Arc-length segmentation, normal alignment (Eqs. 16-17), 5-DOF Laika Xform (Eqs. 18-26).
class Solver {
public:
    static std::vector<BrickSolid> solve(
        const std::vector<SurfaceCurve>& curves,
        const std::vector<std::string>& patterns,
        const std::unordered_map<std::string, BrickData>& brick_library,
        int layer = 0,
        double layer_z_offset = 0.0,
        const std::vector<double>& stagger_shifts = {},
        bool tile_to_curve_end = true,
        bool z_centered = false
    );
};

/// Component 5: Cutter — Border half-space clipping with minimum-volume sliver culling (Figs. 15-16).
class Cutter {
public:
    static std::vector<BrickSolid> cut_borders(
        const std::vector<BrickSolid>& bricks,
        const std::vector<BoundaryPlane>& boundary_planes,
        double border_inset = 0.0,
        double min_volume_ratio = 0.08
    );
};

struct CullReport {
    int initial_count = 0;
    int final_count = 0;
    int pairs_checked = 0;
    int pairs_resolved = 0;
    int remaining_collisions = 0;
    int iterations = 0;
};

/// Component 6: CullIntersection — Laika SpatialRTree O(log n) collision detection & exact cutting (Figs. 2-7, Eqs. 8-15).
class CullIntersection {
public:
    /// Resolve overlaps using mode="bisect" (Fig. 2a, Figs. 3-7, Eq. 11) or mode="priority" (Fig. 2b-e).
    static std::pair<std::vector<BrickSolid>, CullReport> resolve(
        const std::vector<BrickSolid>& bricks,
        const std::string& mode = "bisect",
        double mortar_clearance = -1.0, // < 0 means average of brick mortars
        bool same_layer_only = true,
        double min_volume_ratio = 0.10,
        int max_iters = 4
    );

    /// Compute the exact PoliBrick Figs. 4-7 bisecting cutting plane (origin, normal_1_to_2).
    static std::pair<Point, Vector> compute_bisect_plane(
        const BrickSolid& b1,
        const BrickSolid& b2,
        const Vector& sat_axis
    );

    /// Compute the PoliBrick Fig. 2b-e clashing side-face plane of keeper facing victim.
    static std::pair<Point, Vector> compute_priority_face_plane(
        const BrickSolid& keeper,
        const BrickSolid& victim,
        const Vector& sat_axis
    );
};

} // namespace stereotomy
