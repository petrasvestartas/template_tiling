#pragma once

#include "polibrick.hpp"
#include "polyhedron.hpp"
#include "stereotomy_types.hpp"

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace stereotomy {

/// Exact 1st & 2nd fundamental form differential geometry evaluated via Laika NurbsSurface::evaluate(u, v, 2).
struct CurvatureInfo {
    Point point;
    Vector normal{0.0, 0.0, 1.0};
    double k1 = 0.0;        // maximum principal curvature
    double k2 = 0.0;        // minimum principal curvature
    double gaussian_K = 0.0;
    double mean_H = 0.0;
    Vector d1{1.0, 0.0, 0.0}; // 3D unit tangent for k1
    Vector d2{0.0, 1.0, 0.0}; // 3D unit tangent for k2
    bool has_asymptotic = false;
    Vector asym1{1.0, 0.0, 0.0}; // asymptotic direction 1 (where K < 0)
    Vector asym2{0.0, 1.0, 0.0}; // asymptotic direction 2 (where K < 0)
};

/// Precision & rationalization audit metrics (MADA bedding error + Fu/Du K-set standardization).
struct PrecisionAudit {
    int total_bricks = 0;
    int cut_bricks = 0;
    double cut_fraction = 0.0;
    int collisions = 0;
    int unique_k_types = 0;       // K-set clusters within 2 mm bbox tolerance
    double bedding_p50_mm = 0.0;  // median intrados gap to NURBS surface (mm)
    double bedding_p95_mm = 0.0;  // 95th percentile intrados gap (mm)
    double bedding_max_mm = 0.0;  // max intrados gap (mm)
    double total_volume_m3 = 0.0;
};

struct ChebyshevReport {
    int cells = 0;
    int remaining_collisions = 0;
    double max_edge_error_mm = 0.0;
    double min_shear_deg = 90.0;
    double max_shear_deg = 90.0;
};

/// Evaluate exact principal curvatures, Gaussian curvature K, principal & asymptotic directions on Laika NURBS.
CurvatureInfo surface_curvature_at(const SurfacePatch& patch, double u, double v);

/// SOTA 1 — Tapered planar-faced cut-stone voussoir stereotomy (Rippmann & Block 2018 / Armadillo Vault).
std::pair<std::vector<BrickSolid>, CullReport> tile_voussoirs(
    const SurfacePatch& patch,
    int nu = 12,
    int nv = 14,
    double thickness = 0.12,
    double mortar = 0.002,
    double stagger = 0.5,
    bool closed_u = false,
    bool z_centered = true
);

/// SOTA 2 — Curved-surface Abeille topological interlocking assemblies (Abeille 1699 / Wang & Pauly SIGGRAPH Asia 2019).
std::pair<std::vector<BrickSolid>, CullReport> tile_abeille(
    const SurfacePatch& patch,
    int nu = 10,
    int nv = 10,
    double thickness = 0.09,
    double tilt_deg = 18.0,
    double mortar = 0.002,
    bool z_centered = true
);

/// SOTA 3 — Equal-edge-length discrete Chebyshev net tiling (Garg et al. SIGGRAPH 2014 / Adiels & Williams 2021).
std::pair<std::vector<BrickSolid>, ChebyshevReport> tile_chebyshev(
    const SurfacePatch& patch,
    double edge_length = 0.22,
    double thickness = 0.035,
    double mortar = 0.008,
    std::pair<double, double> start_uv = {0.5, 0.5},
    double yaw_deg = 45.0,
    int max_steps = 12
);

/// SOTA 4 — Curved-surface hexagonal / Lloyd-relaxed Voronoi masonry (Panozzo, Block & Sorkine-Hornung SIGGRAPH 2013).
std::pair<std::vector<BrickSolid>, CullReport> tile_hexagonal(
    const SurfacePatch& patch,
    double cell_radius = 0.14,
    double thickness = 0.045,
    double mortar = 0.008,
    int lloyd_iters = 4
);

/// SOTA 5 — RK4 principal curvature ("principal_1", "principal_2") or asymptotic ("asymptotic_1", "asymptotic_2")
/// guide curves directly from the NURBS 2nd fundamental form (Pottmann 2008 / Schling 2018).
std::vector<SurfaceCurve> trace_curvature_curves(
    const SurfacePatch& patch,
    const std::string& family = "principal_1",
    double spacing = 0.14,
    int n_samples = 120
);

/// Public helper: build a strictly planar-faced convex hexahedral block from 4 CCW surface quad corners & normals.
std::optional<BrickSolid> make_planar_quad_solid(
    const std::array<Point, 4>& p,
    const std::array<Vector, 4>& n,
    double thickness,
    double mortar,
    bool z_centered,
    const std::string& brick_type,
    int layer,
    int course_idx,
    int brick_idx,
    const std::vector<BoundaryPlane>& boundary_planes = {}
);

/// SOTA 5b — Gap-free, collision-free curvature-strip stereotomy along principal ("principal_1", "principal_2")
/// or asymptotic ("asymptotic_1", "asymptotic_2") streamlines with adaptive gore refinement & flush border fusion.
std::tuple<std::vector<BrickSolid>, std::vector<SurfaceCurve>, CullReport> tile_curvature_strips(
    const SurfacePatch& patch,
    const std::string& family,
    const std::array<double, 3>& brick_dims,
    double mortar = 0.008,
    double spacing = 0.12,
    int layer = 0,
    double z_offset = 0.0,
    bool z_centered = true,
    double border_inset = 0.0
);

/// Compute exact precision & standardization metrics for any brick assembly against its NURBS surface.
PrecisionAudit audit_tiling_precision(
    const SurfacePatch& patch,
    const std::vector<BrickSolid>& bricks,
    bool z_centered = true,
    double k_set_tol_m = 0.002
);

/// Build a clean, whole-brick support/perimeter framing ring flush along all 4 vault borders
/// (exact integer brick distribution per edge + 45-deg corner mitres, cf. SailVault / MADA / Guastavino).
std::vector<BrickSolid> build_border_frame(
    const SurfacePatch& patch,
    const std::array<double, 3>& brick_dims = {0.24, 0.115, 0.025},
    double mortar = 0.010,
    int layer = 0,
    double z_offset = 0.0,
    bool z_centered = true
);

/// Merge a priority support/border frame with an interior tiling: keeps every border brick 100% whole
/// and cleanly saw-cuts interior bricks flush against the frame's inner edge with exact mortar clearance.
std::pair<std::vector<BrickSolid>, CullReport> merge_with_border_frame(
    const std::vector<BrickSolid>& frame_bricks,
    const std::vector<BrickSolid>& interior_bricks,
    const SurfacePatch& patch,
    double mortar = 0.010,
    double min_volume_ratio = 0.08
);

} // namespace stereotomy
