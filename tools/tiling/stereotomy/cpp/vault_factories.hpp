#pragma once

#include "stereotomy_types.hpp"

#include <functional>
#include <vector>

namespace stereotomy {

/// Construct a Laika NurbsSurface patch from a control-point grid (u slowest: cvs[iu * nv + iv]),
/// optional weights (empty = non-rational), optional distinct knots & multiplicities.
SurfacePatch make_nurbs_patch_from_grid(
    const std::vector<Point>& cvs_u_major,
    int nu,
    int nv,
    int degree_u = 3,
    int degree_v = 3,
    const std::vector<double>& weights_u_major = {},
    const std::vector<double>& knots_u = {},
    const std::vector<double>& knots_v = {},
    const std::vector<int>& mults_u = {},
    const std::vector<int>& mults_v = {},
    bool flip_normal = false,
    const std::vector<BoundaryPlane>& boundary_planes = {}
);

/// Fit a clamped bicubic Laika NurbsSurface to an analytical surface evaluator fn(u, v) on [0,1]^2.
SurfacePatch fit_bicubic_laika_surface(
    const std::function<Point(double, double)>& fn,
    int nu = 11,
    int nv = 11,
    bool flip_normal = false,
    const std::vector<BoundaryPlane>& boundary_planes = {}
);

/// Circular/segmental barrel vault (PoliBrick Novi Ligure, 45° diagonal, herringbone benchmarks).
SurfacePatch make_barrel_vault(double span = 2.555, double rise = 0.830, double depth = 2.860, double margin = 0.0);

/// Four trimmed intersecting barrel webs forming a cross/groin vault with exact 45° mitre planes.
std::vector<SurfacePatch> make_cross_vault_webs(double span = 3.6, double rise = 1.4);

/// Hemispherical / spherical-cap dome (Arsalan Jadheb Tomb, PoliBrick Figs. 25-26).
SurfacePatch make_hemispherical_dome(
    double radius = 2.4,
    double phi_min_deg = 12.0,
    double phi_max_deg = 78.0
);

/// Helicoidal skew arch barrel (PoliBrick Fig. 27).
SurfacePatch make_skew_arch(
    double span = 3.2,
    double rise = 1.15,
    double depth = 2.6,
    double skew_deg = 32.0
);

/// Free-form doubly-curved shell (Rajabzadeh & Sassone 2017 Catalan workshop dome).
SurfacePatch make_freeform_dome(double span_x = 3.2, double span_y = 2.8, double rise = 1.25, double margin = 0.0);

/// Hyperbolic paraboloid saddle (K < 0 negative Gaussian curvature test).
SurfacePatch make_hypar_saddle(double half_x = 1.4, double half_y = 1.4, double rise = 0.65, double z_base = 0.85, double margin = 0.0);

/// Catenary sail / pendentive vault over a rectangular plan (classic Catalan / IW-Lab topology).
SurfacePatch make_sail_vault(double span_x = 3.4, double span_y = 3.0, double rise = 1.25, double margin = 0.0);

/// Doubly-curved sinusoidal wave shell with mixed K > 0 and K < 0 regions across an inflection line.
SurfacePatch make_wave_shell(double span_x = 3.6, double span_y = 2.6, double amp = 0.45, double rise = 0.65, double margin = 0.0);

} // namespace stereotomy
