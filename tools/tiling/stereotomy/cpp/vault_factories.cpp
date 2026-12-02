#include "vault_factories.hpp"

#include <cmath>
#include <stdexcept>

namespace stereotomy {

namespace {

// Ensure surface normal at (0.5, 0.5) points roughly upward (+z) unless caller requested flip
void orient_upward(SurfacePatch& patch) {
    const Vector n = patch.normal(0.5, 0.5);
    if (n[2] < 0.0) {
        patch.flip_normal = !patch.flip_normal;
    }
}

// Uniform clamped B-spline evaluation of basis N_{i,p}(t) for solving 1D cubic interpolation
std::vector<double> uniform_clamped_knots(int n_ctrl, int deg) {
    const int n_knots = n_ctrl + deg + 1;
    std::vector<double> K(static_cast<size_t>(n_knots), 0.0);
    const int n_int = n_ctrl - deg - 1;
    for (int j = 0; j < n_int; ++j) {
        K[static_cast<size_t>(deg + 1 + j)] = static_cast<double>(j + 1) / static_cast<double>(n_int + 1);
    }
    for (int j = n_ctrl; j < n_knots; ++j) K[static_cast<size_t>(j)] = 1.0;
    return K;
}

std::vector<double> bspline_basis(int n_ctrl, int deg, const std::vector<double>& K, double t) {
    t = std::clamp(t, 0.0, 1.0);
    std::vector<double> N(static_cast<size_t>(n_ctrl), 0.0);
    if (t >= 1.0 - 1e-14) {
        N[static_cast<size_t>(n_ctrl - 1)] = 1.0;
        return N;
    }
    for (int i = 0; i < n_ctrl; ++i) {
        if (K[static_cast<size_t>(i)] <= t && t < K[static_cast<size_t>(i + 1)]) {
            N[static_cast<size_t>(i)] = 1.0;
        }
    }
    for (int p = 1; p <= deg; ++p) {
        std::vector<double> next(static_cast<size_t>(n_ctrl), 0.0);
        for (int i = 0; i < n_ctrl; ++i) {
            const double d1 = K[static_cast<size_t>(i + p)] - K[static_cast<size_t>(i)];
            const double d2 = K[static_cast<size_t>(i + p + 1)] - K[static_cast<size_t>(i + 1)];
            double val = 0.0;
            if (d1 > 1e-14) val += ((t - K[static_cast<size_t>(i)]) / d1) * N[static_cast<size_t>(i)];
            if (d2 > 1e-14 && i + 1 < n_ctrl) val += ((K[static_cast<size_t>(i + p + 1)] - t) / d2) * N[static_cast<size_t>(i + 1)];
            next[static_cast<size_t>(i)] = val;
        }
        N = std::move(next);
    }
    return N;
}

// Small dense Gaussian elimination for exact B-spline interpolation matrix inversion (n <= 25)
std::vector<double> solve_linear(std::vector<std::vector<double>> A, std::vector<double> b) {
    const size_t n = b.size();
    for (size_t i = 0; i < n; ++i) {
        size_t piv = i;
        for (size_t r = i + 1; r < n; ++r) {
            if (std::abs(A[r][i]) > std::abs(A[piv][i])) piv = r;
        }
        std::swap(A[i], A[piv]);
        std::swap(b[i], b[piv]);
        const double diag = A[i][i];
        if (std::abs(diag) < 1e-14) continue;
        for (size_t c = i; c < n; ++c) A[i][c] /= diag;
        b[i] /= diag;
        for (size_t r = 0; r < n; ++r) {
            if (r == i) continue;
            const double f = A[r][i];
            for (size_t c = i; c < n; ++c) A[r][c] -= f * A[i][c];
            b[r] -= f * b[i];
        }
    }
    return b;
}

} // namespace

SurfacePatch make_nurbs_patch_from_grid(
    const std::vector<Point>& cvs_u_major,
    int nu,
    int nv,
    int degree_u,
    int degree_v,
    const std::vector<double>& weights_u_major,
    const std::vector<double>& knots_u,
    const std::vector<double>& knots_v,
    const std::vector<int>& mults_u,
    const std::vector<int>& mults_v,
    bool flip_normal,
    const std::vector<BoundaryPlane>& boundary_planes
) {
    if (static_cast<int>(cvs_u_major.size()) != nu * nv) {
        throw std::invalid_argument("cvs_u_major size must equal nu * nv");
    }
    SurfacePatch patch;
    patch.flip_normal = flip_normal;
    patch.boundary_planes = boundary_planes;

    const bool has_custom = !weights_u_major.empty() || !knots_u.empty() || !knots_v.empty();
    if (!has_custom) {
        patch.surface = NurbsSurface::create(false, false, degree_u, degree_v, nu, nv, cvs_u_major);
    } else {
        // Convert to create_from_parameters layout: pts[iv][iu]
        std::vector<std::vector<Point>> pts_vu(static_cast<size_t>(nv), std::vector<Point>(static_cast<size_t>(nu)));
        std::vector<std::vector<double>> wts_vu(static_cast<size_t>(nv), std::vector<double>(static_cast<size_t>(nu), 1.0));
        for (int iu = 0; iu < nu; ++iu) {
            for (int iv = 0; iv < nv; ++iv) {
                const size_t idx = static_cast<size_t>(iu * nv + iv);
                pts_vu[static_cast<size_t>(iv)][static_cast<size_t>(iu)] = cvs_u_major[idx];
                if (idx < weights_u_major.size()) {
                    wts_vu[static_cast<size_t>(iv)][static_cast<size_t>(iu)] = weights_u_major[idx];
                }
            }
        }
        auto default_km = [](int n_ctrl, int deg) {
            const int n_spans = std::max(1, n_ctrl - deg);
            std::vector<double> ks;
            std::vector<int> ms;
            for (int i = 0; i <= n_spans; ++i) {
                ks.push_back(static_cast<double>(i) / static_cast<double>(n_spans));
                ms.push_back((i == 0 || i == n_spans) ? (deg + 1) : 1);
            }
            return std::make_pair(ks, ms);
        };
        auto [ku, mu] = knots_u.empty() ? default_km(nu, degree_u) : std::make_pair(knots_u, mults_u);
        auto [kv, mv] = knots_v.empty() ? default_km(nv, degree_v) : std::make_pair(knots_v, mults_v);
        patch.surface = NurbsSurface::create_from_parameters(pts_vu, wts_vu, ku, kv, mu, mv, degree_u, degree_v, false, false);
    }
    patch.surface.set_domain(0, 0.0, 1.0);
    patch.surface.set_domain(1, 0.0, 1.0);
    return patch;
}

SurfacePatch fit_bicubic_laika_surface(
    const std::function<Point(double, double)>& fn,
    int nu,
    int nv,
    bool flip_normal,
    const std::vector<BoundaryPlane>& boundary_planes
) {
    const int du = std::min(3, nu - 1);
    const int dv = std::min(3, nv - 1);
    const auto Ku = uniform_clamped_knots(nu, du);
    const auto Kv = uniform_clamped_knots(nv, dv);

    std::vector<std::vector<double>> Bu(static_cast<size_t>(nu));
    for (int i = 0; i < nu; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(nu - 1);
        Bu[static_cast<size_t>(i)] = bspline_basis(nu, du, Ku, u);
    }
    std::vector<std::vector<double>> Bv(static_cast<size_t>(nv));
    for (int j = 0; j < nv; ++j) {
        const double v = static_cast<double>(j) / static_cast<double>(nv - 1);
        Bv[static_cast<size_t>(j)] = bspline_basis(nv, dv, Kv, v);
    }

    // Sample grid Q[i][j]
    std::vector<std::vector<Point>> Q(static_cast<size_t>(nu), std::vector<Point>(static_cast<size_t>(nv)));
    for (int i = 0; i < nu; ++i) {
        const double u = static_cast<double>(i) / static_cast<double>(nu - 1);
        for (int j = 0; j < nv; ++j) {
            const double v = static_cast<double>(j) / static_cast<double>(nv - 1);
            Q[static_cast<size_t>(i)][static_cast<size_t>(j)] = fn(u, v);
        }
    }

    // Solve along u for each j and coordinate k -> intermediate R[i][j]
    std::vector<std::vector<Point>> R(static_cast<size_t>(nu), std::vector<Point>(static_cast<size_t>(nv)));
    for (int j = 0; j < nv; ++j) {
        for (int k = 0; k < 3; ++k) {
            std::vector<double> rhs(static_cast<size_t>(nu));
            for (int i = 0; i < nu; ++i) rhs[static_cast<size_t>(i)] = Q[static_cast<size_t>(i)][static_cast<size_t>(j)][k];
            auto sol = solve_linear(Bu, rhs);
            for (int i = 0; i < nu; ++i) R[static_cast<size_t>(i)][static_cast<size_t>(j)][k] = sol[static_cast<size_t>(i)];
        }
    }

    // Solve along v for each i and coordinate k -> control points C[i][j]
    std::vector<Point> cvs(static_cast<size_t>(nu * nv));
    for (int i = 0; i < nu; ++i) {
        for (int k = 0; k < 3; ++k) {
            std::vector<double> rhs(static_cast<size_t>(nv));
            for (int j = 0; j < nv; ++j) rhs[static_cast<size_t>(j)] = R[static_cast<size_t>(i)][static_cast<size_t>(j)][k];
            auto sol = solve_linear(Bv, rhs);
            for (int j = 0; j < nv; ++j) cvs[static_cast<size_t>(i * nv + j)][k] = sol[static_cast<size_t>(j)];
        }
    }

    return make_nurbs_patch_from_grid(cvs, nu, nv, du, dv, {}, {}, {}, {}, {}, flip_normal, boundary_planes);
}

SurfacePatch make_barrel_vault(double span, double rise, double depth, double margin) {
    const double half = 0.5 * span;
    const double R = (half * half + rise * rise) / (2.0 * rise);
    const double theta_max = std::asin(std::clamp(half / R, -1.0, 1.0));
    const double zc = rise - R;
    const double m = std::max(0.0, margin);
    const double th_ext = std::min(0.49 * kPi, theta_max * (1.0 + m));
    const double d_ext = depth * (1.0 + m);

    auto fn = [=](double u, double v) -> Point {
        const double th = -th_ext + 2.0 * th_ext * u;
        return Point(R * std::sin(th), -0.5 * d_ext + d_ext * v, zc + R * std::cos(th));
    };

    const std::vector<BoundaryPlane> bplanes = {
        {Point(-half, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)},
        {Point(+half, 0.0, 0.0), Vector(+1.0, 0.0, 0.0)},
        {Point(0.0, -0.5 * depth, 0.0), Vector(0.0, -1.0, 0.0)},
        {Point(0.0, +0.5 * depth, 0.0), Vector(0.0, +1.0, 0.0)},
        {Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, -1.0)},
    };

    auto patch = fit_bicubic_laika_surface(fn, 13, 5, false, bplanes);
    orient_upward(patch);
    return patch;
}

std::vector<SurfacePatch> make_cross_vault_webs(double span, double rise) {
    const double half = 0.5 * span;
    const double R = (half * half + rise * rise) / (2.0 * rise);
    const double theta_max = std::asin(std::clamp(half / R, -1.0, 1.0));
    const double zc = rise - R;
    const double inv_s2 = 1.0 / std::sqrt(2.0);

    std::vector<SurfacePatch> webs;
    webs.reserve(4);

    // Web 0: South (y <= -|x|), Web 1: North (y >= |x|), Web 2: West (x <= -|y|), Web 3: East (x >= |y|)
    for (int side = 0; side < 4; ++side) {
        std::function<Point(double, double)> fn;
        std::vector<BoundaryPlane> bps;
        std::function<bool(double, double)> trim;

        const double th_ext = 1.10 * theta_max;
        const double y_pad = 0.16;
        const double g_pad = 0.15;

        if (side == 0) {
            fn = [=](double u, double v) -> Point {
                const double th = -th_ext + 2.0 * th_ext * u;
                return Point(R * std::sin(th), (-half - y_pad) + (half + 2.0 * y_pad) * v, zc + R * std::cos(th));
            };
            bps = {
                {Point(0.0, -half, 0.0), Vector(0.0, -1.0, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(+inv_s2, +inv_s2, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(-inv_s2, +inv_s2, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, -1.0)},
            };
            trim = [=](double u, double v) {
                const Point p = fn(u, v);
                return p[1] <= -std::abs(p[0]) + g_pad && p[1] >= -half - y_pad && p[2] >= -0.10;
            };
        } else if (side == 1) {
            fn = [=](double u, double v) -> Point {
                const double th = -th_ext + 2.0 * th_ext * u;
                return Point(R * std::sin(th), (half + y_pad) - (half + 2.0 * y_pad) * v, zc + R * std::cos(th));
            };
            bps = {
                {Point(0.0, +half, 0.0), Vector(0.0, +1.0, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(+inv_s2, -inv_s2, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(-inv_s2, -inv_s2, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, -1.0)},
            };
            trim = [=](double u, double v) {
                const Point p = fn(u, v);
                return p[1] >= std::abs(p[0]) - g_pad && p[1] <= half + y_pad && p[2] >= -0.10;
            };
        } else if (side == 2) {
            fn = [=](double u, double v) -> Point {
                const double th = -th_ext + 2.0 * th_ext * u;
                return Point((-half - y_pad) + (half + 2.0 * y_pad) * v, R * std::sin(th), zc + R * std::cos(th));
            };
            bps = {
                {Point(-half, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(+inv_s2, +inv_s2, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(+inv_s2, -inv_s2, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, -1.0)},
            };
            trim = [=](double u, double v) {
                const Point p = fn(u, v);
                return p[0] <= -std::abs(p[1]) + g_pad && p[0] >= -half - y_pad && p[2] >= -0.10;
            };
        } else {
            fn = [=](double u, double v) -> Point {
                const double th = -th_ext + 2.0 * th_ext * u;
                return Point((half + y_pad) - (half + 2.0 * y_pad) * v, R * std::sin(th), zc + R * std::cos(th));
            };
            bps = {
                {Point(+half, 0.0, 0.0), Vector(+1.0, 0.0, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(-inv_s2, +inv_s2, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(-inv_s2, -inv_s2, 0.0)},
                {Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, -1.0)},
            };
            trim = [=](double u, double v) {
                const Point p = fn(u, v);
                return p[0] >= std::abs(p[1]) - g_pad && p[0] <= half + y_pad && p[2] >= -0.10;
            };
        }

        auto w = fit_bicubic_laika_surface(fn, 11, 7, false, bps);
        w.trim_fn = trim;
        orient_upward(w);
        webs.push_back(std::move(w));
    }
    return webs;
}

SurfacePatch make_hemispherical_dome(double radius, double phi_min_deg, double phi_max_deg) {
    const double phi0 = deg2rad(phi_min_deg);
    const double phi1 = deg2rad(phi_max_deg);
    const double z_base = radius * std::sin(phi0);

    auto fn = [=](double u, double v) -> Point {
        const double az = 2.0 * kPi * u;
        const double phi = phi0 + (phi1 - phi0) * v;
        return Point(
            radius * std::cos(phi) * std::cos(az),
            radius * std::cos(phi) * std::sin(az),
            radius * std::sin(phi) - z_base
        );
    };

    auto patch = fit_bicubic_laika_surface(fn, 17, 9, false, {{Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, -1.0)}});
    orient_upward(patch);
    return patch;
}

SurfacePatch make_skew_arch(double span, double rise, double depth, double skew_deg) {
    const double half = 0.5 * span;
    const double R = (half * half + rise * rise) / (2.0 * rise);
    const double theta_max = std::asin(std::clamp(half / R, -1.0, 1.0));
    const double zc = rise - R;
    const double t_skew = std::tan(deg2rad(skew_deg));

    auto fn = [=](double u, double v) -> Point {
        const double th = -theta_max + 2.0 * theta_max * u;
        const double x = R * std::sin(th);
        const double y_base = -0.5 * depth + depth * v;
        const double y = y_base + x * t_skew;
        return Point(x, y, zc + R * std::cos(th));
    };

    const Vector n_front = vec_unit(Vector(-t_skew, +1.0, 0.0));
    const Vector n_back = vec_unit(Vector(+t_skew, -1.0, 0.0));
    const std::vector<BoundaryPlane> bps = {
        {Point(-half, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)},
        {Point(+half, 0.0, 0.0), Vector(+1.0, 0.0, 0.0)},
        {Point(0.0, +0.5 * depth, 0.0), n_front},
        {Point(0.0, -0.5 * depth, 0.0), n_back},
        {Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, -1.0)},
    };

    auto patch = fit_bicubic_laika_surface(fn, 11, 7, false, bps);
    orient_upward(patch);
    return patch;
}

SurfacePatch make_freeform_dome(double span_x, double span_y, double rise, double margin) {
    const double hx = 0.5 * span_x;
    const double hy = 0.5 * span_y;
    const double sc = 1.0 + std::max(0.0, margin);
    auto fn = [=](double u, double v) -> Point {
        const double s = (2.0 * u - 1.0) * sc;
        const double t = (2.0 * v - 1.0) * sc;
        const double z = rise * (1.0 - 0.52 * s * s - 0.48 * t * t + 0.14 * std::sin(kPi * std::clamp(s, -1.0, 1.0)) * std::max(0.0, 1.0 - t * t));
        return Point(hx * s, hy * t, z);
    };
    const std::vector<BoundaryPlane> bps = {
        {Point(-hx, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)},
        {Point(+hx, 0.0, 0.0), Vector(+1.0, 0.0, 0.0)},
        {Point(0.0, -hy, 0.0), Vector(0.0, -1.0, 0.0)},
        {Point(0.0, +hy, 0.0), Vector(0.0, +1.0, 0.0)},
    };
    auto patch = fit_bicubic_laika_surface(fn, (margin > 0.0) ? 15 : 11, (margin > 0.0) ? 15 : 11, false, bps);
    orient_upward(patch);
    return patch;
}

SurfacePatch make_hypar_saddle(double half_x, double half_y, double rise, double z_base, double margin) {
    const double sc = 1.0 + std::max(0.0, margin);
    auto fn = [=](double u, double v) -> Point {
        const double s = (2.0 * u - 1.0) * sc;
        const double t = (2.0 * v - 1.0) * sc;
        return Point(half_x * s, half_y * t, rise * (s * s - t * t) + z_base);
    };
    const std::vector<BoundaryPlane> bps = {
        {Point(-half_x, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)},
        {Point(+half_x, 0.0, 0.0), Vector(+1.0, 0.0, 0.0)},
        {Point(0.0, -half_y, 0.0), Vector(0.0, -1.0, 0.0)},
        {Point(0.0, +half_y, 0.0), Vector(0.0, +1.0, 0.0)},
    };
    auto patch = fit_bicubic_laika_surface(fn, (margin > 0.0) ? 13 : 9, (margin > 0.0) ? 13 : 9, false, bps);
    orient_upward(patch);
    return patch;
}

SurfacePatch make_sail_vault(double span_x, double span_y, double rise, double margin) {
    // Catenary sail / pendentive vault standing on its 4 corners (cf. SailVault / IW-Lab)
    const double hx = 0.5 * span_x;
    const double hy = 0.5 * span_y;
    const double sc = 1.0 + std::max(0.0, margin);
    const double c_k = 1.15;
    const double c_den = std::cosh(c_k) - 1.0;
    auto cat = [=](double t) { return (std::cosh(c_k) - std::cosh(c_k * t)) / c_den; };
    auto fn = [=](double u, double v) -> Point {
        const double s = (2.0 * u - 1.0) * sc;
        const double t = (2.0 * v - 1.0) * sc;
        const double z = 0.5 * rise * (cat(s) + cat(t));
        return Point(hx * s, hy * t, z);
    };
    const std::vector<BoundaryPlane> bps = {
        {Point(-hx, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)},
        {Point(+hx, 0.0, 0.0), Vector(+1.0, 0.0, 0.0)},
        {Point(0.0, -hy, 0.0), Vector(0.0, -1.0, 0.0)},
        {Point(0.0, +hy, 0.0), Vector(0.0, +1.0, 0.0)},
    };
    auto patch = fit_bicubic_laika_surface(fn, (margin > 0.0) ? 15 : 11, (margin > 0.0) ? 15 : 11, false, bps);
    orient_upward(patch);
    return patch;
}

SurfacePatch make_wave_shell(double span_x, double span_y, double amp, double rise, double margin) {
    // Mixed-curvature shell: transitions smoothly between synclastic (K > 0) and anticlastic (K < 0)
    const double hx = 0.5 * span_x;
    const double hy = 0.5 * span_y;
    const double sc = 1.0 + std::max(0.0, margin);
    auto fn = [=](double u, double v) -> Point {
        const double s = (2.0 * u - 1.0) * sc;
        const double t = (2.0 * v - 1.0) * sc;
        const double arch = rise * (1.0 - t * t);
        const double wave = amp * std::cos(kPi * s) * (1.0 - 0.35 * t * t);
        return Point(hx * s, hy * t, arch + wave + amp);
    };
    const std::vector<BoundaryPlane> bps = {
        {Point(-hx, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)},
        {Point(+hx, 0.0, 0.0), Vector(+1.0, 0.0, 0.0)},
        {Point(0.0, -hy, 0.0), Vector(0.0, -1.0, 0.0)},
        {Point(0.0, +hy, 0.0), Vector(0.0, +1.0, 0.0)},
    };
    auto patch = fit_bicubic_laika_surface(fn, (margin > 0.0) ? 17 : 13, (margin > 0.0) ? 15 : 11, false, bps);
    orient_upward(patch);
    return patch;
}

} // namespace stereotomy
