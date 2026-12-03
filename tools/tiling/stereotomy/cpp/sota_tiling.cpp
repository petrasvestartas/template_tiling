#include "sota_tiling.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numeric>
#include <stdexcept>
#include <tuple>

namespace stereotomy {

namespace {

// Build a strictly planar-faced convex hexahedral block from 4 surface quad corners (p00, p10, p11, p01),
// their outward unit normals (n00, n10, n11, n01), thickness, optional mortar inset, and optional Abeille tilt.
std::optional<BrickSolid> build_planar_quad_block(
    const std::array<Point, 4>& p, // CCW on surface: 00, 10, 11, 01
    const std::array<Vector, 4>& n,
    double thickness,
    double mortar,
    double tilt_u_deg, // tilt on edges 01->00 and 10->11 (U-boundaries)
    double tilt_v_deg, // tilt on edges 00->10 and 11->01 (V-boundaries)
    bool z_centered,
    const std::string& brick_type,
    int course_idx,
    int brick_idx,
    const std::vector<BoundaryPlane>& boundary_planes
) {
    // Center & average orthonormal frame for initial bounding box
    Point pc(0.0, 0.0, 0.0);
    Vector nc(0.0, 0.0, 0.0);
    for (int k = 0; k < 4; ++k) {
        pc = Point(pc[0] + 0.25 * p[k][0], pc[1] + 0.25 * p[k][1], pc[2] + 0.25 * p[k][2]);
        nc = Vector(nc[0] + n[k][0], nc[1] + n[k][1], nc[2] + n[k][2]);
    }
    nc = vec_unit(nc);

    const Vector e_u = vec_unit(Vector(
        0.5 * ((p[1][0] - p[0][0]) + (p[2][0] - p[3][0])),
        0.5 * ((p[1][1] - p[0][1]) + (p[2][1] - p[3][1])),
        0.5 * ((p[1][2] - p[0][2]) + (p[2][2] - p[3][2]))
    ));
    const double proj_u = vec_dot(e_u, nc);
    const Vector ex = vec_unit(Vector(e_u[0] - proj_u * nc[0], e_u[1] - proj_u * nc[1], e_u[2] - proj_u * nc[2]));
    const Vector ey = vec_unit(vec_cross(nc, ex));

    double max_rad = 0.05;
    for (int k = 0; k < 4; ++k) {
        max_rad = std::max(max_rad, vec_len(p[k] - pc));
    }
    const double box_xy = 3.0 * max_rad + thickness;
    const double z_lo = z_centered ? -0.5 * thickness : 0.0;
    const double z_hi = z_centered ? +0.5 * thickness : thickness;
    const double span_u = 0.5 * (vec_len(p[1] - p[0]) + vec_len(p[2] - p[3]));
    const double span_v = 0.5 * (vec_len(p[3] - p[0]) + vec_len(p[2] - p[1]));

    const Xform frame = Xform::frame_to_world(pc, ex, ey, nc);
    std::optional<BrickSolid> solid = make_box_brick(
        frame, {box_xy, box_xy, thickness}, mortar, brick_type, 0, course_idx, brick_idx, nc, z_centered
    );
    solid->dims = {std::max(span_u - mortar, 0.01), std::max(span_v - mortar, 0.01), thickness};

    // Clip against the 4 side planes (edges: 0->1 [v0], 1->2 [u1], 2->3 [v1], 3->0 [u0])
    constexpr int edge_a[4] = {0, 1, 2, 3};
    constexpr int edge_b[4] = {1, 2, 3, 0};
    const double edge_tilt[4] = {tilt_v_deg, tilt_u_deg, tilt_v_deg, tilt_u_deg};

    for (int e = 0; e < 4; ++e) {
        const Point& pa = p[edge_a[e]];
        const Point& pb = p[edge_b[e]];
        const Point mid(0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2]));
        const Vector edge_dir = pb - pa;
        if (vec_len(edge_dir) < 1e-7) return std::nullopt;
        const Vector n_avg = vec_unit(Vector(
            n[edge_a[e]][0] + n[edge_b[e]][0],
            n[edge_a[e]][1] + n[edge_b[e]][1],
            n[edge_a[e]][2] + n[edge_b[e]][2]
        ));
        // Outward side normal for CCW quad: edge_dir x n_avg
        Vector out_n = vec_cross(edge_dir, n_avg);
        if (vec_len(out_n) < 1e-9) return std::nullopt;
        out_n = vec_unit(out_n);
        if (vec_dot(mid - pc, out_n) < 0.0) {
            out_n = Vector(-out_n[0], -out_n[1], -out_n[2]);
        }

        // Apply Abeille topological interlocking face tilt around the edge tangent
        if (std::abs(edge_tilt[e]) > 1e-6) {
            const double rad = deg2rad(edge_tilt[e]);
            const double c = std::cos(rad);
            const double s = std::sin(rad);
            out_n = vec_unit(Vector(
                c * out_n[0] + s * n_avg[0],
                c * out_n[1] + s * n_avg[1],
                c * out_n[2] + s * n_avg[2]
            ));
        }

        const double sag_extra = 0.25 * vec_len(edge_dir) * vec_len(n[edge_b[e]] - n[edge_a[e]]);
        const double hm = 0.5 * mortar + sag_extra;
        // Account for chord sagitta on curved staggered bed joints so adjacent planar faces never graze
        Point plane_pt(mid[0] - hm * out_n[0], mid[1] - hm * out_n[1], mid[2] - hm * out_n[2]);
        solid = clip_brick_halfspace(*solid, plane_pt, out_n);
        if (!solid.has_value()) return std::nullopt;
    }

    // Refine intrados & extrados caps precisely to local thickness bounds along nc
    const Point p_bot(pc[0] + z_lo * nc[0], pc[1] + z_lo * nc[1], pc[2] + z_lo * nc[2]);
    const Point p_top(pc[0] + z_hi * nc[0], pc[1] + z_hi * nc[1], pc[2] + z_hi * nc[2]);
    solid = clip_brick_halfspace(*solid, p_top, nc);
    if (!solid.has_value()) return std::nullopt;
    solid = clip_brick_halfspace(*solid, p_bot, Vector(-nc[0], -nc[1], -nc[2]));
    if (!solid.has_value()) return std::nullopt;

    // Reset clipped flag unless trimmed by explicit surface boundary planes
    solid->clipped = false;
    for (const auto& bp : boundary_planes) {
        solid = clip_brick_halfspace(*solid, bp.origin, bp.outward_normal);
        if (!solid.has_value()) return std::nullopt;
    }

    if (solid->volume() < 0.0015 * solid->nominal_volume()) {
        return std::nullopt;
    }
    return solid;
}

// Compute arclength-uniform parameter samples along u or v at the mid-isocurve
std::vector<double> arclength_params(const SurfacePatch& patch, char axis, int n_cells) {
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const int n_fine = std::max(120, n_cells * 12);
    std::vector<double> ts(static_cast<size_t>(n_fine));
    std::vector<double> ss(static_cast<size_t>(n_fine), 0.0);
    const double t0 = (axis == 'u') ? u0 : v0;
    const double t1 = (axis == 'u') ? u1 : v1;
    const double mid = (axis == 'u') ? 0.5 * (v0 + v1) : 0.5 * (u0 + u1);

    Point prev = (axis == 'u') ? patch.eval(t0, mid) : patch.eval(mid, t0);
    ts[0] = t0;
    for (int i = 1; i < n_fine; ++i) {
        const double t = t0 + (t1 - t0) * static_cast<double>(i) / static_cast<double>(n_fine - 1);
        ts[static_cast<size_t>(i)] = t;
        const Point cur = (axis == 'u') ? patch.eval(t, mid) : patch.eval(mid, t);
        ss[static_cast<size_t>(i)] = ss[static_cast<size_t>(i - 1)] + vec_len(cur - prev);
        prev = cur;
    }
    const double total = std::max(ss.back(), 1e-12);
    std::vector<double> out(static_cast<size_t>(n_cells + 1));
    out[0] = t0;
    out[static_cast<size_t>(n_cells)] = t1;
    for (int k = 1; k < n_cells; ++k) {
        const double target_s = total * static_cast<double>(k) / static_cast<double>(n_cells);
        auto it = std::upper_bound(ss.begin(), ss.end(), target_s);
        size_t idx = (it == ss.begin()) ? 0 : static_cast<size_t>(it - ss.begin() - 1);
        if (idx >= ts.size() - 1) idx = ts.size() - 2;
        const double frac = std::clamp((target_s - ss[idx]) / std::max(ss[idx + 1] - ss[idx], 1e-12), 0.0, 1.0);
        out[static_cast<size_t>(k)] = ts[idx] + frac * (ts[idx + 1] - ts[idx]);
    }
    return out;
}

double sample_param_interp(const std::vector<double>& grid, double f_idx, bool closed) {
    const int n = static_cast<int>(grid.size()) - 1;
    if (n <= 0) return grid.empty() ? 0.0 : grid[0];
    if (closed) {
        f_idx = std::fmod(std::fmod(f_idx, static_cast<double>(n)) + static_cast<double>(n), static_cast<double>(n));
    } else {
        f_idx = std::clamp(f_idx, 0.0, static_cast<double>(n));
    }
    const int i0 = std::clamp(static_cast<int>(std::floor(f_idx)), 0, n - 1);
    const double alpha = f_idx - static_cast<double>(i0);
    return grid[static_cast<size_t>(i0)] + alpha * (grid[static_cast<size_t>(i0 + 1)] - grid[static_cast<size_t>(i0)]);
}

// Project a 3D unit tangent vector v onto the (du, dv) parameter velocity using 1st fundamental form
std::pair<double, double> tangent_to_duv(const Vector& Su, const Vector& Sv, const Vector& dir) {
    const double E = vec_dot(Su, Su) + 1e-12;
    const double F = vec_dot(Su, Sv);
    const double G = vec_dot(Sv, Sv) + 1e-12;
    const double det = E * G - F * F;
    if (std::abs(det) < 1e-18) return {0.0, 0.0};
    const double b0 = vec_dot(dir, Su);
    const double b1 = vec_dot(dir, Sv);
    return {(G * b0 - F * b1) / det, (-F * b0 + E * b1) / det};
}

// Build a genuine Laika cubic B-spline SurfaceCurve from UV samples
std::optional<SurfaceCurve> make_laika_surface_curve(
    const SurfacePatch& patch,
    const std::vector<std::pair<double, double>>& uv_pts,
    int course_idx
) {
    if (uv_pts.size() < 2) return std::nullopt;
    SurfaceCurve crv;
    crv.patch = &patch;
    crv.uv = uv_pts;
    crv.course_idx = course_idx;
    crv.closed = false;
    crv.points.reserve(uv_pts.size());
    crv.arc_lengths.reserve(uv_pts.size());
    double s_acc = 0.0;
    for (size_t i = 0; i < uv_pts.size(); ++i) {
        const Point p = patch.eval(uv_pts[i].first, uv_pts[i].second);
        if (i > 0) s_acc += vec_len(p - crv.points.back());
        crv.points.push_back(p);
        crv.arc_lengths.push_back(s_acc);
    }
    if (s_acc < 1e-5) return std::nullopt;
    if (crv.points.size() >= 4) {
        const int stride = std::max(1, static_cast<int>(crv.points.size()) / 24);
        std::vector<Point> fit_pts;
        for (size_t i = 0; i < crv.points.size(); i += static_cast<size_t>(stride)) {
            fit_pts.push_back(crv.points[i]);
        }
        if (vec_len(fit_pts.back() - crv.points.back()) > 1e-6) {
            fit_pts.push_back(crv.points.back());
        }
        if (fit_pts.size() >= 4) {
            crv.nurbs_curve = NurbsCurve::create_interpolated(fit_pts);
        }
    }
    return crv;
}

} // namespace

CurvatureInfo surface_curvature_at(const SurfacePatch& patch, double u, double v) {
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const double eps_u = 1e-5 * (u1 - u0);
    const double eps_v = 1e-5 * (v1 - v0);
    const double uc = std::clamp(u, u0 + eps_u, u1 - eps_u);
    const double vc = std::clamp(v, v0 + eps_v, v1 - eps_v);

    CurvatureInfo info;
    const auto d = patch.surface.evaluate(uc, vc, 2);
    // Verified Laika jet(u, v, 2) order: [0]=S, [1]=Sv, [2]=Svv, [3]=Su, [4]=Suv, [5]=Suu
    if (d.size() < 6) {
        info.point = patch.eval(uc, vc);
        info.normal = patch.normal(uc, vc);
        return info;
    }

    info.point = Point(d[0][0], d[0][1], d[0][2]);
    const Vector& Sv = d[1];
    const Vector& Svv = d[2];
    const Vector& Su = d[3];
    const Vector& Suv = d[4];
    const Vector& Suu = d[5];

    Vector n = vec_cross(Su, Sv);
    if (vec_len(n) < 1e-12) {
        info.normal = patch.normal(uc, vc);
        return info;
    }
    n = vec_unit(n);
    if (patch.flip_normal) n = Vector(-n[0], -n[1], -n[2]);
    info.normal = n;

    const double E = vec_dot(Su, Su);
    const double F = vec_dot(Su, Sv);
    const double G = vec_dot(Sv, Sv);
    const double detI = E * G - F * F;
    if (detI < 1e-16) return info;

    const double L = vec_dot(Suu, n);
    const double M = vec_dot(Suv, n);
    const double N = vec_dot(Svv, n);

    // Weingarten shape operator W = I^{-1} II
    const double w00 = (G * L - F * M) / detI;
    const double w01 = (G * M - F * N) / detI;
    const double w10 = (-F * L + E * M) / detI;
    const double w11 = (-F * M + E * N) / detI;

    const double tr = w00 + w11;
    const double detW = w00 * w11 - w01 * w10;
    const double disc = std::sqrt(std::max(0.0, 0.25 * tr * tr - detW));

    info.mean_H = 0.5 * tr;
    info.gaussian_K = detW;
    info.k1 = info.mean_H + disc;
    info.k2 = info.mean_H - disc;

    auto eigvec_to_3d = [&](double lam) -> Vector {
        // Solve (W - lam I) [du, dv]^T = 0
        const double a00 = w00 - lam;
        const double a01 = w01;
        const double a10 = w10;
        const double a11 = w11 - lam;
        double du = 1.0, dv = 0.0;
        if (std::abs(a00) + std::abs(a01) >= std::abs(a10) + std::abs(a11)) {
            if (std::abs(a00) + std::abs(a01) > 1e-12) {
                du = -a01;
                dv = a00;
            }
        } else {
            if (std::abs(a10) + std::abs(a11) > 1e-12) {
                du = -a11;
                dv = a10;
            }
        }
        Vector v3(du * Su[0] + dv * Sv[0], du * Su[1] + dv * Sv[1], du * Su[2] + dv * Sv[2]);
        return (vec_len(v3) > 1e-12) ? vec_unit(v3) : vec_unit(Su);
    };

    if (disc < 1e-7) {
        // Umbilic / planar point: fall back to orthonormal surface frame
        Point pd;
        Vector eu, ev, nd;
        patch.frame(uc, vc, pd, eu, ev, nd);
        info.d1 = eu;
        info.d2 = ev;
    } else {
        info.d1 = eigvec_to_3d(info.k1);
        info.d2 = vec_unit(vec_cross(info.normal, info.d1));
    }

    // Asymptotic directions where K < 0: L du^2 + 2 M du dv + N dv^2 = 0
    if (info.gaussian_K < -1e-6) {
        const double d_asym = std::sqrt(std::max(0.0, M * M - L * N));
        auto root_to_3d = [&](double du, double dv) -> Vector {
            return vec_unit(Vector(du * Su[0] + dv * Sv[0], du * Su[1] + dv * Sv[1], du * Su[2] + dv * Sv[2]));
        };
        if (std::abs(L) >= std::abs(N) && std::abs(L) > 1e-12) {
            info.asym1 = root_to_3d((-M + d_asym) / L, 1.0);
            info.asym2 = root_to_3d((-M - d_asym) / L, 1.0);
            info.has_asymptotic = true;
        } else if (std::abs(N) > 1e-12) {
            info.asym1 = root_to_3d(1.0, (-M + d_asym) / N);
            info.asym2 = root_to_3d(1.0, (-M - d_asym) / N);
            info.has_asymptotic = true;
        } else if (std::abs(M) > 1e-12) {
            // Pure twist saddle (L = N = 0): asymptotic directions are Su and Sv!
            info.asym1 = vec_unit(Su);
            info.asym2 = vec_unit(Sv);
            info.has_asymptotic = true;
        }
    }

    return info;
}

// ---------------------------------------------------------------------------
// SOTA 1: Tapered Planar-Faced Cut-Stone Voussoirs (Rippmann & Block 2018)
// ---------------------------------------------------------------------------

std::pair<std::vector<BrickSolid>, CullReport> tile_voussoirs(
    const SurfacePatch& patch,
    int nu,
    int nv,
    double thickness,
    double mortar,
    double stagger,
    bool closed_u,
    bool z_centered
) {
    nu = std::max(2, nu);
    nv = std::max(2, nv);
    const auto u_grid = arclength_params(patch, 'u', nu);
    const auto v_grid = arclength_params(patch, 'v', nv);

    std::vector<BrickSolid> blocks;
    blocks.reserve(static_cast<size_t>(nu * nv));

    for (int j = 0; j < nv; ++j) {
        const double va = v_grid[static_cast<size_t>(j)];
        const double vb = v_grid[static_cast<size_t>(j + 1)];
        const double shift = (j % 2 == 1) ? std::clamp(stagger, 0.0, 0.99) : 0.0;
        const int i_start = (!closed_u && shift > 1e-6) ? -1 : 0;
        const int i_end = nu;

        for (int i = i_start; i < i_end; ++i) {
            double fa = static_cast<double>(i) + shift;
            double fb = static_cast<double>(i + 1) + shift;
            if (!closed_u) {
                fa = std::max(0.0, fa);
                fb = std::min(static_cast<double>(nu), fb);
                if (fb - fa < 0.25) continue;
            }
            const double ua = sample_param_interp(u_grid, fa, closed_u);
            double ub = sample_param_interp(u_grid, fb, closed_u);
            if (closed_u && std::abs(fb - static_cast<double>(nu)) <= 1e-9) {
                ub = u_grid.back();
            }
            const double um = (closed_u && ub < ua) ? std::fmod(0.5 * (ua + ub + (u_grid.back() - u_grid.front())), u_grid.back()) : 0.5 * (ua + ub);
            const double vm = 0.5 * (va + vb);
            if (!patch.is_inside(um, vm, 1e-3)) continue;

            std::array<Point, 4> pts = {
                patch.eval(ua, va),
                patch.eval(ub, va),
                patch.eval(ub, vb),
                patch.eval(ua, vb),
            };
            std::array<Vector, 4> nrms = {
                patch.normal(ua, va),
                patch.normal(ub, va),
                patch.normal(ub, vb),
                patch.normal(ua, vb),
            };
            const std::string bt = (j % 2 == 0) ? "A" : "B";
            // On staggered curved arches, a half-step bed chord has ~1-2 mm sagitta relative to a full-step chord;
            // adding a tiny 2 mm clearance when staggered guarantees 0 collisions without diagonal bisect cuts!
            const double eff_mortar = (stagger > 1e-6) ? std::max(mortar, 0.008) : mortar;
            // Outer voussoir side planes already align cleanly to the vault's arch edges along the surface normal
            // (passing mid-surface vertical boundary_planes would clip outward-flaring extrados corners!).
            if (auto blk = build_planar_quad_block(
                    pts, nrms, thickness, eff_mortar, 0.0, 0.0, z_centered, bt, j, i, {}
                )) {
                blocks.push_back(std::move(*blk));
            }
        }
    }

    // Final R-tree safety check; use priority face-aligned cutting (never 45-deg centroid bisection) if needed
    CullReport rep;
    rep.initial_count = static_cast<int>(blocks.size());
    rep.remaining_collisions = count_collisions_rtree(blocks, true, 1e-4);
    if (rep.remaining_collisions > 0) {
        return CullIntersection::resolve(blocks, "priority", std::max(mortar, 0.001), true, 0.10, 4);
    }
    rep.final_count = rep.initial_count;
    return {std::move(blocks), rep};
}

// ---------------------------------------------------------------------------
// SOTA 2: Curved Abeille Topological Interlocking (Abeille 1699 / Wang & Pauly 2019)
// ---------------------------------------------------------------------------

std::pair<std::vector<BrickSolid>, CullReport> tile_abeille(
    const SurfacePatch& patch,
    int nu,
    int nv,
    double thickness,
    double tilt_deg,
    double mortar,
    bool z_centered
) {
    nu = std::max(2, nu);
    nv = std::max(2, nv);
    const double tilt = std::clamp(tilt_deg, 5.0, 35.0);
    const auto u_grid = arclength_params(patch, 'u', nu);
    const auto v_grid = arclength_params(patch, 'v', nv);

    std::vector<BrickSolid> blocks;
    blocks.reserve(static_cast<size_t>(nu * nv));

    for (int j = 0; j < nv; ++j) {
        const double va = v_grid[static_cast<size_t>(j)];
        const double vb = v_grid[static_cast<size_t>(j + 1)];
        for (int i = 0; i < nu; ++i) {
            const double ua = u_grid[static_cast<size_t>(i)];
            const double ub = u_grid[static_cast<size_t>(i + 1)];
            if (!patch.is_inside(0.5 * (ua + ub), 0.5 * (va + vb), 1e-3)) continue;

            std::array<Point, 4> pts = {
                patch.eval(ua, va),
                patch.eval(ub, va),
                patch.eval(ub, vb),
                patch.eval(ua, vb),
            };
            std::array<Vector, 4> nrms = {
                patch.normal(ua, va),
                patch.normal(ub, va),
                patch.normal(ub, vb),
                patch.normal(ua, vb),
            };
            // Checkerboard parity: opposite tilted faces lock every block in BOTH +n and -n!
            const double parity = ((i + j) % 2 == 0) ? +1.0 : -1.0;
            const std::string bt = ((i + j) % 2 == 0) ? "A" : "B";
            if (auto blk = build_planar_quad_block(
                    pts, nrms, thickness, mortar, parity * tilt, -parity * tilt, z_centered, bt, j, i, patch.boundary_planes
                )) {
                blocks.push_back(std::move(*blk));
            }
        }
    }

    CullReport rep;
    rep.initial_count = static_cast<int>(blocks.size());
    rep.remaining_collisions = count_collisions_rtree(blocks, true, 1e-4);
    if (rep.remaining_collisions > 0) {
        return CullIntersection::resolve(blocks, "bisect", std::max(mortar, 0.001), true, 0.10, 4);
    }
    rep.final_count = rep.initial_count;
    return {std::move(blocks), rep};
}

// ---------------------------------------------------------------------------
// SOTA 3: Discrete Chebyshev Net Tiling (Garg et al. 2014 / Adiels & Williams 2021)
// ---------------------------------------------------------------------------

std::pair<std::vector<BrickSolid>, ChebyshevReport> tile_chebyshev(
    const SurfacePatch& patch,
    double edge_length,
    double thickness,
    double mortar,
    std::pair<double, double> start_uv,
    double yaw_deg,
    int max_steps
) {
    const double L = std::max(edge_length, 0.05);
    const int M = std::clamp(max_steps, 2, 64);
    const int S = 2 * M + 1; // indices [-M .. +M] shifted by +M

    struct Node {
        bool valid = false;
        bool extrapolated = false;
        double u = 0.5;
        double v = 0.5;
        Point p;
        Vector n;
    };
    std::vector<std::vector<Node>> grid(static_cast<size_t>(S), std::vector<Node>(static_cast<size_t>(S)));

    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();

    auto geodesic_step = [&](const Node& from, const Vector& dir_in, double step_len) -> std::optional<Node> {
        Vector d = vec_unit(dir_in);
        const Point mid_t(from.p[0] + 0.5 * step_len * d[0], from.p[1] + 0.5 * step_len * d[1], from.p[2] + 0.5 * step_len * d[2]);
        auto [um, vm, pm] = patch.closest_uv(mid_t, std::make_pair(from.u, from.v));
        if (!patch.is_inside(um, vm, 1e-4)) return std::nullopt;
        const Vector nm = patch.normal(um, vm);
        const double pd = vec_dot(d, nm);
        const Vector dm = vec_unit(Vector(d[0] - pd * nm[0], d[1] - pd * nm[1], d[2] - pd * nm[2]));
        const Point end_t(pm[0] + 0.5 * step_len * dm[0], pm[1] + 0.5 * step_len * dm[1], pm[2] + 0.5 * step_len * dm[2]);
        auto [ue, ve, pe] = patch.closest_uv(end_t, std::make_pair(um, vm));
        if (!patch.is_inside(ue, ve, 1e-4)) return std::nullopt;
        // Refine radial chord length to exact L along surface
        double u = ue, v = ve;
        for (int it = 0; it < 6; ++it) {
            const auto ev = patch.surface.evaluate(u, v, 1);
            if (ev.size() < 3) break;
            const Point pc(ev[0][0], ev[0][1], ev[0][2]);
            const Vector r = pc - from.p;
            const double dist = vec_len(r);
            if (std::abs(dist - step_len) < 1e-6) break;
            const Vector ru = vec_unit(r);
            const Point corr(from.p[0] + step_len * ru[0], from.p[1] + step_len * ru[1], from.p[2] + step_len * ru[2]);
            auto [un, vn, pn] = patch.closest_uv(corr, std::make_pair(u, v));
            (void)pn;
            u = un;
            v = vn;
        }
        const Point pf = patch.eval(u, v);
        if (std::abs(vec_len(pf - from.p) - step_len) > 0.05 * step_len) return std::nullopt;
        return Node{true, false, u, v, pf, patch.normal(u, v)};
    };

    // Compass solver: find P on surface with |P - pa| == L and |P - pb| == L, seeded by parallelogram prediction
    auto compass_solve = [&](const Node& p_prev, const Node& pa, const Node& pb) -> std::optional<Node> {
        const Point guess(pa.p[0] + pb.p[0] - p_prev.p[0], pa.p[1] + pb.p[1] - p_prev.p[1], pa.p[2] + pb.p[2] - p_prev.p[2]);
        auto [u, v, p_init] = patch.closest_uv(guess, std::make_pair(0.5 * (pa.u + pb.u), 0.5 * (pa.v + pb.v)));
        (void)p_init;
        for (int it = 0; it < 12; ++it) {
            const auto ev = patch.surface.evaluate(u, v, 1);
            if (ev.size() < 3) return std::nullopt;
            const Point pc(ev[0][0], ev[0][1], ev[0][2]);
            const Vector& Sv = ev[1];
            const Vector& Su = ev[2];
            const Vector ra = pc - pa.p;
            const Vector rb = pc - pb.p;
            const double fa = 0.5 * (vec_dot(ra, ra) - L * L);
            const double fb = 0.5 * (vec_dot(rb, rb) - L * L);
            if (std::abs(fa) < 1e-7 * L && std::abs(fb) < 1e-7 * L) break;
            const double j00 = vec_dot(ra, Su);
            const double j01 = vec_dot(ra, Sv);
            const double j10 = vec_dot(rb, Su);
            const double j11 = vec_dot(rb, Sv);
            const double det = j00 * j11 - j01 * j10;
            if (std::abs(det) < 1e-14) return std::nullopt;
            const double du = -(j11 * fa - j01 * fb) / det;
            const double dv = -(-j10 * fa + j00 * fb) / det;
            u = std::clamp(u + du, u0, u1);
            v = std::clamp(v + dv, v0, v1);
        }
        if (!patch.is_inside(u, v, 1e-4)) return std::nullopt;
        const Point pf = patch.eval(u, v);
        const double ea = std::abs(vec_len(pf - pa.p) - L);
        const double eb = std::abs(vec_len(pf - pb.p) - L);
        if (ea > 0.025 * L || eb > 0.025 * L) return std::nullopt;
        // Reject collapsed shear angle (< 18 deg)
        const Vector va = vec_unit(pa.p - pf);
        const Vector vb = vec_unit(pb.p - pf);
        if (std::abs(vec_dot(va, vb)) > 0.95) return std::nullopt;
        return Node{true, false, u, v, pf, patch.normal(u, v)};
    };

    // Seed center (M, M) and 4 orthogonal geodesic axes
    Point pc0;
    Vector eu0, ev0, n0;
    patch.frame(start_uv.first, start_uv.second, pc0, eu0, ev0, n0);
    const double rad = deg2rad(yaw_deg);
    const Vector dir_u(std::cos(rad) * eu0[0] + std::sin(rad) * ev0[0],
                       std::cos(rad) * eu0[1] + std::sin(rad) * ev0[1],
                       std::cos(rad) * eu0[2] + std::sin(rad) * ev0[2]);
    const Vector dir_v = vec_unit(vec_cross(n0, dir_u));

    grid[static_cast<size_t>(M)][static_cast<size_t>(M)] = Node{true, false, start_uv.first, start_uv.second, pc0, n0};

    // March +u, -u, +v, -v backbones
    auto march_axis = [&](int di, int dj, Vector init_dir) {
        int ci = M, cj = M;
        Vector d = init_dir;
        for (int k = 1; k <= M; ++k) {
            const Node& prev = grid[static_cast<size_t>(ci)][static_cast<size_t>(cj)];
            auto nxt = geodesic_step(prev, d, L);
            if (!nxt.has_value()) break;
            d = vec_unit(nxt->p - prev.p);
            ci += di;
            cj += dj;
            grid[static_cast<size_t>(ci)][static_cast<size_t>(cj)] = *nxt;
        }
    };
    march_axis(+1, 0, dir_u);
    march_axis(-1, 0, Vector(-dir_u[0], -dir_u[1], -dir_u[2]));
    march_axis(0, +1, dir_v);
    march_axis(0, -1, Vector(-dir_v[0], -dir_v[1], -dir_v[2]));

    // Propagate all 4 quadrants using exact compass solver
    const int sgn[2] = {+1, -1};
    for (int su : sgn) {
        for (int sv : sgn) {
            for (int iu = 1; iu <= M; ++iu) {
                for (int iv = 1; iv <= M; ++iv) {
                    const int i = M + su * iu;
                    const int j = M + sv * iv;
                    const Node& p_diag = grid[static_cast<size_t>(i - su)][static_cast<size_t>(j - sv)];
                    const Node& p_a = grid[static_cast<size_t>(i - su)][static_cast<size_t>(j)];
                    const Node& p_b = grid[static_cast<size_t>(i)][static_cast<size_t>(j - sv)];
                    if (!p_diag.valid || !p_a.valid || !p_b.valid) continue;
                    if (auto solved = compass_solve(p_diag, p_a, p_b)) {
                        grid[static_cast<size_t>(i)][static_cast<size_t>(j)] = *solved;
                    }
                }
            }
        }
    }

    // Add 2 rings of tangent-extrapolated border overshoot nodes so boundary_planes clip flush right into corners!
    if (!patch.boundary_planes.empty()) {
        for (int pass = 0; pass < 2; ++pass) {
        std::vector<std::tuple<int, int, Node>> extra;
        for (int i = 0; i < S; ++i) {
            for (int j = 0; j < S; ++j) {
                if (grid[static_cast<size_t>(i)][static_cast<size_t>(j)].valid) continue;
                Point acc(0.0, 0.0, 0.0);
                Vector n_acc(0.0, 0.0, 0.0);
                int cnt = 0;
                // Linear extrapolate along U or V if two consecutive valid nodes exist
                const int d2[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                for (auto& d : d2) {
                    const int i1 = i + d[0], j1 = j + d[1];
                    const int i2 = i + 2 * d[0], j2 = j + 2 * d[1];
                    if (i1 >= 0 && i1 < S && j1 >= 0 && j1 < S && i2 >= 0 && i2 < S && j2 >= 0 && j2 < S &&
                        grid[static_cast<size_t>(i1)][static_cast<size_t>(j1)].valid &&
                        grid[static_cast<size_t>(i2)][static_cast<size_t>(j2)].valid) {
                        const auto& n1 = grid[static_cast<size_t>(i1)][static_cast<size_t>(j1)];
                        const auto& n2 = grid[static_cast<size_t>(i2)][static_cast<size_t>(j2)];
                        acc = Point(acc[0] + 2.0 * n1.p[0] - n2.p[0],
                                    acc[1] + 2.0 * n1.p[1] - n2.p[1],
                                    acc[2] + 2.0 * n1.p[2] - n2.p[2]);
                        n_acc = Vector(n_acc[0] + n1.n[0], n_acc[1] + n1.n[1], n_acc[2] + n1.n[2]);
                        ++cnt;
                    }
                }
                if (cnt == 0) {
                    // Parallelogram corner extrapolation
                    for (int su : sgn) {
                        for (int sv : sgn) {
                            const int ia = i + su, ja = j;
                            const int ib = i, jb = j + sv;
                            const int id = i + su, jd = j + sv;
                            if (ia >= 0 && ia < S && jb >= 0 && jb < S &&
                                grid[static_cast<size_t>(ia)][static_cast<size_t>(ja)].valid &&
                                grid[static_cast<size_t>(ib)][static_cast<size_t>(jb)].valid &&
                                grid[static_cast<size_t>(id)][static_cast<size_t>(jd)].valid) {
                                const auto& na = grid[static_cast<size_t>(ia)][static_cast<size_t>(ja)];
                                const auto& nb = grid[static_cast<size_t>(ib)][static_cast<size_t>(jb)];
                                const auto& nd = grid[static_cast<size_t>(id)][static_cast<size_t>(jd)];
                                acc = Point(acc[0] + na.p[0] + nb.p[0] - nd.p[0],
                                            acc[1] + na.p[1] + nb.p[1] - nd.p[1],
                                            acc[2] + na.p[2] + nb.p[2] - nd.p[2]);
                                n_acc = Vector(n_acc[0] + nd.n[0], n_acc[1] + nd.n[1], n_acc[2] + nd.n[2]);
                                ++cnt;
                            }
                        }
                    }
                }
                if (cnt > 0) {
                    const double inv = 1.0 / static_cast<double>(cnt);
                    const Point p_ext(acc[0] * inv, acc[1] * inv, acc[2] * inv);
                    extra.emplace_back(i, j, Node{true, true, 0.5, 0.5, p_ext, vec_unit(n_acc)});
                }
            }
        }
        for (const auto& [ei, ej, en] : extra) {
            grid[static_cast<size_t>(ei)][static_cast<size_t>(ej)] = en;
        }
        }
    }

    std::vector<BrickSolid> tiles;
    ChebyshevReport rep;
    for (int i = 0; i + 1 < S; ++i) {
        for (int j = 0; j + 1 < S; ++j) {
            const Node& n00 = grid[static_cast<size_t>(i)][static_cast<size_t>(j)];
            const Node& n10 = grid[static_cast<size_t>(i + 1)][static_cast<size_t>(j)];
            const Node& n11 = grid[static_cast<size_t>(i + 1)][static_cast<size_t>(j + 1)];
            const Node& n01 = grid[static_cast<size_t>(i)][static_cast<size_t>(j + 1)];
            if (!n00.valid || !n10.valid || !n11.valid || !n01.valid) continue;

            // Measure edge accuracy & shear on interior net cells (exact compass nodes)
            const bool is_interior = (!n00.extrapolated && !n10.extrapolated && !n11.extrapolated && !n01.extrapolated);
            if (is_interior) {
                const double lens[4] = {
                    vec_len(n10.p - n00.p), vec_len(n11.p - n10.p),
                    vec_len(n01.p - n11.p), vec_len(n00.p - n01.p),
                };
                for (double len : lens) {
                    rep.max_edge_error_mm = std::max(rep.max_edge_error_mm, std::abs(len - L) * 1000.0);
                }
                const double cos_g = std::clamp(vec_dot(vec_unit(n10.p - n00.p), vec_unit(n01.p - n00.p)), -1.0, 1.0);
                const double shear_deg = rad2deg(std::acos(cos_g));
                rep.min_shear_deg = std::min(rep.min_shear_deg, shear_deg);
                rep.max_shear_deg = std::max(rep.max_shear_deg, shear_deg);
            }

            std::array<Point, 4> pts = {n00.p, n10.p, n11.p, n01.p};
            std::array<Vector, 4> nrms = {n00.n, n10.n, n11.n, n01.n};
            const std::string bt = ((i + j) % 2 == 0) ? "A" : "B";
            if (auto blk = build_planar_quad_block(
                    pts, nrms, thickness, mortar, 0.0, 0.0, true, bt, j - M, i - M, patch.boundary_planes
                )) {
                tiles.push_back(std::move(*blk));
            }
        }
    }

    if (count_collisions_rtree(tiles, true, 1e-4) > 0) {
        auto [clean, crep] = CullIntersection::resolve(tiles, "bisect", mortar, true, 0.12, 3);
        tiles = std::move(clean);
        rep.remaining_collisions = crep.remaining_collisions;
    } else {
        rep.remaining_collisions = 0;
    }
    rep.cells = static_cast<int>(tiles.size());
    return {std::move(tiles), rep};
}

// ---------------------------------------------------------------------------
// SOTA 4: Curved Hexagonal / Lloyd-Relaxed Voronoi Masonry (Panozzo & Block 2013)
// ---------------------------------------------------------------------------

std::pair<std::vector<BrickSolid>, CullReport> tile_hexagonal(
    const SurfacePatch& patch,
    double cell_radius,
    double thickness,
    double mortar,
    int lloyd_iters
) {
    const double R = std::max(cell_radius, 0.04);
    const double dx_hex = std::sqrt(3.0) * R;
    const double dy_hex = 1.5 * R;

    // Measure approximate physical dimensions of the surface
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    auto arc_u = arclength_params(patch, 'u', 40);
    auto arc_v = arclength_params(patch, 'v', 40);
    double len_u = 0.0, len_v = 0.0;
    const double vm = 0.5 * (v0 + v1);
    const double um = 0.5 * (u0 + u1);
    for (size_t i = 0; i + 1 < arc_u.size(); ++i) len_u += vec_len(patch.eval(arc_u[i + 1], vm) - patch.eval(arc_u[i], vm));
    for (size_t j = 0; j + 1 < arc_v.size(); ++j) len_v += vec_len(patch.eval(um, arc_v[j + 1]) - patch.eval(um, arc_v[j]));

    const int nu_hex = std::max(3, static_cast<int>(std::round(len_u / dx_hex)));
    const int nv_hex = std::max(3, static_cast<int>(std::round(len_v / dy_hex)));
    const auto u_grid = arclength_params(patch, 'u', nu_hex);
    const auto v_grid = arclength_params(patch, 'v', nv_hex);

    struct Site {
        double u;
        double v;
        Point p;
        Vector n;
        int row;
        int col;
    };
    std::vector<Site> sites;
    for (int j = 0; j < nv_hex; ++j) {
        const double fv = static_cast<double>(j) + 0.5;
        const double v = sample_param_interp(v_grid, fv, false);
        const double shift = (j % 2 == 1) ? 0.5 : 0.0;
        for (int i = 0; i < nu_hex; ++i) {
            const double fu = static_cast<double>(i) + 0.5 + shift;
            if (fu >= static_cast<double>(nu_hex) - 0.05) continue;
            const double u = sample_param_interp(u_grid, fu, false);
            if (!patch.is_inside(u, v, 1e-3)) continue;
            sites.push_back({u, v, patch.eval(u, v), patch.normal(u, v), j, i});
        }
    }

    // Lloyd-like surface-constrained relaxation to equalize cell spacing on curved domes/saddles
    for (int it = 0; it < std::max(0, lloyd_iters); ++it) {
        SpatialRTree<int, double, 3> rt;
        for (size_t i = 0; i < sites.size(); ++i) {
            const Point& p = sites[i].p;
            double lo[3] = {p[0] - 1e-4, p[1] - 1e-4, p[2] - 1e-4};
            double hi[3] = {p[0] + 1e-4, p[1] + 1e-4, p[2] + 1e-4};
            rt.insert(lo, hi, static_cast<int>(i));
        }
        std::vector<Point> next_p(sites.size());
        const double search_r = 2.4 * R;
        for (size_t i = 0; i < sites.size(); ++i) {
            const Point& pi = sites[i].p;
            double qlo[3] = {pi[0] - search_r, pi[1] - search_r, pi[2] - search_r};
            double qhi[3] = {pi[0] + search_r, pi[1] + search_r, pi[2] + search_r};
            Vector disp(0.0, 0.0, 0.0);
            int cnt = 0;
            rt.search(qlo, qhi, [&](const int& j) -> bool {
                if (j == static_cast<int>(i)) return true;
                const Vector d = pi - sites[static_cast<size_t>(j)].p;
                const double dist = vec_len(d);
                if (dist > 1e-6 && dist < 1.95 * R) {
                    const double push = (dx_hex - dist) / dist;
                    disp = Vector(disp[0] + push * d[0], disp[1] + push * d[1], disp[2] + push * d[2]);
                    ++cnt;
                }
                return true;
            });
            if (cnt > 0) {
                const double step = 0.25 / static_cast<double>(cnt);
                next_p[i] = Point(pi[0] + step * disp[0], pi[1] + step * disp[1], pi[2] + step * disp[2]);
            } else {
                next_p[i] = pi;
            }
        }
        for (size_t i = 0; i < sites.size(); ++i) {
            auto [un, vn, pn] = patch.closest_uv(next_p[i], std::make_pair(sites[i].u, sites[i].v));
            if (patch.is_inside(un, vn, 1e-3)) {
                sites[i].u = un;
                sites[i].v = vn;
                sites[i].p = pn;
                sites[i].n = patch.normal(un, vn);
            }
        }
    }

    // Build R-tree of final sites and construct each convex polygonal Voronoi masonry block
    SpatialRTree<int, double, 3> site_rtree;
    for (size_t i = 0; i < sites.size(); ++i) {
        const Point& p = sites[i].p;
        double lo[3] = {p[0] - 1e-4, p[1] - 1e-4, p[2] - 1e-4};
        double hi[3] = {p[0] + 1e-4, p[1] + 1e-4, p[2] + 1e-4};
        site_rtree.insert(lo, hi, static_cast<int>(i));
    }

    std::vector<BrickSolid> blocks;
    blocks.reserve(sites.size());
    const double q_rad = 3.2 * R;

    for (size_t i = 0; i < sites.size(); ++i) {
        const auto& si = sites[i];
        Point pd;
        Vector eu, ev, nd;
        patch.frame(si.u, si.v, pd, eu, ev, nd);
        const Xform frame = Xform::frame_to_world(si.p, eu, ev, nd);
        const double init_w = 2.6 * R;
        std::optional<BrickSolid> cell = make_box_brick(
            frame, {init_w, init_w, thickness}, mortar, (si.row % 2 == 0) ? "A" : "B", 0, si.row, si.col, nd, true
        );
        cell->dims = {dx_hex, dx_hex, thickness};

        // Clip against bisector planes of nearby Voronoi neighbors (projected perpendicular to nd)
        double qlo[3] = {si.p[0] - q_rad, si.p[1] - q_rad, si.p[2] - q_rad};
        double qhi[3] = {si.p[0] + q_rad, si.p[1] + q_rad, si.p[2] + q_rad};
        std::vector<int> neighs;
        site_rtree.search(qlo, qhi, [&](const int& j) -> bool {
            if (j != static_cast<int>(i)) neighs.push_back(j);
            return true;
        });

        for (int j : neighs) {
            if (!cell.has_value()) break;
            const Point& pj = sites[static_cast<size_t>(j)].p;
            const Vector diff = pj - si.p;
            const double dlen = vec_len(diff);
            if (dlen < 1e-6) continue;
            const double proj = vec_dot(diff, nd);
            Vector n_bis(diff[0] - proj * nd[0], diff[1] - proj * nd[1], diff[2] - proj * nd[2]);
            if (vec_len(n_bis) < 1e-8) continue;
            n_bis = vec_unit(n_bis);
            const Point mid(0.5 * (si.p[0] + pj[0]), 0.5 * (si.p[1] + pj[1]), 0.5 * (si.p[2] + pj[2]));
            const double hm = 0.5 * mortar;
            const Point p_cut(mid[0] - hm * n_bis[0], mid[1] - hm * n_bis[1], mid[2] - hm * n_bis[2]);
            cell = clip_brick_halfspace(*cell, p_cut, n_bis);
        }
        if (!cell.has_value()) continue;

        // Also clip outer cells smoothly against surface domain border & explicit boundary planes
        cell->clipped = false;
        for (const auto& bp : patch.boundary_planes) {
            cell = clip_brick_halfspace(*cell, bp.origin, bp.outward_normal);
            if (!cell.has_value()) break;
        }
        if (cell.has_value() && cell->volume() > 0.08 * (2.598 * R * R * thickness)) {
            blocks.push_back(std::move(*cell));
        }
    }

    return CullIntersection::resolve(blocks, "bisect", mortar, true, 0.10, 4);
}

// ---------------------------------------------------------------------------
// SOTA 5: RK4 Principal Curvature & Asymptotic Curves (Pottmann 2008 / Schling 2018)
// ---------------------------------------------------------------------------

std::vector<SurfaceCurve> trace_curvature_curves(
    const SurfacePatch& patch,
    const std::string& family,
    double spacing,
    int n_samples
) {
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const double um = 0.5 * (u0 + u1);
    const double vm = 0.5 * (v0 + v1);

    auto field_dir = [&](double u, double v, const Vector& prev_dir) -> std::optional<Vector> {
        const auto ci = surface_curvature_at(patch, u, v);
        const bool has_prev = vec_len(prev_dir) > 0.5;
        auto pick_best = [&](const Vector& a, const Vector& b) -> Vector {
            const Vector cand[4] = {
                a, Vector(-a[0], -a[1], -a[2]),
                b, Vector(-b[0], -b[1], -b[2]),
            };
            double best = -2.0;
            Vector out = a;
            for (const auto& c : cand) {
                const double dot = vec_dot(c, prev_dir);
                if (dot > best) {
                    best = dot;
                    out = c;
                }
            }
            return out;
        };

        Vector d;
        if (family == "principal_1") {
            if (has_prev && std::abs(ci.k1 - ci.k2) < 0.05 * (std::abs(ci.k1) + std::abs(ci.k2) + 1e-3)) {
                // Near an umbilic point (k1 ≈ k2), transport smoothly without flipping branch
                const double p = vec_dot(prev_dir, ci.normal);
                d = vec_unit(Vector(prev_dir[0] - p * ci.normal[0], prev_dir[1] - p * ci.normal[1], prev_dir[2] - p * ci.normal[2]));
            } else {
                d = ci.d1;
                if (has_prev && vec_dot(d, prev_dir) < 0.0) d = Vector(-d[0], -d[1], -d[2]);
            }
        } else if (family == "principal_2") {
            if (has_prev && std::abs(ci.k1 - ci.k2) < 0.05 * (std::abs(ci.k1) + std::abs(ci.k2) + 1e-3)) {
                const double p = vec_dot(prev_dir, ci.normal);
                d = vec_unit(Vector(prev_dir[0] - p * ci.normal[0], prev_dir[1] - p * ci.normal[1], prev_dir[2] - p * ci.normal[2]));
            } else {
                d = ci.d2;
                if (has_prev && vec_dot(d, prev_dir) < 0.0) d = Vector(-d[0], -d[1], -d[2]);
            }
        } else if (family == "asymptotic_1" || family == "asymptotic_2") {
            if (!ci.has_asymptotic) return std::nullopt;
            if (has_prev) {
                // Continuous branch tracking: prevents swapping asym1 <-> asym2 when |L| crosses |N|
                d = pick_best(ci.asym1, ci.asym2);
            } else {
                d = (family == "asymptotic_1") ? ci.asym1 : ci.asym2;
            }
        } else {
            throw std::invalid_argument("Unknown curvature curve family: " + family);
        }
        return d;
    };

    // Determine seed direction transverse to field at surface center
    const auto d0_opt = field_dir(um, vm, Vector(0.0, 0.0, 0.0));
    if (!d0_opt.has_value()) return {};
    const Vector n_center = patch.normal(um, vm);
    const Vector seed_dir = vec_unit(vec_cross(n_center, *d0_opt));

    // Step seeds outward in both +/- seed_dir at exact `spacing`, preserving orientation continuously
    std::vector<std::tuple<double, double, Vector>> seeds = {{um, vm, *d0_opt}};
    auto march_seeds = [&](Vector dir) {
        double cu = um, cv = vm;
        Point cp = patch.eval(cu, cv);
        Vector cd = dir;
        Vector prev_field = *d0_opt;
        for (int k = 0; k < 96; ++k) {
            const Point target(cp[0] + spacing * cd[0], cp[1] + spacing * cd[1], cp[2] + spacing * cd[2]);
            auto [un, vn, pn] = patch.closest_uv(target, std::make_pair(cu, cv));
            if (vec_len(pn - cp) < 0.45 * spacing || !patch.is_inside(un, vn, 1e-4)) break;
            if (un <= u0 + 1e-4 || un >= u1 - 1e-4 || vn <= v0 + 1e-4 || vn >= v1 - 1e-4) break;
            auto f_here = field_dir(un, vn, prev_field);
            if (!f_here.has_value()) break;
            const Vector n_here = patch.normal(un, vn);
            Vector next_cd = vec_unit(vec_cross(n_here, *f_here));
            if (vec_dot(next_cd, cd) < 0.0) next_cd = Vector(-next_cd[0], -next_cd[1], -next_cd[2]);
            cd = next_cd;
            prev_field = *f_here;
            cu = un;
            cv = vn;
            cp = pn;
            seeds.emplace_back(cu, cv, *f_here);
        }
    };
    march_seeds(seed_dir);
    march_seeds(Vector(-seed_dir[0], -seed_dir[1], -seed_dir[2]));

    // Trace each streamline forward & backward via RK4 in UV space
    const double ds = std::max(0.025, 0.35 * spacing);
    const int max_half = std::max(20, n_samples / 2);
    std::vector<SurfaceCurve> curves;
    int cidx = 0;

    for (const auto& [su_s, sv_s, init_d] : seeds) {
        auto integrate = [&](Vector start_d) -> std::vector<std::pair<double, double>> {
            std::vector<std::pair<double, double>> pts;
            double u = su_s, v = sv_s;
            Vector cur_d = start_d;
            for (int st = 0; st < max_half; ++st) {
                auto vel = [&](double uu, double vv, const Vector& hint) -> std::optional<std::pair<double, double>> {
                    if (uu < u0 + 1e-5 || uu > u1 - 1e-5 || vv < v0 + 1e-5 || vv > v1 - 1e-5) return std::nullopt;
                    auto fd = field_dir(uu, vv, hint);
                    if (!fd.has_value()) return std::nullopt;
                    const auto ev = patch.surface.evaluate(uu, vv, 1);
                    if (ev.size() < 3) return std::nullopt;
                    return tangent_to_duv(ev[2], ev[1], *fd);
                };
                auto k1 = vel(u, v, cur_d);
                if (!k1.has_value()) break;
                auto k2 = vel(u + 0.5 * ds * k1->first, v + 0.5 * ds * k1->second, cur_d);
                if (!k2.has_value()) break;
                auto k3 = vel(u + 0.5 * ds * k2->first, v + 0.5 * ds * k2->second, cur_d);
                if (!k3.has_value()) break;
                auto k4 = vel(u + ds * k3->first, v + ds * k3->second, cur_d);
                if (!k4.has_value()) break;

                const double un = u + (ds / 6.0) * (k1->first + 2.0 * k2->first + 2.0 * k3->first + k4->first);
                const double vn = v + (ds / 6.0) * (k1->second + 2.0 * k2->second + 2.0 * k3->second + k4->second);
                if (un < u0 || un > u1 || vn < v0 || vn > v1 || !patch.is_inside(un, vn, 1e-4)) break;
                const Point p_prev = patch.eval(u, v);
                const Point p_next = patch.eval(un, vn);
                if (vec_len(p_next - p_prev) < 1e-5) break;
                cur_d = vec_unit(p_next - p_prev);
                u = un;
                v = vn;
                pts.emplace_back(u, v);
            }
            return pts;
        };

        auto back = integrate(Vector(-init_d[0], -init_d[1], -init_d[2]));
        auto fwd = integrate(init_d);
        std::reverse(back.begin(), back.end());
        back.emplace_back(su_s, sv_s);
        back.insert(back.end(), fwd.begin(), fwd.end());
        if (back.size() >= 3) {
            if (auto crv = make_laika_surface_curve(patch, back, cidx++)) {
                curves.push_back(std::move(*crv));
            }
        }
    }
    return curves;
}

// ---------------------------------------------------------------------------
// Precision & K-Set Standardization Auditor
// ---------------------------------------------------------------------------

PrecisionAudit audit_tiling_precision(
    const SurfacePatch& patch,
    const std::vector<BrickSolid>& bricks,
    bool z_centered,
    double k_set_tol_m
) {
    PrecisionAudit a;
    a.total_bricks = static_cast<int>(bricks.size());
    if (bricks.empty()) return a;

    a.collisions = count_collisions_rtree(bricks, true, 1e-4);

    std::vector<double> gaps_mm;
    gaps_mm.reserve(bricks.size());
    std::map<std::tuple<int, int, int>, int> k_clusters;
    const double q = std::max(k_set_tol_m, 1e-4);

    for (const auto& b : bricks) {
        if (b.clipped) ++a.cut_bricks;
        a.total_volume_m3 += b.volume();

        // K-set clustering using sorted local bounding extents quantized to k_set_tol_m
        const Point c = b.centroid();
        const Vector ez = vec_unit(b.surface_normal);
        Vector ref = (std::abs(ez[0]) < 0.9) ? Vector(1.0, 0.0, 0.0) : Vector(0.0, 1.0, 0.0);
        const double pr = vec_dot(ref, ez);
        const Vector ex = vec_unit(Vector(ref[0] - pr * ez[0], ref[1] - pr * ez[1], ref[2] - pr * ez[2]));
        const Vector ey = vec_unit(vec_cross(ez, ex));

        double min_x = 1e30, max_x = -1e30, min_y = 1e30, max_y = -1e30, min_z = 1e30, max_z = -1e30;
        for (const auto& v : b.vertices) {
            const Vector r = v - c;
            const double lx = vec_dot(r, ex);
            const double ly = vec_dot(r, ey);
            const double lz = vec_dot(r, ez);
            min_x = std::min(min_x, lx); max_x = std::max(max_x, lx);
            min_y = std::min(min_y, ly); max_y = std::max(max_y, ly);
            min_z = std::min(min_z, lz); max_z = std::max(max_z, lz);
        }
        std::array<double, 3> ext = {max_x - min_x, max_y - min_y, max_z - min_z};
        std::sort(ext.begin(), ext.end());
        k_clusters[{
            static_cast<int>(std::round(ext[0] / q)),
            static_cast<int>(std::round(ext[1] / q)),
            static_cast<int>(std::round(ext[2] / q))
        }]++;

        // Bedding error: distance from brick's intrados face corners to the target surface offset
        const double expected_z = z_centered ? -0.5 * b.dims[2] : 0.0;
        double max_brick_gap = 0.0;
        for (const auto& v : b.vertices) {
            const double lz = vec_dot(v - c, ez);
            if (lz > min_z + 0.25 * (max_z - min_z)) continue; // only bottom/intrados corners
            auto [uu, vv, ps] = patch.closest_uv(v);
            (void)uu;
            (void)vv;
            const double signed_h = vec_dot(v - ps, ez);
            max_brick_gap = std::max(max_brick_gap, std::abs(signed_h - expected_z));
        }
        gaps_mm.push_back(max_brick_gap * 1000.0);
    }

    a.cut_fraction = static_cast<double>(a.cut_bricks) / static_cast<double>(a.total_bricks);
    a.unique_k_types = static_cast<int>(k_clusters.size());
    std::sort(gaps_mm.begin(), gaps_mm.end());
    a.bedding_p50_mm = gaps_mm[gaps_mm.size() / 2];
    a.bedding_p95_mm = gaps_mm[std::min(gaps_mm.size() - 1, static_cast<size_t>(0.95 * static_cast<double>(gaps_mm.size())))];
    a.bedding_max_mm = gaps_mm.back();
    return a;
}

// ---------------------------------------------------------------------------
// Support / Perimeter Border Frame Builder (SailVault / MADA / Guastavino)
// ---------------------------------------------------------------------------

std::vector<BrickSolid> build_border_frame(
    const SurfacePatch& patch,
    const std::array<double, 3>& brick_dims,
    double mortar,
    int layer,
    double z_offset,
    bool z_centered
) {
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();

    // Measure physical lengths along U and V to convert half-width inset cleanly into UV offset
    const auto u_arc = arclength_params(patch, 'u', 32);
    const auto v_arc = arclength_params(patch, 'v', 32);
    double len_u = 0.0, len_v = 0.0;
    const double um = 0.5 * (u0 + u1);
    const double vm = 0.5 * (v0 + v1);
    for (size_t i = 0; i + 1 < u_arc.size(); ++i) len_u += vec_len(patch.eval(u_arc[i + 1], vm) - patch.eval(u_arc[i], vm));
    for (size_t j = 0; j + 1 < v_arc.size(); ++j) len_v += vec_len(patch.eval(um, v_arc[j + 1]) - patch.eval(um, v_arc[j]));

    const double half_w = 0.5 * brick_dims[1];
    const double du_in = std::clamp((half_w / std::max(len_u, 1e-6)) * (u1 - u0), 0.005 * (u1 - u0), 0.15 * (u1 - u0));
    const double dv_in = std::clamp((half_w / std::max(len_v, 1e-6)) * (v1 - v0), 0.005 * (v1 - v0), 0.15 * (v1 - v0));

    // Build 4 perimeter border curves inset by half brick width so outer faces sit FLUSH on the vault edges
    struct EdgeSpec {
        bool along_u;
        double fixed_val;
        int course_id;
    };
    const EdgeSpec edges[4] = {
        {true,  v0 + dv_in, -1}, // south support edge
        {true,  v1 - dv_in, -2}, // north support edge
        {false, u0 + du_in, -3}, // west support edge
        {false, u1 - du_in, -4}, // east support edge
    };

    std::vector<BrickSolid> frame;
    const double nom_step = brick_dims[0] + mortar;

    for (const auto& es : edges) {
        const int n_samp = 120;
        std::vector<std::pair<double, double>> uv_pts;
        uv_pts.reserve(n_samp);
        for (int k = 0; k < n_samp; ++k) {
            const double f = static_cast<double>(k) / static_cast<double>(n_samp - 1);
            const double u = es.along_u ? (u0 + f * (u1 - u0)) : es.fixed_val;
            const double v = es.along_u ? es.fixed_val : (v0 + f * (v1 - v0));
            uv_pts.emplace_back(u, v);
        }
        auto crv_opt = make_laika_surface_curve(patch, uv_pts, es.course_id);
        if (!crv_opt.has_value()) continue;
        const auto& crv = *crv_opt;
        const double L = crv.total_length();
        const int n_bricks = std::max(2, static_cast<int>(std::round(L / nom_step)));
        const double step = L / static_cast<double>(n_bricks);
        const double brick_len = std::max(0.04, step - mortar);

        for (int k = 0; k < n_bricks; ++k) {
            const double s_mid = (static_cast<double>(k) + 0.5) * step;
            Point p;
            Vector tang, nrm;
            std::pair<double, double> uv;
            crv.sample_at_s(s_mid, p, tang, nrm, uv);
            const Vector ez = vec_unit(nrm);
            const Vector ey = vec_unit(vec_cross(ez, tang));
            const Vector ex = vec_unit(vec_cross(ey, ez));
            const Point org(p[0] + z_offset * ez[0], p[1] + z_offset * ez[1], p[2] + z_offset * ez[2]);
            const Xform xf = Xform::frame_to_world(org, ex, ey, ez);
            frame.push_back(make_box_brick(
                xf, {brick_len, brick_dims[1], brick_dims[2]}, mortar, "F", layer, es.course_id, k, ez, z_centered
            ));
        }
    }

    if (!patch.boundary_planes.empty()) {
        frame = Cutter::cut_borders(frame, patch.boundary_planes, 0.0, 0.08);
    }
    // Exact 45-degree mitres at the 4 corners of the support/border frame!
    auto [clean_frame, rep] = CullIntersection::resolve(frame, "bisect", mortar, true, 0.10, 4);
    (void)rep;
    return clean_frame;
}

std::pair<std::vector<BrickSolid>, CullReport> merge_with_border_frame(
    const std::vector<BrickSolid>& frame_bricks,
    const std::vector<BrickSolid>& interior_bricks,
    const SurfacePatch& patch,
    double mortar,
    double min_volume_ratio
) {
    // 1. Clip interior bricks cleanly to surface boundary planes
    std::vector<BrickSolid> interior = patch.boundary_planes.empty()
        ? interior_bricks
        : Cutter::cut_borders(interior_bricks, patch.boundary_planes, 0.0, min_volume_ratio);

    // 2. Build Laika SpatialRTree over the whole border frame bricks (keepers!)
    SpatialRTree<int, double, 3> frame_rtree;
    for (size_t i = 0; i < frame_bricks.size(); ++i) {
        auto [lo, hi] = frame_bricks[i].aabb_bounds();
        frame_rtree.insert(lo.data(), hi.data(), static_cast<int>(i));
    }

    // 3. Priority-cut every colliding interior brick cleanly against the border frame's inner faces
    std::vector<BrickSolid> trimmed_interior;
    trimmed_interior.reserve(interior.size());
    const double pad = mortar + 0.005;

    for (const auto& b : interior) {
        std::optional<BrickSolid> cur = b;
        const double nom_vol = b.nominal_volume();
        auto [lo, hi] = cur->aabb_bounds();
        double qmin[3] = {lo[0] - pad, lo[1] - pad, lo[2] - pad};
        double qmax[3] = {hi[0] + pad, hi[1] + pad, hi[2] + pad};
        std::vector<int> f_hits;
        frame_rtree.search(qmin, qmax, [&](const int& idx) -> bool {
            f_hits.push_back(idx);
            return true;
        });
        for (int fi : f_hits) {
            if (!cur.has_value()) break;
            const BrickSolid& fb = frame_bricks[static_cast<size_t>(fi)];
            const auto sat = sat_penetration(fb, *cur, 0.5 * mortar);
            if (!sat.hit || sat.penetration < 1e-4) continue;
            auto [anchor, cut_n] = CullIntersection::compute_priority_face_plane(fb, *cur, sat.axis);
            const Point p_cut(anchor[0] + mortar * cut_n[0], anchor[1] + mortar * cut_n[1], anchor[2] + mortar * cut_n[2]);
            cur = clip_brick_halfspace(*cur, p_cut, Vector(-cut_n[0], -cut_n[1], -cut_n[2]));
            if (!cur.has_value() || cur->volume() < min_volume_ratio * nom_vol) {
                cur.reset();
                break;
            }
        }
        if (cur.has_value()) {
            trimmed_interior.push_back(std::move(*cur));
        }
    }

    // 4. Resolve any remaining interior-vs-interior overlaps symmetrically (zero holes!)
    auto [clean_int, rep] = CullIntersection::resolve(trimmed_interior, "bisect", mortar, true, min_volume_ratio, 4);

    std::vector<BrickSolid> combined;
    combined.reserve(frame_bricks.size() + clean_int.size());
    combined.insert(combined.end(), frame_bricks.begin(), frame_bricks.end());
    combined.insert(combined.end(), clean_int.begin(), clean_int.end());
    rep.initial_count = static_cast<int>(frame_bricks.size() + interior_bricks.size());
    rep.final_count = static_cast<int>(combined.size());
    rep.remaining_collisions = count_collisions_rtree(combined, true, 1e-4);
    return {std::move(combined), rep};
}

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
    const std::vector<BoundaryPlane>& boundary_planes
) {
    auto blk = build_planar_quad_block(
        p, n, thickness, mortar, 0.0, 0.0, z_centered, brick_type, course_idx, brick_idx, boundary_planes
    );
    if (blk.has_value()) {
        blk->layer = layer;
    }
    return blk;
}

std::tuple<std::vector<BrickSolid>, std::vector<SurfaceCurve>, CullReport> tile_curvature_strips(
    const SurfacePatch& patch,
    const std::string& family,
    const std::array<double, 3>& brick_dims,
    double mortar,
    double spacing,
    int layer,
    double z_offset,
    bool z_centered,
    double border_inset
) {
    const double nom_w = std::max(spacing, brick_dims[1] + mortar + 0.002);
    const double nom_step = std::max(brick_dims[0] + mortar, 0.06);
    const double thick = std::max(brick_dims[2], 0.01);

    auto raw_curves = trace_curvature_curves(patch, family, nom_w, 720);
    CullReport rep;
    if (raw_curves.empty()) {
        return {{}, std::move(raw_curves), rep};
    }

    // Build constant-width surface-parallel offsets from the central master curvature streamline raw_curves[0]:
    // preserves exact asymptotic / principal trajectory at patch spine while guaranteeing 100% uniform course width
    // (eliminating umbilic convergence crushes and discard-margin global strip-halving).
    struct OffsetSample {
        Point p;
        std::pair<double, double> uv;
        Vector tan;
        Vector nrm;
    };

    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const double ds_crv = std::max(0.022, 0.25 * nom_w);

    auto enrich_samples = [&](const std::vector<std::pair<double, double>>& uv_in) -> std::vector<OffsetSample> {
        std::vector<OffsetSample> out;
        if (uv_in.size() < 3) return out;
        out.reserve(uv_in.size());
        for (const auto& [uu, vv] : uv_in) {
            out.push_back({patch.eval(uu, vv), {uu, vv}, Vector(1.0, 0.0, 0.0), patch.normal(uu, vv)});
        }
        for (size_t i = 0; i < out.size(); ++i) {
            Vector t = (i + 1 < out.size())
                ? ((i > 0) ? (out[i + 1].p - out[i - 1].p) : (out[i + 1].p - out[i].p))
                : (out[i].p - out[i - 1].p);
            const double pr = vec_dot(t, out[i].nrm);
            t = Vector(t[0] - pr * out[i].nrm[0], t[1] - pr * out[i].nrm[1], t[2] - pr * out[i].nrm[2]);
            out[i].tan = (vec_len(t) > 1e-10) ? vec_unit(t) : Vector(1.0, 0.0, 0.0);
        }
        return out;
    };

    auto extend_ends = [&](std::vector<OffsetSample>& crv) {
        if (crv.size() < 3) return;
        auto march_end = [&](OffsetSample seed, double dir_sign) -> std::vector<OffsetSample> {
            std::vector<OffsetSample> ext;
            OffsetSample cur = seed;
            for (int k = 0; k < 220; ++k) {
                const Vector d = Vector(dir_sign * cur.tan[0], dir_sign * cur.tan[1], dir_sign * cur.tan[2]);
                const Point tgt(cur.p[0] + ds_crv * d[0], cur.p[1] + ds_crv * d[1], cur.p[2] + ds_crv * d[2]);
                auto [un, vn, pn] = patch.closest_uv(tgt, cur.uv);
                if (!patch.is_inside(un, vn, 1e-4)) break;
                if (vec_len(pn - cur.p) < 0.35 * ds_crv) break;
                const bool at_dom_edge = (un <= u0 + 1e-5 || un >= u1 - 1e-5 || vn <= v0 + 1e-5 || vn >= v1 - 1e-5);
                const Vector nn = patch.normal(un, vn);
                Vector tn = pn - cur.p;
                tn = Vector(tn[0] * dir_sign, tn[1] * dir_sign, tn[2] * dir_sign);
                const double pr = vec_dot(tn, nn);
                tn = vec_unit(Vector(tn[0] - pr * nn[0], tn[1] - pr * nn[1], tn[2] - pr * nn[2]));
                cur = {pn, {un, vn}, tn, nn};
                ext.push_back(cur);
                if (at_dom_edge) break;
            }
            return ext;
        };
        auto ext_back = march_end(crv.front(), -1.0);
        auto ext_fwd = march_end(crv.back(), +1.0);
        std::reverse(ext_back.begin(), ext_back.end());
        ext_back.insert(ext_back.end(), crv.begin(), crv.end());
        ext_back.insert(ext_back.end(), ext_fwd.begin(), ext_fwd.end());
        crv = std::move(ext_back);
    };

    auto step_offset_curve = [&](const std::vector<OffsetSample>& prev, double dy_off) -> std::vector<OffsetSample> {
        std::vector<OffsetSample> raw;
        raw.reserve(prev.size());
        for (const auto& s : prev) {
            const Vector ey = vec_unit(vec_cross(s.nrm, s.tan));
            const Point tgt(s.p[0] + dy_off * ey[0], s.p[1] + dy_off * ey[1], s.p[2] + dy_off * ey[2]);
            auto [un, vn, pn] = patch.closest_uv(tgt, s.uv);
            if (!patch.is_inside(un, vn, 1e-4)) continue;
            if (vec_len(pn - s.p) < 0.35 * std::abs(dy_off)) continue;
            if (!raw.empty() && vec_len(pn - raw.back().p) < 0.25 * ds_crv) continue;
            raw.push_back({pn, {un, vn}, s.tan, patch.normal(un, vn)});
        }
        if (raw.size() < 4) return {};
        for (int it = 0; it < 3; ++it) {
            std::vector<Point> sm(raw.size());
            sm.front() = raw.front().p;
            sm.back() = raw.back().p;
            for (size_t i = 1; i + 1 < raw.size(); ++i) {
                sm[i] = Point(
                    0.25 * raw[i - 1].p[0] + 0.50 * raw[i].p[0] + 0.25 * raw[i + 1].p[0],
                    0.25 * raw[i - 1].p[1] + 0.50 * raw[i].p[1] + 0.25 * raw[i + 1].p[1],
                    0.25 * raw[i - 1].p[2] + 0.50 * raw[i].p[2] + 0.25 * raw[i + 1].p[2]
                );
            }
            for (size_t i = 1; i + 1 < raw.size(); ++i) {
                auto [un, vn, pn] = patch.closest_uv(sm[i], raw[i].uv);
                if (patch.is_inside(un, vn, 1e-4)) {
                    raw[i].p = pn;
                    raw[i].uv = {un, vn};
                    raw[i].nrm = patch.normal(un, vn);
                }
            }
        }
        for (size_t i = 0; i < raw.size(); ++i) {
            Vector t = (i + 1 < raw.size())
                ? ((i > 0) ? (raw[i + 1].p - raw[i - 1].p) : (raw[i + 1].p - raw[i].p))
                : (raw[i].p - raw[i - 1].p);
            const double pr = vec_dot(t, raw[i].nrm);
            t = Vector(t[0] - pr * raw[i].nrm[0], t[1] - pr * raw[i].nrm[1], t[2] - pr * raw[i].nrm[2]);
            raw[i].tan = (vec_len(t) > 1e-10) ? vec_unit(t) : prev.front().tan;
        }
        extend_ends(raw);
        return raw;
    };

    auto c_master = enrich_samples(raw_curves[0].uv);
    if (c_master.size() < 4) {
        return {{}, std::move(raw_curves), rep};
    }
    extend_ends(c_master);

    // Course-phase search: shift the whole course family by phase*nom_w and keep the phase that produces the
    // fewest tiny boundary closers (eliminates pairs of small triangles "kissing" at domain corners).
    auto build_for_phase = [&](double phase_w, std::vector<SurfaceCurve>& out_curves) -> std::vector<BrickSolid> {
    std::vector<OffsetSample> c_base = c_master;
    if (std::abs(phase_w) > 1e-9) {
        auto sh = step_offset_curve(c_master, phase_w * nom_w);
        if (sh.size() >= 4) c_base = std::move(sh);
    }
    std::vector<std::vector<OffsetSample>> neg_lines, pos_lines;
    {
        auto cur = step_offset_curve(c_base, -0.5 * nom_w);
        if (cur.size() >= 4) {
            neg_lines.push_back(cur);
            for (int r = 0; r < 64; ++r) {
                auto nxt = step_offset_curve(cur, -nom_w);
                if (nxt.size() < 4) break;
                neg_lines.push_back(nxt);
                cur = std::move(nxt);
            }
        }
    }
    {
        auto cur = step_offset_curve(c_base, +0.5 * nom_w);
        if (cur.size() >= 4) {
            pos_lines.push_back(cur);
            for (int r = 0; r < 64; ++r) {
                auto nxt = step_offset_curve(cur, +nom_w);
                if (nxt.size() < 4) break;
                pos_lines.push_back(nxt);
                cur = std::move(nxt);
            }
        }
    }

    std::reverse(neg_lines.begin(), neg_lines.end());
    std::vector<std::vector<Point>> lines;
    out_curves.clear();
    int cid = 0;
    auto push_line = [&](const std::vector<OffsetSample>& os) {
        std::vector<Point> pts;
        std::vector<std::pair<double, double>> uvs;
        pts.reserve(os.size());
        uvs.reserve(os.size());
        for (const auto& s : os) {
            pts.push_back(s.p);
            uvs.push_back(s.uv);
        }
        lines.push_back(std::move(pts));
        if (auto sc = make_laika_surface_curve(patch, uvs, cid++)) {
            out_curves.push_back(std::move(*sc));
        }
    };
    for (const auto& nl : neg_lines) push_line(nl);
    for (const auto& pl : pos_lines) push_line(pl);
    if (lines.size() < 2) {
        return std::vector<BrickSolid>{};
    }

    // Helper: closest point onto a polyline, flagging whether it hit an interior segment vs clamped endpoint
    struct PolyProj {
        Point p;
        double dist;
        bool clamped_end;
    };
    auto project_to_polyline = [](const std::vector<Point>& poly, const Point& q) -> PolyProj {
        double best_d2 = 1e30;
        Point best_p = poly.front();
        bool best_clamped = true;
        for (size_t i = 0; i + 1 < poly.size(); ++i) {
            const Vector ab = poly[i + 1] - poly[i];
            const double ab2 = vec_dot(ab, ab);
            const double raw_t = (ab2 > 1e-14) ? (vec_dot(q - poly[i], ab) / ab2) : 0.0;
            const double t = std::clamp(raw_t, 0.0, 1.0);
            const Point cand(poly[i][0] + t * ab[0], poly[i][1] + t * ab[1], poly[i][2] + t * ab[2]);
            const double d2 = vec_dot(q - cand, q - cand);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_p = cand;
                best_clamped = (i == 0 && raw_t < -1e-3) || (i + 2 == poly.size() && raw_t > 1.0 + 1e-3);
            }
        }
        return {best_p, std::sqrt(best_d2), best_clamped};
    };

    // Prepare shifted boundary planes for border_inset
    std::vector<BoundaryPlane> eff_planes = patch.boundary_planes;
    if (std::abs(border_inset) > 1e-9) {
        for (auto& bp : eff_planes) {
            const Vector u = vec_unit(bp.outward_normal);
            bp.origin = Point(bp.origin[0] - border_inset * u[0], bp.origin[1] - border_inset * u[1], bp.origin[2] - border_inset * u[2]);
        }
    }

    auto inside_planes = [&](const Point& p) -> bool {
        for (const auto& bp : eff_planes) {
            if (vec_dot(p - bp.origin, vec_unit(bp.outward_normal)) > 0.0) return false;
        }
        return true;
    };

    std::vector<BrickSolid> bricks;

    for (size_t j = 0; j + 1 < lines.size(); ++j) {
        const auto& ca = lines[j];
        const auto& cb = lines[j + 1];
        if (ca.size() < 3 || cb.size() < 3) continue;

        // Build paired sample table (pa, pb, pmid, s_acc) along strip j
        struct StripSample {
            Point pa;
            Point pb;
            Point pm;
            double s = 0.0;
        };
        std::vector<StripSample> samp;
        for (size_t ia = 0; ia < ca.size(); ++ia) {
            const auto& pa = ca[ia];
            const Vector tan_raw = (ia + 1 < ca.size())
                ? ((ia > 0) ? (ca[ia + 1] - ca[ia - 1]) : (ca[ia + 1] - ca[ia]))
                : (ca[ia] - ca[ia - 1]);
            const Vector tan_a = (vec_len(tan_raw) > 1e-10) ? vec_unit(tan_raw) : Vector(1.0, 0.0, 0.0);
            auto [pb, w, clamped_end] = project_to_polyline(cb, pa);
            if (clamped_end) continue;
            if (w < 0.35 * nom_w || w > 1.75 * nom_w) continue;
            if (std::abs(vec_dot(pb - pa, tan_a)) > 0.32 * nom_w) continue;
            const Point pm_raw(0.5 * (pa[0] + pb[0]), 0.5 * (pa[1] + pb[1]), 0.5 * (pa[2] + pb[2]));
            auto [um, vm, pm] = patch.closest_uv(pm_raw);
            (void)um; (void)vm;
            if (!samp.empty()) {
                const double ds = vec_len(pm - samp.back().pm);
                if (ds < 0.008) continue;
                samp.push_back({pa, pb, pm, samp.back().s + ds});
            } else {
                samp.push_back({pa, pb, pm, 0.0});
            }
        }
        if (samp.size() < 2 || samp.back().s < 0.35 * nom_step) continue;

        auto interp_strip = [&](double s_q) -> std::pair<Point, Point> {
            s_q = std::clamp(s_q, 0.0, samp.back().s);
            size_t idx = 0;
            while (idx + 2 < samp.size() && samp[idx + 1].s < s_q) ++idx;
            const double denom = std::max(samp[idx + 1].s - samp[idx].s, 1e-12);
            const double t = std::clamp((s_q - samp[idx].s) / denom, 0.0, 1.0);
            Point qa(samp[idx].pa[0] + t * (samp[idx + 1].pa[0] - samp[idx].pa[0]),
                     samp[idx].pa[1] + t * (samp[idx + 1].pa[1] - samp[idx].pa[1]),
                     samp[idx].pa[2] + t * (samp[idx + 1].pa[2] - samp[idx].pa[2]));
            Point qb(samp[idx].pb[0] + t * (samp[idx + 1].pb[0] - samp[idx].pb[0]),
                     samp[idx].pb[1] + t * (samp[idx + 1].pb[1] - samp[idx].pb[1]),
                     samp[idx].pb[2] + t * (samp[idx + 1].pb[2] - samp[idx].pb[2]));
            return {qa, qb};
        };

        // Scan strip at 4 mm resolution across BOTH intrados & extrados offsets to find exact
        // boundary entry/exit and fuse any near-border head joints into clean closer bricks (zero corner notches!).
        const double z_lo_s = z_offset + (z_centered ? -0.5 * thick : 0.0);
        const double z_hi_s = z_offset + (z_centered ? +0.5 * thick : thick);
        auto pt_inside_3d = [&](const Point& p_surf) -> std::pair<bool, bool> {
            if (eff_planes.empty()) return {true, true};
            auto [uu, vv, ps] = patch.closest_uv(p_surf);
            const Vector nn = patch.normal(uu, vv);
            const Point p_lo(ps[0] + z_lo_s * nn[0], ps[1] + z_lo_s * nn[1], ps[2] + z_lo_s * nn[2]);
            const Point p_hi(ps[0] + z_hi_s * nn[0], ps[1] + z_hi_s * nn[1], ps[2] + z_hi_s * nn[2]);
            const bool in_lo = inside_planes(p_lo);
            const bool in_hi = inside_planes(p_hi);
            return {in_lo || in_hi, in_lo && in_hi};
        };

        double s_enter = samp.back().s, s_exit = 0.0;
        double s_fin = samp.back().s, s_fout = 0.0;
        bool any_in = false;
        const int n_scan = std::max(120, static_cast<int>(std::ceil(samp.back().s / 0.004)));
        for (int is = 0; is <= n_scan; ++is) {
            const double sq = samp.back().s * static_cast<double>(is) / static_cast<double>(n_scan);
            auto [qa, qb] = interp_strip(sq);
            const Point qm(0.5 * (qa[0] + qb[0]), 0.5 * (qa[1] + qb[1]), 0.5 * (qa[2] + qb[2]));
            auto [any_a, all_a] = pt_inside_3d(qa);
            auto [any_b, all_b] = pt_inside_3d(qb);
            auto [any_m, all_m] = pt_inside_3d(qm);
            if (all_a && all_b && all_m) { s_fin = std::min(s_fin, sq); s_fout = std::max(s_fout, sq); }
            if (any_a || any_b || any_m) {
                s_enter = std::min(s_enter, sq);
                s_exit = std::max(s_exit, sq);
                any_in = true;
            }
        }
        if (!any_in && !eff_planes.empty()) continue;

        const double s_lo = eff_planes.empty() ? 0.0 : std::max(0.0, s_enter - 0.14 * nom_step);
        const double s_hi = eff_planes.empty() ? samp.back().s : std::min(samp.back().s, s_exit + 0.14 * nom_step);
        const double s_mid = 0.5 * (s_enter + s_exit);
        const double phase = (j % 2 == 1) ? 0.5 * nom_step : 0.0;

        std::vector<double> cuts;
        cuts.push_back(s_lo);
        if (eff_planes.empty()) {
            const int k_min = static_cast<int>(std::floor((s_lo - (s_mid + phase)) / nom_step)) - 1;
            const int k_max = static_cast<int>(std::ceil((s_hi - (s_mid + phase)) / nom_step)) + 1;
            for (int k = k_min; k <= k_max; ++k) {
                const double sc = std::clamp(s_mid + phase + static_cast<double>(k) * nom_step, s_lo, s_hi);
                if (sc - cuts.back() > 0.02 && s_hi - sc > 0.02) {
                    cuts.push_back(sc);
                }
            }
        } else if ((s_exit - s_enter) > 0.52 * nom_step) {
            const double guard_in = std::max(s_enter + 0.30 * nom_step, std::min(s_fin, s_exit) + 0.30 * nom_step);
            const double guard_out = std::min(s_exit - 0.30 * nom_step, std::max(s_fout, s_enter) - 0.30 * nom_step);
            std::vector<double> int_cuts;
            if (guard_out >= guard_in) {
                const int k_min = static_cast<int>(std::floor((guard_in - (s_mid + phase)) / nom_step)) - 1;
                const int k_max = static_cast<int>(std::ceil((guard_out - (s_mid + phase)) / nom_step)) + 1;
                for (int k = k_min; k <= k_max; ++k) {
                    const double sc = s_mid + phase + static_cast<double>(k) * nom_step;
                    if (sc >= guard_in && sc <= guard_out) {
                        int_cuts.push_back(sc);
                    }
                }
            }
            if (int_cuts.empty() && (s_exit - s_enter) > 1.12 * nom_step) {
                int_cuts.push_back(0.5 * (s_enter + s_exit));
            } else if (!int_cuts.empty()) {
                if (int_cuts.front() - s_enter > 1.08 * nom_step) {
                    int_cuts.insert(int_cuts.begin(), 0.5 * (s_enter + int_cuts.front()));
                }
                if (s_exit - int_cuts.back() > 1.08 * nom_step) {
                    int_cuts.push_back(0.5 * (int_cuts.back() + s_exit));
                }
            }
            for (double sc : int_cuts) {
                if (sc - cuts.back() > 0.04) cuts.push_back(sc);
            }
        }
        if (s_hi - cuts.back() > 0.02) {
            cuts.push_back(s_hi);
        } else {
            cuts.back() = s_hi;
        }
        if (cuts.size() < 2) cuts = {s_lo, s_hi};

        const std::string bt = (j % 2 == 0) ? "A" : "B";
        for (size_t k = 0; k + 1 < cuts.size(); ++k) {
            auto [p00, p01] = interp_strip(cuts[k]);
            auto [p10, p11] = interp_strip(cuts[k + 1]);
            Point q[4] = {p00, p10, p11, p01};
            Vector nrm[4];
            for (int c = 0; c < 4; ++c) {
                auto [uu, vv, ps] = patch.closest_uv(q[c]);
                nrm[c] = patch.normal(uu, vv);
                q[c] = Point(ps[0] + z_offset * nrm[c][0], ps[1] + z_offset * nrm[c][1], ps[2] + z_offset * nrm[c][2]);
            }
            // Enforce strict CCW surface winding
            if (vec_dot(vec_cross(q[1] - q[0], q[3] - q[0]), nrm[0]) < 0.0) {
                std::swap(q[1], q[3]);
                std::swap(nrm[1], nrm[3]);
            }
            if (auto blk = build_planar_quad_block(
                    {q[0], q[1], q[2], q[3]}, {nrm[0], nrm[1], nrm[2], nrm[3]},
                    thick, mortar, 0.0, 0.0, z_centered, bt, static_cast<int>(j), static_cast<int>(k), eff_planes
                )) {
                blk->layer = layer;
                if (blk->volume() >= 0.002 * brick_dims[0] * brick_dims[1] * thick) {
                    bricks.push_back(std::move(*blk));
                }
            }
        }
    }
    return bricks;
    };

    const double nom_vol = brick_dims[0] * brick_dims[1] * thick;
    auto score_bricks = [&](const std::vector<BrickSolid>& bs) -> double {
        double s = 0.0;
        for (const auto& b : bs) {
            const double fr = b.volume() / std::max(nom_vol, 1e-12);
            if (fr < 0.12) s += 3.0;        // tiny triangular chip
            else if (fr < 0.30) s += 1.0;   // small closer
        }
        return s;
    };
    std::vector<SurfaceCurve> out_curves;
    std::vector<BrickSolid> bricks;
    double best_score = 1e30;
    for (double ph : {0.0, 0.25, 0.5, -0.25}) {
        std::vector<SurfaceCurve> oc;
        auto bs = build_for_phase(ph, oc);
        if (bs.empty()) continue;
        const double sc = score_bricks(bs) - 1e-4 * static_cast<double>(bs.size());
        if (sc < best_score) {
            best_score = sc;
            bricks = std::move(bs);
            out_curves = std::move(oc);
        }
    }
    if (bricks.empty()) {
        return {{}, std::move(raw_curves), rep};
    }

    rep.initial_count = static_cast<int>(bricks.size());
    rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    if (rep.remaining_collisions > 0) {
        std::map<std::pair<int, int>, std::pair<bool, double>> orig_meta;
        for (const auto& b : bricks) {
            orig_meta[{b.course_idx, b.brick_idx}] = {b.clipped, b.volume()};
        }
        auto [resolved, r2] = CullIntersection::resolve(bricks, "priority", 0.001, true, 0.05, 4);
        for (auto& b : resolved) {
            auto it = orig_meta.find({b.course_idx, b.brick_idx});
            if (it != orig_meta.end() && !it->second.first && b.volume() >= 0.96 * it->second.second) {
                b.clipped = false;
            }
        }
        bricks = std::move(resolved);
        rep = r2;
        if (count_collisions_rtree(bricks, true, 1e-4) > 0) {
            auto [res3, r3] = CullIntersection::resolve(bricks, "priority", mortar, true, 0.05, 6);
            bricks = std::move(res3);
            rep = r3;
        }
    } else {
        rep.final_count = rep.initial_count;
    }
    return {std::move(bricks), std::move(out_curves), rep};
}

} // namespace stereotomy
