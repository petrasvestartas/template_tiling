#include "polibrick.hpp"

#include <cctype>
#include <cmath>
#include <stdexcept>

namespace stereotomy {

namespace {

std::optional<SurfaceCurve> build_surface_curve(
    const SurfacePatch& patch,
    const std::vector<std::pair<double, double>>& uv_list,
    int course_idx = 0,
    bool closed = false
) {
    if (uv_list.size() < 2) return std::nullopt;
    SurfaceCurve c;
    c.patch = &patch;
    c.uv = uv_list;
    c.points.reserve(uv_list.size());
    c.arc_lengths.reserve(uv_list.size());
    double acc = 0.0;
    for (size_t i = 0; i < uv_list.size(); ++i) {
        const Point p = patch.eval(uv_list[i].first, uv_list[i].second);
        if (i > 0) acc += vec_len(p - c.points.back());
        c.points.push_back(p);
        c.arc_lengths.push_back(acc);
    }
    if (acc < 1e-6) return std::nullopt;
    c.course_idx = course_idx;
    c.closed = closed;

    // Fit genuine Laika cubic B-spline through sampled surface points (PoliBrick Eq. 6-7)
    if (c.points.size() >= 4) {
        std::vector<Point> fit_pts;
        const size_t step = std::max<size_t>(1, c.points.size() / 24);
        for (size_t i = 0; i < c.points.size(); i += step) {
            if (fit_pts.empty() || vec_len(c.points[i] - fit_pts.back()) > 1e-6) {
                fit_pts.push_back(c.points[i]);
            }
        }
        if (vec_len(c.points.back() - fit_pts.back()) > 1e-6) {
            fit_pts.push_back(c.points.back());
        }
        if (fit_pts.size() >= 4) {
            c.nurbs_curve = NurbsCurve::create_interpolated(fit_pts);
        }
    }
    return c;
}

double interp_1d(double x, const std::vector<double>& xp, const std::vector<double>& fp) {
    if (xp.empty()) return 0.0;
    if (x <= xp.front()) return fp.front();
    if (x >= xp.back()) return fp.back();
    auto it = std::upper_bound(xp.begin(), xp.end(), x);
    size_t idx = (it == xp.begin()) ? 0 : static_cast<size_t>(it - xp.begin() - 1);
    if (idx >= xp.size() - 1) idx = xp.size() - 2;
    const double t = (x - xp[idx]) / std::max(xp[idx + 1] - xp[idx], 1e-12);
    return fp[idx] + t * (fp[idx + 1] - fp[idx]);
}

double measure_centerline_length(const SurfacePatch& patch, char dir) {
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const double um = 0.5 * (u0 + u1);
    const double vm = 0.5 * (v0 + v1);
    constexpr int N = 80;
    double len = 0.0;
    Point prev = (dir == 'u') ? patch.eval(u0, vm) : patch.eval(um, v0);
    for (int i = 1; i <= N; ++i) {
        const double t = static_cast<double>(i) / static_cast<double>(N);
        const Point cur = (dir == 'u')
            ? patch.eval(u0 + t * (u1 - u0), vm)
            : patch.eval(um, v0 + t * (v1 - v0));
        len += vec_len(cur - prev);
        prev = cur;
    }
    return len;
}

std::vector<std::pair<Vector, Point>> side_faces_of(const BrickSolid& brick) {
    std::vector<Vector> normals;
    std::vector<Point> centers;
    brick.face_normals_and_centers(normals, centers);
    const Vector sn = vec_unit(brick.surface_normal);
    std::vector<std::pair<Vector, Point>> out;
    out.reserve(normals.size());
    for (size_t i = 0; i < normals.size(); ++i) {
        if (std::abs(vec_dot(normals[i], sn)) < 0.72) {
            out.emplace_back(normals[i], centers[i]);
        }
    }
    return out;
}

} // namespace

// ---------------------------------------------------------------------------
// 1. CrvOnSrf
// ---------------------------------------------------------------------------

std::vector<SurfaceCurve> CrvOnSrf::linear_uv(
    const SurfacePatch& patch,
    double slope,
    double intercept,
    int n_samples,
    int course_idx
) {
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    std::vector<std::vector<std::pair<double, double>>> segs;
    std::vector<std::pair<double, double>> cur;
    for (int i = 0; i < n_samples; ++i) {
        const double u = u0 + (u1 - u0) * (static_cast<double>(i) / std::max(1, n_samples - 1));
        const double v = slope * u + intercept;
        if (v >= v0 - 1e-6 && v <= v1 + 1e-6) {
            const double vc = std::clamp(v, v0, v1);
            if (patch.is_inside(u, vc)) {
                cur.emplace_back(u, vc);
                continue;
            }
        }
        if (cur.size() >= 2) segs.push_back(cur);
        cur.clear();
    }
    if (cur.size() >= 2) segs.push_back(cur);
    std::vector<SurfaceCurve> out;
    for (const auto& s : segs) {
        if (auto c = build_surface_curve(patch, s, course_idx, false)) out.push_back(std::move(*c));
    }
    return out;
}

std::vector<SurfaceCurve> CrvOnSrf::parallel_courses(
    const SurfacePatch& patch,
    char direction,
    double spacing,
    bool arclength_spacing,
    double start_margin,
    int n_samples,
    bool closed
) {
    if (direction != 'u' && direction != 'v') {
        throw std::invalid_argument("direction must be 'u' or 'v'");
    }
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    constexpr int M = 400;
    std::vector<double> t_dense(M), arc(M, 0.0);
    const double mid_u = 0.5 * (u0 + u1);
    const double mid_v = 0.5 * (v0 + v1);
    Point prev;
    for (int i = 0; i < M; ++i) {
        const double f = static_cast<double>(i) / static_cast<double>(M - 1);
        t_dense[i] = (direction == 'u') ? (v0 + f * (v1 - v0)) : (u0 + f * (u1 - u0));
        const Point p = (direction == 'u') ? patch.eval(mid_u, t_dense[i]) : patch.eval(t_dense[i], mid_v);
        if (i > 0) arc[i] = arc[i - 1] + vec_len(p - prev);
        prev = p;
    }
    const double total_span = arc.back();
    if (total_span < 1e-6) return {};

    std::vector<double> t_vals;
    if (arclength_spacing) {
        const double s_start = start_margin * spacing;
        const int n_courses = std::max(1, static_cast<int>(std::floor((total_span - 2.0 * s_start) / spacing)) + 1);
        t_vals.reserve(static_cast<size_t>(n_courses));
        if (n_courses == 1) {
            t_vals.push_back(interp_1d(0.5 * total_span, arc, t_dense));
        } else {
            for (int k = 0; k < n_courses; ++k) {
                const double s = s_start + (total_span - 2.0 * s_start) * (static_cast<double>(k) / static_cast<double>(n_courses - 1));
                t_vals.push_back(interp_1d(s, arc, t_dense));
            }
        }
    } else {
        const int n_courses = std::max(1, static_cast<int>(std::llround(total_span / spacing)));
        t_vals.reserve(static_cast<size_t>(n_courses));
        for (int k = 1; k <= n_courses; ++k) {
            const double f = static_cast<double>(k) / static_cast<double>(n_courses + 1);
            t_vals.push_back(t_dense.front() + f * (t_dense.back() - t_dense.front()));
        }
    }

    std::vector<SurfaceCurve> curves;
    for (int idx = 0; idx < static_cast<int>(t_vals.size()); ++idx) {
        const double tv = t_vals[static_cast<size_t>(idx)];
        std::vector<std::pair<double, double>> cur;
        for (int j = 0; j < n_samples; ++j) {
            const double f = static_cast<double>(j) / std::max(1, n_samples - 1);
            const double u = (direction == 'u') ? (u0 + f * (u1 - u0)) : tv;
            const double v = (direction == 'u') ? tv : (v0 + f * (v1 - v0));
            if (patch.is_inside(u, v, 1e-4)) {
                cur.emplace_back(u, v);
            } else {
                if (cur.size() >= 2) {
                    if (auto c = build_surface_curve(patch, cur, idx, closed)) curves.push_back(std::move(*c));
                }
                cur.clear();
            }
        }
        if (cur.size() >= 2) {
            if (auto c = build_surface_curve(patch, cur, idx, closed)) curves.push_back(std::move(*c));
        }
    }
    return curves;
}

std::vector<SurfaceCurve> CrvOnSrf::diagonal_courses(
    const SurfacePatch& patch,
    double angle_deg,
    double spacing,
    bool rhombus,
    int n_samples
) {
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const double lu = std::max(measure_centerline_length(patch, 'u'), 1e-9);
    const double lv = std::max(measure_centerline_length(patch, 'v'), 1e-9);
    std::vector<SurfaceCurve> curves;
    int idx = 0;

    if (rhombus) {
        const double cx = 0.5 * lu;
        const double cy = 0.5 * lv;
        const double max_r = cx + cy;
        const double r_step = spacing * std::sqrt(2.0);
        const int seg_n = std::max(16, n_samples / 2);
        for (double r = 0.5 * r_step; r < max_r; r += r_step) {
            const std::array<std::pair<double, double>, 4> corners = {{
                {cx + r, cy}, {cx, cy + r}, {cx - r, cy}, {cx, cy - r}
            }};
            for (int e = 0; e < 4; ++e) {
                const auto [x0, y0] = corners[static_cast<size_t>(e)];
                const auto [x1, y1] = corners[static_cast<size_t>((e + 1) % 4)];
                std::vector<std::pair<double, double>> seg;
                for (int k = 0; k < seg_n; ++k) {
                    const double t = static_cast<double>(k) / static_cast<double>(seg_n - 1);
                    const double u = u0 + (u1 - u0) * ((x0 + t * (x1 - x0)) / lu);
                    const double v = v0 + (v1 - v0) * ((y0 + t * (y1 - y0)) / lv);
                    if (u >= u0 && u <= u1 && v >= v0 && v <= v1 && patch.is_inside(u, v)) {
                        seg.emplace_back(u, v);
                    } else {
                        if (seg.size() >= 2) {
                            if (auto c = build_surface_curve(patch, seg, idx++, false)) curves.push_back(std::move(*c));
                        }
                        seg.clear();
                    }
                }
                if (seg.size() >= 2) {
                    if (auto c = build_surface_curve(patch, seg, idx++, false)) curves.push_back(std::move(*c));
                }
            }
        }
        return curves;
    }

    const double th = deg2rad(angle_deg);
    const double ct = std::cos(th);
    const double st = std::sin(th);
    const std::array<std::pair<double, double>, 4> corners = {{{0, 0}, {lu, 0}, {lu, lv}, {0, lv}}};
    double d_min = 1e30, d_max = -1e30;
    for (auto [x, y] : corners) {
        const double d = ct * x - st * y;
        d_min = std::min(d_min, d);
        d_max = std::max(d_max, d);
    }
    const int n_lines = std::max(1, static_cast<int>(std::floor((d_max - d_min) / spacing)));
    const double t_span = std::hypot(lu, lv);
    for (int li = 0; li < n_lines; ++li) {
        const double f = (n_lines == 1) ? 0.5 : static_cast<double>(li) / static_cast<double>(n_lines - 1);
        const double d = (d_min + 0.5 * spacing) + f * ((d_max - d_min) - spacing);
        std::vector<std::pair<double, double>> seg;
        for (int k = 0; k < n_samples; ++k) {
            const double t = -t_span + 2.0 * t_span * (static_cast<double>(k) / std::max(1, n_samples - 1));
            const double x = d * ct + t * st;
            const double y = -d * st + t * ct;
            const double u = u0 + (u1 - u0) * (x / lu);
            const double v = v0 + (v1 - v0) * (y / lv);
            if (u >= u0 && u <= u1 && v >= v0 && v <= v1 && patch.is_inside(u, v)) {
                seg.emplace_back(u, v);
            } else {
                if (seg.size() >= 2) {
                    if (auto c = build_surface_curve(patch, seg, idx++, false)) curves.push_back(std::move(*c));
                }
                seg.clear();
            }
        }
        if (seg.size() >= 2) {
            if (auto c = build_surface_curve(patch, seg, idx++, false)) curves.push_back(std::move(*c));
        }
    }
    return curves;
}

std::vector<SurfaceCurve> CrvOnSrf::helicoidal_twin_curves(
    const SurfacePatch& patch,
    double spacing,
    double skew_deg,
    int n_samples
) {
    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const double lu = std::max(measure_centerline_length(patch, 'u'), 1e-9);
    const double lv = std::max(measure_centerline_length(patch, 'v'), 1e-9);
    const double slope_phys = -std::tan(deg2rad(skew_deg));
    const std::array<std::pair<double, double>, 4> corners = {{{0, 0}, {lu, 0}, {lu, lv}, {0, lv}}};
    double c_min = 1e30, c_max = -1e30;
    for (auto [x, y] : corners) {
        const double cv = y - slope_phys * x;
        c_min = std::min(c_min, cv);
        c_max = std::max(c_max, cv);
    }
    const double c_step = spacing / std::max(std::cos(deg2rad(skew_deg)), 0.1);
    const int n_lines = std::max(1, static_cast<int>(std::floor((c_max - c_min) / c_step)));
    std::vector<SurfaceCurve> curves;
    int idx = 0;
    for (int li = 0; li < n_lines; ++li) {
        const double f = (n_lines == 1) ? 0.5 : static_cast<double>(li) / static_cast<double>(n_lines - 1);
        const double c_off = (c_min + 0.5 * c_step) + f * ((c_max - c_min) - c_step);
        std::vector<std::pair<double, double>> seg;
        for (int k = 0; k < n_samples; ++k) {
            const double x = lu * (static_cast<double>(k) / std::max(1, n_samples - 1));
            const double y = slope_phys * x + c_off;
            const double u = u0 + (u1 - u0) * (x / lu);
            const double v = v0 + (v1 - v0) * (y / lv);
            if (u >= u0 && u <= u1 && v >= v0 && v <= v1 && patch.is_inside(u, v)) {
                seg.emplace_back(u, v);
            }
        }
        if (seg.size() >= 2) {
            if (auto c = build_surface_curve(patch, seg, idx++, false)) curves.push_back(std::move(*c));
        }
    }
    return curves;
}

// ---------------------------------------------------------------------------
// 2. PattGenerator
// ---------------------------------------------------------------------------

namespace {

struct PattParser {
    std::vector<std::string> tokens;
    size_t pos = 0;

    static std::vector<std::string> tokenize(const std::string& s) {
        std::vector<std::string> out;
        size_t i = 0;
        while (i < s.size()) {
            if (std::isspace(static_cast<unsigned char>(s[i]))) {
                ++i;
            } else if (s[i] == '(' || s[i] == ')' || s[i] == '+' || s[i] == '*') {
                out.emplace_back(1, s[i++]);
            } else if (std::isalpha(static_cast<unsigned char>(s[i]))) {
                size_t j = i;
                while (j < s.size() && std::isalpha(static_cast<unsigned char>(s[j]))) ++j;
                out.push_back(s.substr(i, j - i));
                i = j;
            } else if (std::isdigit(static_cast<unsigned char>(s[i]))) {
                size_t j = i;
                while (j < s.size() && std::isdigit(static_cast<unsigned char>(s[j]))) ++j;
                out.push_back(s.substr(i, j - i));
                i = j;
            } else {
                ++i;
            }
        }
        return out;
    }

    static bool is_digits(const std::string& tok) {
        return !tok.empty() && std::all_of(tok.begin(), tok.end(), [](unsigned char c) { return std::isdigit(c); });
    }

    static std::string repeat_str(const std::string& s, int n) {
        std::string r;
        if (n <= 0) return r;
        r.reserve(s.size() * static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) r += s;
        return r;
    }

    std::string parse_expr() {
        std::string res = parse_term();
        while (pos < tokens.size() && tokens[pos] == "+") {
            ++pos;
            res += parse_term();
        }
        return res;
    }

    std::string parse_term() {
        std::string val = parse_atom();
        while (pos < tokens.size()) {
            if (tokens[pos] == "*") {
                ++pos;
                if (pos < tokens.size() && is_digits(tokens[pos])) {
                    val = repeat_str(val, std::stoi(tokens[pos++]));
                }
            } else if (is_digits(tokens[pos])) {
                val = repeat_str(val, std::stoi(tokens[pos++]));
            } else {
                break;
            }
        }
        return val;
    }

    std::string parse_atom() {
        if (pos >= tokens.size()) return "";
        if (tokens[pos] == "(") {
            ++pos;
            std::string inner = parse_expr();
            if (pos < tokens.size() && tokens[pos] == ")") ++pos;
            return inner;
        }
        return tokens[pos++];
    }
};

} // namespace

std::string PattGenerator::expand(const std::string& expr, int repeat, const std::string& plus) {
    PattParser parser;
    parser.tokens = PattParser::tokenize(expr);
    std::string base = PattParser::repeat_str(parser.parse_expr(), std::max(1, repeat));
    if (!plus.empty()) base += expand(plus, 1, "");
    return base;
}

// ---------------------------------------------------------------------------
// 4. Solver
// ---------------------------------------------------------------------------

std::vector<BrickSolid> Solver::solve(
    const std::vector<SurfaceCurve>& curves,
    const std::vector<std::string>& patterns,
    const std::unordered_map<std::string, BrickData>& brick_library,
    int layer,
    double layer_z_offset,
    const std::vector<double>& stagger_shifts,
    bool tile_to_curve_end,
    bool z_centered
) {
    if (curves.empty() || patterns.empty()) return {};
    std::vector<std::string> expanded;
    expanded.reserve(patterns.size());
    for (const auto& p : patterns) expanded.push_back(PattGenerator::expand(p));

    std::vector<BrickSolid> bricks;
    for (size_t c_idx = 0; c_idx < curves.size(); ++c_idx) {
        const auto& crv = curves[c_idx];
        const auto& pat = expanded[c_idx % expanded.size()];
        if (pat.empty()) continue;
        const double L = crv.total_length();
        if (L < 1e-6) continue;

        const double shift = stagger_shifts.empty() ? 0.0 : stagger_shifts[c_idx % stagger_shifts.size()];
        // For closed rings (e.g. domes), adjust step slightly when pattern has a uniform cycle so the ring
        // closes cleanly without creating a tiny sliver or overlapping seam brick (master-mason mortar distribution).
        double ring_scale = 1.0;
        if (crv.closed && !pat.empty()) {
            double cycle_len = 0.0;
            for (char c : pat) {
                auto itc = brick_library.find(std::string(1, c));
                if (itc != brick_library.end()) {
                    const auto& bdc = itc->second;
                    cycle_len += (bdc.curve_step > 0.0) ? bdc.curve_step : (bdc.u + bdc.mortar);
                }
            }
            if (cycle_len > 1e-6) {
                const double n_cyc = std::max(1.0, std::round(L / cycle_len));
                const double candidate_scale = L / (n_cyc * cycle_len);
                if (candidate_scale >= 0.92 && candidate_scale <= 1.12) {
                    ring_scale = candidate_scale;
                }
            }
        }
        double s = crv.closed ? std::fmod(std::max(0.0, shift), L) : ((shift > 0.0) ? -shift : 0.0);
        const double s_start = s;
        size_t char_idx = 0;
        std::unordered_map<char, int> type_counts;
        int brick_seq_idx = 0;

        while (true) {
            if (!tile_to_curve_end && char_idx >= pat.size()) break;
            const char ch = pat[char_idx % pat.size()];
            ++char_idx;
            const std::string key(1, ch);
            auto it = brick_library.find(key);
            if (it == brick_library.end()) {
                throw std::out_of_range("Brick character missing from brick_library: " + key);
            }
            const BrickData& bd = it->second;
            const double raw_step = (bd.curve_step > 0.0) ? bd.curve_step : (bd.u + bd.mortar);
            const double step = crv.closed ? (raw_step * ring_scale) : raw_step;
            if (step <= 1e-9) break;

            const double s_mid = s + 0.5 * step;
            if (crv.closed) {
                if ((s - s_start) + 0.5 * step >= L - 1e-6) break;
            } else if (s >= L + 0.25 * bd.u) {
                break;
            }

            const int occ = type_counts[ch]++;
            const bool is_gap = bd.is_gap;
            if (!is_gap && (crv.closed || (s_mid >= -0.45 * bd.u && s_mid <= L + 0.45 * bd.u))) {
                Point p;
                Vector tang, nrm;
                std::pair<double, double> uv;
                if (crv.closed) {
                    const double s_wrap = std::fmod(std::fmod(s_mid, L) + L, L);
                    crv.sample_at_s(s_wrap, p, tang, nrm, uv);
                } else if (s_mid >= 0.0 && s_mid <= L) {
                    crv.sample_at_s(s_mid, p, tang, nrm, uv);
                } else if (s_mid < 0.0) {
                    crv.sample_at_s(0.0, p, tang, nrm, uv);
                    p = Point(p[0] + tang[0] * s_mid, p[1] + tang[1] * s_mid, p[2] + tang[2] * s_mid);
                } else {
                    crv.sample_at_s(L, p, tang, nrm, uv);
                    const double ds = s_mid - L;
                    p = Point(p[0] + tang[0] * ds, p[1] + tang[1] * ds, p[2] + tang[2] * ds);
                }

                // Orthonormal surface-aligned frame via Laika Xform (PoliBrick Eqs. 16-26)
                const Vector ez = vec_unit(nrm);
                const Vector ey = vec_unit(vec_cross(ez, tang));
                const Vector ex = vec_unit(vec_cross(ey, ez));
                const Xform base_frame = Xform::frame_to_world(p, ex, ey, ez);

                const double a_deg = BrickData::mask_active(bd.alpha_pattern, occ) ? bd.alpha : 0.0;
                const double b_deg = BrickData::mask_active(bd.beta_pattern, occ) ? bd.beta : 0.0;
                const double g_deg = BrickData::mask_active(bd.gamma_pattern, occ) ? bd.gamma : 0.0;
                const double dy = BrickData::mask_active(bd.delta_pattern, occ) ? bd.delta : 0.0;
                const double dx = BrickData::mask_active(bd.epsilon_pattern, occ) ? bd.epsilon : 0.0;
                const double dz = layer_z_offset + bd.z_offset;

                const Xform local_T =
                    Xform::translation(dx, dy, dz) *
                    Xform::rotation_z(a_deg, true) *
                    Xform::rotation_y(b_deg, true) *
                    Xform::rotation_x(g_deg, true);
                const Xform frame = base_frame * local_T;

                bricks.push_back(make_box_brick(
                    frame,
                    {bd.u, bd.v, bd.w},
                    bd.mortar,
                    key,
                    layer,
                    crv.course_idx,
                    brick_seq_idx++,
                    ez,
                    z_centered
                ));
            }

            s += step;
            if (tile_to_curve_end && char_idx > 20000) break;
        }
    }
    return bricks;
}

// ---------------------------------------------------------------------------
// 5. Cutter
// ---------------------------------------------------------------------------

std::vector<BrickSolid> Cutter::cut_borders(
    const std::vector<BrickSolid>& bricks,
    const std::vector<BoundaryPlane>& boundary_planes,
    double border_inset,
    double min_volume_ratio
) {
    if (boundary_planes.empty()) return bricks;
    std::vector<BrickSolid> kept;
    kept.reserve(bricks.size());
    for (const auto& b : bricks) {
        std::optional<BrickSolid> cur = b;
        const double nom_vol = b.nominal_volume();
        for (const auto& bp : boundary_planes) {
            if (!cur.has_value()) break;
            const Vector nu = vec_unit(bp.outward_normal);
            const Point p_shift(
                bp.origin[0] - border_inset * nu[0],
                bp.origin[1] - border_inset * nu[1],
                bp.origin[2] - border_inset * nu[2]
            );
            cur = clip_brick_halfspace(*cur, p_shift, nu);
        }
        if (cur.has_value() && cur->volume() >= min_volume_ratio * nom_vol) {
            kept.push_back(std::move(*cur));
        }
    }
    return kept;
}

// ---------------------------------------------------------------------------
// 6. CullIntersection — Exact PoliBrick Figs. 3-7 & Eq. (11)-(15) on Laika SpatialRTree
// ---------------------------------------------------------------------------

std::pair<Point, Vector> CullIntersection::compute_bisect_plane(
    const BrickSolid& b1,
    const BrickSolid& b2,
    const Vector& sat_axis
) {
    const Point c1 = b1.centroid();
    const Point c2 = b2.centroid();
    Vector sn(
        b1.surface_normal[0] + b2.surface_normal[0],
        b1.surface_normal[1] + b2.surface_normal[1],
        b1.surface_normal[2] + b2.surface_normal[2]
    );
    sn = (vec_len(sn) > 1e-12) ? vec_unit(sn) : vec_unit(b1.surface_normal);

    // PoliBrick Figs. 3-6 & Eq. (11):
    // 1. Compute exact convex intersection solid I = B1 ∩ B2
    const auto inter_opt = intersect_convex_bricks(b1, b2);
    if (inter_opt.has_value() && !inter_opt->vertices.empty()) {
        const Point o_int = inter_opt->centroid();
        const auto sf1 = side_faces_of(b1);
        const auto sf2 = side_faces_of(b2);

        auto farthest_face_normal = [&](const std::vector<std::pair<Vector, Point>>& sfs) -> std::optional<Vector> {
            double best_d2 = -1.0;
            std::optional<Vector> best_n;
            for (const auto& [fn, fc] : sfs) {
                const Vector dv = fc - o_int;
                const double d2 = vec_dot(dv, dv);
                if (d2 > best_d2) {
                    best_d2 = d2;
                    best_n = fn;
                }
            }
            return best_n;
        };

        const auto nf1 = farthest_face_normal(sf1);
        const auto nf2 = farthest_face_normal(sf2);

        if (nf1.has_value() && nf2.has_value()) {
            // Fig. 5: Vector A = sum of farthest side-face unit normals (exact angle bisector!)
            Vector A((*nf1)[0] + (*nf2)[0], (*nf1)[1] + (*nf2)[1], (*nf1)[2] + (*nf2)[2]);
            // Project A perpendicular to surface normal sn
            const double p_a = vec_dot(A, sn);
            Vector A_perp(A[0] - p_a * sn[0], A[1] - p_a * sn[1], A[2] - p_a * sn[2]);

            if (vec_len(A_perp) > 0.15) {
                A_perp = vec_unit(A_perp);
                // Fig. 6 & Eq. (11): choose intersection vertex with largest projection along A_perp
                double best_proj = -1e30;
                Point origin = o_int;
                for (const auto& vp : inter_opt->vertices) {
                    const double sc = vec_dot(vp - o_int, A_perp);
                    if (sc > best_proj) {
                        best_proj = sc;
                        origin = vp;
                    }
                }
                // Fig. 7: plane spanned by (x = A_perp, y = sn) -> normal = A_perp x sn
                Vector n_cut = vec_unit(vec_cross(A_perp, sn));
                if (vec_dot(c2 - c1, n_cut) < 0.0) {
                    n_cut = Vector(-n_cut[0], -n_cut[1], -n_cut[2]);
                }
                // Sanity verify that the bisect plane genuinely separates c1 and c2; otherwise fall back to SAT midpoint
                if (vec_dot(c1 - origin, n_cut) < -1e-6 && vec_dot(c2 - origin, n_cut) > 1e-6) {
                    return {origin, n_cut};
                }
            }
        }
    }

    // Fallback for head-on / collinear overlaps (where n_far1 + n_far2 == 0): SAT tangent-projected bisect
    const double ps = vec_dot(sat_axis, sn);
    Vector n_cut(sat_axis[0] - ps * sn[0], sat_axis[1] - ps * sn[1], sat_axis[2] - ps * sn[2]);
    if (vec_len(n_cut) < 1e-6) {
        const Vector d = c2 - c1;
        const double pd = vec_dot(d, sn);
        n_cut = Vector(d[0] - pd * sn[0], d[1] - pd * sn[1], d[2] - pd * sn[2]);
    }
    n_cut = (vec_len(n_cut) > 1e-9) ? vec_unit(n_cut) : vec_unit(sat_axis);
    if (vec_dot(c2 - c1, n_cut) < 0.0) {
        n_cut = Vector(-n_cut[0], -n_cut[1], -n_cut[2]);
    }
    double p1_max = -1e30, p2_min = 1e30;
    for (const auto& v : b1.vertices) p1_max = std::max(p1_max, pt_dot(v, n_cut));
    for (const auto& v : b2.vertices) p2_min = std::min(p2_min, pt_dot(v, n_cut));
    const double mid_proj = 0.5 * (p1_max + p2_min);
    const Point mid_pt(0.5 * (c1[0] + c2[0]), 0.5 * (c1[1] + c2[1]), 0.5 * (c1[2] + c2[2]));
    const double shift = mid_proj - pt_dot(mid_pt, n_cut);
    const Point origin(mid_pt[0] + shift * n_cut[0], mid_pt[1] + shift * n_cut[1], mid_pt[2] + shift * n_cut[2]);
    return {origin, n_cut};
}

std::pair<Point, Vector> CullIntersection::compute_priority_face_plane(
    const BrickSolid& keeper,
    const BrickSolid& victim,
    const Vector& sat_axis
) {
    const Point c_keep = keeper.centroid();
    const Point c_vic = victim.centroid();
    const Vector to_vic = vec_unit(c_vic - c_keep);
    const auto sfs = side_faces_of(keeper);

    double best_score = -1e30;
    Vector best_n = vec_unit(sat_axis);
    Point best_pt = c_keep;
    for (const auto& [fn, fc] : sfs) {
        const double score = vec_dot(fn, sat_axis) + 0.35 * vec_dot(fn, to_vic);
        if (score > best_score) {
            best_score = score;
            best_n = fn;
            best_pt = fc;
        }
    }

    // Make cut plane orthogonal to victim's surface normal and anchored at keeper's extremal vertex along cut_n
    const Vector nv = vec_unit(victim.surface_normal);
    const double pn = vec_dot(best_n, nv);
    Vector cut_n(best_n[0] - pn * nv[0], best_n[1] - pn * nv[1], best_n[2] - pn * nv[2]);
    cut_n = (vec_len(cut_n) > 1e-8) ? vec_unit(cut_n) : vec_unit(best_n);
    if (vec_dot(cut_n, sat_axis) < 0.0) {
        cut_n = Vector(-cut_n[0], -cut_n[1], -cut_n[2]);
    }
    double k_max = -1e30;
    for (const auto& v : keeper.vertices) k_max = std::max(k_max, pt_dot(v, cut_n));
    const double delta = k_max - pt_dot(best_pt, cut_n);
    const Point anchor(best_pt[0] + delta * cut_n[0], best_pt[1] + delta * cut_n[1], best_pt[2] + delta * cut_n[2]);
    return {anchor, cut_n};
}

std::pair<std::vector<BrickSolid>, CullReport> CullIntersection::resolve(
    const std::vector<BrickSolid>& bricks,
    const std::string& mode,
    double mortar_clearance,
    bool same_layer_only,
    double min_volume_ratio,
    int max_iters
) {
    if (mode != "bisect" && mode != "priority") {
        throw std::invalid_argument("mode must be 'bisect' or 'priority'");
    }

    std::vector<std::optional<BrickSolid>> work;
    work.reserve(bricks.size());
    for (const auto& b : bricks) work.push_back(b);

    CullReport report;
    report.initial_count = static_cast<int>(bricks.size());

    for (int it = 0; it < max_iters; ++it) {
        report.iterations = it + 1;
        SpatialRTree<int, double, 3> rtree;
        std::vector<int> active;
        active.reserve(work.size());
        for (size_t i = 0; i < work.size(); ++i) {
            if (!work[i].has_value()) continue;
            auto [lo, hi] = work[i]->aabb_bounds();
            rtree.insert(lo.data(), hi.data(), static_cast<int>(i));
            active.push_back(static_cast<int>(i));
        }

        int changed = 0;
        for (int i : active) {
            if (!work[static_cast<size_t>(i)].has_value()) continue;
            auto [lo_i, hi_i] = work[static_cast<size_t>(i)]->aabb_bounds();
            const double pad = std::max((mortar_clearance >= 0.0) ? mortar_clearance : work[static_cast<size_t>(i)]->mortar, 0.002);
            double qmin[3] = {lo_i[0] - pad, lo_i[1] - pad, lo_i[2] - pad};
            double qmax[3] = {hi_i[0] + pad, hi_i[1] + pad, hi_i[2] + pad};

            std::vector<int> neighs;
            rtree.search(qmin, qmax, [&](const int& j) -> bool {
                if (j > i) neighs.push_back(j);
                return true;
            });

            for (int j : neighs) {
                if (!work[static_cast<size_t>(i)].has_value()) break;
                if (!work[static_cast<size_t>(j)].has_value()) continue;
                const BrickSolid& bi = *work[static_cast<size_t>(i)];
                const BrickSolid& bj = *work[static_cast<size_t>(j)];
                if (same_layer_only && bi.layer != bj.layer) continue;

                ++report.pairs_checked;
                const double gap_req = (mortar_clearance >= 0.0)
                    ? mortar_clearance
                    : 0.5 * (bi.mortar + bj.mortar);
                const auto sat = sat_penetration(bi, bj, 0.5 * gap_req);
                if (!sat.hit || sat.penetration < 1e-4) continue;

                const double nom_i = bi.nominal_volume();
                const double nom_j = bj.nominal_volume();

                if (mode == "bisect") {
                    auto [origin, n12] = compute_bisect_plane(bi, bj, sat.axis);
                    const double hm = 0.5 * gap_req;
                    const Point p1(origin[0] - hm * n12[0], origin[1] - hm * n12[1], origin[2] - hm * n12[2]);
                    const Point p2(origin[0] + hm * n12[0], origin[1] + hm * n12[1], origin[2] + hm * n12[2]);
                    auto bi_new = clip_brick_halfspace(bi, p1, n12);
                    auto bj_new = clip_brick_halfspace(bj, p2, Vector(-n12[0], -n12[1], -n12[2]));
                    if (!bi_new.has_value() || bi_new->volume() < min_volume_ratio * nom_i) {
                        work[static_cast<size_t>(i)].reset();
                    } else {
                        work[static_cast<size_t>(i)] = std::move(*bi_new);
                    }
                    if (!bj_new.has_value() || bj_new->volume() < min_volume_ratio * nom_j) {
                        work[static_cast<size_t>(j)].reset();
                    } else {
                        work[static_cast<size_t>(j)] = std::move(*bj_new);
                    }
                } else {
                    auto [anchor, cut_n] = compute_priority_face_plane(bi, bj, sat.axis);
                    const Point p_cut(
                        anchor[0] + gap_req * cut_n[0],
                        anchor[1] + gap_req * cut_n[1],
                        anchor[2] + gap_req * cut_n[2]
                    );
                    auto bj_new = clip_brick_halfspace(bj, p_cut, Vector(-cut_n[0], -cut_n[1], -cut_n[2]));
                    if (!bj_new.has_value() || bj_new->volume() < min_volume_ratio * nom_j) {
                        work[static_cast<size_t>(j)].reset();
                    } else {
                        work[static_cast<size_t>(j)] = std::move(*bj_new);
                    }
                }

                ++report.pairs_resolved;
                ++changed;
            }
        }
        if (changed == 0) break;
    }

    std::vector<BrickSolid> out;
    out.reserve(work.size());
    for (auto& b : work) {
        if (b.has_value()) out.push_back(std::move(*b));
    }
    report.final_count = static_cast<int>(out.size());
    report.remaining_collisions = count_collisions_rtree(out, same_layer_only, 1e-4);
    return {std::move(out), report};
}

} // namespace stereotomy
