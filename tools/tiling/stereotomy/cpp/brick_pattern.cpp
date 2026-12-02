#include "brick_pattern.hpp"

#include <cmath>

namespace stereotomy {

namespace {

Vector frame_col(const Xform& xf, int col) {
    return Vector(xf(0, col), xf(1, col), xf(2, col));
}

Point frame_origin(const Xform& xf) {
    return Point(xf(0, 3), xf(1, 3), xf(2, 3));
}

Vector rotate_in_plane(const Vector& v, const Vector& n, double angle_deg) {
    const double rad = deg2rad(angle_deg);
    const double c = std::cos(rad);
    const double s = std::sin(rad);
    const Vector cr = vec_cross(n, v);
    return Vector(c * v[0] + s * cr[0], c * v[1] + s * cr[1], c * v[2] + s * cr[2]);
}

std::pair<std::optional<BrickSolid>, bool> insert_with_auto_cut(
    const std::vector<BrickSolid>& existing,
    SpatialRTree<int, double, 3>& rtree,
    const BrickSolid& candidate,
    double mortar,
    const std::array<double, 3>& dims,
    bool auto_cut,
    double min_vol_ratio = 0.18
) {
    const double nom_vol = std::max(dims[0] * dims[1] * dims[2], 1e-12);
    std::optional<BrickSolid> cur = candidate;
    bool was_cut = false;
    const double pad = mortar + 0.002;

    auto [clo, chi] = cur->aabb_bounds();
    double qmin[3] = {clo[0] - pad, clo[1] - pad, clo[2] - pad};
    double qmax[3] = {chi[0] + pad, chi[1] + pad, chi[2] + pad};

    std::vector<int> neighs;
    rtree.search(qmin, qmax, [&](const int& idx) -> bool {
        neighs.push_back(idx);
        return true;
    });

    for (int idx : neighs) {
        if (!cur.has_value()) return {std::nullopt, was_cut};
        const BrickSolid& prev = existing[static_cast<size_t>(idx)];
        const auto sat = sat_penetration(prev, *cur, 0.45 * mortar);
        if (!sat.hit || sat.penetration < 1e-4) continue;
        if (!auto_cut) return {std::nullopt, false};
        cur = special_brick_cut(prev, *cur, mortar);
        was_cut = true;
        if (!cur.has_value() || cur->volume() < min_vol_ratio * nom_vol) {
            return {std::nullopt, true};
        }
    }
    return {cur, was_cut};
}

} // namespace

std::array<NeighborOffset, 16> neighbor_offset_table(double a, double b, double d) {
    return {{
        { 1, +2.0 * a + d,      0.0,             0.0},
        { 2, +a + b + d,       +a - b,          90.0},
        { 3, +a + 0.5 * d,     +2.0 * b + d,     0.0},
        { 4, +a - b,           +a + b + d,      90.0},
        { 5,  0.0,             +2.0 * b + d,     0.0},
        { 6, -a + b,           +a + b + d,      90.0},
        { 7, -a - 0.5 * d,     +2.0 * b + d,     0.0},
        { 8, -a - b - d,       +a - b,          90.0},
        { 9, -2.0 * a - d,      0.0,             0.0},
        {10, -a - b - d,       -a + b,          90.0},
        {11, -a - 0.5 * d,     -2.0 * b - d,     0.0},
        {12, -a + b,           -a - b - d,      90.0},
        {13,  0.0,             -2.0 * b - d,     0.0},
        {14, +a - b,           -a - b - d,      90.0},
        {15, +a + 0.5 * d,     -2.0 * b - d,     0.0},
        {16, +a + b + d,       -a + b,          90.0},
    }};
}

Vector project_direction_to_tangent_plane(const Vector& dir_in, const Vector& n_out) {
    const Vector n = vec_unit(n_out);
    const double pr = vec_dot(dir_in, n);
    Vector proj(dir_in[0] - pr * n[0], dir_in[1] - pr * n[1], dir_in[2] - pr * n[2]);
    if (vec_len(proj) < 1e-12) {
        const Vector ref = (std::abs(n[0]) < 0.9) ? Vector(1.0, 0.0, 0.0) : Vector(0.0, 1.0, 0.0);
        const double p2 = vec_dot(ref, n);
        proj = Vector(ref[0] - p2 * n[0], ref[1] - p2 * n[1], ref[2] - p2 * n[2]);
    }
    return vec_unit(proj);
}

Xform make_surface_brick_frame(
    const SurfacePatch& patch,
    double u,
    double v,
    const Vector& dir_hint,
    double yaw_deg,
    double z_offset
) {
    Point p;
    Vector eu, ev, n;
    patch.frame(u, v, p, eu, ev, n);
    Vector ex = project_direction_to_tangent_plane(dir_hint, n);
    if (std::abs(yaw_deg) > 1e-9) {
        ex = vec_unit(rotate_in_plane(ex, n, yaw_deg));
    }
    const Vector ey = vec_unit(vec_cross(n, ex));
    const Point org(p[0] + z_offset * n[0], p[1] + z_offset * n[1], p[2] + z_offset * n[2]);
    return Xform::frame_to_world(org, ex, ey, n);
}

std::optional<std::pair<Xform, std::pair<double, double>>> step_to_neighbor(
    const SurfacePatch& patch,
    const Xform& prev_frame,
    std::pair<double, double> prev_uv,
    double dx_local,
    double dy_local,
    double rel_yaw_deg,
    double z_offset
) {
    const Vector ex = frame_col(prev_frame, 0);
    const Vector ey = frame_col(prev_frame, 1);
    const Vector ez = frame_col(prev_frame, 2);
    const Point org_full = frame_origin(prev_frame);
    const Point origin(org_full[0] - z_offset * ez[0], org_full[1] - z_offset * ez[1], org_full[2] - z_offset * ez[2]);

    const Point target(
        origin[0] + dx_local * ex[0] + dy_local * ey[0],
        origin[1] + dx_local * ex[1] + dy_local * ey[1],
        origin[2] + dx_local * ex[2] + dy_local * ey[2]
    );
    auto [u_new, v_new, p_new] = patch.closest_uv(target, prev_uv);

    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const bool on_edge =
        (u_new <= u0 + 1e-5 && prev_uv.first <= u0 + 1e-4) ||
        (u_new >= u1 - 1e-5 && prev_uv.first >= u1 - 1e-4) ||
        (v_new <= v0 + 1e-5 && prev_uv.second <= v0 + 1e-4) ||
        (v_new >= v1 - 1e-5 && prev_uv.second >= v1 - 1e-4);
    if (!patch.is_inside(u_new, v_new, 1e-4)) return std::nullopt;
    const double target_len = std::hypot(dx_local, dy_local);
    if (on_edge && vec_len(p_new - origin) < 0.45 * target_len) return std::nullopt;

    // Refine geodesic step length when high curvature foreshortens chord
    const Vector step_vec = p_new - origin;
    const double step_len = vec_len(step_vec);
    if (step_len > 1e-6 && std::abs(step_len - target_len) > 0.03 * target_len) {
        const double scale = target_len / step_len;
        const Point refined(
            origin[0] + step_vec[0] * scale,
            origin[1] + step_vec[1] * scale,
            origin[2] + step_vec[2] * scale
        );
        std::tie(u_new, v_new, p_new) = patch.closest_uv(refined, std::make_pair(u_new, v_new));
        if (!patch.is_inside(u_new, v_new, 1e-4)) return std::nullopt;
        if (vec_len(p_new - origin) < 0.55 * target_len) return std::nullopt;
    }

    const Xform nf = make_surface_brick_frame(patch, u_new, v_new, ex, rel_yaw_deg, z_offset);
    return std::make_pair(nf, std::make_pair(u_new, v_new));
}

std::optional<BrickSolid> special_brick_cut(
    const BrickSolid& keeper,
    const BrickSolid& victim,
    double mortar
) {
    const auto sat = sat_penetration(keeper, victim, 0.5 * mortar);
    if (!sat.hit || sat.penetration < 1e-4) return victim;

    std::vector<Vector> normals;
    std::vector<Point> centers;
    keeper.face_normals_and_centers(normals, centers);

    double best_score = -1e30;
    Vector best_n = sat.axis;
    Point best_pt = keeper.centroid();
    for (size_t i = 0; i < normals.size(); ++i) {
        if (std::abs(vec_dot(normals[i], keeper.surface_normal)) > 0.72) continue;
        const double sc = vec_dot(normals[i], sat.axis);
        if (sc > best_score) {
            best_score = sc;
            best_n = normals[i];
            best_pt = centers[i];
        }
    }

    // Cutting plane strictly parallel to victim.surface_normal (Rajabzadeh Fig. 10)
    const Vector n_out = vec_unit(victim.surface_normal);
    const double pn = vec_dot(best_n, n_out);
    Vector cut_n(best_n[0] - pn * n_out[0], best_n[1] - pn * n_out[1], best_n[2] - pn * n_out[2]);
    cut_n = (vec_len(cut_n) > 1e-8) ? vec_unit(cut_n) : vec_unit(best_n);
    if (vec_dot(cut_n, sat.axis) < 0.0) {
        cut_n = Vector(-cut_n[0], -cut_n[1], -cut_n[2]);
    }
    double k_max = -1e30;
    for (const auto& v : keeper.vertices) k_max = std::max(k_max, pt_dot(v, cut_n));
    const double shift = k_max - pt_dot(best_pt, cut_n);
    const Point anchor(
        best_pt[0] + (shift + mortar) * cut_n[0],
        best_pt[1] + (shift + mortar) * cut_n[1],
        best_pt[2] + (shift + mortar) * cut_n[2]
    );
    return clip_brick_halfspace(victim, anchor, Vector(-cut_n[0], -cut_n[1], -cut_n[2]));
}

BrickPatternMarcher::BrickPatternMarcher(
    const SurfacePatch& patch_,
    const std::array<double, 3>& brick_dims,
    double mortar_,
    int layer_,
    double z_offset_
)
    : patch(patch_),
      dims(brick_dims),
      mortar(mortar_),
      layer(layer_),
      z_offset(z_offset_),
      table(neighbor_offset_table(0.5 * brick_dims[0], 0.5 * brick_dims[1], mortar_)) {}

std::vector<BrickSolid> BrickPatternMarcher::brick_line(
    std::pair<double, double> start_uv,
    double yaw_deg,
    int n_forward,
    int n_backward,
    int course_idx,
    bool auto_cut
) const {
    Point p0;
    Vector eu0, ev0, n0;
    patch.frame(start_uv.first, start_uv.second, p0, eu0, ev0, n0);
    const Xform f0 = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, z_offset);

    std::vector<BrickSolid> bricks;
    SpatialRTree<int, double, 3> rtree;
    auto push_brick = [&](BrickSolid b) {
        auto [lo, hi] = b.aabb_bounds();
        rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
        bricks.push_back(std::move(b));
    };

    push_brick(make_box_brick(f0, dims, mortar, "A", layer, course_idx, 0, frame_col(f0, 2)));

    // Forward: neighbor #1 (index 0)
    Xform cf = f0;
    auto cuv = start_uv;
    for (int k = 1; k < n_forward; ++k) {
        auto st = step_to_neighbor(patch, cf, cuv, table[0].dx, table[0].dy, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        auto cand = make_box_brick(cf, dims, mortar, "A", layer, course_idx, k, frame_col(cf, 2));
        auto [ok, _] = insert_with_auto_cut(bricks, rtree, cand, mortar, dims, auto_cut);
        if (ok.has_value()) push_brick(std::move(*ok));
    }

    // Backward: neighbor #9 (index 8)
    cf = f0;
    cuv = start_uv;
    for (int k = 1; k <= n_backward; ++k) {
        auto st = step_to_neighbor(patch, cf, cuv, table[8].dx, table[8].dy, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        auto cand = make_box_brick(cf, dims, mortar, "A", layer, course_idx, -k, frame_col(cf, 2));
        auto [ok, _] = insert_with_auto_cut(bricks, rtree, cand, mortar, dims, auto_cut);
        if (ok.has_value()) push_brick(std::move(*ok));
    }
    return bricks;
}

std::pair<std::vector<BrickSolid>, MarchingReport> BrickPatternMarcher::stretcher_bond(
    std::pair<double, double> start_uv,
    double yaw_deg,
    int courses_pos,
    int courses_neg,
    int bricks_pos,
    int bricks_neg,
    bool auto_cut
) const {
    Point p0;
    Vector eu0, ev0, n0;
    patch.frame(start_uv.first, start_uv.second, p0, eu0, ev0, n0);
    const Xform f0 = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, z_offset);

    struct Seed { int idx; Xform f; std::pair<double, double> uv; };
    std::vector<Seed> seeds = {{0, f0, start_uv}};

    Xform cf = f0;
    auto cuv = start_uv;
    for (int r = 1; r <= courses_pos; ++r) {
        const auto& nbr = (r % 2 == 1) ? table[2] : table[6]; // #3 and #7
        auto st = step_to_neighbor(patch, cf, cuv, nbr.dx, nbr.dy, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        seeds.push_back({r, cf, cuv});
    }

    cf = f0;
    cuv = start_uv;
    for (int r = 1; r <= courses_neg; ++r) {
        const auto& nbr = (r % 2 == 1) ? table[14] : table[10]; // #15 and #11
        auto st = step_to_neighbor(patch, cf, cuv, nbr.dx, nbr.dy, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        seeds.push_back({-r, cf, cuv});
    }

    std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) { return a.idx < b.idx; });

    std::vector<BrickSolid> bricks;
    SpatialRTree<int, double, 3> rtree;
    MarchingReport rep;

    auto try_add = [&](const BrickSolid& cand) {
        auto [ok, cut] = insert_with_auto_cut(bricks, rtree, cand, mortar, dims, auto_cut);
        if (ok.has_value()) {
            auto [lo, hi] = ok->aabb_bounds();
            rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
            bricks.push_back(std::move(*ok));
            if (cut) ++rep.special_cuts;
        } else {
            ++rep.culled_overlaps;
        }
    };

    for (const auto& sd : seeds) {
        const std::string bt = (sd.idx % 2 == 0) ? "A" : "B";
        try_add(make_box_brick(sd.f, dims, mortar, bt, layer, sd.idx, 0, frame_col(sd.f, 2)));

        cf = sd.f;
        cuv = sd.uv;
        for (int k = 1; k <= bricks_pos; ++k) {
            auto st = step_to_neighbor(patch, cf, cuv, table[0].dx, table[0].dy, 0.0, z_offset);
            if (!st.has_value()) break;
            cf = st->first;
            cuv = st->second;
            try_add(make_box_brick(cf, dims, mortar, bt, layer, sd.idx, k, frame_col(cf, 2)));
        }

        cf = sd.f;
        cuv = sd.uv;
        for (int k = 1; k <= bricks_neg; ++k) {
            auto st = step_to_neighbor(patch, cf, cuv, table[8].dx, table[8].dy, 0.0, z_offset);
            if (!st.has_value()) break;
            cf = st->first;
            cuv = st->second;
            try_add(make_box_brick(cf, dims, mortar, bt, layer, sd.idx, -k, frame_col(cf, 2)));
        }
    }

    rep.placed = static_cast<int>(bricks.size());
    rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    return {std::move(bricks), rep};
}

std::pair<std::vector<BrickSolid>, MarchingReport> BrickPatternMarcher::herringbone_bond(
    std::pair<double, double> start_uv,
    double yaw_deg,
    int n_rows,
    int n_cols,
    bool auto_cut
) const {
    Point p0;
    Vector eu0, ev0, n0;
    patch.frame(start_uv.first, start_uv.second, p0, eu0, ev0, n0);
    const Xform f0 = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, z_offset);
    const double pitch = dims[1] + mortar;

    struct Seed { int idx; Xform f; std::pair<double, double> uv; };
    std::vector<Seed> seeds = {{0, f0, start_uv}};
    const int half_rows = n_rows / 2;

    Xform cf = f0;
    auto cuv = start_uv;
    for (int r = 1; r <= half_rows; ++r) {
        auto st = step_to_neighbor(patch, cf, cuv, -pitch, +pitch, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        seeds.push_back({r, cf, cuv});
    }

    cf = f0;
    cuv = start_uv;
    for (int r = 1; r < n_rows - half_rows; ++r) {
        auto st = step_to_neighbor(patch, cf, cuv, +pitch, -pitch, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        seeds.push_back({-r, cf, cuv});
    }
    std::sort(seeds.begin(), seeds.end(), [](const Seed& a, const Seed& b) { return a.idx < b.idx; });

    std::vector<BrickSolid> bricks;
    SpatialRTree<int, double, 3> rtree;
    MarchingReport rep;

    auto try_add = [&](const BrickSolid& cand) {
        auto [ok, cut] = insert_with_auto_cut(bricks, rtree, cand, mortar, dims, auto_cut);
        if (ok.has_value()) {
            auto [lo, hi] = ok->aabb_bounds();
            rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
            bricks.push_back(std::move(*ok));
            if (cut) ++rep.special_cuts;
        } else {
            ++rep.culled_overlaps;
        }
    };

    const int half_cols = n_cols / 2;
    for (const auto& sd : seeds) {
        try_add(make_box_brick(sd.f, dims, mortar, "A", layer, sd.idx, 0, frame_col(sd.f, 2)));

        // Forward zigzag: Table #2 (idx 1) and Table #14 (idx 13)
        cf = sd.f;
        cuv = sd.uv;
        bool is_h = true;
        for (int k = 1; k <= half_cols; ++k) {
            auto st = is_h
                ? step_to_neighbor(patch, cf, cuv, table[1].dx, table[1].dy, +90.0, z_offset)
                : step_to_neighbor(patch, cf, cuv, table[13].dx, table[13].dy, -90.0, z_offset);
            if (!st.has_value()) break;
            cf = st->first;
            cuv = st->second;
            try_add(make_box_brick(cf, dims, mortar, is_h ? "B" : "A", layer, sd.idx, k, frame_col(cf, 2)));
            is_h = !is_h;
        }

        // Backward zigzag: Table #12 (idx 11) and Table #8 (idx 7)
        cf = sd.f;
        cuv = sd.uv;
        is_h = true;
        for (int k = 1; k < n_cols - half_cols; ++k) {
            auto st = is_h
                ? step_to_neighbor(patch, cf, cuv, table[11].dx, table[11].dy, +90.0, z_offset)
                : step_to_neighbor(patch, cf, cuv, table[7].dx, table[7].dy, -90.0, z_offset);
            if (!st.has_value()) break;
            cf = st->first;
            cuv = st->second;
            try_add(make_box_brick(cf, dims, mortar, is_h ? "B" : "A", layer, sd.idx, -k, frame_col(cf, 2)));
            is_h = !is_h;
        }
    }

    rep.placed = static_cast<int>(bricks.size());
    rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    return {std::move(bricks), rep};
}

} // namespace stereotomy
