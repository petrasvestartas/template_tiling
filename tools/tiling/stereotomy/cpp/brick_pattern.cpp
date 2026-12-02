#include "brick_pattern.hpp"
#include "polibrick.hpp"

#include <algorithm>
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
    bool auto_cut,
    double min_vol_ratio = 0.18
) {
    const double nom_vol = candidate.nominal_volume();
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

Vector transport_direction_plane_intersection(
    const Vector& prev_ex,
    const Vector& prev_normal,
    const Vector& new_normal
) {
    // Decompiled Brick Pattern.rhp (StretcherBond/SmartLine lines 331-352) & Fig. 9:
    // firstPlane = span(prev_ex, prev_normal) -> normal n1 = prev_normal x prev_ex = prev_ey.
    // secondPlane = new tangent plane -> normal n2 = new_normal.
    // Intersection line direction = n2 x n1, oriented along prev_ex (zero lateral roll drift).
    const Vector n_prev = vec_unit(prev_normal);
    const Vector n_new = vec_unit(new_normal);
    const Vector prev_ey = vec_cross(n_prev, prev_ex);
    if (vec_len(prev_ey) < 1e-10) {
        return project_direction_to_tangent_plane(prev_ex, n_new);
    }
    Vector line_dir = vec_cross(vec_unit(prev_ey), n_new);
    if (vec_len(line_dir) < 1e-9) {
        return project_direction_to_tangent_plane(prev_ex, n_new);
    }
    line_dir = vec_unit(line_dir);
    if (vec_dot(line_dir, prev_ex) < 0.0) {
        line_dir = Vector(-line_dir[0], -line_dir[1], -line_dir[2]);
    }
    return line_dir;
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
    const Point org = frame_origin(prev_frame);
    const Vector ex_prev = frame_col(prev_frame, 0);
    const Vector ey_prev = frame_col(prev_frame, 1);
    const Vector ez_prev = frame_col(prev_frame, 2);

    // Second-order (RK2 midpoint) geodesic surface step:
    // Step half-way in tangent plane, project onto NURBS surface, transport frame to midpoint,
    // then complete the second half-step. Eliminates chord shortening on tightly curved domes!
    const Point mid_target(
        org[0] + 0.5 * (dx_local * ex_prev[0] + dy_local * ey_prev[0]),
        org[1] + 0.5 * (dx_local * ex_prev[1] + dy_local * ey_prev[1]),
        org[2] + 0.5 * (dx_local * ex_prev[2] + dy_local * ey_prev[2])
    );
    auto [um, vm, p_mid] = patch.closest_uv(mid_target, prev_uv);
    Point target;
    std::pair<double, double> hint_uv = prev_uv;
    if (patch.is_inside(um, vm, 1e-4)) {
        const Vector n_mid = patch.normal(um, vm);
        const Vector ex_mid = transport_direction_plane_intersection(ex_prev, ez_prev, n_mid);
        const Vector ey_mid = vec_unit(vec_cross(n_mid, ex_mid));
        target = Point(
            p_mid[0] + 0.5 * (dx_local * ex_mid[0] + dy_local * ey_mid[0]),
            p_mid[1] + 0.5 * (dx_local * ex_mid[1] + dy_local * ey_mid[1]),
            p_mid[2] + 0.5 * (dx_local * ex_mid[2] + dy_local * ey_mid[2])
        );
        hint_uv = {um, vm};
    } else {
        target = Point(
            org[0] + dx_local * ex_prev[0] + dy_local * ey_prev[0],
            org[1] + dx_local * ex_prev[1] + dy_local * ey_prev[1],
            org[2] + dx_local * ex_prev[2] + dy_local * ey_prev[2]
        );
    }

    auto [u, v, p_proj] = patch.closest_uv(target, hint_uv);

    const Vector dp = p_proj - org;
    const double step_dist = vec_len(dp);
    const double desired = std::hypot(dx_local, dy_local);

    auto [u0, u1] = patch.domain_u();
    auto [v0, v1] = patch.domain_v();
    const bool prev_at_edge =
        (prev_uv.first <= u0 + 1e-4 || prev_uv.first >= u1 - 1e-4 ||
         prev_uv.second <= v0 + 1e-4 || prev_uv.second >= v1 - 1e-4);
    const bool at_edge = (u <= u0 + 1e-5 || u >= u1 - 1e-5 || v <= v0 + 1e-5 || v >= v1 - 1e-5);

    if (!patch.is_inside(u, v, 1e-4)) {
        return std::nullopt;
    }

    // Exact decompiled plane-plane intersection transport onto new tangent plane
    const Vector n_new = patch.normal(u, v);
    Vector ex_new = transport_direction_plane_intersection(ex_prev, ez_prev, n_new);
    if (std::abs(rel_yaw_deg) > 1e-9) {
        ex_new = vec_unit(rotate_in_plane(ex_new, n_new, rel_yaw_deg));
    }
    const Vector ey_new = vec_unit(vec_cross(n_new, ex_new));

    Point base_pt = p_proj;
    if (at_edge) {
        if (prev_at_edge) {
            return std::nullopt; // Already placed the border overshoot brick; stop marching
        }
        if (!patch.boundary_planes.empty()) {
            // Allow 1 clean tangent-extrapolated overshoot brick straddling the border so Cutter clips razor-flush!
            if (vec_len(target - p_proj) > 0.85 * desired) {
                return std::nullopt;
            }
            base_pt = target;
        } else if (step_dist < 0.65 * desired) {
            return std::nullopt;
        }
    } else if (step_dist < 0.25 * desired) {
        return std::nullopt;
    }

    const Point p_out(
        base_pt[0] + z_offset * n_new[0],
        base_pt[1] + z_offset * n_new[1],
        base_pt[2] + z_offset * n_new[2]
    );
    return std::make_pair(Xform::frame_to_world(p_out, ex_new, ey_new, n_new), std::make_pair(u, v));
}

std::optional<BrickSolid> special_brick_cut(
    const BrickSolid& keeper,
    const BrickSolid& victim,
    double mortar
) {
    const auto sat = sat_penetration(keeper, victim, 0.5 * mortar);
    if (!sat.hit || sat.penetration < 1e-5) {
        return victim;
    }

    // Decompiled SpecialBricks.py: select clashing side face of keeper, orthogonalize against victim's
    // bed normal (straight saw cut through brick thickness), anchor at keeper's face, offset by mortar.
    std::vector<Vector> normals;
    std::vector<Point> centers;
    keeper.face_normals_and_centers(normals, centers);

    const Point ck = keeper.centroid();
    const Point cv = victim.centroid();
    const Vector to_v = vec_unit(cv - ck);
    const Vector nk = vec_unit(keeper.surface_normal);

    double best_score = -1e30;
    Vector best_n = vec_unit(sat.axis);
    Point best_fc = ck;
    for (size_t i = 0; i < normals.size(); ++i) {
        if (std::abs(vec_dot(normals[i], nk)) > 0.72) continue; // skip bed/top faces
        const double sc = vec_dot(normals[i], sat.axis) + 0.35 * vec_dot(normals[i], to_v);
        if (sc > best_score) {
            best_score = sc;
            best_n = normals[i];
            best_fc = centers[i];
        }
    }

    const Vector nv = vec_unit(victim.surface_normal);
    const double proj = vec_dot(best_n, nv);
    Vector cut_n(best_n[0] - proj * nv[0], best_n[1] - proj * nv[1], best_n[2] - proj * nv[2]);
    cut_n = (vec_len(cut_n) > 1e-8) ? vec_unit(cut_n) : vec_unit(best_n);
    if (vec_dot(cut_n, sat.axis) < 0.0) {
        cut_n = Vector(-cut_n[0], -cut_n[1], -cut_n[2]);
    }

    double k_max = -1e30;
    for (const auto& v : keeper.vertices) k_max = std::max(k_max, pt_dot(v, cut_n));
    const double shift = (k_max - pt_dot(best_fc, cut_n)) + mortar;
    const Point p_cut(best_fc[0] + shift * cut_n[0], best_fc[1] + shift * cut_n[1], best_fc[2] + shift * cut_n[2]);

    // Keep side where (p - p_cut) . cut_n >= 0  <=>  (p - p_cut) . (-cut_n) <= 0
    return clip_brick_halfspace(victim, p_cut, Vector(-cut_n[0], -cut_n[1], -cut_n[2]));
}

BrickPatternMarcher::BrickPatternMarcher(
    const SurfacePatch& patch_,
    const std::array<double, 3>& brick_dims,
    double mortar_,
    int layer_,
    double z_offset_,
    bool z_centered_
)
    : patch(patch_),
      dims(brick_dims),
      mortar(mortar_),
      layer(layer_),
      z_offset(z_offset_),
      z_centered(z_centered_),
      table(neighbor_offset_table(0.5 * brick_dims[0], 0.5 * brick_dims[1], mortar_)) {}

BrickSolid BrickPatternMarcher::single_brick(
    std::pair<double, double> uv,
    double yaw_deg,
    const std::string& brick_type,
    int course_idx,
    int brick_idx
) const {
    Point p0;
    Vector eu0, ev0, n0;
    patch.frame(uv.first, uv.second, p0, eu0, ev0, n0);
    const Xform f = make_surface_brick_frame(patch, uv.first, uv.second, eu0, yaw_deg, z_offset);
    return make_box_brick(f, dims, mortar, brick_type, layer, course_idx, brick_idx, frame_col(f, 2), z_centered);
}

std::pair<std::vector<BrickSolid>, MarchingReport> BrickPatternMarcher::brick_line(
    std::pair<double, double> start_uv,
    double yaw_deg,
    int n_forward,
    int n_backward,
    int neighbor_id,
    int course_idx,
    bool auto_cut
) const {
    const int nid = std::clamp(neighbor_id, 1, 16) - 1;
    const int opp_nid = (nid + 8) % 16;

    Point p0;
    Vector eu0, ev0, n0;
    patch.frame(start_uv.first, start_uv.second, p0, eu0, ev0, n0);
    const Xform f0 = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, z_offset);

    std::vector<BrickSolid> bricks;
    SpatialRTree<int, double, 3> rtree;
    MarchingReport rep;

    auto try_add = [&](const BrickSolid& cand) {
        auto [ok, cut] = insert_with_auto_cut(bricks, rtree, cand, mortar, auto_cut);
        if (ok.has_value()) {
            auto [lo, hi] = ok->aabb_bounds();
            rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
            bricks.push_back(std::move(*ok));
            if (cut) ++rep.special_cuts;
        } else {
            ++rep.culled_overlaps;
        }
    };

    try_add(make_box_brick(f0, dims, mortar, "A", layer, course_idx, 0, frame_col(f0, 2), z_centered));

    Xform cf = f0;
    auto cuv = start_uv;
    for (int k = 1; k <= n_forward; ++k) {
        const auto& off = table[static_cast<size_t>(nid)];
        auto st = step_to_neighbor(patch, cf, cuv, off.dx, off.dy, off.rel_yaw_deg, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        try_add(make_box_brick(cf, dims, mortar, "A", layer, course_idx, k, frame_col(cf, 2), z_centered));
    }

    cf = f0;
    cuv = start_uv;
    for (int k = 1; k <= n_backward; ++k) {
        const auto& off = table[static_cast<size_t>(opp_nid)];
        auto st = step_to_neighbor(patch, cf, cuv, off.dx, off.dy, off.rel_yaw_deg, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        try_add(make_box_brick(cf, dims, mortar, "A", layer, course_idx, -k, frame_col(cf, 2), z_centered));
    }

    rep.placed = static_cast<int>(bricks.size());
    rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    return {std::move(bricks), rep};
}

std::pair<std::vector<BrickSolid>, MarchingReport> BrickPatternMarcher::smart_chain(
    const std::vector<Point>& guide_points,
    double yaw_deg,
    bool auto_cut
) const {
    std::vector<BrickSolid> bricks;
    SpatialRTree<int, double, 3> rtree;
    MarchingReport rep;
    if (guide_points.empty()) return {bricks, rep};

    auto try_add = [&](const BrickSolid& cand) {
        auto [ok, cut] = insert_with_auto_cut(bricks, rtree, cand, mortar, auto_cut);
        if (ok.has_value()) {
            auto [lo, hi] = ok->aabb_bounds();
            rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
            bricks.push_back(std::move(*ok));
            if (cut) ++rep.special_cuts;
        } else {
            ++rep.culled_overlaps;
        }
    };

    // SmartStain.py: place first brick on surface closest to guide_points[0], then transport frame
    // via plane-plane intersection to each subsequent guide point.
    auto [u0, v0, p0] = patch.closest_uv(guide_points[0]);
    Vector dir_hint;
    if (guide_points.size() >= 2) {
        dir_hint = guide_points[1] - guide_points[0];
    } else {
        Point pd;
        Vector eu, ev, nd;
        patch.frame(u0, v0, pd, eu, ev, nd);
        dir_hint = eu;
    }
    Xform cf = make_surface_brick_frame(patch, u0, v0, dir_hint, yaw_deg, z_offset);
    auto cuv = std::make_pair(u0, v0);
    try_add(make_box_brick(cf, dims, mortar, "A", layer, 0, 0, frame_col(cf, 2), z_centered));

    for (size_t i = 1; i < guide_points.size(); ++i) {
        auto [ui, vi, pi] = patch.closest_uv(guide_points[i], cuv);
        if (!patch.is_inside(ui, vi, 1e-4)) continue;
        const Vector n_new = patch.normal(ui, vi);
        const Vector ex_new = transport_direction_plane_intersection(frame_col(cf, 0), frame_col(cf, 2), n_new);
        const Vector ey_new = vec_unit(vec_cross(n_new, ex_new));
        const Point org(pi[0] + z_offset * n_new[0], pi[1] + z_offset * n_new[1], pi[2] + z_offset * n_new[2]);
        cf = Xform::frame_to_world(org, ex_new, ey_new, n_new);
        cuv = {ui, vi};
        try_add(make_box_brick(cf, dims, mortar, "A", layer, 0, static_cast<int>(i), n_new, z_centered));
    }

    rep.placed = static_cast<int>(bricks.size());
    rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    return {std::move(bricks), rep};
}

std::pair<std::vector<BrickSolid>, MarchingReport> BrickPatternMarcher::stack_bond(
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

    struct Cell { int r; int c; Xform f; std::pair<double, double> uv; };
    std::vector<Cell> row0;
    row0.push_back({0, 0, f0, start_uv});

    Xform cf = f0;
    auto cuv = start_uv;
    for (int c = 1; c <= bricks_pos; ++c) {
        auto st = step_to_neighbor(patch, cf, cuv, table[0].dx, table[0].dy, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        row0.push_back({0, c, cf, cuv});
    }
    cf = f0;
    cuv = start_uv;
    for (int c = 1; c <= bricks_neg; ++c) {
        auto st = step_to_neighbor(patch, cf, cuv, table[8].dx, table[8].dy, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        row0.push_back({0, -c, cf, cuv});
    }

    std::vector<BrickSolid> bricks;
    SpatialRTree<int, double, 3> rtree;
    MarchingReport rep;
    auto try_add = [&](const BrickSolid& cand) {
        auto [ok, cut] = insert_with_auto_cut(bricks, rtree, cand, mortar, auto_cut);
        if (ok.has_value()) {
            auto [lo, hi] = ok->aabb_bounds();
            rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
            bricks.push_back(std::move(*ok));
            if (cut) ++rep.special_cuts;
        } else {
            ++rep.culled_overlaps;
        }
    };

    for (const auto& cell : row0) {
        try_add(make_box_brick(cell.f, dims, mortar, "A", layer, 0, cell.c, frame_col(cell.f, 2), z_centered));
        Xform up_f = cell.f;
        auto up_uv = cell.uv;
        for (int r = 1; r <= courses_pos; ++r) {
            auto st = step_to_neighbor(patch, up_f, up_uv, table[4].dx, table[4].dy, 0.0, z_offset);
            if (!st.has_value()) break;
            up_f = st->first;
            up_uv = st->second;
            try_add(make_box_brick(up_f, dims, mortar, "A", layer, r, cell.c, frame_col(up_f, 2), z_centered));
        }
        Xform dn_f = cell.f;
        auto dn_uv = cell.uv;
        for (int r = 1; r <= courses_neg; ++r) {
            auto st = step_to_neighbor(patch, dn_f, dn_uv, table[12].dx, table[12].dy, 0.0, z_offset);
            if (!st.has_value()) break;
            dn_f = st->first;
            dn_uv = st->second;
            try_add(make_box_brick(dn_f, dims, mortar, "A", layer, -r, cell.c, frame_col(dn_f, 2), z_centered));
        }
    }

    rep.placed = static_cast<int>(bricks.size());
    rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    return {std::move(bricks), rep};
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
    // Decompiled StretcherBond.py topology: build Row 0 along Table #1 / #9, then march EVERY column
    // locally upward/downward alternating Table #3 (+stagger) and #7 (-stagger) — minimizing curvature drift!
    Point p0;
    Vector eu0, ev0, n0;
    patch.frame(start_uv.first, start_uv.second, p0, eu0, ev0, n0);
    const Xform f0 = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, z_offset);

    struct Cell { int c; Xform f; std::pair<double, double> uv; };
    std::vector<Cell> row0;
    row0.push_back({0, f0, start_uv});

    Xform cf = f0;
    auto cuv = start_uv;
    for (int c = 1; c <= bricks_pos; ++c) {
        auto st = step_to_neighbor(patch, cf, cuv, table[0].dx, table[0].dy, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        row0.push_back({c, cf, cuv});
    }
    cf = f0;
    cuv = start_uv;
    for (int c = 1; c <= bricks_neg; ++c) {
        auto st = step_to_neighbor(patch, cf, cuv, table[8].dx, table[8].dy, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        row0.push_back({-c, cf, cuv});
    }
    std::sort(row0.begin(), row0.end(), [](const Cell& a, const Cell& b) { return a.c < b.c; });

    std::vector<BrickSolid> candidates;
    MarchingReport rep;
    auto push_cand = [&](const BrickSolid& cand) { candidates.push_back(cand); };

    // Place Row 0 first so base course is completely intact
    for (const auto& cell : row0) {
        push_cand(make_box_brick(cell.f, dims, mortar, "A", layer, 0, cell.c, frame_col(cell.f, 2), z_centered));
    }

    // Helper to extend a row horizontally (+X via Table #1, -X via Table #9) so curved shells fill 100% wall-to-wall
    auto extend_row_to_borders = [&](std::vector<Cell>& row, int r_idx, const std::string& bt) {
        if (row.empty()) return;
        std::sort(row.begin(), row.end(), [](const Cell& a, const Cell& b) { return a.c < b.c; });
        // Extend right (+X)
        Cell rc = row.back();
        for (int k = 1; k <= 8; ++k) {
            auto st = step_to_neighbor(patch, rc.f, rc.uv, table[0].dx, table[0].dy, 0.0, z_offset);
            if (!st.has_value()) break;
            rc = {rc.c + 1, st->first, st->second};
            row.push_back(rc);
            push_cand(make_box_brick(rc.f, dims, mortar, bt, layer, r_idx, rc.c, frame_col(rc.f, 2), z_centered));
        }
        // Extend left (-X)
        Cell lc = row.front();
        for (int k = 1; k <= 8; ++k) {
            auto st = step_to_neighbor(patch, lc.f, lc.uv, table[8].dx, table[8].dy, 0.0, z_offset);
            if (!st.has_value()) break;
            lc = {lc.c - 1, st->first, st->second};
            row.push_back(lc);
            push_cand(make_box_brick(lc.f, dims, mortar, bt, layer, r_idx, lc.c, frame_col(lc.f, 2), z_centered));
        }
        std::sort(row.begin(), row.end(), [](const Cell& a, const Cell& b) { return a.c < b.c; });
    };

    // Grow +Y rows: row r steps from row r-1 alternating Table #3 (idx 2) and #7 (idx 6)
    std::vector<Cell> cur_row = row0;
    for (int r = 1; r <= courses_pos; ++r) {
        std::vector<Cell> next_row;
        const auto& off = (r % 2 == 1) ? table[2] : table[6];
        const std::string bt = (r % 2 == 0) ? "A" : "B";
        for (const auto& cell : cur_row) {
            auto st = step_to_neighbor(patch, cell.f, cell.uv, off.dx, off.dy, 0.0, z_offset);
            if (!st.has_value()) continue;
            next_row.push_back({cell.c, st->first, st->second});
            push_cand(make_box_brick(st->first, dims, mortar, bt, layer, r, cell.c, frame_col(st->first, 2), z_centered));
        }
        if (next_row.empty()) break;
        extend_row_to_borders(next_row, r, bt);
        cur_row = std::move(next_row);
    }

    // Grow -Y rows: alternating Table #15 (idx 14) and #11 (idx 10)
    cur_row = row0;
    for (int r = 1; r <= courses_neg; ++r) {
        std::vector<Cell> next_row;
        const auto& off = (r % 2 == 1) ? table[14] : table[10];
        const std::string bt = (r % 2 == 0) ? "A" : "B";
        for (const auto& cell : cur_row) {
            auto st = step_to_neighbor(patch, cell.f, cell.uv, off.dx, off.dy, 0.0, z_offset);
            if (!st.has_value()) continue;
            next_row.push_back({cell.c, st->first, st->second});
            push_cand(make_box_brick(st->first, dims, mortar, bt, layer, -r, cell.c, frame_col(st->first, 2), z_centered));
        }
        if (next_row.empty()) break;
        extend_row_to_borders(next_row, -r, bt);
        cur_row = std::move(next_row);
    }

    std::vector<BrickSolid> bricks;
    if (auto_cut) {
        // Symmetric bisect resolution via Laika SpatialRTree prevents greedy holes on K > 0 domes!
        auto [clean, crep] = CullIntersection::resolve(candidates, "bisect", mortar, true, 0.02, 4);
        bricks = std::move(clean);
        rep.culled_overlaps = crep.initial_count - crep.final_count;
        for (const auto& b : bricks) {
            if (b.clipped) ++rep.special_cuts;
        }
        rep.remaining_collisions = crep.remaining_collisions;
    } else {
        SpatialRTree<int, double, 3> rtree;
        for (const auto& cand : candidates) {
            auto [ok, cut] = insert_with_auto_cut(bricks, rtree, cand, mortar, false);
            if (ok.has_value()) {
                auto [lo, hi] = ok->aabb_bounds();
                rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
                bricks.push_back(std::move(*ok));
                (void)cut;
            } else {
                ++rep.culled_overlaps;
            }
        }
        rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    }

    rep.placed = static_cast<int>(bricks.size());
    return {std::move(bricks), rep};
}

std::pair<std::vector<BrickSolid>, MarchingReport> BrickPatternMarcher::flemish_bond(
    std::pair<double, double> start_uv,
    double yaw_deg,
    int courses_pos,
    int courses_neg,
    int units_pos,
    int units_neg,
    bool auto_cut
) const {
    // Classic Flemish bond: alternating Stretcher (L x W) and Header (W x W) per course,
    // shifted by half a Flemish module (0.5*(L + W) + d) on odd courses so headers center over stretchers.
    const std::array<double, 3> header_dims = {dims[1], dims[1], dims[2]};
    const double step_sh = 0.5 * (dims[0] + dims[1]) + mortar; // center-to-center stretcher <-> header
    const double dy_course = dims[1] + mortar;

    Point p0;
    Vector eu0, ev0, n0;
    patch.frame(start_uv.first, start_uv.second, p0, eu0, ev0, n0);
    const Xform f0 = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, z_offset);

    struct Cell { int c; bool is_hdr; Xform f; std::pair<double, double> uv; };
    std::vector<Cell> row0;
    row0.push_back({0, false, f0, start_uv});

    Xform cf = f0;
    auto cuv = start_uv;
    bool is_hdr = false;
    for (int k = 1; k <= units_pos; ++k) {
        auto st = step_to_neighbor(patch, cf, cuv, +step_sh, 0.0, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        is_hdr = !is_hdr;
        row0.push_back({k, is_hdr, cf, cuv});
    }
    cf = f0;
    cuv = start_uv;
    is_hdr = false;
    for (int k = 1; k <= units_neg; ++k) {
        auto st = step_to_neighbor(patch, cf, cuv, -step_sh, 0.0, 0.0, z_offset);
        if (!st.has_value()) break;
        cf = st->first;
        cuv = st->second;
        is_hdr = !is_hdr;
        row0.push_back({-k, is_hdr, cf, cuv});
    }
    std::sort(row0.begin(), row0.end(), [](const Cell& a, const Cell& b) { return a.c < b.c; });

    std::vector<BrickSolid> candidates;
    MarchingReport rep;
    auto push_cell = [&](const Cell& cell, int r_idx) {
        const auto& bd = cell.is_hdr ? header_dims : dims;
        candidates.push_back(make_box_brick(
            cell.f, bd, mortar, cell.is_hdr ? "H" : "S", layer, r_idx, cell.c, frame_col(cell.f, 2), z_centered
        ));
    };

    for (const auto& cell : row0) push_cell(cell, 0);

    // Extend each marched row horizontally so curved shells fill 100% wall-to-wall
    auto extend_row = [&](std::vector<Cell>& row, int r_idx) {
        if (row.empty()) return;
        std::sort(row.begin(), row.end(), [](const Cell& a, const Cell& b) { return a.c < b.c; });
        Cell rc = row.back();
        for (int k = 1; k <= 8; ++k) {
            auto st = step_to_neighbor(patch, rc.f, rc.uv, +step_sh, 0.0, 0.0, z_offset);
            if (!st.has_value()) break;
            rc = {rc.c + 1, !rc.is_hdr, st->first, st->second};
            row.push_back(rc);
            push_cell(rc, r_idx);
        }
        Cell lc = row.front();
        for (int k = 1; k <= 8; ++k) {
            auto st = step_to_neighbor(patch, lc.f, lc.uv, -step_sh, 0.0, 0.0, z_offset);
            if (!st.has_value()) break;
            lc = {lc.c - 1, !lc.is_hdr, st->first, st->second};
            row.push_back(lc);
            push_cell(lc, r_idx);
        }
        std::sort(row.begin(), row.end(), [](const Cell& a, const Cell& b) { return a.c < b.c; });
    };

    // Row-by-row geodesic marching: in Flemish bond, H centers directly over S and S over H (dx=0, dy=±(W+d))!
    std::vector<Cell> cur_row = row0;
    for (int r = 1; r <= courses_pos; ++r) {
        std::vector<Cell> next_row;
        for (const auto& cell : cur_row) {
            auto st = step_to_neighbor(patch, cell.f, cell.uv, 0.0, +dy_course, 0.0, z_offset);
            if (!st.has_value()) continue;
            Cell nc{cell.c, !cell.is_hdr, st->first, st->second};
            next_row.push_back(nc);
            push_cell(nc, r);
        }
        if (next_row.empty()) break;
        extend_row(next_row, r);
        cur_row = std::move(next_row);
    }

    cur_row = row0;
    for (int r = 1; r <= courses_neg; ++r) {
        std::vector<Cell> next_row;
        for (const auto& cell : cur_row) {
            auto st = step_to_neighbor(patch, cell.f, cell.uv, 0.0, -dy_course, 0.0, z_offset);
            if (!st.has_value()) continue;
            Cell nc{cell.c, !cell.is_hdr, st->first, st->second};
            next_row.push_back(nc);
            push_cell(nc, -r);
        }
        if (next_row.empty()) break;
        extend_row(next_row, -r);
        cur_row = std::move(next_row);
    }

    std::vector<BrickSolid> bricks;
    if (auto_cut) {
        // Symmetric bisect resolution via Laika SpatialRTree prevents greedy interior holes on K > 0 domes!
        auto [clean, crep] = CullIntersection::resolve(candidates, "bisect", mortar, true, 0.02, 4);
        bricks = std::move(clean);
        rep.culled_overlaps = crep.initial_count - crep.final_count;
        for (const auto& b : bricks) {
            if (b.clipped) ++rep.special_cuts;
        }
        rep.remaining_collisions = crep.remaining_collisions;
    } else {
        SpatialRTree<int, double, 3> rtree;
        for (const auto& cand : candidates) {
            auto [ok, cut] = insert_with_auto_cut(bricks, rtree, cand, mortar, false);
            if (ok.has_value()) {
                auto [lo, hi] = ok->aabb_bounds();
                rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
                bricks.push_back(std::move(*ok));
                (void)cut;
            } else {
                ++rep.culled_overlaps;
            }
        }
        rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    }

    rep.placed = static_cast<int>(bricks.size());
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

    std::vector<BrickSolid> candidates;
    MarchingReport rep;
    auto push_cand = [&](BrickSolid&& cand) {
        candidates.push_back(std::move(cand));
    };

    const int half_cols = n_cols / 2;
    for (const auto& sd : seeds) {
        push_cand(make_box_brick(sd.f, dims, mortar, "A", layer, sd.idx, 0, frame_col(sd.f, 2), z_centered));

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
            push_cand(make_box_brick(cf, dims, mortar, is_h ? "B" : "A", layer, sd.idx, k, frame_col(cf, 2), z_centered));
            is_h = !is_h;
        }

        // Exact 180-deg collinear backward zigzag: Table #10 (idx 9) and Table #6 (idx 5)
        cf = sd.f;
        cuv = sd.uv;
        is_h = true;
        for (int k = 1; k < n_cols - half_cols; ++k) {
            auto st = is_h
                ? step_to_neighbor(patch, cf, cuv, table[9].dx, table[9].dy, +90.0, z_offset)
                : step_to_neighbor(patch, cf, cuv, table[5].dx, table[5].dy, -90.0, z_offset);
            if (!st.has_value()) break;
            cf = st->first;
            cuv = st->second;
            push_cand(make_box_brick(cf, dims, mortar, is_h ? "B" : "A", layer, sd.idx, -k, frame_col(cf, 2), z_centered));
            is_h = !is_h;
        }
    }

    std::vector<BrickSolid> bricks;
    if (auto_cut) {
        auto [clean, crep] = CullIntersection::resolve(candidates, "bisect", mortar, true, 0.02, 4);
        bricks = std::move(clean);
        rep.culled_overlaps = crep.initial_count - crep.final_count;
        for (const auto& b : bricks) {
            if (b.clipped) ++rep.special_cuts;
        }
        rep.remaining_collisions = crep.remaining_collisions;
    } else {
        SpatialRTree<int, double, 3> rtree;
        for (const auto& cand : candidates) {
            auto [ok, cut] = insert_with_auto_cut(bricks, rtree, cand, mortar, false);
            if (ok.has_value()) {
                auto [lo, hi] = ok->aabb_bounds();
                rtree.insert(lo.data(), hi.data(), static_cast<int>(bricks.size()));
                bricks.push_back(std::move(*ok));
                (void)cut;
            } else {
                ++rep.culled_overlaps;
            }
        }
        rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
    }

    rep.placed = static_cast<int>(bricks.size());
    return {std::move(bricks), rep};
}

} // namespace stereotomy
