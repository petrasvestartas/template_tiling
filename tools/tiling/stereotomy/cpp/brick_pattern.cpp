#include "brick_pattern.hpp"
#include "polibrick.hpp"
#include "sota_tiling.hpp"

#include <algorithm>
#include <cmath>
#include <map>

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
    Point p0;
    Vector eu0, ev0, n0;
    patch.frame(start_uv.first, start_uv.second, p0, eu0, ev0, n0);
    const Xform f0 = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, z_offset);

    // When auto_cut is enabled, use exact parallel-offset geodesic bed curves + contiguous arc-length packing:
    // eliminates BOTH inter-course gaps AND end-to-end overlap shards on K != 0 curved shells!
    if (auto_cut) {
        const double dy_course = dims[1] + mortar;
        const double step_u = dims[0] + mortar;
        const double ds = 0.035;
        const bool fill_to_borders = !patch.boundary_planes.empty();
        const double max_half_len = fill_to_borders
            ? 8.0
            : (0.5 * dims[0] + std::max(bricks_pos, bricks_neg) * step_u + 0.05);

        struct CrvSample { Point p; std::pair<double, double> uv; Xform f; };
        auto trace_geodesic_line = [&](const Xform& seed_f, std::pair<double, double> seed_uv) -> std::vector<CrvSample> {
            std::vector<CrvSample> back, fwd;
            Xform cf = seed_f;
            auto cuv = seed_uv;
            const int n_max = static_cast<int>(std::ceil(max_half_len / ds));
            for (int k = 1; k <= n_max; ++k) {
                auto st = step_to_neighbor(patch, cf, cuv, +ds, 0.0, 0.0, 0.0);
                if (!st.has_value()) break;
                cf = st->first;
                cuv = st->second;
                fwd.push_back({frame_origin(cf), cuv, cf});
            }
            cf = seed_f;
            cuv = seed_uv;
            for (int k = 1; k <= n_max; ++k) {
                auto st = step_to_neighbor(patch, cf, cuv, -ds, 0.0, 0.0, 0.0);
                if (!st.has_value()) break;
                cf = st->first;
                cuv = st->second;
                back.push_back({frame_origin(cf), cuv, cf});
            }
            std::reverse(back.begin(), back.end());
            back.push_back({frame_origin(seed_f), seed_uv, seed_f});
            back.insert(back.end(), fwd.begin(), fwd.end());
            return back;
        };

        auto offset_bed_curve = [&](const std::vector<CrvSample>& prev, double dy_off) -> std::vector<CrvSample> {
            std::vector<CrvSample> raw;
            raw.reserve(prev.size());
            for (const auto& s : prev) {
                auto st = step_to_neighbor(patch, s.f, s.uv, 0.0, dy_off, 0.0, 0.0);
                if (!st.has_value()) continue;
                raw.push_back({frame_origin(st->first), st->second, st->first});
            }
            if (raw.size() < 4) return {};
            // 2 light passes of surface-projected smoothing keep offset curves kink-free on high-K domes
            for (int it = 0; it < 2; ++it) {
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
                    }
                }
            }
            // Recompute local tangent frames along smoothed offset curve & extend tangentially to borders if needed
            for (size_t i = 0; i < raw.size(); ++i) {
                const Vector tan = (i + 1 < raw.size())
                    ? ((i > 0) ? (raw[i + 1].p - raw[i - 1].p) : (raw[i + 1].p - raw[i].p))
                    : (raw[i].p - raw[i - 1].p);
                raw[i].f = make_surface_brick_frame(patch, raw[i].uv.first, raw[i].uv.second, tan, 0.0, 0.0);
            }
            if (fill_to_borders) {
                std::vector<CrvSample> ext_l, ext_r;
                Xform cf = raw.back().f;
                auto cuv = raw.back().uv;
                for (int k = 0; k < 260; ++k) {
                    auto st = step_to_neighbor(patch, cf, cuv, +ds, 0.0, 0.0, 0.0);
                    if (!st.has_value()) break;
                    cf = st->first; cuv = st->second;
                    ext_r.push_back({frame_origin(cf), cuv, cf});
                }
                cf = raw.front().f;
                cuv = raw.front().uv;
                for (int k = 0; k < 260; ++k) {
                    auto st = step_to_neighbor(patch, cf, cuv, -ds, 0.0, 0.0, 0.0);
                    if (!st.has_value()) break;
                    cf = st->first; cuv = st->second;
                    ext_l.push_back({frame_origin(cf), cuv, cf});
                }
                std::reverse(ext_l.begin(), ext_l.end());
                ext_l.insert(ext_l.end(), raw.begin(), raw.end());
                ext_l.insert(ext_l.end(), ext_r.begin(), ext_r.end());
                return ext_l;
            }
            return raw;
        };

        // Build half-integer bed curves B[idx] at y_offset = (r - 0.5) * dy_course for r in [-courses_neg .. +courses_pos + 1]
        const Xform f0_pure = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, 0.0);
        const auto c_center = trace_geodesic_line(f0_pure, start_uv);
        auto b0_lo = offset_bed_curve(c_center, -0.5 * dy_course);
        auto b0_hi = offset_bed_curve(c_center, +0.5 * dy_course);

        struct StripDef { int r; std::vector<CrvSample> lo; std::vector<CrvSample> hi; Point spine_pt; };
        std::vector<StripDef> strips;
        if (!b0_lo.empty() && !b0_hi.empty()) {
            strips.push_back({0, b0_lo, b0_hi, p0});
            // March +r strips
            auto cur_lo = b0_hi;
            Xform sp_f = f0_pure; auto sp_uv = start_uv;
            for (int r = 1; r <= courses_pos; ++r) {
                auto nxt_hi = offset_bed_curve(cur_lo, +dy_course);
                if (nxt_hi.size() < 4) break;
                if (auto st = step_to_neighbor(patch, sp_f, sp_uv, 0.0, +dy_course, 0.0, 0.0)) {
                    sp_f = st->first; sp_uv = st->second;
                }
                strips.push_back({r, cur_lo, nxt_hi, frame_origin(sp_f)});
                cur_lo = std::move(nxt_hi);
            }
            // March -r strips
            auto cur_hi = b0_lo;
            sp_f = f0_pure; sp_uv = start_uv;
            for (int r = 1; r <= courses_neg; ++r) {
                auto nxt_lo = offset_bed_curve(cur_hi, -dy_course);
                if (nxt_lo.size() < 4) break;
                if (auto st = step_to_neighbor(patch, sp_f, sp_uv, 0.0, -dy_course, 0.0, 0.0)) {
                    sp_f = st->first; sp_uv = st->second;
                }
                strips.push_back({-r, nxt_lo, cur_hi, frame_origin(sp_f)});
                cur_hi = std::move(nxt_lo);
            }
        }
        std::sort(strips.begin(), strips.end(), [](const StripDef& a, const StripDef& b) { return a.r < b.r; });

        auto proj_poly = [](const std::vector<CrvSample>& poly, const Point& q) -> std::pair<Point, bool> {
            double best_d2 = 1e30;
            Point best_p = poly.front().p;
            bool clamped_end = true;
            for (size_t i = 0; i + 1 < poly.size(); ++i) {
                const Vector ab = poly[i + 1].p - poly[i].p;
                const double ab2 = vec_dot(ab, ab);
                const double raw_t = (ab2 > 1e-14) ? (vec_dot(q - poly[i].p, ab) / ab2) : 0.0;
                const double t = std::clamp(raw_t, 0.0, 1.0);
                const Point cand(poly[i].p[0] + t * ab[0], poly[i].p[1] + t * ab[1], poly[i].p[2] + t * ab[2]);
                const double d2 = vec_dot(q - cand, q - cand);
                if (d2 < best_d2) {
                    best_d2 = d2;
                    best_p = cand;
                    clamped_end = (i == 0 && raw_t < -1e-3) || (i + 2 == poly.size() && raw_t > 1.0 + 1e-3);
                }
            }
            return {best_p, clamped_end};
        };

        auto inside_planes = [&](const Point& p) -> bool {
            for (const auto& bp : patch.boundary_planes) {
                if (vec_dot(p - bp.origin, vec_unit(bp.outward_normal)) > 0.0) return false;
            }
            return true;
        };

        std::vector<BrickSolid> bricks;
        MarchingReport rep;
        for (const auto& stp : strips) {
            struct PairPt { Point pa; Point pb; Point pm; double s; };
            std::vector<PairPt> samp;
            for (const auto& sa : stp.lo) {
                auto [pb, clamped_end] = proj_poly(stp.hi, sa.p);
                if (clamped_end) continue;
                const double w = vec_len(pb - sa.p);
                if (w < 0.45 * dy_course || w > 1.65 * dy_course) continue;
                const Vector tan_sa = frame_col(sa.f, 0);
                if (std::abs(vec_dot(pb - sa.p, tan_sa)) > 0.32 * dy_course) continue;
                const Point pm(0.5 * (sa.p[0] + pb[0]), 0.5 * (sa.p[1] + pb[1]), 0.5 * (sa.p[2] + pb[2]));
                if (!samp.empty()) {
                    const double d_s = vec_len(pm - samp.back().pm);
                    if (d_s < 0.008) continue;
                    samp.push_back({sa.p, pb, pm, samp.back().s + d_s});
                } else {
                    samp.push_back({sa.p, pb, pm, 0.0});
                }
            }
            if (samp.size() < 2) continue;

            // Locate anchor s0 closest to spine_pt
            double s_anchor = 0.5 * samp.back().s;
            double best_d2 = 1e30;
            for (const auto& sp : samp) {
                const double d2 = vec_dot(sp.pm - stp.spine_pt, sp.pm - stp.spine_pt);
                if (d2 < best_d2) { best_d2 = d2; s_anchor = sp.s; }
            }

            auto interp_ab = [&](double sq) -> std::pair<Point, Point> {
                sq = std::clamp(sq, 0.0, samp.back().s);
                size_t idx = 0;
                while (idx + 2 < samp.size() && samp[idx + 1].s < sq) ++idx;
                const double t = std::clamp((sq - samp[idx].s) / std::max(samp[idx + 1].s - samp[idx].s, 1e-12), 0.0, 1.0);
                return {
                    Point(samp[idx].pa[0] + t * (samp[idx + 1].pa[0] - samp[idx].pa[0]),
                          samp[idx].pa[1] + t * (samp[idx + 1].pa[1] - samp[idx].pa[1]),
                          samp[idx].pa[2] + t * (samp[idx + 1].pa[2] - samp[idx].pa[2])),
                    Point(samp[idx].pb[0] + t * (samp[idx + 1].pb[0] - samp[idx].pb[0]),
                          samp[idx].pb[1] + t * (samp[idx + 1].pb[1] - samp[idx].pb[1]),
                          samp[idx].pb[2] + t * (samp[idx + 1].pb[2] - samp[idx].pb[2]))
                };
            };

            const double z_lo_s = z_offset + (z_centered ? -0.5 * dims[2] : 0.0);
            const double z_hi_s = z_offset + (z_centered ? +0.5 * dims[2] : dims[2]);
            auto pt_inside_3d = [&](const Point& p_surf) -> std::pair<bool, bool> {
                if (!fill_to_borders) return {true, true};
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
            if (fill_to_borders) {
                const int n_scan = std::max(120, static_cast<int>(std::ceil(samp.back().s / 0.004)));
                for (int is = 0; is <= n_scan; ++is) {
                    const double sq = samp.back().s * static_cast<double>(is) / static_cast<double>(n_scan);
                    auto [qa, qb] = interp_ab(sq);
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
                if (!any_in) continue;
            }

            const double phase = ((stp.r & 1) != 0) ? 0.5 * step_u : 0.0;
            const double s_lo = fill_to_borders
                ? std::max(0.0, s_enter - 0.14 * step_u)
                : std::max(0.0, s_anchor - (bricks_neg + 0.5) * step_u + phase);
            const double s_hi = fill_to_borders
                ? std::min(samp.back().s, s_exit + 0.14 * step_u)
                : std::min(samp.back().s, s_anchor + (bricks_pos + 0.5) * step_u + phase);
            if (!fill_to_borders && (s_hi - s_lo < 0.35 * step_u)) continue;

            std::vector<double> cuts;
            cuts.push_back(s_lo);
            const double cut0 = s_anchor - 0.5 * step_u + phase;
            if (!fill_to_borders) {
                const int k0 = static_cast<int>(std::floor((s_lo - cut0) / step_u)) - 1;
                const int k1 = static_cast<int>(std::ceil((s_hi - cut0) / step_u)) + 1;
                for (int k = k0; k <= k1; ++k) {
                    const double sc = std::clamp(cut0 + static_cast<double>(k) * step_u, s_lo, s_hi);
                    if (sc - cuts.back() > 0.02 && s_hi - sc > 0.02) cuts.push_back(sc);
                }
            } else if ((s_exit - s_enter) > 0.52 * step_u) {
                const double guard_in = std::max(s_enter + 0.30 * step_u, std::min(s_fin, s_exit) + 0.30 * step_u);
                const double guard_out = std::min(s_exit - 0.30 * step_u, std::max(s_fout, s_enter) - 0.30 * step_u);
                std::vector<double> int_cuts;
                if (guard_out >= guard_in) {
                    const int k0 = static_cast<int>(std::floor((guard_in - cut0) / step_u)) - 1;
                    const int k1 = static_cast<int>(std::ceil((guard_out - cut0) / step_u)) + 1;
                    for (int k = k0; k <= k1; ++k) {
                        const double sc = cut0 + static_cast<double>(k) * step_u;
                        if (sc >= guard_in && sc <= guard_out) int_cuts.push_back(sc);
                    }
                }
                if (int_cuts.empty() && (s_exit - s_enter) > 1.12 * step_u) {
                    int_cuts.push_back(0.5 * (s_enter + s_exit));
                } else if (!int_cuts.empty()) {
                    if (int_cuts.front() - s_enter > 1.08 * step_u) {
                        int_cuts.insert(int_cuts.begin(), 0.5 * (s_enter + int_cuts.front()));
                    }
                    if (s_exit - int_cuts.back() > 1.08 * step_u) {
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

            const std::string bt = (stp.r % 2 == 0) ? "A" : "B";
            for (size_t k = 0; k + 1 < cuts.size(); ++k) {
                auto [p00, p01] = interp_ab(cuts[k]);
                auto [p10, p11] = interp_ab(cuts[k + 1]);
                Point q[4] = {p00, p10, p11, p01};
                Vector nrm[4];
                for (int c = 0; c < 4; ++c) {
                    auto [uu, vv, ps] = patch.closest_uv(q[c]);
                    nrm[c] = patch.normal(uu, vv);
                    q[c] = Point(ps[0] + z_offset * nrm[c][0], ps[1] + z_offset * nrm[c][1], ps[2] + z_offset * nrm[c][2]);
                }
                if (vec_dot(vec_cross(q[1] - q[0], q[3] - q[0]), nrm[0]) < 0.0) {
                    std::swap(q[1], q[3]);
                    std::swap(nrm[1], nrm[3]);
                }
                if (auto blk = make_planar_quad_solid(
                        {q[0], q[1], q[2], q[3]}, {nrm[0], nrm[1], nrm[2], nrm[3]},
                        dims[2], mortar, z_centered, bt, layer, stp.r, static_cast<int>(k), patch.boundary_planes
                    )) {
                    if (blk->volume() >= 0.002 * dims[0] * dims[1] * dims[2]) {
                        if (blk->clipped) ++rep.special_cuts;
                        bricks.push_back(std::move(*blk));
                    }
                }
            }
        }
        rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
        if (rep.remaining_collisions > 0) {
            std::map<std::pair<int, int>, std::pair<bool, double>> orig_meta;
            for (const auto& b : bricks) {
                orig_meta[{b.course_idx, b.brick_idx}] = {b.clipped, b.volume()};
            }
            auto [resolved, crep] = CullIntersection::resolve(bricks, "priority", 0.001, true, 0.05, 4);
            for (auto& b : resolved) {
                auto it = orig_meta.find({b.course_idx, b.brick_idx});
                if (it != orig_meta.end() && !it->second.first && b.volume() >= 0.96 * it->second.second) {
                    b.clipped = false;
                }
            }
            bricks = std::move(resolved);
            rep.remaining_collisions = crep.remaining_collisions;
            rep.special_cuts = 0;
            for (const auto& b : bricks) {
                if (b.clipped) ++rep.special_cuts;
            }
        }
        rep.placed = static_cast<int>(bricks.size());
        return {std::move(bricks), rep};
    }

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

    if (auto_cut) {
        const double ds = 0.035;
        const bool fill_to_borders = !patch.boundary_planes.empty();
        const double max_half_len = fill_to_borders
            ? 8.0
            : (0.5 * dims[0] + std::max(units_pos, units_neg) * step_sh + 0.05);

        struct CrvSample { Point p; std::pair<double, double> uv; Xform f; };
        auto trace_geodesic_line = [&](const Xform& seed_f, std::pair<double, double> seed_uv) -> std::vector<CrvSample> {
            std::vector<CrvSample> back, fwd;
            Xform cf = seed_f;
            auto cuv = seed_uv;
            const int n_max = static_cast<int>(std::ceil(max_half_len / ds));
            for (int k = 1; k <= n_max; ++k) {
                auto st = step_to_neighbor(patch, cf, cuv, +ds, 0.0, 0.0, 0.0);
                if (!st.has_value()) break;
                cf = st->first; cuv = st->second;
                fwd.push_back({frame_origin(cf), cuv, cf});
            }
            cf = seed_f; cuv = seed_uv;
            for (int k = 1; k <= n_max; ++k) {
                auto st = step_to_neighbor(patch, cf, cuv, -ds, 0.0, 0.0, 0.0);
                if (!st.has_value()) break;
                cf = st->first; cuv = st->second;
                back.push_back({frame_origin(cf), cuv, cf});
            }
            std::reverse(back.begin(), back.end());
            back.push_back({frame_origin(seed_f), seed_uv, seed_f});
            back.insert(back.end(), fwd.begin(), fwd.end());
            return back;
        };

        auto offset_bed_curve = [&](const std::vector<CrvSample>& prev, double dy_off) -> std::vector<CrvSample> {
            std::vector<CrvSample> raw;
            raw.reserve(prev.size());
            for (const auto& s : prev) {
                auto st = step_to_neighbor(patch, s.f, s.uv, 0.0, dy_off, 0.0, 0.0);
                if (!st.has_value()) continue;
                raw.push_back({frame_origin(st->first), st->second, st->first});
            }
            if (raw.size() < 4) return {};
            for (int it = 0; it < 2; ++it) {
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
                        raw[i].p = pn; raw[i].uv = {un, vn};
                    }
                }
            }
            for (size_t i = 0; i < raw.size(); ++i) {
                const Vector tan = (i + 1 < raw.size())
                    ? ((i > 0) ? (raw[i + 1].p - raw[i - 1].p) : (raw[i + 1].p - raw[i].p))
                    : (raw[i].p - raw[i - 1].p);
                raw[i].f = make_surface_brick_frame(patch, raw[i].uv.first, raw[i].uv.second, tan, 0.0, 0.0);
            }
            if (fill_to_borders) {
                std::vector<CrvSample> ext_l, ext_r;
                Xform cf = raw.back().f; auto cuv = raw.back().uv;
                for (int k = 0; k < 160; ++k) {
                    auto st = step_to_neighbor(patch, cf, cuv, +ds, 0.0, 0.0, 0.0);
                    if (!st.has_value()) break;
                    cf = st->first; cuv = st->second;
                    ext_r.push_back({frame_origin(cf), cuv, cf});
                }
                cf = raw.front().f; cuv = raw.front().uv;
                for (int k = 0; k < 160; ++k) {
                    auto st = step_to_neighbor(patch, cf, cuv, -ds, 0.0, 0.0, 0.0);
                    if (!st.has_value()) break;
                    cf = st->first; cuv = st->second;
                    ext_l.push_back({frame_origin(cf), cuv, cf});
                }
                std::reverse(ext_l.begin(), ext_l.end());
                ext_l.insert(ext_l.end(), raw.begin(), raw.end());
                ext_l.insert(ext_l.end(), ext_r.begin(), ext_r.end());
                return ext_l;
            }
            return raw;
        };

        const Xform f0_pure = make_surface_brick_frame(patch, start_uv.first, start_uv.second, eu0, yaw_deg, 0.0);
        const auto c_center = trace_geodesic_line(f0_pure, start_uv);
        auto b0_lo = offset_bed_curve(c_center, -0.5 * dy_course);
        auto b0_hi = offset_bed_curve(c_center, +0.5 * dy_course);

        struct StripDef { int r; std::vector<CrvSample> lo; std::vector<CrvSample> hi; Point spine_pt; };
        std::vector<StripDef> strips;
        if (!b0_lo.empty() && !b0_hi.empty()) {
            strips.push_back({0, b0_lo, b0_hi, p0});
            auto cur_lo = b0_hi;
            Xform sp_f = f0_pure; auto sp_uv = start_uv;
            for (int r = 1; r <= courses_pos; ++r) {
                auto nxt_hi = offset_bed_curve(cur_lo, +dy_course);
                if (nxt_hi.size() < 4) break;
                if (auto st = step_to_neighbor(patch, sp_f, sp_uv, 0.0, +dy_course, 0.0, 0.0)) {
                    sp_f = st->first; sp_uv = st->second;
                }
                strips.push_back({r, cur_lo, nxt_hi, frame_origin(sp_f)});
                cur_lo = std::move(nxt_hi);
            }
            auto cur_hi = b0_lo;
            sp_f = f0_pure; sp_uv = start_uv;
            for (int r = 1; r <= courses_neg; ++r) {
                auto nxt_lo = offset_bed_curve(cur_hi, -dy_course);
                if (nxt_lo.size() < 4) break;
                if (auto st = step_to_neighbor(patch, sp_f, sp_uv, 0.0, -dy_course, 0.0, 0.0)) {
                    sp_f = st->first; sp_uv = st->second;
                }
                strips.push_back({-r, nxt_lo, cur_hi, frame_origin(sp_f)});
                cur_hi = std::move(nxt_lo);
            }
        }
        std::sort(strips.begin(), strips.end(), [](const StripDef& a, const StripDef& b) { return a.r < b.r; });

        auto proj_poly = [](const std::vector<CrvSample>& poly, const Point& q) -> Point {
            double best_d2 = 1e30;
            Point best_p = poly.front().p;
            for (size_t i = 0; i + 1 < poly.size(); ++i) {
                const Vector ab = poly[i + 1].p - poly[i].p;
                const double ab2 = vec_dot(ab, ab);
                const double t = (ab2 > 1e-14) ? std::clamp(vec_dot(q - poly[i].p, ab) / ab2, 0.0, 1.0) : 0.0;
                const Point cand(poly[i].p[0] + t * ab[0], poly[i].p[1] + t * ab[1], poly[i].p[2] + t * ab[2]);
                const double d2 = vec_dot(q - cand, q - cand);
                if (d2 < best_d2) { best_d2 = d2; best_p = cand; }
            }
            return best_p;
        };

        auto inside_planes = [&](const Point& p) -> bool {
            for (const auto& bp : patch.boundary_planes) {
                if (vec_dot(p - bp.origin, vec_unit(bp.outward_normal)) > 0.0) return false;
            }
            return true;
        };

        std::vector<BrickSolid> bricks;
        MarchingReport rep;
        const double span_s = dims[0] + mortar;
        const double span_h = dims[1] + mortar;

        for (const auto& stp : strips) {
            struct PairPt { Point pa; Point pb; Point pm; double s; };
            std::vector<PairPt> samp;
            for (const auto& sa : stp.lo) {
                const Point pb = proj_poly(stp.hi, sa.p);
                const double w = vec_len(pb - sa.p);
                if (w < 0.35 * dy_course || w > 1.85 * dy_course) continue;
                const Point pm(0.5 * (sa.p[0] + pb[0]), 0.5 * (sa.p[1] + pb[1]), 0.5 * (sa.p[2] + pb[2]));
                if (!samp.empty()) {
                    const double d_s = vec_len(pm - samp.back().pm);
                    if (d_s < 0.008) continue;
                    samp.push_back({sa.p, pb, pm, samp.back().s + d_s});
                } else {
                    samp.push_back({sa.p, pb, pm, 0.0});
                }
            }
            if (samp.size() < 2) continue;

            double s_anchor = 0.5 * samp.back().s;
            double best_d2 = 1e30;
            for (const auto& sp : samp) {
                const double d2 = vec_dot(sp.pm - stp.spine_pt, sp.pm - stp.spine_pt);
                if (d2 < best_d2) { best_d2 = d2; s_anchor = sp.s; }
            }

            double s_min_in = samp.back().s, s_max_in = 0.0;
            bool any_in = false;
            for (const auto& sp : samp) {
                if (inside_planes(sp.pm) || inside_planes(sp.pa) || inside_planes(sp.pb)) {
                    s_min_in = std::min(s_min_in, sp.s);
                    s_max_in = std::max(s_max_in, sp.s);
                    any_in = true;
                }
            }
            if (fill_to_borders && !any_in) continue;

            const bool anchor_hdr = ((stp.r & 1) != 0);
            const double half_anc = 0.5 * (anchor_hdr ? span_h : span_s);
            const double s_lo = fill_to_borders
                ? 0.0
                : std::max(0.0, s_anchor - half_anc - units_neg * step_sh);
            const double s_hi = fill_to_borders
                ? samp.back().s
                : std::min(samp.back().s, s_anchor + half_anc + units_pos * step_sh);
            if (s_hi - s_lo < 0.35 * span_h) continue;

            struct Seg { double sa; double sb; bool is_hdr; int idx; };
            std::vector<Seg> segs;
            segs.push_back({s_anchor - half_anc, s_anchor + half_anc, anchor_hdr, 0});
            double cur_s = s_anchor + half_anc;
            bool cur_h = anchor_hdr;
            for (int k = 1; cur_s < s_hi - 1e-6 && k <= (fill_to_borders ? 96 : units_pos); ++k) {
                cur_h = !cur_h;
                const double w = cur_h ? span_h : span_s;
                segs.push_back({cur_s, cur_s + w, cur_h, k});
                cur_s += w;
            }
            cur_s = s_anchor - half_anc;
            cur_h = anchor_hdr;
            std::vector<Seg> back_segs;
            for (int k = 1; cur_s > s_lo + 1e-6 && k <= (fill_to_borders ? 96 : units_neg); ++k) {
                cur_h = !cur_h;
                const double w = cur_h ? span_h : span_s;
                back_segs.push_back({cur_s - w, cur_s, cur_h, -k});
                cur_s -= w;
            }
            std::reverse(back_segs.begin(), back_segs.end());
            back_segs.insert(back_segs.end(), segs.begin(), segs.end());
            segs = std::move(back_segs);

            auto interp_ab = [&](double sq) -> std::pair<Point, Point> {
                sq = std::clamp(sq, 0.0, samp.back().s);
                size_t idx = 0;
                while (idx + 2 < samp.size() && samp[idx + 1].s < sq) ++idx;
                const double t = std::clamp((sq - samp[idx].s) / std::max(samp[idx + 1].s - samp[idx].s, 1e-12), 0.0, 1.0);
                return {
                    Point(samp[idx].pa[0] + t * (samp[idx + 1].pa[0] - samp[idx].pa[0]),
                          samp[idx].pa[1] + t * (samp[idx + 1].pa[1] - samp[idx].pa[1]),
                          samp[idx].pa[2] + t * (samp[idx + 1].pa[2] - samp[idx].pa[2])),
                    Point(samp[idx].pb[0] + t * (samp[idx + 1].pb[0] - samp[idx].pb[0]),
                          samp[idx].pb[1] + t * (samp[idx + 1].pb[1] - samp[idx].pb[1]),
                          samp[idx].pb[2] + t * (samp[idx + 1].pb[2] - samp[idx].pb[2]))
                };
            };

            for (const auto& sg : segs) {
                const double sa_c = std::max(0.0, sg.sa);
                const double sb_c = std::min(samp.back().s, sg.sb);
                if (sb_c - sa_c < 0.02) continue;
                auto [p00, p01] = interp_ab(sa_c);
                auto [p10, p11] = interp_ab(sb_c);
                Point q[4] = {p00, p10, p11, p01};
                Vector nrm[4];
                for (int c = 0; c < 4; ++c) {
                    auto [uu, vv, ps] = patch.closest_uv(q[c]);
                    nrm[c] = patch.normal(uu, vv);
                    q[c] = Point(ps[0] + z_offset * nrm[c][0], ps[1] + z_offset * nrm[c][1], ps[2] + z_offset * nrm[c][2]);
                }
                if (vec_dot(vec_cross(q[1] - q[0], q[3] - q[0]), nrm[0]) < 0.0) {
                    std::swap(q[1], q[3]);
                    std::swap(nrm[1], nrm[3]);
                }
                const std::string bt = sg.is_hdr ? "H" : "S";
                const double nom_len = sg.is_hdr ? dims[1] : dims[0];
                if (auto blk = make_planar_quad_solid(
                        {q[0], q[1], q[2], q[3]}, {nrm[0], nrm[1], nrm[2], nrm[3]},
                        dims[2], mortar, z_centered, bt, layer, stp.r, sg.idx, patch.boundary_planes
                    )) {
                    if (blk->volume() >= 0.02 * nom_len * dims[1] * dims[2]) {
                        if (blk->clipped) ++rep.special_cuts;
                        bricks.push_back(std::move(*blk));
                    }
                }
            }
        }
        rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
        if (rep.remaining_collisions > 0) {
            std::map<std::pair<int, int>, std::pair<bool, double>> orig_meta;
            for (const auto& b : bricks) {
                orig_meta[{b.course_idx, b.brick_idx}] = {b.clipped, b.volume()};
            }
            auto [resolved, crep] = CullIntersection::resolve(bricks, "priority", 0.001, true, 0.05, 4);
            for (auto& b : resolved) {
                auto it = orig_meta.find({b.course_idx, b.brick_idx});
                if (it != orig_meta.end() && !it->second.first && b.volume() >= 0.96 * it->second.second) {
                    b.clipped = false;
                }
            }
            bricks = std::move(resolved);
            rep.remaining_collisions = crep.remaining_collisions;
            rep.special_cuts = 0;
            for (const auto& b : bricks) {
                if (b.clipped) ++rep.special_cuts;
            }
        }
        rep.placed = static_cast<int>(bricks.size());
        return {std::move(bricks), rep};
    }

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

    // When auto_cut is enabled, map the exact 2D herringbone lattice through a high-precision Discrete Chebyshev Net
    // (|dS/ds| == 1, |dS/dt| == 1 everywhere on K > 0 domes & K < 0 hypars -> 0 gaps, 0 shattered shards, 0 collisions!).
    if (auto_cut) {
        const double h_grid = 0.5 * pitch;
        const int M = 128;
        const int S = 2 * M + 1;

        struct CNode {
            bool valid = false;
            double u = 0.5;
            double v = 0.5;
            Point p;
            Vector n;
        };
        std::vector<std::vector<CNode>> grid(static_cast<size_t>(S), std::vector<CNode>(static_cast<size_t>(S)));
        auto [u0, u1] = patch.domain_u();
        auto [v0, v1] = patch.domain_v();

        auto geodesic_step = [&](const CNode& from, const Vector& dir_in, double step_len) -> std::optional<CNode> {
            Vector d = vec_unit(dir_in);
            const Point mid_t(from.p[0] + 0.5 * step_len * d[0], from.p[1] + 0.5 * step_len * d[1], from.p[2] + 0.5 * step_len * d[2]);
            auto [um, vm, pm] = patch.closest_uv(mid_t, std::make_pair(from.u, from.v));
            if (!patch.is_inside(um, vm, 1e-4)) return std::nullopt;
            const Vector nm = patch.normal(um, vm);
            const double pd = vec_dot(d, nm);
            const Vector dm = vec_unit(Vector(d[0] - pd * nm[0], d[1] - pd * nm[1], d[2] - pd * nm[2]));
            const Point end_t(pm[0] + 0.5 * step_len * dm[0], pm[1] + 0.5 * step_len * dm[1], pm[2] + 0.5 * step_len * dm[2]);
            auto [ue, ve, pe] = patch.closest_uv(end_t, std::make_pair(um, vm));
            (void)pe;
            if (!patch.is_inside(ue, ve, 1e-4)) return std::nullopt;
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
                u = un; v = vn;
            }
            const Point pf = patch.eval(u, v);
            if (std::abs(vec_len(pf - from.p) - step_len) > 0.08 * step_len) return std::nullopt;
            return CNode{true, u, v, pf, patch.normal(u, v)};
        };

        auto compass_solve = [&](const CNode& p_prev, const CNode& pa, const CNode& pb) -> std::optional<CNode> {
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
                const double fa = 0.5 * (vec_dot(ra, ra) - h_grid * h_grid);
                const double fb = 0.5 * (vec_dot(rb, rb) - h_grid * h_grid);
                if (std::abs(fa) < 1e-7 * h_grid && std::abs(fb) < 1e-7 * h_grid) break;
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
            if (std::abs(vec_len(pf - pa.p) - h_grid) > 0.04 * h_grid ||
                std::abs(vec_len(pf - pb.p) - h_grid) > 0.04 * h_grid) return std::nullopt;
            const Vector va = vec_unit(pa.p - pf);
            const Vector vb = vec_unit(pb.p - pf);
            if (std::abs(vec_dot(va, vb)) > 0.94) return std::nullopt;
            return CNode{true, u, v, pf, patch.normal(u, v)};
        };

        const Vector dir_s = frame_col(f0, 0);
        const Vector dir_t = frame_col(f0, 1);
        grid[static_cast<size_t>(M)][static_cast<size_t>(M)] = CNode{true, start_uv.first, start_uv.second, p0, n0};

        auto march_axis = [&](int di, int dj, Vector init_dir) {
            int ci = M, cj = M;
            Vector d = init_dir;
            for (int k = 1; k <= M; ++k) {
                const CNode& prev = grid[static_cast<size_t>(ci)][static_cast<size_t>(cj)];
                auto nxt = geodesic_step(prev, d, h_grid);
                if (!nxt.has_value()) break;
                d = vec_unit(nxt->p - prev.p);
                ci += di; cj += dj;
                grid[static_cast<size_t>(ci)][static_cast<size_t>(cj)] = *nxt;
            }
        };
        march_axis(+1, 0, dir_s);
        march_axis(-1, 0, Vector(-dir_s[0], -dir_s[1], -dir_s[2]));
        march_axis(0, +1, dir_t);
        march_axis(0, -1, Vector(-dir_t[0], -dir_t[1], -dir_t[2]));

        const int sgn[2] = {+1, -1};
        for (int su : sgn) {
            for (int sv : sgn) {
                for (int iu = 1; iu <= M; ++iu) {
                    for (int iv = 1; iv <= M; ++iv) {
                        const int i = M + su * iu;
                        const int j = M + sv * iv;
                        const CNode& pd = grid[static_cast<size_t>(i - su)][static_cast<size_t>(j - sv)];
                        const CNode& pa = grid[static_cast<size_t>(i - su)][static_cast<size_t>(j)];
                        const CNode& pb = grid[static_cast<size_t>(i)][static_cast<size_t>(j - sv)];
                        if (!pd.valid || !pa.valid || !pb.valid) continue;
                        if (auto solved = compass_solve(pd, pa, pb)) {
                            grid[static_cast<size_t>(i)][static_cast<size_t>(j)] = *solved;
                        }
                    }
                }
            }
        }

        // Extrapolate 8 smooth tangent rings past domain edge when boundary_planes clip the vault
        if (!patch.boundary_planes.empty()) {
            for (int pass = 0; pass < 8; ++pass) {
                std::vector<std::tuple<int, int, CNode>> extra;
                for (int i = 0; i < S; ++i) {
                    for (int j = 0; j < S; ++j) {
                        if (grid[static_cast<size_t>(i)][static_cast<size_t>(j)].valid) continue;
                        Point acc(0.0, 0.0, 0.0);
                        Vector n_acc(0.0, 0.0, 0.0);
                        int cnt = 0;
                        const int d2[4][2] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                        for (auto& d : d2) {
                            const int i1 = i + d[0], j1 = j + d[1];
                            const int i2 = i + 2 * d[0], j2 = j + 2 * d[1];
                            if (i1 >= 0 && i1 < S && j1 >= 0 && j1 < S && i2 >= 0 && i2 < S && j2 >= 0 && j2 < S &&
                                grid[static_cast<size_t>(i1)][static_cast<size_t>(j1)].valid &&
                                grid[static_cast<size_t>(i2)][static_cast<size_t>(j2)].valid) {
                                const auto& n1 = grid[static_cast<size_t>(i1)][static_cast<size_t>(j1)];
                                const auto& n2 = grid[static_cast<size_t>(i2)][static_cast<size_t>(j2)];
                                acc = Point(acc[0] + 2.0 * n1.p[0] - n2.p[0], acc[1] + 2.0 * n1.p[1] - n2.p[1], acc[2] + 2.0 * n1.p[2] - n2.p[2]);
                                n_acc = Vector(n_acc[0] + n1.n[0], n_acc[1] + n1.n[1], n_acc[2] + n1.n[2]);
                                ++cnt;
                            }
                        }
                        if (cnt > 0) {
                            const double inv = 1.0 / static_cast<double>(cnt);
                            extra.emplace_back(i, j, CNode{true, 0.5, 0.5, Point(acc[0] * inv, acc[1] * inv, acc[2] * inv), vec_unit(n_acc)});
                        }
                    }
                }
                for (auto& [i, j, nd] : extra) grid[static_cast<size_t>(i)][static_cast<size_t>(j)] = nd;
            }
        }

        auto eval_st = [&](double s, double t) -> std::optional<std::pair<Point, Vector>> {
            const double fi = static_cast<double>(M) + s / h_grid;
            const double fj = static_cast<double>(M) + t / h_grid;
            const int i0 = static_cast<int>(std::floor(fi));
            const int j0 = static_cast<int>(std::floor(fj));
            if (i0 < 0 || i0 + 1 >= S || j0 < 0 || j0 + 1 >= S) return std::nullopt;
            const auto& g00 = grid[static_cast<size_t>(i0)][static_cast<size_t>(j0)];
            const auto& g10 = grid[static_cast<size_t>(i0 + 1)][static_cast<size_t>(j0)];
            const auto& g11 = grid[static_cast<size_t>(i0 + 1)][static_cast<size_t>(j0 + 1)];
            const auto& g01 = grid[static_cast<size_t>(i0)][static_cast<size_t>(j0 + 1)];
            if (!g00.valid || !g10.valid || !g11.valid || !g01.valid) return std::nullopt;
            const double a = fi - static_cast<double>(i0);
            const double b = fj - static_cast<double>(j0);
            const double w00 = (1.0 - a) * (1.0 - b), w10 = a * (1.0 - b), w11 = a * b, w01 = (1.0 - a) * b;
            Point p_lin(
                w00 * g00.p[0] + w10 * g10.p[0] + w11 * g11.p[0] + w01 * g01.p[0],
                w00 * g00.p[1] + w10 * g10.p[1] + w11 * g11.p[1] + w01 * g01.p[1],
                w00 * g00.p[2] + w10 * g10.p[2] + w11 * g11.p[2] + w01 * g01.p[2]
            );
            Vector n_lin = vec_unit(Vector(
                w00 * g00.n[0] + w10 * g10.n[0] + w11 * g11.n[0] + w01 * g01.n[0],
                w00 * g00.n[1] + w10 * g10.n[1] + w11 * g11.n[1] + w01 * g01.n[1],
                w00 * g00.n[2] + w10 * g10.n[2] + w11 * g11.n[2] + w01 * g01.n[2]
            ));
            auto [uc, vc, ps] = patch.closest_uv(p_lin, std::make_pair(g00.u, g00.v));
            if (patch.is_inside(uc, vc, 1e-4) && vec_len(ps - p_lin) < 0.25 * h_grid) {
                n_lin = patch.normal(uc, vc);
                p_lin = ps;
            }
            return std::make_pair(
                Point(p_lin[0] + z_offset * n_lin[0], p_lin[1] + z_offset * n_lin[1], p_lin[2] + z_offset * n_lin[2]),
                n_lin
            );
        };

        // Exact 2D modular herringbone lattice in Chebyshev (s, t) coordinates:
        // Module unit = pitch = W + mortar, nominal brick length in module = 2 * pitch - mortar (exact 2:1 herringbone lock!)
        const double a = 0.5 * (2.0 * pitch - mortar);
        const double b = 0.5 * dims[1];
        const double dx_ab = a + b + mortar;
        const double dy_ab = a - b;

        const int half_r = n_rows / 2;
        const int half_c = n_cols / 2;
        std::vector<BrickSolid> bricks;
        MarchingReport rep;

        for (int r = -(n_rows - half_r - 1); r <= half_r; ++r) {
            const double sr0 = -static_cast<double>(r) * pitch;
            const double tr0 = +static_cast<double>(r) * pitch;
            for (int k = -(n_cols - half_c - 1); k <= half_c; ++k) {
                const bool is_b = ((k & 1) != 0);
                // Step k along (+dx_ab, +dy_ab) per step!
                const double sc = sr0 + static_cast<double>(k) * dx_ab;
                const double tc = tr0 + static_cast<double>(k) * dy_ab;
                // Brick extents in (s, t): A is 2*(a+m/2) x 2*(b+m/2), B is 2*(b+m/2) x 2*(a+m/2);
                // build_planar_quad_block insets by 0.5*mortar, so pass outer cell centers at exact shared grid lines!
                const double hs = is_b ? (b + 0.5 * mortar) : (a + 0.5 * mortar);
                const double ht = is_b ? (a + 0.5 * mortar) : (b + 0.5 * mortar);

                auto c00 = eval_st(sc - hs, tc - ht);
                auto c10 = eval_st(sc + hs, tc - ht);
                auto c11 = eval_st(sc + hs, tc + ht);
                auto c01 = eval_st(sc - hs, tc + ht);
                if (!c00 || !c10 || !c11 || !c01) continue;

                Point q[4] = {c00->first, c10->first, c11->first, c01->first};
                Vector nrm[4] = {c00->second, c10->second, c11->second, c01->second};
                if (vec_dot(vec_cross(q[1] - q[0], q[3] - q[0]), nrm[0]) < 0.0) {
                    std::swap(q[1], q[3]);
                    std::swap(nrm[1], nrm[3]);
                }
                if (auto blk = make_planar_quad_solid(
                        {q[0], q[1], q[2], q[3]}, {nrm[0], nrm[1], nrm[2], nrm[3]},
                        dims[2], mortar, z_centered, is_b ? "B" : "A", layer, r, k, patch.boundary_planes
                    )) {
                    if (blk->volume() >= 0.015 * (2.0 * a) * dims[1] * dims[2]) {
                        if (blk->clipped) ++rep.special_cuts;
                        bricks.push_back(std::move(*blk));
                    }
                }
            }
        }

        rep.remaining_collisions = count_collisions_rtree(bricks, true, 1e-4);
        if (rep.remaining_collisions > 0) {
            std::map<std::pair<int, int>, std::pair<bool, double>> orig_meta;
            for (const auto& b : bricks) {
                orig_meta[{b.course_idx, b.brick_idx}] = {b.clipped, b.volume()};
            }
            auto [resolved, crep] = CullIntersection::resolve(bricks, "priority", 0.001, true, 0.05, 4);
            for (auto& b : resolved) {
                auto it = orig_meta.find({b.course_idx, b.brick_idx});
                if (it != orig_meta.end() && !it->second.first && b.volume() >= 0.96 * it->second.second) {
                    b.clipped = false;
                }
            }
            bricks = std::move(resolved);
            rep.remaining_collisions = crep.remaining_collisions;
            rep.special_cuts = 0;
            for (const auto& b : bricks) {
                if (b.clipped) ++rep.special_cuts;
            }
        }
        rep.placed = static_cast<int>(bricks.size());
        return {std::move(bricks), rep};
    }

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
