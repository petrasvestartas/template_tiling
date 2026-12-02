#include "polyhedron.hpp"

#include <cmath>
#include <unordered_map>

namespace stereotomy {

namespace {

std::vector<Point> clip_polygon_halfspace(
    const std::vector<Point>& poly,
    const Point& origin,
    const Vector& n,
    double eps
) {
    if (poly.empty()) return {};
    std::vector<Point> out;
    out.reserve(poly.size() + 2);
    const size_t m = poly.size();
    for (size_t i = 0; i < m; ++i) {
        const Point& p1 = poly[i];
        const Point& p2 = poly[(i + 1) % m];
        const double d1 = vec_dot(p1 - origin, n);
        const double d2 = vec_dot(p2 - origin, n);
        const bool in1 = (d1 <= eps);
        const bool in2 = (d2 <= eps);
        if (in1) out.push_back(p1);
        if (in1 != in2) {
            const double denom = d1 - d2;
            const double t = (std::abs(denom) > 1e-14) ? std::clamp(d1 / denom, 0.0, 1.0) : 0.5;
            out.emplace_back(
                p1[0] + t * (p2[0] - p1[0]),
                p1[1] + t * (p2[1] - p1[1]),
                p1[2] + t * (p2[2] - p1[2])
            );
        }
    }
    // Remove consecutive near-duplicates
    std::vector<Point> clean;
    clean.reserve(out.size());
    for (const auto& p : out) {
        if (clean.empty() || vec_len(p - clean.back()) > 1e-7) {
            clean.push_back(p);
        }
    }
    if (clean.size() >= 2 && vec_len(clean.front() - clean.back()) <= 1e-7) {
        clean.pop_back();
    }
    return (clean.size() >= 3) ? clean : std::vector<Point>{};
}

void weld_polygons_to_brick(
    const std::vector<std::vector<Point>>& polys,
    BrickSolid& out,
    double weld_tol = 1e-6
) {
    out.vertices.clear();
    out.faces.clear();
    auto find_or_add = [&](const Point& p) -> int {
        for (size_t i = 0; i < out.vertices.size(); ++i) {
            if (vec_len(p - out.vertices[i]) <= weld_tol) {
                return static_cast<int>(i);
            }
        }
        out.vertices.push_back(p);
        return static_cast<int>(out.vertices.size() - 1);
    };
    for (const auto& poly : polys) {
        std::vector<int> f;
        f.reserve(poly.size());
        for (const auto& p : poly) {
            const int idx = find_or_add(p);
            if (f.empty() || f.back() != idx) f.push_back(idx);
        }
        if (f.size() >= 2 && f.front() == f.back()) f.pop_back();
        if (f.size() >= 3) out.faces.push_back(std::move(f));
    }
    // Enforce CCW outward orientation for every face relative to centroid
    const Point c = out.centroid();
    for (auto& f : out.faces) {
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (int idx : f) {
            cx += out.vertices[idx][0];
            cy += out.vertices[idx][1];
            cz += out.vertices[idx][2];
        }
        const double inv = 1.0 / static_cast<double>(f.size());
        const Point fc(cx * inv, cy * inv, cz * inv);
        Vector n(0.0, 0.0, 0.0);
        for (size_t k = 1; k + 1 < f.size(); ++k) {
            const Vector cr = vec_cross(
                out.vertices[f[k]] - out.vertices[f[0]],
                out.vertices[f[k + 1]] - out.vertices[f[0]]
            );
            n = Vector(n[0] + cr[0], n[1] + cr[1], n[2] + cr[2]);
        }
        if (vec_dot(fc - c, n) < 0.0) {
            std::reverse(f.begin(), f.end());
        }
    }
}

} // namespace

BrickSolid make_box_brick(
    const Xform& frame,
    const std::array<double, 3>& dims,
    double mortar,
    const std::string& brick_type,
    int layer,
    int course_idx,
    int brick_idx,
    const Vector& surface_normal,
    bool z_centered
) {
    const double hu = 0.5 * dims[0];
    const double hv = 0.5 * dims[1];
    const double z0 = z_centered ? -0.5 * dims[2] : 0.0;
    const double z1 = z_centered ? +0.5 * dims[2] : dims[2];

    const std::array<Point, 8> local = {
        Point(-hu, -hv, z0), Point(+hu, -hv, z0), Point(+hu, +hv, z0), Point(-hu, +hv, z0),
        Point(-hu, -hv, z1), Point(+hu, -hv, z1), Point(+hu, +hv, z1), Point(-hu, +hv, z1)
    };

    BrickSolid b;
    b.vertices.reserve(8);
    for (const auto& lp : local) {
        b.vertices.push_back(frame.transform_point(lp));
    }
    b.faces = {
        {0, 3, 2, 1}, // bottom (-z)
        {4, 5, 6, 7}, // top (+z)
        {0, 1, 5, 4}, // -v side
        {1, 2, 6, 5}, // +u side
        {2, 3, 7, 6}, // +v side
        {3, 0, 4, 7}  // -u side
    };
    b.surface_normal = vec_unit(surface_normal);
    b.dims = dims;
    b.mortar = mortar;
    b.brick_type = brick_type;
    b.layer = layer;
    b.course_idx = course_idx;
    b.brick_idx = brick_idx;
    b.clipped = false;
    return b;
}

std::optional<BrickSolid> clip_brick_halfspace(
    const BrickSolid& brick,
    const Point& plane_origin,
    const Vector& outward_normal,
    double eps
) {
    const Vector n = vec_unit(outward_normal);
    double d_min = 1e30;
    double d_max = -1e30;
    for (const auto& v : brick.vertices) {
        const double d = vec_dot(v - plane_origin, n);
        if (d < d_min) d_min = d;
        if (d > d_max) d_max = d;
    }
    if (d_max <= eps) return brick;       // completely inside
    if (d_min >= -eps) return std::nullopt; // completely outside

    std::vector<std::vector<Point>> kept_polys;
    kept_polys.reserve(brick.faces.size() + 1);
    std::vector<Point> cap_pts;

    for (const auto& f : brick.faces) {
        std::vector<Point> poly;
        poly.reserve(f.size());
        for (int idx : f) poly.push_back(brick.vertices[idx]);
        auto clipped = clip_polygon_halfspace(poly, plane_origin, n, eps);
        if (clipped.size() >= 3) {
            for (const auto& p : clipped) {
                if (std::abs(vec_dot(p - plane_origin, n)) <= 1e-5) {
                    cap_pts.push_back(p);
                }
            }
            kept_polys.push_back(std::move(clipped));
        }
    }
    if (kept_polys.size() < 3) return std::nullopt;

    // Deduplicate cap vertices and order CCW around plane normal n
    std::vector<Point> uniq_cap;
    for (const auto& p : cap_pts) {
        bool dup = false;
        for (const auto& q : uniq_cap) {
            if (vec_len(p - q) <= 1e-6) {
                dup = true;
                break;
            }
        }
        if (!dup) uniq_cap.push_back(p);
    }
    if (uniq_cap.size() >= 3) {
        double cx = 0.0, cy = 0.0, cz = 0.0;
        for (const auto& p : uniq_cap) {
            cx += p[0];
            cy += p[1];
            cz += p[2];
        }
        const double inv = 1.0 / static_cast<double>(uniq_cap.size());
        const Point cc(cx * inv, cy * inv, cz * inv);
        Vector ref = (std::abs(n[0]) < 0.9) ? Vector(1.0, 0.0, 0.0) : Vector(0.0, 1.0, 0.0);
        const double pr = vec_dot(ref, n);
        const Vector ex = vec_unit(Vector(ref[0] - pr * n[0], ref[1] - pr * n[1], ref[2] - pr * n[2]));
        const Vector ey = vec_unit(vec_cross(n, ex));
        std::sort(uniq_cap.begin(), uniq_cap.end(), [&](const Point& a, const Point& b) {
            const Vector da = a - cc;
            const Vector db = b - cc;
            return std::atan2(vec_dot(da, ey), vec_dot(da, ex)) < std::atan2(vec_dot(db, ey), vec_dot(db, ex));
        });
        kept_polys.push_back(std::move(uniq_cap));
    }

    BrickSolid res = brick;
    res.clipped = true;
    weld_polygons_to_brick(kept_polys, res);
    if (res.vertices.size() < 4 || res.faces.size() < 4 || res.volume() < 1e-10) {
        return std::nullopt;
    }
    return res;
}

std::optional<BrickSolid> intersect_convex_bricks(
    const BrickSolid& b1,
    const BrickSolid& b2,
    double eps
) {
    std::vector<Vector> n2;
    std::vector<Point> c2;
    b2.face_normals_and_centers(n2, c2);
    std::optional<BrickSolid> cur = b1;
    for (size_t i = 0; i < n2.size(); ++i) {
        cur = clip_brick_halfspace(*cur, c2[i], n2[i], eps);
        if (!cur.has_value()) return std::nullopt;
    }
    return cur;
}

SATResult sat_penetration(
    const BrickSolid& a,
    const BrickSolid& b,
    double clearance
) {
    // Quick AABB early-out
    auto [alo, ahi] = a.aabb_bounds();
    auto [blo, bhi] = b.aabb_bounds();
    for (int k = 0; k < 3; ++k) {
        if (ahi[k] + clearance < blo[k] || bhi[k] + clearance < alo[k]) {
            return {false, 0.0, Vector(1.0, 0.0, 0.0)};
        }
    }

    std::vector<Vector> na, nb;
    std::vector<Point> ca, cb;
    a.face_normals_and_centers(na, ca);
    b.face_normals_and_centers(nb, cb);

    auto collect_edges = [](const BrickSolid& s) {
        std::vector<Vector> edges;
        edges.reserve(12);
        for (const auto& f : s.faces) {
            const size_t m = f.size();
            for (size_t k = 0; k < m; ++k) {
                Vector e = s.vertices[f[(k + 1) % m]] - s.vertices[f[k]];
                const double l = vec_len(e);
                if (l < 1e-9) continue;
                e = Vector(e[0] / l, e[1] / l, e[2] / l);
                bool dup = false;
                for (const auto& ex : edges) {
                    if (std::abs(vec_dot(ex, e)) > 0.999) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) edges.push_back(e);
            }
        }
        return edges;
    };

    std::vector<Vector> axes;
    axes.reserve(na.size() + nb.size() + 36);
    auto push_axis = [&](const Vector& v) {
        const double l = vec_len(v);
        if (l < 1e-8) return;
        const Vector u(v[0] / l, v[1] / l, v[2] / l);
        for (const auto& ex : axes) {
            if (std::abs(vec_dot(ex, u)) > 0.9995) return;
        }
        axes.push_back(u);
    };

    for (const auto& n : na) push_axis(n);
    for (const auto& n : nb) push_axis(n);

    const auto ea = collect_edges(a);
    const auto eb = collect_edges(b);
    for (const auto& u : ea) {
        for (const auto& v : eb) {
            push_axis(vec_cross(u, v));
        }
    }

    const Vector ab = b.centroid() - a.centroid();
    double min_pen = 1e30;
    Vector best_axis(1.0, 0.0, 0.0);

    for (const auto& ax : axes) {
        double a_min = 1e30, a_max = -1e30;
        double b_min = 1e30, b_max = -1e30;
        for (const auto& p : a.vertices) {
            const double pr = pt_dot(p, ax);
            if (pr < a_min) a_min = pr;
            if (pr > a_max) a_max = pr;
        }
        for (const auto& p : b.vertices) {
            const double pr = pt_dot(p, ax);
            if (pr < b_min) b_min = pr;
            if (pr > b_max) b_max = pr;
        }
        const double overlap = std::min(a_max, b_max) - std::max(a_min, b_min) + clearance;
        if (overlap <= 0.0) {
            return {false, 0.0, Vector(1.0, 0.0, 0.0)};
        }
        if (overlap < min_pen) {
            min_pen = overlap;
            best_axis = (vec_dot(ab, ax) >= 0.0) ? ax : Vector(-ax[0], -ax[1], -ax[2]);
        }
    }
    return {true, min_pen, best_axis};
}

int count_collisions_rtree(
    const std::vector<BrickSolid>& bricks,
    bool same_layer_only,
    double tol
) {
    if (bricks.empty()) return 0;
    SpatialRTree<int, double, 3> rtree;
    std::vector<std::array<double, 3>> los(bricks.size()), his(bricks.size());
    for (size_t i = 0; i < bricks.size(); ++i) {
        auto [lo, hi] = bricks[i].aabb_bounds();
        los[i] = lo;
        his[i] = hi;
        rtree.insert(lo.data(), hi.data(), static_cast<int>(i));
    }

    int count = 0;
    for (size_t i = 0; i < bricks.size(); ++i) {
        rtree.search(los[i].data(), his[i].data(), [&](const int& j_raw) -> bool {
            const size_t j = static_cast<size_t>(j_raw);
            if (j <= i) return true;
            if (same_layer_only && bricks[i].layer != bricks[j].layer) return true;
            const auto sat = sat_penetration(bricks[i], bricks[j], 0.0);
            if (sat.hit && sat.penetration > tol) {
                ++count;
            }
            return true;
        });
    }
    return count;
}

} // namespace stereotomy
