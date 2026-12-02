#pragma once

#include "aabb.h"
#include "closest.h"
#include "mesh.h"
#include "nurbscurve.h"
#include "nurbssurface.h"
#include "plane.h"
#include "point.h"
#include "spatial_rtree.h"
#include "tolerance.h"
#include "vector.h"
#include "xform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace stereotomy {

using laika_cpp::AABB;
using laika_cpp::Closest;
using laika_cpp::Mesh;
using laika_cpp::NurbsCurve;
using laika_cpp::NurbsSurface;
using laika_cpp::Plane;
using laika_cpp::Point;
using laika_cpp::SpatialRTree;
using laika_cpp::Tolerance;
using laika_cpp::Vector;
using laika_cpp::Xform;

constexpr double kPi = 3.14159265358979323846;

inline double deg2rad(double d) { return d * (kPi / 180.0); }
inline double rad2deg(double r) { return r * (180.0 / kPi); }

inline double vec_len(const Vector& v) {
    return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
}

inline Vector vec_unit(const Vector& v) {
    const double l = vec_len(v);
    if (l < 1e-12) return Vector(0.0, 0.0, 1.0);
    return Vector(v[0] / l, v[1] / l, v[2] / l);
}

inline Vector vec_cross(const Vector& a, const Vector& b) {
    return Vector(
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    );
}

inline double vec_dot(const Vector& a, const Vector& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline double pt_dot(const Point& p, const Vector& v) {
    return p[0] * v[0] + p[1] * v[1] + p[2] * v[2];
}

struct BoundaryPlane {
    Point origin;
    Vector outward_normal; // points OUTSIDE the kept masonry domain
};

struct BrickSolid {
    std::vector<Point> vertices;
    std::vector<std::vector<int>> faces; // CCW outward-oriented polygon faces
    Vector surface_normal{0.0, 0.0, 1.0};
    std::array<double, 3> dims{0.25, 0.12, 0.055};
    double mortar = 0.010;
    std::string brick_type = "A";
    int layer = 0;
    int course_idx = 0;
    int brick_idx = 0;
    bool clipped = false;

    double nominal_volume() const {
        return std::max(dims[0] * dims[1] * dims[2], 1e-12);
    }

    std::pair<std::array<double, 3>, std::array<double, 3>> aabb_bounds() const {
        std::array<double, 3> lo{1e30, 1e30, 1e30};
        std::array<double, 3> hi{-1e30, -1e30, -1e30};
        for (const auto& p : vertices) {
            for (int k = 0; k < 3; ++k) {
                if (p[k] < lo[k]) lo[k] = p[k];
                if (p[k] > hi[k]) hi[k] = p[k];
            }
        }
        return {lo, hi};
    }

    Point centroid() const {
        if (vertices.empty()) return Point(0.0, 0.0, 0.0);
        double sx = 0.0, sy = 0.0, sz = 0.0;
        for (const auto& p : vertices) {
            sx += p[0];
            sy += p[1];
            sz += p[2];
        }
        const double inv = 1.0 / static_cast<double>(vertices.size());
        return Point(sx * inv, sy * inv, sz * inv);
    }

    double volume() const {
        if (vertices.size() < 4 || faces.size() < 4) return 0.0;
        const Point c = centroid();
        double vol6 = 0.0;
        for (const auto& f : faces) {
            if (f.size() < 3) continue;
            const Vector a = vertices[f[0]] - c;
            for (size_t k = 1; k + 1 < f.size(); ++k) {
                const Vector b = vertices[f[k]] - c;
                const Vector d = vertices[f[k + 1]] - c;
                vol6 += vec_dot(a, vec_cross(b, d));
            }
        }
        return std::abs(vol6) / 6.0;
    }

    void face_normals_and_centers(
        std::vector<Vector>& normals,
        std::vector<Point>& centers
    ) const {
        normals.clear();
        centers.clear();
        const Point c = centroid();
        for (const auto& f : faces) {
            if (f.size() < 3) continue;
            double cx = 0.0, cy = 0.0, cz = 0.0;
            for (int idx : f) {
                cx += vertices[idx][0];
                cy += vertices[idx][1];
                cz += vertices[idx][2];
            }
            const double inv = 1.0 / static_cast<double>(f.size());
            const Point fc(cx * inv, cy * inv, cz * inv);
            Vector n(0.0, 0.0, 0.0);
            for (size_t k = 1; k + 1 < f.size(); ++k) {
                const Vector e1 = vertices[f[k]] - vertices[f[0]];
                const Vector e2 = vertices[f[k + 1]] - vertices[f[0]];
                const Vector cr = vec_cross(e1, e2);
                n = Vector(n[0] + cr[0], n[1] + cr[1], n[2] + cr[2]);
            }
            const double nl = vec_len(n);
            if (nl < 1e-12) continue;
            n = Vector(n[0] / nl, n[1] / nl, n[2] / nl);
            if (vec_dot(fc - c, n) < 0.0) {
                n = Vector(-n[0], -n[1], -n[2]);
            }
            normals.push_back(n);
            centers.push_back(fc);
        }
    }

    Mesh to_laika_mesh() const {
        std::vector<std::vector<size_t>> f_sz;
        f_sz.reserve(faces.size());
        for (const auto& f : faces) {
            std::vector<size_t> row;
            row.reserve(f.size());
            for (int idx : f) row.push_back(static_cast<size_t>(idx));
            f_sz.push_back(std::move(row));
        }
        return Mesh::from_vertices_and_faces(vertices, f_sz);
    }
};

struct SurfacePatch {
    NurbsSurface surface;
    bool flip_normal = false;
    std::vector<BoundaryPlane> boundary_planes;
    std::function<bool(double, double)> trim_fn; // optional UV trim predicate

    std::pair<double, double> domain_u() const { return surface.domain(0); }
    std::pair<double, double> domain_v() const { return surface.domain(1); }

    bool is_inside(double u, double v, double tol = 1e-5) const {
        auto [u0, u1] = domain_u();
        auto [v0, v1] = domain_v();
        if (u < u0 - tol || u > u1 + tol || v < v0 - tol || v > v1 + tol) return false;
        if (trim_fn) return trim_fn(u, v);
        return true;
    }

    Point eval(double u, double v) const {
        auto [u0, u1] = domain_u();
        auto [v0, v1] = domain_v();
        const double uc = std::clamp(u, u0, u1);
        const double vc = std::clamp(v, v0, v1);
        return surface.point_at(uc, vc);
    }

    Vector normal(double u, double v) const {
        auto [u0, u1] = domain_u();
        auto [v0, v1] = domain_v();
        const double uc = std::clamp(u, u0, u1);
        const double vc = std::clamp(v, v0, v1);
        // Slightly pull off singular poles so normal_at is always well-conditioned
        const double eps_u = 1e-6 * (u1 - u0);
        const double eps_v = 1e-6 * (v1 - v0);
        const double us = std::clamp(uc, u0 + eps_u, u1 - eps_u);
        const double vs = std::clamp(vc, v0 + eps_v, v1 - eps_v);
        Vector n = vec_unit(surface.normal_at(us, vs));
        if (flip_normal) n = Vector(-n[0], -n[1], -n[2]);
        return n;
    }

    // Orthonormal surface frame: origin P, eu along dS/du, ev = n x eu, n = unit normal
    void frame(double u, double v, Point& P, Vector& eu, Vector& ev, Vector& n) const {
        auto [u0, u1] = domain_u();
        auto [v0, v1] = domain_v();
        const double uc = std::clamp(u, u0, u1);
        const double vc = std::clamp(v, v0, v1);
        P = surface.point_at(uc, vc);
        n = normal(uc, vc);
        const auto derivs = surface.evaluate(uc, vc, 1);
        // Laika evaluate order: [S, Sv, Su] for num_derivs=1
        Vector Su = (derivs.size() >= 3) ? derivs[2] : Vector(1.0, 0.0, 0.0);
        // Orthogonalize Su against n
        const double proj = vec_dot(Su, n);
        Vector t(Su[0] - proj * n[0], Su[1] - proj * n[1], Su[2] - proj * n[2]);
        if (vec_len(t) < 1e-9) {
            Vector ref = (std::abs(n[0]) < 0.9) ? Vector(1.0, 0.0, 0.0) : Vector(0.0, 1.0, 0.0);
            const double p2 = vec_dot(ref, n);
            t = Vector(ref[0] - p2 * n[0], ref[1] - p2 * n[1], ref[2] - p2 * n[2]);
        }
        eu = vec_unit(t);
        ev = vec_unit(vec_cross(n, eu));
    }

    // Fast closest point using local Gauss-Newton seeded at hint, falling back to Laika Closest::surface_point
    std::tuple<double, double, Point> closest_uv(
        const Point& target,
        std::optional<std::pair<double, double>> uv_hint = std::nullopt
    ) const {
        auto [u0, u1] = domain_u();
        auto [v0, v1] = domain_v();
        double u = 0.5 * (u0 + u1);
        double v = 0.5 * (v0 + v1);
        if (uv_hint.has_value()) {
            u = std::clamp(uv_hint->first, u0, u1);
            v = std::clamp(uv_hint->second, v0, v1);
        } else {
            auto [cu, cv, dist] = Closest::surface_point(surface, target, u0, u1, v0, v1);
            (void)dist;
            u = std::clamp(cu, u0, u1);
            v = std::clamp(cv, v0, v1);
        }

        // Local Gauss-Newton refinement (fast, exact, respects hint neighborhood)
        for (int iter = 0; iter < 12; ++iter) {
            const auto d = surface.evaluate(u, v, 1);
            if (d.size() < 3) break;
            const Point p(d[0][0], d[0][1], d[0][2]);
            const Vector Sv = d[1];
            const Vector Su = d[2];
            const Vector r = p - target;
            const double g00 = vec_dot(Su, Su) + 1e-12;
            const double g01 = vec_dot(Su, Sv);
            const double g11 = vec_dot(Sv, Sv) + 1e-12;
            const double det = g00 * g11 - g01 * g01;
            if (std::abs(det) < 1e-18) break;
            const double rhs0 = -vec_dot(r, Su);
            const double rhs1 = -vec_dot(r, Sv);
            const double du = (g11 * rhs0 - g01 * rhs1) / det;
            const double dv = (-g01 * rhs0 + g00 * rhs1) / det;
            const double un = std::clamp(u + du, u0, u1);
            const double vn = std::clamp(v + dv, v0, v1);
            if (std::abs(un - u) < 1e-9 && std::abs(vn - v) < 1e-9) {
                u = un;
                v = vn;
                break;
            }
            u = un;
            v = vn;
        }
        return {u, v, eval(u, v)};
    }
};

struct SurfaceCurve {
    const SurfacePatch* patch = nullptr;
    NurbsCurve nurbs_curve; // Genuine Laika cubic B-spline curve (PoliBrick Eq. 6-7)
    std::vector<std::pair<double, double>> uv;
    std::vector<Point> points;
    std::vector<double> arc_lengths;
    int course_idx = 0;
    bool closed = false;

    double total_length() const {
        return arc_lengths.empty() ? 0.0 : arc_lengths.back();
    }

    void sample_at_s(double s, Point& p, Vector& tangent, Vector& normal, std::pair<double, double>& uv_out) const {
        if (points.size() < 2 || !patch) {
            if (!uv.empty() && patch) {
                uv_out = uv[0];
                Vector ev;
                patch->frame(uv_out.first, uv_out.second, p, tangent, ev, normal);
            }
            return;
        }
        const double sc = std::clamp(s, 0.0, total_length());
        auto it = std::upper_bound(arc_lengths.begin(), arc_lengths.end(), sc);
        size_t idx = (it == arc_lengths.begin()) ? 0 : static_cast<size_t>(it - arc_lengths.begin() - 1);
        if (idx >= points.size() - 1) idx = points.size() - 2;

        const double s0 = arc_lengths[idx];
        const double s1 = arc_lengths[idx + 1];
        const double t = std::clamp((sc - s0) / std::max(s1 - s0, 1e-12), 0.0, 1.0);
        const double u = uv[idx].first + t * (uv[idx + 1].first - uv[idx].first);
        const double v = uv[idx].second + t * (uv[idx + 1].second - uv[idx].second);
        uv_out = {u, v};
        p = patch->eval(u, v);
        normal = patch->normal(u, v);

        const Vector seg = points[idx + 1] - points[idx];
        const double pr = vec_dot(seg, normal);
        Vector tg(seg[0] - pr * normal[0], seg[1] - pr * normal[1], seg[2] - pr * normal[2]);
        if (vec_len(tg) < 1e-12) {
            Point pd;
            Vector evd, nd;
            patch->frame(u, v, pd, tg, evd, nd);
        }
        tangent = vec_unit(tg);
    }
};

struct BrickData {
    std::string name = "A";
    double u = 0.25;
    double v = 0.12;
    double w = 0.055;
    double mortar = 0.010;
    double alpha = 0.0;
    double beta = 0.0;
    double gamma = 0.0;
    double delta = 0.0;
    double epsilon = 0.0;
    double z_offset = 0.0;
    std::string alpha_pattern = "T";
    std::string beta_pattern = "T";
    std::string gamma_pattern = "T";
    std::string delta_pattern = "T";
    std::string epsilon_pattern = "T";
    bool is_gap = false;
    double curve_step = -1.0; // <= 0 means u + mortar

    static bool mask_active(const std::string& mask, int idx) {
        if (mask.empty()) return true;
        const char ch = mask[static_cast<size_t>(idx) % mask.size()];
        return ch == 'T' || ch == 't' || ch == '1';
    }
};

} // namespace stereotomy
