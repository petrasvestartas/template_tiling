#include "tiler_gjk.hpp"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Constrained_Delaunay_triangulation_2.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <map>
#include <numeric>
#include <optional>
#include <set>
#include <unordered_map>
#include <unordered_set>

namespace mada {

namespace {

constexpr double kTileL = 0.140;
constexpr double kTileW = 0.065;
constexpr double kTileT = 0.020;
constexpr double kJoint = 0.006;
constexpr double kJointMin = 0.005;
constexpr double kInteriorMin = 0.0014;

// ============================================================================
// 1. Exact Stack-Allocated 3D GJK with Closest-Point Witness Pairs
// ============================================================================
struct GjkVertex {
    Eigen::Vector3d s;  // a - b
    Eigen::Vector3d a;  // point in P
    Eigen::Vector3d b;  // point in Q
};

void solve_simplex(std::array<GjkVertex, 4>& S, int& k, Eigen::Vector3d& v, Eigen::Vector3d& pa, Eigen::Vector3d& qb) {
    if (k == 1) {
        v = S[0].s;
        pa = S[0].a;
        qb = S[0].b;
        return;
    }
    if (k == 2) {
        Eigen::Vector3d ab = S[1].s - S[0].s;
        double denom = ab.squaredNorm();
        if (denom < 1e-24) {
            k = 1;
            v = S[0].s; pa = S[0].a; qb = S[0].b;
            return;
        }
        double t = (-S[0].s.dot(ab)) / denom;
        if (t <= 0.0) {
            k = 1;
            v = S[0].s; pa = S[0].a; qb = S[0].b;
            return;
        }
        if (t >= 1.0) {
            S[0] = S[1];
            k = 1;
            v = S[0].s; pa = S[0].a; qb = S[0].b;
            return;
        }
        v = S[0].s + t * ab;
        pa = (1.0 - t) * S[0].a + t * S[1].a;
        qb = (1.0 - t) * S[0].b + t * S[1].b;
        return;
    }
    if (k == 3) {
        const Eigen::Vector3d& a = S[0].s;
        const Eigen::Vector3d& b = S[1].s;
        const Eigen::Vector3d& c = S[2].s;
        Eigen::Vector3d ab = b - a, ac = c - a, ap = -a;
        double d1 = ab.dot(ap), d2 = ac.dot(ap);
        if (d1 <= 0.0 && d2 <= 0.0) {
            k = 1;
            v = S[0].s; pa = S[0].a; qb = S[0].b;
            return;
        }
        Eigen::Vector3d bp = -b;
        double d3 = ab.dot(bp), d4 = ac.dot(bp);
        if (d3 >= 0.0 && d4 <= d3) {
            S[0] = S[1]; k = 1;
            v = S[0].s; pa = S[0].a; qb = S[0].b;
            return;
        }
        double vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
            double w = d1 / (d1 - d3);
            k = 2;
            v = a + w * ab;
            pa = (1.0 - w) * S[0].a + w * S[1].a;
            qb = (1.0 - w) * S[0].b + w * S[1].b;
            return;
        }
        Eigen::Vector3d cp = -c;
        double d5 = ab.dot(cp), d6 = ac.dot(cp);
        if (d6 >= 0.0 && d5 <= d6) {
            S[0] = S[2]; k = 1;
            v = S[0].s; pa = S[0].a; qb = S[0].b;
            return;
        }
        double vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
            double w = d2 / (d2 - d6);
            S[1] = S[2]; k = 2;
            v = a + w * ac;
            pa = (1.0 - w) * S[0].a + w * S[1].a;
            qb = (1.0 - w) * S[0].b + w * S[1].b;
            return;
        }
        double va = d3 * d6 - d5 * d4;
        if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
            double w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            S[0] = S[1]; S[1] = S[2]; k = 2;
            v = S[0].s + w * (S[1].s - S[0].s);
            pa = (1.0 - w) * S[0].a + w * S[1].a;
            qb = (1.0 - w) * S[0].b + w * S[1].b;
            return;
        }
        double denom = 1.0 / (va + vb + vc);
        double wb = vb * denom, wc = vc * denom, wa = 1.0 - wb - wc;
        v = wa * a + wb * b + wc * c;
        pa = wa * S[0].a + wb * S[1].a + wc * S[2].a;
        qb = wa * S[0].b + wb * S[1].b + wc * S[2].b;
        return;
    }

    // k == 4 tetrahedron
    static const int faces[4][4] = {{0, 1, 2, 3}, {0, 2, 3, 1}, {0, 3, 1, 2}, {1, 3, 2, 0}};
    double best_d2 = std::numeric_limits<double>::infinity();
    std::array<GjkVertex, 4> best_S = S;
    int best_k = 4;
    Eigen::Vector3d best_v = Eigen::Vector3d::Zero(), best_pa = S[0].a, best_qb = S[0].b;
    bool inside = true;

    for (int f = 0; f < 4; ++f) {
        int i0 = faces[f][0], i1 = faces[f][1], i2 = faces[f][2], io = faces[f][3];
        Eigen::Vector3d n = (S[i1].s - S[i0].s).cross(S[i2].s - S[i0].s);
        if (n.dot(S[io].s - S[i0].s) > 0.0) n = -n;
        if (n.dot(-S[i0].s) > 1e-14) {
            inside = false;
            std::array<GjkVertex, 4> sub{S[i0], S[i1], S[i2], S[0]};
            int sk = 3;
            Eigen::Vector3d sv, spa, sqb;
            solve_simplex(sub, sk, sv, spa, sqb);
            double d2 = sv.squaredNorm();
            if (d2 < best_d2) {
                best_d2 = d2;
                best_S = sub;
                best_k = sk;
                best_v = sv;
                best_pa = spa;
                best_qb = sqb;
            }
        }
    }
    if (inside) {
        v = Eigen::Vector3d::Zero();
        pa = S[0].a;
        qb = S[0].b;
        return;
    }
    S = best_S;
    k = best_k;
    v = best_v;
    pa = best_pa;
    qb = best_qb;
}

double gjk_closest_points_3d(
    const Eigen::MatrixXd& P,
    const Eigen::MatrixXd& Q,
    Eigen::Vector3d& pa_out,
    Eigen::Vector3d& qb_out
) {
    const int nP = P.rows(), nQ = Q.rows();
    if (nP == 0 || nQ == 0) return std::numeric_limits<double>::infinity();

    auto support = [&](const Eigen::Vector3d& dir) -> GjkVertex {
        int ip = 0, iq = 0;
        double best_p = -std::numeric_limits<double>::infinity();
        double best_q = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < nP; ++i) {
            double val = P(i, 0) * (-dir.x()) + P(i, 1) * (-dir.y()) + P(i, 2) * (-dir.z());
            if (val > best_p) { best_p = val; ip = i; }
        }
        for (int j = 0; j < nQ; ++j) {
            double val = Q(j, 0) * dir.x() + Q(j, 1) * dir.y() + Q(j, 2) * dir.z();
            if (val > best_q) { best_q = val; iq = j; }
        }
        Eigen::Vector3d a = P.row(ip).transpose();
        Eigen::Vector3d b = Q.row(iq).transpose();
        return GjkVertex{a - b, a, b};
    };

    Eigen::Vector3d v = P.colwise().mean().transpose() - Q.colwise().mean().transpose();
    if (v.squaredNorm() < 1e-24) v = Eigen::Vector3d(1.0, 0.0, 0.0);

    std::array<GjkVertex, 4> S;
    S[0] = support(v);
    int k = 1;
    v = S[0].s;
    pa_out = S[0].a;
    qb_out = S[0].b;

    for (int iter = 0; iter < 30; ++iter) {
        double d2 = v.squaredNorm();
        if (d2 < 1e-20) return 0.0;
        GjkVertex w = support(v);
        if (d2 - v.dot(w.s) <= 1e-8 * std::sqrt(d2) + 1e-16) {
            return std::sqrt(d2);
        }
        bool dup = false;
        for (int i = 0; i < k; ++i) {
            if ((S[i].s - w.s).squaredNorm() < 1e-20) { dup = true; break; }
        }
        if (dup) return std::sqrt(d2);
        S[k++] = w;
        solve_simplex(S, k, v, pa_out, qb_out);
        if (k == 4 && v.squaredNorm() < 1e-20) return 0.0;
    }
    return std::sqrt(std::max(v.squaredNorm(), 0.0));
}

double tile_closest_points_3d(
    const TileCpp& t1,
    const TileCpp& t2,
    Eigen::Vector3d& p1_out,
    Eigen::Vector3d& p2_out
) {
    double cen_d = (t1.center - t2.center).norm();
    if (cen_d - (t1.radius + t2.radius) > 0.25) {
        return cen_d - (t1.radius + t2.radius);
    }
    double best = std::numeric_limits<double>::infinity();
    for (const auto& P : t1.parts) {
        for (const auto& Q : t2.parts) {
            Eigen::Vector3d pa, qb;
            double d = gjk_closest_points_3d(P, Q, pa, qb);
            if (d < best) {
                best = d;
                p1_out = pa;
                p2_out = qb;
                if (best == 0.0) return 0.0;
            }
        }
    }
    return best;
}

// ============================================================================
// 2. Fast 3D Spatial Hash Grid
// ============================================================================
class SpatialGrid3D {
public:
    double cell = 0.16;
    const std::vector<TileCpp>* ref_tiles = nullptr;
    std::unordered_map<int64_t, std::vector<int>> buckets;

    SpatialGrid3D() = default;
    explicit SpatialGrid3D(const std::vector<TileCpp>* tiles, double cell_size = 0.16)
        : cell(cell_size), ref_tiles(tiles) {
        if (tiles) {
            buckets.reserve(tiles->size() * 2 + 16);
            for (size_t i = 0; i < tiles->size(); ++i) insert_index(static_cast<int>(i), (*tiles)[i].center);
        }
    }

    static int64_t pack(int ix, int iy, int iz) {
        return (static_cast<int64_t>(ix & 0xFFFFF) << 40)
             | (static_cast<int64_t>(iy & 0xFFFFF) << 20)
             | static_cast<int64_t>(iz & 0xFFFFF);
    }

    void insert_index(int idx, const Eigen::Vector3d& p) {
        int ix = static_cast<int>(std::floor(p.x() / cell));
        int iy = static_cast<int>(std::floor(p.y() / cell));
        int iz = static_cast<int>(std::floor(p.z() / cell));
        buckets[pack(ix, iy, iz)].push_back(idx);
    }

    void query_ball(const Eigen::Vector3d& p, double r, std::vector<int>& out) const {
        out.clear();
        if (!ref_tiles || buckets.empty()) return;
        const double r2 = r * r;
        int ix0 = static_cast<int>(std::floor((p.x() - r) / cell));
        int ix1 = static_cast<int>(std::floor((p.x() + r) / cell));
        int iy0 = static_cast<int>(std::floor((p.y() - r) / cell));
        int iy1 = static_cast<int>(std::floor((p.y() + r) / cell));
        int iz0 = static_cast<int>(std::floor((p.z() - r) / cell));
        int iz1 = static_cast<int>(std::floor((p.z() + r) / cell));
        for (int ix = ix0; ix <= ix1; ++ix) {
            for (int iy = iy0; iy <= iy1; ++iy) {
                for (int iz = iz0; iz <= iz1; ++iz) {
                    auto it = buckets.find(pack(ix, iy, iz));
                    if (it == buckets.end()) continue;
                    for (int idx : it->second) {
                        if (((*ref_tiles)[idx].center - p).squaredNorm() <= r2) {
                            out.push_back(idx);
                        }
                    }
                }
            }
        }
    }
};

// ============================================================================
// 3. Exact CGAL-Triangulated 2D Domain Clipper (Zero-Exception Polygon+Holes)
// ============================================================================
double signed_area_ring(const std::vector<Eigen::Vector2d>& pts) {
    double a = 0.0;
    const size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const auto& p = pts[i];
        const auto& q = pts[(i + 1) % n];
        a += p.x() * q.y() - q.x() * p.y();
    }
    return 0.5 * a;
}

bool point_in_vec_ring(const Eigen::Vector2d& pt, const std::vector<Eigen::Vector2d>& ring) {
    bool inside = false;
    const size_t n = ring.size();
    for (size_t i = 0, j = n - 1; i < n; j = i++) {
        double xi = ring[i].x(), yi = ring[i].y();
        double xj = ring[j].x(), yj = ring[j].y();
        bool inter = ((yi > pt.y()) != (yj > pt.y())) &&
                     (pt.x() < (xj - xi) * (pt.y() - yi) / (yj - yi + 1e-30) + xi);
        if (inter) inside = !inside;
    }
    return inside;
}

bool segs_intersect_2d(
    const Eigen::Vector2d& a, const Eigen::Vector2d& b,
    const Eigen::Vector2d& c, const Eigen::Vector2d& d
) {
    auto cross2 = [](const Eigen::Vector2d& u, const Eigen::Vector2d& v) {
        return u.x() * v.y() - u.y() * v.x();
    };
    Eigen::Vector2d ab = b - a, cd = d - c;
    double d1 = cross2(ab, c - a), d2 = cross2(ab, d - a);
    double d3 = cross2(cd, a - c), d4 = cross2(cd, b - c);
    if (((d1 > -1e-9 && d2 < 1e-9) || (d1 < 1e-9 && d2 > -1e-9)) &&
        ((d3 > -1e-9 && d4 < 1e-9) || (d3 < 1e-9 && d4 > -1e-9))) {
        // Also verify bounding box overlap (handles collinear case)
        if (std::max(a.x(), b.x()) < std::min(c.x(), d.x()) - 1e-9) return false;
        if (std::max(c.x(), d.x()) < std::min(a.x(), b.x()) - 1e-9) return false;
        if (std::max(a.y(), b.y()) < std::min(c.y(), d.y()) - 1e-9) return false;
        if (std::max(c.y(), d.y()) < std::min(a.y(), b.y()) - 1e-9) return false;
        return true;
    }
    return false;
}

std::vector<Eigen::Vector2d> clip_poly_against_ccw_tri(
    const std::array<Eigen::Vector2d, 4>& quad,
    const std::array<Eigen::Vector2d, 3>& tri
) {
    std::vector<Eigen::Vector2d> poly(quad.begin(), quad.end());
    std::vector<Eigen::Vector2d> next_poly;
    next_poly.reserve(8);

    for (int e = 0; e < 3; ++e) {
        const Eigen::Vector2d& A = tri[e];
        const Eigen::Vector2d& B = tri[(e + 1) % 3];
        Eigen::Vector2d edge = B - A;
        // Inward normal of CCW triangle edge A->B: (-edge.y, edge.x)
        Eigen::Vector2d n(-edge.y(), edge.x());
        next_poly.clear();
        const size_t m = poly.size();
        if (m < 3) return {};
        for (size_t i = 0; i < m; ++i) {
            const Eigen::Vector2d& P = poly[i];
            const Eigen::Vector2d& Q = poly[(i + 1) % m];
            double dP = n.dot(P - A);
            double dQ = n.dot(Q - A);
            bool inP = dP >= -1e-12;
            bool inQ = dQ >= -1e-12;
            if (inP) next_poly.push_back(P);
            if (inP != inQ && std::abs(dQ - dP) > 1e-20) {
                double t = dP / (dP - dQ);
                next_poly.push_back(P + std::clamp(t, 0.0, 1.0) * (Q - P));
            }
        }
        poly.swap(next_poly);
    }
    return poly;
}

double min_caliper_width(const std::vector<Eigen::Vector2d>& pts) {
    const size_t n = pts.size();
    if (n < 3) return 0.0;
    double min_w = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < n; ++i) {
        Eigen::Vector2d d = pts[(i + 1) % n] - pts[i];
        double len = d.norm();
        if (len < 1e-8) continue;
        Eigen::Vector2d nrm(-d.y() / len, d.x() / len);
        double lo = std::numeric_limits<double>::infinity();
        double hi = -std::numeric_limits<double>::infinity();
        for (const auto& p : pts) {
            double v = nrm.dot(p);
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
        min_w = std::min(min_w, hi - lo);
    }
    return std::isfinite(min_w) ? min_w : 0.0;
}

class TriangulatedDomain2D {
public:
    struct CompRings {
        std::vector<Eigen::Vector2d> outer;
        std::vector<std::vector<Eigen::Vector2d>> holes;
    };

    std::vector<CompRings> comps;
    std::vector<std::array<Eigen::Vector2d, 3>> tris;
    std::vector<std::array<bool, 3>> tri_edge_bnd;
    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> bnd_segs;
    double cell = 0.16;
    std::unordered_map<int64_t, std::vector<int>> tri_grid;
    std::unordered_map<int64_t, std::vector<int>> seg_grid;

    static int64_t pack2(int ix, int iy) {
        return (static_cast<int64_t>(ix) << 32) | static_cast<uint32_t>(iy);
    }

    static std::vector<Eigen::Vector2d> clean_ring(const Eigen::MatrixXd& m, bool want_ccw) {
        std::vector<Eigen::Vector2d> out;
        out.reserve(m.rows());
        for (int i = 0; i < m.rows(); ++i) {
            Eigen::Vector2d p = m.row(i).head<2>();
            if (out.empty() || (p - out.back()).norm() > 1e-7) out.push_back(p);
        }
        if (out.size() > 1 && (out.front() - out.back()).norm() < 1e-7) out.pop_back();
        if (out.size() < 3) return {};
        double a = signed_area_ring(out);
        if (std::abs(a) < 1e-10) return {};
        if ((want_ccw && a < 0.0) || (!want_ccw && a > 0.0)) {
            std::reverse(out.begin(), out.end());
        }
        return out;
    }

    explicit TriangulatedDomain2D(const std::vector<PolyWithHoles2D>& polys) {
        using K = CGAL::Exact_predicates_inexact_constructions_kernel;
        using Vb = CGAL::Triangulation_vertex_base_with_info_2<int, K>;
        using Fb = CGAL::Constrained_triangulation_face_base_2<K>;
        using Tds = CGAL::Triangulation_data_structure_2<Vb, Fb>;
        using CDT = CGAL::Constrained_Delaunay_triangulation_2<K, Tds, CGAL::Exact_predicates_tag>;
        using Point2 = CDT::Point;

        for (const auto& ph : polys) {
            CompRings cr;
            cr.outer = clean_ring(ph.first, true);
            if (cr.outer.size() < 3) continue;
            for (const auto& h : ph.second) {
                auto hc = clean_ring(h, false);
                if (hc.size() >= 3) cr.holes.push_back(std::move(hc));
            }

            CDT cdt;
            auto add_ring = [&](const std::vector<Eigen::Vector2d>& r) {
                size_t m = r.size();
                std::vector<CDT::Vertex_handle> vhs(m);
                for (size_t i = 0; i < m; ++i) vhs[i] = cdt.insert(Point2(r[i].x(), r[i].y()));
                for (size_t i = 0; i < m; ++i) {
                    size_t j = (i + 1) % m;
                    if (vhs[i] != vhs[j]) cdt.insert_constraint(vhs[i], vhs[j]);
                    int si = static_cast<int>(bnd_segs.size());
                    bnd_segs.emplace_back(r[i], r[j]);
                    double x0 = std::min(r[i].x(), r[j].x()), x1 = std::max(r[i].x(), r[j].x());
                    double y0 = std::min(r[i].y(), r[j].y()), y1 = std::max(r[i].y(), r[j].y());
                    for (int ix = static_cast<int>(std::floor(x0 / cell)); ix <= static_cast<int>(std::floor(x1 / cell)); ++ix)
                        for (int iy = static_cast<int>(std::floor(y0 / cell)); iy <= static_cast<int>(std::floor(y1 / cell)); ++iy)
                            seg_grid[pack2(ix, iy)].push_back(si);
                }
            };
            add_ring(cr.outer);
            for (const auto& hr : cr.holes) add_ring(hr);

            for (auto fit = cdt.finite_faces_begin(); fit != cdt.finite_faces_end(); ++fit) {
                Eigen::Vector2d p0(fit->vertex(0)->point().x(), fit->vertex(0)->point().y());
                Eigen::Vector2d p1(fit->vertex(1)->point().x(), fit->vertex(1)->point().y());
                Eigen::Vector2d p2(fit->vertex(2)->point().x(), fit->vertex(2)->point().y());
                double a2 = (p1.x() - p0.x()) * (p2.y() - p0.y()) - (p1.y() - p0.y()) * (p2.x() - p0.x());
                if (std::abs(a2) <= 1e-13) continue;
                Eigen::Vector2d cen = (p0 + p1 + p2) / 3.0;
                if (!point_in_vec_ring(cen, cr.outer)) continue;
                bool in_h = false;
                for (const auto& hr : cr.holes) {
                    if (point_in_vec_ring(cen, hr)) { in_h = true; break; }
                }
                if (in_h) continue;
                bool c0 = fit->is_constrained(0);
                bool c1 = fit->is_constrained(1);
                bool c2 = fit->is_constrained(2);
                std::array<bool, 3> ebnd = (a2 >= 0.0)
                    ? std::array<bool, 3>{c2, c0, c1}
                    : std::array<bool, 3>{c1, c0, c2};
                if (a2 < 0.0) std::swap(p1, p2);
                int ti = static_cast<int>(tris.size());
                tris.push_back({p0, p1, p2});
                tri_edge_bnd.push_back(ebnd);
                double x0 = std::min({p0.x(), p1.x(), p2.x()}), x1 = std::max({p0.x(), p1.x(), p2.x()});
                double y0 = std::min({p0.y(), p1.y(), p2.y()}), y1 = std::max({p0.y(), p1.y(), p2.y()});
                for (int ix = static_cast<int>(std::floor(x0 / cell)); ix <= static_cast<int>(std::floor(x1 / cell)); ++ix)
                    for (int iy = static_cast<int>(std::floor(y0 / cell)); iy <= static_cast<int>(std::floor(y1 / cell)); ++iy)
                        tri_grid[pack2(ix, iy)].push_back(ti);
            }
            comps.push_back(std::move(cr));
        }
    }

    bool contains_point(const Eigen::Vector2d& p) const {
        for (const auto& cr : comps) {
            if (!point_in_vec_ring(p, cr.outer)) continue;
            bool in_h = false;
            for (const auto& hr : cr.holes) {
                if (point_in_vec_ring(p, hr)) { in_h = true; break; }
            }
            if (!in_h) return true;
        }
        return false;
    }

    bool quad_strictly_inside(const std::array<Eigen::Vector2d, 4>& q) const {
        Eigen::Vector2d cen = 0.25 * (q[0] + q[1] + q[2] + q[3]);
        if (!contains_point(cen)) return false;

        double x0 = std::min({q[0].x(), q[1].x(), q[2].x(), q[3].x()}) - 1e-5;
        double x1 = std::max({q[0].x(), q[1].x(), q[2].x(), q[3].x()}) + 1e-5;
        double y0 = std::min({q[0].y(), q[1].y(), q[2].y(), q[3].y()}) - 1e-5;
        double y1 = std::max({q[0].y(), q[1].y(), q[2].y(), q[3].y()}) + 1e-5;

        auto pt_in_ccw_quad = [&](const Eigen::Vector2d& p) {
            for (int e = 0; e < 4; ++e) {
                Eigen::Vector2d edge = q[(e + 1) % 4] - q[e];
                Eigen::Vector2d n(-edge.y(), edge.x());
                if (n.dot(p - q[e]) < -1e-9) return false;
            }
            return true;
        };

        for (int ix = static_cast<int>(std::floor(x0 / cell)); ix <= static_cast<int>(std::floor(x1 / cell)); ++ix) {
            for (int iy = static_cast<int>(std::floor(y0 / cell)); iy <= static_cast<int>(std::floor(y1 / cell)); ++iy) {
                auto it = seg_grid.find(pack2(ix, iy));
                if (it == seg_grid.end()) continue;
                for (int si : it->second) {
                    const auto& seg = bnd_segs[si];
                    if (pt_in_ccw_quad(seg.first) || pt_in_ccw_quad(seg.second)) return false;
                    for (int e = 0; e < 4; ++e) {
                        if (segs_intersect_2d(q[e], q[(e + 1) % 4], seg.first, seg.second)) return false;
                    }
                }
            }
        }
        return true;
    }

    struct ClippedPiece2D {
        std::vector<Eigen::Vector2d> outer_xy;
        std::vector<std::vector<Eigen::Vector2d>> convex_parts_xy;
    };

    std::vector<ClippedPiece2D> clip_quad(const std::array<Eigen::Vector2d, 4>& q) const {
        double x0 = std::min({q[0].x(), q[1].x(), q[2].x(), q[3].x()});
        double x1 = std::max({q[0].x(), q[1].x(), q[2].x(), q[3].x()});
        double y0 = std::min({q[0].y(), q[1].y(), q[2].y(), q[3].y()});
        double y1 = std::max({q[0].y(), q[1].y(), q[2].y(), q[3].y()});

        std::vector<int> cand_tris;
        for (int ix = static_cast<int>(std::floor(x0 / cell)); ix <= static_cast<int>(std::floor(x1 / cell)); ++ix) {
            for (int iy = static_cast<int>(std::floor(y0 / cell)); iy <= static_cast<int>(std::floor(y1 / cell)); ++iy) {
                auto it = tri_grid.find(pack2(ix, iy));
                if (it != tri_grid.end()) {
                    cand_tris.insert(cand_tris.end(), it->second.begin(), it->second.end());
                }
            }
        }
        if (cand_tris.empty()) return {};
        std::sort(cand_tris.begin(), cand_tris.end());
        cand_tris.erase(std::unique(cand_tris.begin(), cand_tris.end()), cand_tris.end());

        // Snap vertices to 0.1 micron grid so shared mesh-edge intersections unify identically
        std::map<std::pair<int64_t, int64_t>, int> snap_map;
        std::vector<Eigen::Vector2d> v_pool;
        auto get_vid = [&](const Eigen::Vector2d& p) -> int {
            std::pair<int64_t, int64_t> key{
                static_cast<int64_t>(std::llround(p.x() * 1e7)),
                static_cast<int64_t>(std::llround(p.y() * 1e7))
            };
            auto it = snap_map.find(key);
            if (it != snap_map.end()) return it->second;
            int id = static_cast<int>(v_pool.size());
            snap_map[key] = id;
            v_pool.push_back(p);
            return id;
        };

        std::vector<std::vector<int>> pieces_vids;
        std::vector<std::vector<Eigen::Vector2d>> pieces_xy;

        for (int ti : cand_tris) {
            auto cp = clip_poly_against_ccw_tri(q, tris[ti]);
            if (cp.size() < 3 || signed_area_ring(cp) < 1e-9) continue;
            std::vector<int> vids;
            for (const auto& pt : cp) {
                int id = get_vid(pt);
                if (vids.empty() || vids.back() != id) vids.push_back(id);
            }
            if (vids.size() > 1 && vids.front() == vids.back()) vids.pop_back();
            if (vids.size() < 3) continue;
            std::vector<Eigen::Vector2d> clean_xy;
            clean_xy.reserve(vids.size());
            for (int id : vids) clean_xy.push_back(v_pool[id]);
            if (signed_area_ring(clean_xy) < 1e-9) continue;
            pieces_vids.push_back(std::move(vids));
            pieces_xy.push_back(std::move(clean_xy));
        }

        const int nP = static_cast<int>(pieces_vids.size());
        if (nP == 0) return {};

        // Union-Find on pieces sharing cancelled internal half-edges (u->v and v->u)
        std::vector<int> parent(nP);
        std::iota(parent.begin(), parent.end(), 0);
        auto find_p = [&](auto& self, int x) -> int {
            return parent[x] == x ? x : (parent[x] = self(self, parent[x]));
        };
        auto unite_p = [&](int a, int b) {
            a = find_p(find_p, a); b = find_p(find_p, b);
            if (a != b) parent[b] = a;
        };

        std::map<std::pair<int, int>, int> he_owner;
        std::set<std::pair<int, int>> cancelled;
        for (int pi = 0; pi < nP; ++pi) {
            const auto& pv = pieces_vids[pi];
            size_t m = pv.size();
            for (size_t k = 0; k < m; ++k) {
                int u = pv[k], v = pv[(k + 1) % m];
                auto rev = he_owner.find({v, u});
                if (rev != he_owner.end()) {
                    unite_p(pi, rev->second);
                    cancelled.insert({u, v});
                    cancelled.insert({v, u});
                } else {
                    he_owner[{u, v}] = pi;
                }
            }
        }

        std::map<int, std::vector<int>> groups;
        for (int pi = 0; pi < nP; ++pi) groups[find_p(find_p, pi)].push_back(pi);

        std::vector<ClippedPiece2D> result;
        for (const auto& kv : groups) {
            const auto& g_pieces = kv.second;
            std::unordered_map<int, std::vector<int>> out_edges;
            for (int pi : g_pieces) {
                const auto& pv = pieces_vids[pi];
                size_t m = pv.size();
                for (size_t k = 0; k < m; ++k) {
                    int u = pv[k], v = pv[(k + 1) % m];
                    if (cancelled.count({u, v}) == 0) {
                        out_edges[u].push_back(v);
                    }
                }
            }
            if (out_edges.empty()) continue;

            // Trace largest outer boundary loop
            std::set<std::pair<int, int>> used_he;
            std::vector<Eigen::Vector2d> best_loop;
            double best_area = 0.0;

            for (const auto& oe : out_edges) {
                for (int second_v : oe.second) {
                    if (used_he.count({oe.first, second_v})) continue;
                    std::vector<int> loop_ids;
                    int prev = oe.first, cur = second_v;
                    loop_ids.push_back(prev);
                    used_he.insert({prev, cur});
                    for (int step = 0; step < 512; ++step) {
                        if (cur == oe.first) break;
                        loop_ids.push_back(cur);
                        auto it = out_edges.find(cur);
                        if (it == out_edges.end() || it->second.empty()) break;
                        int nxt = -1;
                        if (it->second.size() == 1) {
                            nxt = it->second[0];
                        } else {
                            // Pick unused outgoing edge turning most clockwise (exterior walk)
                            Eigen::Vector2d dir_in = (v_pool[cur] - v_pool[prev]).normalized();
                            double best_ang = std::numeric_limits<double>::infinity();
                            for (int cand : it->second) {
                                if (used_he.count({cur, cand})) continue;
                                Eigen::Vector2d d_out = (v_pool[cand] - v_pool[cur]).normalized();
                                double ang = std::atan2(dir_in.x() * d_out.y() - dir_in.y() * d_out.x(), dir_in.dot(d_out));
                                if (ang < best_ang) { best_ang = ang; nxt = cand; }
                            }
                        }
                        if (nxt < 0 || used_he.count({cur, nxt})) break;
                        used_he.insert({cur, nxt});
                        prev = cur;
                        cur = nxt;
                    }
                    if (loop_ids.size() >= 3) {
                        std::vector<Eigen::Vector2d> lpts;
                        for (int id : loop_ids) lpts.push_back(v_pool[id]);
                        // Simplify nearly collinear intermediate vertices along straight cut lines
                        bool changed = true;
                        while (changed && lpts.size() > 3) {
                            changed = false;
                            for (size_t i = 0; i < lpts.size(); ++i) {
                                const auto& a = lpts[(i + lpts.size() - 1) % lpts.size()];
                                const auto& b = lpts[i];
                                const auto& c = lpts[(i + 1) % lpts.size()];
                                Eigen::Vector2d e1 = b - a, e2 = c - b;
                                double l1 = e1.norm(), l2 = e2.norm();
                                if (l1 < 2e-4 || (e1.dot(e2) > 0.0 && std::abs(e1.x() * e2.y() - e1.y() * e2.x()) < 2e-4 * (l1 + l2))) {
                                    lpts.erase(lpts.begin() + i);
                                    changed = true;
                                    break;
                                }
                            }
                        }
                        double a = signed_area_ring(lpts);
                        if (a > best_area) {
                            best_area = a;
                            best_loop = std::move(lpts);
                        }
                    }
                }
            }
            if (best_loop.size() >= 3 && best_area > 1e-8) {
                ClippedPiece2D item;
                item.outer_xy = std::move(best_loop);
                for (int pi : g_pieces) item.convex_parts_xy.push_back(pieces_xy[pi]);
                result.push_back(std::move(item));
            }
        }
        return result;
    }
};

// ============================================================================
// 4. 3D Prism Construction & Exact Polyhedron Half-Space Clipping
// ============================================================================
Eigen::MatrixXd box_corners_3d(
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& ex,
    const Eigen::Vector3d& ey,
    const Eigen::Vector3d& ez,
    double L = kTileL,
    double W = kTileW,
    double T = kTileT
) {
    const double hx = 0.5 * L, hy = 0.5 * W, hz = 0.5 * T;
    Eigen::MatrixXd V(8, 3);
    const double sx[4] = {-hx, hx, hx, -hx};
    const double sy[4] = {-hy, -hy, hy, hy};
    for (int i = 0; i < 4; ++i) {
        Eigen::Vector3d mid = c + sx[i] * ex + sy[i] * ey;
        V.row(i) = (mid - hz * ez).transpose();
        V.row(i + 4) = (mid + hz * ez).transpose();
    }
    return V;
}

void prism_from_uv_ring(
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& ex,
    const Eigen::Vector3d& ey,
    const Eigen::Vector3d& ez,
    const std::vector<Eigen::Vector2d>& uv_ring,
    double T,
    Eigen::MatrixXd& verts,
    std::vector<std::vector<int>>& faces
) {
    const int m = static_cast<int>(uv_ring.size());
    verts.resize(2 * m, 3);
    for (int i = 0; i < m; ++i) {
        Eigen::Vector3d mid = c + uv_ring[i].x() * ex + uv_ring[i].y() * ey;
        verts.row(i) = (mid - 0.5 * T * ez).transpose();
        verts.row(m + i) = (mid + 0.5 * T * ez).transpose();
    }
    faces.clear();
    faces.reserve(m + 2);
    std::vector<int> bot(m), top(m);
    for (int i = 0; i < m; ++i) {
        bot[i] = m - 1 - i;
        top[i] = m + i;
    }
    faces.push_back(std::move(bot));
    faces.push_back(std::move(top));
    for (int i = 0; i < m; ++i) {
        int j = (i + 1) % m;
        faces.push_back({i, j, m + j, m + i});
    }
}

bool clip_polyhedron_halfspace(
    Eigen::MatrixXd& verts,
    std::vector<std::vector<int>>& faces,
    const Eigen::Vector3d& normal,
    double offset,
    bool& did_cut
) {
    const int nV = verts.rows();
    if (nV < 4 || faces.size() < 4) return false;
    Eigen::VectorXd vals = (verts * normal).array() - offset;
    if (vals.minCoeff() >= -1e-9) {
        did_cut = false;
        return true;
    }
    if (vals.maxCoeff() <= 1e-9) {
        did_cut = true;
        return false;
    }
    did_cut = true;

    std::vector<Eigen::Vector3d> new_verts(nV);
    for (int i = 0; i < nV; ++i) new_verts[i] = verts.row(i).transpose();

    std::map<std::pair<int, int>, int> edge_cut;
    auto get_cut_vert = [&](int u, int v) -> int {
        std::pair<int, int> key = (u < v) ? std::make_pair(u, v) : std::make_pair(v, u);
        auto it = edge_cut.find(key);
        if (it != edge_cut.end()) return it->second;
        double vu = vals[u], vv = vals[v];
        double t = std::clamp(vu / (vu - vv), 0.0, 1.0);
        Eigen::Vector3d p = new_verts[u] + t * (new_verts[v] - new_verts[u]);
        int idx = static_cast<int>(new_verts.size());
        new_verts.push_back(p);
        edge_cut[key] = idx;
        return idx;
    };

    std::vector<std::vector<int>> new_faces;
    std::vector<std::pair<int, int>> cap_segs;

    for (const auto& f : faces) {
        std::vector<int> clipped;
        int enter_v = -1, exit_v = -1;
        size_t n = f.size();
        for (size_t i = 0; i < n; ++i) {
            int u = f[i], v = f[(i + 1) % n];
            bool in_u = vals[u] >= -1e-12;
            bool in_v = vals[v] >= -1e-12;
            if (in_u) clipped.push_back(u);
            if (in_u != in_v) {
                int w = get_cut_vert(u, v);
                clipped.push_back(w);
                if (in_u && !in_v) exit_v = w;
                else enter_v = w;
            }
        }
        std::vector<int> clean;
        for (int idx : clipped) {
            if (clean.empty() || clean.back() != idx) clean.push_back(idx);
        }
        if (clean.size() > 1 && clean.front() == clean.back()) clean.pop_back();
        if (clean.size() >= 3) {
            new_faces.push_back(std::move(clean));
            if (exit_v >= 0 && enter_v >= 0 && exit_v != enter_v) {
                cap_segs.emplace_back(exit_v, enter_v);
            }
        }
    }

    if (cap_segs.size() >= 3) {
        std::unordered_map<int, int> nxt_map;
        for (const auto& s : cap_segs) nxt_map[s.first] = s.second;
        int start = cap_segs[0].first;
        std::vector<int> loop{start};
        int cur = start;
        for (size_t step = 0; step <= cap_segs.size() + 1; ++step) {
            auto it = nxt_map.find(cur);
            if (it == nxt_map.end() || it->second == start) break;
            loop.push_back(it->second);
            cur = it->second;
        }
        if (loop.size() >= 3) {
            Eigen::Vector3d p0 = new_verts[loop[0]];
            Eigen::Vector3d area_vec = Eigen::Vector3d::Zero();
            for (size_t k = 1; k + 1 < loop.size(); ++k) {
                area_vec += (new_verts[loop[k]] - p0).cross(new_verts[loop[k + 1]] - p0);
            }
            if (area_vec.dot(normal) > 0.0) std::reverse(loop.begin(), loop.end());
            new_faces.push_back(std::move(loop));
        }
    }

    std::vector<int> used_flag(new_verts.size(), -1);
    std::vector<Eigen::Vector3d> compact_v;
    for (const auto& f : new_faces) {
        for (int idx : f) {
            if (used_flag[idx] < 0) {
                used_flag[idx] = static_cast<int>(compact_v.size());
                compact_v.push_back(new_verts[idx]);
            }
        }
    }
    if (compact_v.size() < 4 || new_faces.size() < 4) return false;

    verts.resize(compact_v.size(), 3);
    for (size_t i = 0; i < compact_v.size(); ++i) verts.row(i) = compact_v[i].transpose();
    for (auto& f : new_faces) {
        for (int& idx : f) idx = used_flag[idx];
    }
    faces = std::move(new_faces);
    return true;
}

bool clip_convex_cloud_halfspace(Eigen::MatrixXd& P, const Eigen::Vector3d& normal, double offset) {
    // Clip a convex prism's vertex set P against dot(x, normal) >= offset,
    // computing the 2D convex hull on the cut plane so vertex count stays O(12) across repeated trims!
    const int n = P.rows();
    if (n == 0) return false;
    Eigen::VectorXd vals = (P * normal).array() - offset;
    if (vals.minCoeff() >= -1e-9) return true;
    if (vals.maxCoeff() <= 1e-9) return false;

    std::vector<Eigen::Vector3d> kept;
    kept.reserve(n + 16);
    for (int i = 0; i < n; ++i) {
        if (vals[i] >= -1e-12) kept.push_back(P.row(i).transpose());
    }

    // Collect intersection points on the cut plane and keep only their 2D convex hull vertices
    std::vector<Eigen::Vector3d> cut_pts;
    for (int i = 0; i < n; ++i) {
        if (vals[i] < -1e-12) continue;
        for (int j = 0; j < n; ++j) {
            if (vals[j] >= -1e-12) continue;
            double dv = vals[i] - vals[j];
            if (std::abs(dv) > 1e-15) {
                double t = std::clamp(vals[i] / dv, 0.0, 1.0);
                cut_pts.push_back((1.0 - t) * P.row(i).transpose() + t * P.row(j).transpose());
            }
        }
    }
    if (!cut_pts.empty()) {
        Eigen::Vector3d n_hat = normal.normalized();
        Eigen::Vector3d ref = (std::abs(n_hat.z()) < 0.9) ? Eigen::Vector3d(0, 0, 1) : Eigen::Vector3d(1, 0, 0);
        Eigen::Vector3d u_ax = n_hat.cross(ref).normalized();
        Eigen::Vector3d v_ax = n_hat.cross(u_ax).normalized();
        Eigen::Vector3d p0 = cut_pts[0];
        struct P2 { double x, y; int idx; };
        std::vector<P2> q2;
        q2.reserve(cut_pts.size());
        for (size_t k = 0; k < cut_pts.size(); ++k) {
            Eigen::Vector3d d = cut_pts[k] - p0;
            q2.push_back({d.dot(u_ax), d.dot(v_ax), static_cast<int>(k)});
        }
        std::sort(q2.begin(), q2.end(), [](const P2& a, const P2& b) {
            return (a.x < b.x - 1e-7) || (std::abs(a.x - b.x) <= 1e-7 && a.y < b.y);
        });
        // Deduplicate near-identical points
        std::vector<P2> uq;
        for (const auto& pt : q2) {
            if (uq.empty() || std::hypot(pt.x - uq.back().x, pt.y - uq.back().y) > 1e-5) uq.push_back(pt);
        }
        auto cross2 = [](const P2& o, const P2& a, const P2& b) {
            return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
        };
        std::vector<P2> hull;
        if (uq.size() <= 3) {
            hull = uq;
        } else {
            for (const auto& pt : uq) {
                while (hull.size() >= 2 && cross2(hull[hull.size() - 2], hull.back(), pt) <= 1e-10) hull.pop_back();
                hull.push_back(pt);
            }
            size_t t_sz = hull.size() + 1;
            for (int i = static_cast<int>(uq.size()) - 2; i >= 0; --i) {
                while (hull.size() >= t_sz && cross2(hull[hull.size() - 2], hull.back(), uq[i]) <= 1e-10) hull.pop_back();
                hull.push_back(uq[i]);
            }
            if (hull.size() > 1) hull.pop_back();
        }
        for (const auto& h : hull) kept.push_back(cut_pts[h.idx]);
    }
    if (kept.size() < 4) return false;
    P.resize(kept.size(), 3);
    for (size_t i = 0; i < kept.size(); ++i) P.row(i) = kept[i].transpose();
    return true;
}

double exact_uv_footprint_area(const TileCpp& t);

std::vector<TileCpp> make_tile_with_domain(
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& ex,
    const Eigen::Vector3d& ey,
    const Eigen::Vector3d& ez,
    const TriangulatedDomain2D* dom,
    double L,
    double W,
    double T,
    double min_area_frac,
    bool clip_wall
) {
    const double hx = 0.5 * L, hy = 0.5 * W;
    std::vector<Eigen::Vector2d> uv_rect{{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}};
    Eigen::Matrix2d J;
    J.col(0) = ex.head<2>();
    J.col(1) = ey.head<2>();
    double detJ = J.determinant();
    if (std::abs(detJ) < 1e-12) return {};
    const double full_area = L * W;

    Eigen::MatrixXd verts0;
    std::vector<std::vector<int>> faces0;
    prism_from_uv_ring(c, ex, ey, ez, uv_rect, T, verts0, faces0);

    const Eigen::Vector3d ez_floor(0.0, 0.0, 1.0);
    const Eigen::Vector3d ex_wall(1.0, 0.0, 0.0);
    bool base_floor_cut = false;
    if (!clip_polyhedron_halfspace(verts0, faces0, ez_floor, 0.0, base_floor_cut)) return {};
    bool base_wall_cut = false;
    if (clip_wall && verts0.col(0).minCoeff() < -1e-5 && c.x() < 0.25) {
        if (!clip_polyhedron_halfspace(verts0, faces0, ex_wall, 0.0, base_wall_cut)) return {};
    }

    auto make_tile_struct = [&](Eigen::MatrixXd&& v_in, std::vector<std::vector<int>>&& f_in,
                                std::vector<Eigen::MatrixXd>&& p_in, bool out_cut) -> std::optional<TileCpp> {
        Eigen::VectorXd proj_u = (v_in.rowwise() - c.transpose()) * ex;
        Eigen::VectorXd proj_v = (v_in.rowwise() - c.transpose()) * ey;
        if ((proj_u.maxCoeff() - proj_u.minCoeff()) < 1e-5 ||
            (proj_v.maxCoeff() - proj_v.minCoeff()) < 1e-5) {
            return std::nullopt;
        }
        TileCpp t;
        t.c = c; t.ex = ex; t.ey = ey; t.ez = ez;
        t.verts = std::move(v_in);
        t.faces = std::move(f_in);
        t.parts = std::move(p_in);
        t.center = t.verts.colwise().mean().transpose();
        t.radius = 0.0;
        for (int i = 0; i < t.verts.rows(); ++i) {
            t.radius = std::max(t.radius, (t.verts.row(i).transpose() - t.center).norm());
        }
        t.is_cut = out_cut || base_floor_cut || base_wall_cut;
        t.outline_cut = out_cut || base_wall_cut;
        t.floor_cut = base_floor_cut;
        if (out_cut && exact_uv_footprint_area(t) < min_area_frac * full_area) {
            return std::nullopt;
        }
        return t;
    };

    if (!dom) {
        std::vector<Eigen::MatrixXd> parts{verts0};
        if (auto t = make_tile_struct(std::move(verts0), std::move(faces0), std::move(parts), false)) {
            return {*t};
        }
        return {};
    }

    // Check if BOTH bottom and top 3D faces of the brick lie strictly inside `dom` in XY:
    // if so, keep the brick 100% UNCUT (zero boundary cuts)!
    Eigen::MatrixXd raw_box = box_corners_3d(c, ex, ey, ez, L, W, T);
    std::array<Eigen::Vector2d, 4> q_bot, q_top;
    for (int i = 0; i < 4; ++i) {
        q_bot[i] = raw_box.row(i).head<2>();
        q_top[i] = raw_box.row(i + 4).head<2>();
    }
    if (detJ < 0.0) {
        std::swap(q_bot[1], q_bot[3]);
        std::swap(q_top[1], q_top[3]);
    }
    if (dom->quad_strictly_inside(q_bot) && dom->quad_strictly_inside(q_top)) {
        std::vector<Eigen::MatrixXd> parts{verts0};
        if (auto t = make_tile_struct(std::move(verts0), std::move(faces0), std::move(parts), false)) {
            return {*t};
        }
        return {};
    }

    // Otherwise, slice the 3D brick VERTICALLY (normal = (nx, ny, 0)) by the 2D boundary polygon `dom`!
    const double x0 = verts0.col(0).minCoeff(), x1 = verts0.col(0).maxCoeff();
    const double y0 = verts0.col(1).minCoeff(), y1 = verts0.col(1).maxCoeff();
    std::vector<int> cand_tris;
    for (int ix = static_cast<int>(std::floor(x0 / dom->cell)); ix <= static_cast<int>(std::floor(x1 / dom->cell)); ++ix) {
        for (int iy = static_cast<int>(std::floor(y0 / dom->cell)); iy <= static_cast<int>(std::floor(y1 / dom->cell)); ++iy) {
            auto it = dom->tri_grid.find(TriangulatedDomain2D::pack2(ix, iy));
            if (it != dom->tri_grid.end()) {
                cand_tris.insert(cand_tris.end(), it->second.begin(), it->second.end());
            }
        }
    }
    if (cand_tris.empty()) return {};
    std::sort(cand_tris.begin(), cand_tris.end());
    cand_tris.erase(std::unique(cand_tris.begin(), cand_tris.end()), cand_tris.end());

    struct TriPiece3D {
        int ti;
        Eigen::MatrixXd verts;
        std::vector<std::vector<int>> faces;
        std::array<Eigen::Vector3d, 3> edge_n;
        std::array<double, 3> edge_off;
        std::array<bool, 3> edge_is_bnd;
        std::array<bool, 3> edge_did_cut;
    };
    std::vector<TriPiece3D> pieces;
    for (int ti : cand_tris) {
        Eigen::MatrixXd vt = verts0;
        std::vector<std::vector<int>> ft = faces0;
        std::array<Eigen::Vector3d, 3> en;
        std::array<double, 3> eo;
        std::array<bool, 3> edc{false, false, false};
        bool ok = true;
        for (int e = 0; e < 3; ++e) {
            const Eigen::Vector2d& A = dom->tris[ti][e];
            const Eigen::Vector2d& B = dom->tris[ti][(e + 1) % 3];
            Eigen::Vector2d d = B - A;
            double len = d.norm();
            if (len < 1e-12) { ok = false; break; }
            en[e] = Eigen::Vector3d(-d.y() / len, d.x() / len, 0.0);
            eo[e] = en[e].head<2>().dot(A);
            bool dc = false;
            if (!clip_polyhedron_halfspace(vt, ft, en[e], eo[e], dc)) {
                ok = false;
                break;
            }
            edc[e] = dc;
        }
        if (ok && vt.rows() >= 4 && ft.size() >= 4) {
            pieces.push_back({ti, std::move(vt), std::move(ft), en, eo, dom->tri_edge_bnd[ti], edc});
        }
    }
    if (pieces.empty()) return {};

    // Group pieces into connected components via shared 3D vertices (snapped to 1 micron)
    const int nP = static_cast<int>(pieces.size());
    std::vector<int> parent(nP);
    std::iota(parent.begin(), parent.end(), 0);
    auto find_p = [&](auto& self, int x) -> int { return parent[x] == x ? x : (parent[x] = self(self, parent[x])); };
    auto unite_p = [&](int a, int b) { a = find_p(find_p, a); b = find_p(find_p, b); if (a != b) parent[b] = a; };

    std::map<std::tuple<int64_t, int64_t, int64_t>, int> v_owner;
    for (int pi = 0; pi < nP; ++pi) {
        for (int vi = 0; vi < pieces[pi].verts.rows(); ++vi) {
            auto key = std::make_tuple(
                static_cast<int64_t>(std::llround(pieces[pi].verts(vi, 0) * 1e5)),
                static_cast<int64_t>(std::llround(pieces[pi].verts(vi, 1) * 1e5)),
                static_cast<int64_t>(std::llround(pieces[pi].verts(vi, 2) * 1e5))
            );
            auto it = v_owner.find(key);
            if (it != v_owner.end()) unite_p(pi, it->second);
            else v_owner[key] = pi;
        }
    }

    std::map<int, std::vector<int>> comps;
    for (int pi = 0; pi < nP; ++pi) comps[find_p(find_p, pi)].push_back(pi);

    std::vector<TileCpp> results;
    for (const auto& kv : comps) {
        const auto& grp = kv.second;
        bool any_bnd_cut = false;
        for (int pi : grp) {
            for (int e = 0; e < 3; ++e) {
                if (pieces[pi].edge_is_bnd[e] && pieces[pi].edge_did_cut[e]) any_bnd_cut = true;
            }
        }
        if (!any_bnd_cut) {
            // Brick touched an internal CDT edge only; it is actually 100% inside `dom`!
            Eigen::MatrixXd vc = verts0;
            std::vector<std::vector<int>> fc = faces0;
            std::vector<Eigen::MatrixXd> pts_c{vc};
            if (auto t = make_tile_struct(std::move(vc), std::move(fc), std::move(pts_c), false)) {
                results.push_back(std::move(*t));
            }
            continue;
        }

        // Fast exact convex path (99.5% of border bricks: locally convex boundary segment/corner):
        // clip `verts0, faces0` directly by all active vertical boundary planes of this component!
        Eigen::MatrixXd v_conv = verts0;
        std::vector<std::vector<int>> f_conv = faces0;
        bool conv_ok = true;
        for (int pi : grp) {
            for (int e = 0; e < 3; ++e) {
                if (pieces[pi].edge_is_bnd[e] && pieces[pi].edge_did_cut[e]) {
                    bool dc = false;
                    if (!clip_polyhedron_halfspace(v_conv, f_conv, pieces[pi].edge_n[e], pieces[pi].edge_off[e], dc)) {
                        conv_ok = false;
                        break;
                    }
                }
            }
            if (!conv_ok) break;
        }
        if (conv_ok && v_conv.rows() >= 4 && f_conv.size() >= 4) {
            Eigen::Vector2d cen2 = v_conv.colwise().mean().head<2>();
            bool all_in = dom->contains_point(cen2);
            for (int vi = 0; all_in && vi < v_conv.rows(); ++vi) {
                Eigen::Vector2d pv = v_conv.row(vi).head<2>().transpose();
                Eigen::Vector2d nudged = pv + 2e-4 * (cen2 - pv);
                if (!dom->contains_point(nudged)) all_in = false;
            }
            if (all_in) {
                std::vector<Eigen::MatrixXd> pts_c{v_conv};
                if (auto t = make_tile_struct(std::move(v_conv), std::move(f_conv), std::move(pts_c), true)) {
                    results.push_back(std::move(*t));
                    continue;
                }
            }
        }

        // General concave-boundary fallback: merge CDT vertical-prism pieces, omitting internal CDT diagonal walls!
        std::vector<Eigen::Vector3d> m_verts;
        std::vector<std::vector<int>> m_faces;
        std::vector<Eigen::MatrixXd> m_parts;
        std::map<std::tuple<int64_t, int64_t, int64_t>, int> v_map;
        auto add_v = [&](const Eigen::Vector3d& p) -> int {
            auto key = std::make_tuple(
                static_cast<int64_t>(std::llround(p.x() * 1e6)),
                static_cast<int64_t>(std::llround(p.y() * 1e6)),
                static_cast<int64_t>(std::llround(p.z() * 1e6))
            );
            auto it = v_map.find(key);
            if (it != v_map.end()) return it->second;
            int id = static_cast<int>(m_verts.size());
            v_map[key] = id;
            m_verts.push_back(p);
            return id;
        };

        for (int pi : grp) {
            const auto& pc = pieces[pi];
            m_parts.push_back(pc.verts);
            for (const auto& f : pc.faces) {
                if (f.size() < 3) continue;
                Eigen::Vector3d p0 = pc.verts.row(f[0]).transpose();
                Eigen::Vector3d n_f = Eigen::Vector3d::Zero();
                for (size_t k = 1; k + 1 < f.size(); ++k) {
                    Eigen::Vector3d v1 = pc.verts.row(f[k]).transpose() - p0;
                    Eigen::Vector3d v2 = pc.verts.row(f[k + 1]).transpose() - p0;
                    n_f += v1.cross(v2);
                }
                if (n_f.norm() < 1e-12) continue;
                n_f.normalize();
                bool is_internal_diag = false;
                for (int e = 0; e < 3; ++e) {
                    if (!pc.edge_is_bnd[e] && pc.edge_did_cut[e]) {
                        // Outward normal of clip plane (x . edge_n >= edge_off) is -edge_n
                        if (n_f.dot(-pc.edge_n[e]) > 0.999 && std::abs(p0.dot(pc.edge_n[e]) - pc.edge_off[e]) < 1e-4) {
                            is_internal_diag = true;
                            break;
                        }
                    }
                }
                if (is_internal_diag) continue;
                std::vector<int> mf;
                mf.reserve(f.size());
                for (int idx : f) mf.push_back(add_v(pc.verts.row(idx).transpose()));
                m_faces.push_back(std::move(mf));
            }
        }
        if (m_verts.size() >= 4 && m_faces.size() >= 4) {
            Eigen::MatrixXd vm(m_verts.size(), 3);
            for (size_t i = 0; i < m_verts.size(); ++i) vm.row(i) = m_verts[i].transpose();
            if (auto t = make_tile_struct(std::move(vm), std::move(m_faces), std::move(m_parts), true)) {
                results.push_back(std::move(*t));
            }
        }
    }
    return results;
}

// Compute exact 2D footprint area of a tile in its local (ex, ey) frame by summing 2D convex-hull areas of its disjoint convex parts
double exact_uv_footprint_area(const TileCpp& t) {
    auto hull_area_2d = [&](const Eigen::MatrixXd& P) -> double {
        const int n = P.rows();
        if (n < 3) return 0.0;
        struct P2 { double u, v; };
        std::vector<P2> pts(n);
        for (int i = 0; i < n; ++i) {
            Eigen::Vector3d d = P.row(i).transpose() - t.c;
            pts[i] = {d.dot(t.ex), d.dot(t.ey)};
        }
        std::sort(pts.begin(), pts.end(), [](const P2& a, const P2& b) {
            return (a.u < b.u - 1e-8) || (std::abs(a.u - b.u) <= 1e-8 && a.v < b.v);
        });
        std::vector<P2> uq;
        uq.reserve(n);
        for (const auto& p : pts) {
            if (uq.empty() || std::hypot(p.u - uq.back().u, p.v - uq.back().v) > 1e-6) uq.push_back(p);
        }
        if (uq.size() < 3) return 0.0;
        auto cross2 = [](const P2& o, const P2& a, const P2& b) {
            return (a.u - o.u) * (b.v - o.v) - (a.v - o.v) * (b.u - o.u);
        };
        std::vector<P2> H;
        for (const auto& p : uq) {
            while (H.size() >= 2 && cross2(H[H.size() - 2], H.back(), p) <= 1e-12) H.pop_back();
            H.push_back(p);
        }
        size_t t_sz = H.size() + 1;
        for (int i = static_cast<int>(uq.size()) - 2; i >= 0; --i) {
            while (H.size() >= t_sz && cross2(H[H.size() - 2], H.back(), uq[i]) <= 1e-12) H.pop_back();
            H.push_back(uq[i]);
        }
        if (H.size() > 1) H.pop_back();
        if (H.size() < 3) return 0.0;
        double a = 0.0;
        for (size_t i = 0; i < H.size(); ++i) {
            const auto& p = H[i];
            const auto& q = H[(i + 1) % H.size()];
            a += p.u * q.v - q.u * p.v;
        }
        return 0.5 * std::abs(a);
    };

    if (t.parts.empty()) return hull_area_2d(t.verts);
    double total = 0.0;
    for (const auto& P : t.parts) total += hull_area_2d(P);
    return total;
}

// Trim a tile in 3D against an obstacle tile using exact-polygon-area minimum-loss separating half-spaces
// (prioritizing parallel bed/head faces over diagonal cuts, plus 3D witness normals for steep V-funnels & bed seating).
bool bevel_trim_cut_tile_against_obstacle(TileCpp& t, const TileCpp& obs, double target_gap = 0.0055) {
    if (!t.is_cut) return false;
    Eigen::Vector3d pt, qo;
    double d = tile_closest_points_3d(t, obs, pt, qo);
    if (d >= target_gap - 1e-4) return true;

    struct CandNormal { Eigen::Vector3d n; double weight; };
    std::vector<CandNormal> cand_dirs;
    cand_dirs.reserve(18);

    // 0. Pure vertical (plumb) separating planes along bed/head directions (keeps seam/rib trims vertical!)
    const std::array<Eigen::Vector3d, 8> axes{{t.ey, -t.ey, t.ex, -t.ex, obs.ey, -obs.ey, obs.ex, -obs.ex}};
    for (const Eigen::Vector3d& raw_ax : axes) {
        Eigen::Vector3d nv(raw_ax.x(), raw_ax.y(), 0.0);
        if (nv.norm() > 1e-6) cand_dirs.push_back({nv.normalized(), 1.14});
        Eigen::Vector3d nt = raw_ax - raw_ax.dot(t.ez) * t.ez;
        if (nt.norm() > 1e-6) cand_dirs.push_back({nt.normalized(), 1.06});
    }

    // 2. True 3D face & witness normals (handles steep V-funnels like node 91 and inter-layer bed bevels cleanly)
    const std::array<Eigen::Vector3d, 7> axes_3d{{obs.ey, -obs.ey, obs.ex, -obs.ex, obs.ez, -obs.ez, t.ez}};
    for (const Eigen::Vector3d& raw_3d : axes_3d) {
        if (raw_3d.norm() > 1e-6) cand_dirs.push_back({raw_3d.normalized(), 1.00});
    }
    if (d > 1e-6) {
        Eigen::Vector3d ng3 = pt - qo;
        if (ng3.norm() > 1e-6) cand_dirs.push_back({ng3.normalized(), 0.98});
        Eigen::Vector3d ng2 = ng3 - ng3.dot(t.ez) * t.ez;
        if (ng2.norm() > 1e-6) cand_dirs.push_back({ng2.normalized(), 0.96});
    }

    // 3. Last-resort center-to-center vector (penalized so diagonal chops never beat parallel bed/head trims!)
    Eigen::Vector3d dc = t.center - obs.center;
    dc -= dc.dot(t.ez) * t.ez;
    if (dc.norm() > 1e-6) cand_dirs.push_back({dc.normalized(), 0.75});

    TileCpp best_t;
    double best_score = -1.0;

    for (const auto& cd : cand_dirs) {
        const Eigen::Vector3d& n_sep = cd.n;
        double obs_sup = (obs.verts * n_sep).maxCoeff();
        double cut_off = obs_sup + target_gap + 0.00025;

        TileCpp cand = t;
        bool did_cut = false;
        if (!clip_polyhedron_halfspace(cand.verts, cand.faces, n_sep, cut_off, did_cut)) continue;

        Eigen::VectorXd proj_u = (cand.verts.rowwise() - cand.c.transpose()) * cand.ex;
        Eigen::VectorXd proj_v = (cand.verts.rowwise() - cand.c.transpose()) * cand.ey;
        double du = proj_u.maxCoeff() - proj_u.minCoeff();
        double dv = proj_v.maxCoeff() - proj_v.minCoeff();
        if (du < 1e-5 || dv < 1e-5) continue;

        if (cand.parts.size() <= 1) {
            cand.parts = {cand.verts};
        } else {
            std::vector<Eigen::MatrixXd> new_parts;
            for (auto P : cand.parts) {
                if (clip_convex_cloud_halfspace(P, n_sep, cut_off)) {
                    new_parts.push_back(std::move(P));
                }
            }
            if (new_parts.empty()) continue;
            cand.parts = std::move(new_parts);
        }
        cand.center = cand.verts.colwise().mean().transpose();
        cand.radius = 0.0;
        for (int i = 0; i < cand.verts.rows(); ++i) {
            cand.radius = std::max(cand.radius, (cand.verts.row(i).transpose() - cand.center).norm());
        }
        if (tile_distance_3d(cand, obs) < std::min(kJointMin, target_gap - 0.0004)) continue;

        double exact_area = exact_uv_footprint_area(cand);
        if (exact_area < 1.5e-5) continue;
        double score = exact_area * cd.weight;
        if (score > best_score) {
            best_score = score;
            best_t = std::move(cand);
        }
    }

    if (best_score < 0.0) return false;
    best_t.outline_cut = true;
    best_t.is_cut = true;
    t = std::move(best_t);
    return true;
}

// ============================================================================
// 5. 1D Gaussian Smoothing & Curve Frame Helpers
// ============================================================================
Eigen::VectorXd gaussian_smooth_1d(const Eigen::VectorXd& x, double sigma) {
    const int n = x.size();
    if (n <= 2 || sigma <= 1e-6) return x;
    int rad = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    std::vector<double> kern(2 * rad + 1);
    double ksum = 0.0;
    for (int k = -rad; k <= rad; ++k) {
        kern[k + rad] = std::exp(-0.5 * (k * k) / (sigma * sigma));
        ksum += kern[k + rad];
    }
    for (double& v : kern) v /= ksum;

    Eigen::VectorXd out(n);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = -rad; k <= rad; ++k) {
            int j = std::clamp(i + k, 0, n - 1);
            acc += kern[k + rad] * x[j];
        }
        out[i] = acc;
    }
    return out;
}

struct CurveFrames3D {
    Eigen::VectorXd s_3d;
    Eigen::MatrixXd c;
    Eigen::MatrixXd ex;
    Eigen::MatrixXd ey;
    Eigen::MatrixXd ez;
};

CurveFrames3D precompute_curve_frames_surf(
    const SmoothOffsetGridCpp& surf,
    const Eigen::MatrixXd& xy_arr,
    const Eigen::MatrixXd& tang_arr,
    const Eigen::VectorXd* shift_arr = nullptr
) {
    const int n = xy_arr.rows();
    CurveFrames3D out;
    out.c.resize(n, 3);
    out.ex.resize(n, 3);
    out.ey.resize(n, 3);
    out.ez.resize(n, 3);
    out.s_3d.resize(n);

    for (int i = 0; i < n; ++i) {
        Eigen::Vector3d pt, ez;
        surf.eval_point_and_normal(xy_arr(i, 0), xy_arr(i, 1), pt, ez);
        Eigen::Vector2d tg = tang_arr.row(i).head<2>();
        Eigen::Vector3d ex(tg.x(), tg.y(), -(ez.x() * tg.x() + ez.y() * tg.y()) / std::max(ez.z(), 1e-6));
        ex.normalize();
        Eigen::Vector3d ey = ez.cross(ex).normalized();

        if (shift_arr && shift_arr->size() == n && std::abs((*shift_arr)[i]) > 1e-9) {
            Eigen::Vector2d xy_sh = xy_arr.row(i).head<2>().transpose() + (*shift_arr)[i] * ey.head<2>();
            surf.eval_point_and_normal(xy_sh.x(), xy_sh.y(), pt, ez);
            ex = Eigen::Vector3d(tg.x(), tg.y(), -(ez.x() * tg.x() + ez.y() * tg.y()) / std::max(ez.z(), 1e-6)).normalized();
            ey = ez.cross(ex).normalized();
        }
        out.c.row(i) = pt.transpose();
        out.ex.row(i) = ex.transpose();
        out.ey.row(i) = ey.transpose();
        out.ez.row(i) = ez.transpose();
        out.s_3d[i] = (i == 0) ? 0.0 : (out.s_3d[i - 1] + (pt - out.c.row(i - 1).transpose()).norm());
    }
    return out;
}

void interp_frame_3d(
    const CurveFrames3D& fr,
    double s_val,
    Eigen::Vector3d& c,
    Eigen::Vector3d& ex,
    Eigen::Vector3d& ey,
    Eigen::Vector3d& ez
) {
    const int n = fr.s_3d.size();
    if (s_val <= fr.s_3d[0]) {
        c = fr.c.row(0); ex = fr.ex.row(0); ey = fr.ey.row(0); ez = fr.ez.row(0);
        return;
    }
    if (s_val >= fr.s_3d[n - 1]) {
        c = fr.c.row(n - 1); ex = fr.ex.row(n - 1); ey = fr.ey.row(n - 1); ez = fr.ez.row(n - 1);
        return;
    }
    auto it = std::upper_bound(fr.s_3d.data(), fr.s_3d.data() + n, s_val);
    int idx = std::clamp(static_cast<int>(it - fr.s_3d.data()) - 1, 0, n - 2);
    double ds = fr.s_3d[idx + 1] - fr.s_3d[idx];
    double w = (ds > 1e-15) ? ((s_val - fr.s_3d[idx]) / ds) : 0.0;
    c = (1.0 - w) * fr.c.row(idx).transpose() + w * fr.c.row(idx + 1).transpose();
    ez = ((1.0 - w) * fr.ez.row(idx).transpose() + w * fr.ez.row(idx + 1).transpose()).normalized();
    ex = (1.0 - w) * fr.ex.row(idx).transpose() + w * fr.ex.row(idx + 1).transpose();
    ex = (ex - ex.dot(ez) * ez).normalized();
    ey = ez.cross(ex).normalized();
}

bool resample_and_extend_polyline_2d(
    const Eigen::MatrixXd& pts_in,
    double ds,
    double ext,
    double smooth_sigma,
    Eigen::VectorXd& s_arc,
    Eigen::MatrixXd& full_xy,
    Eigen::MatrixXd& tang
) {
    std::vector<Eigen::Vector2d> pts;
    pts.reserve(pts_in.rows());
    for (int i = 0; i < pts_in.rows(); ++i) {
        Eigen::Vector2d p = pts_in.row(i).head<2>();
        if (pts.empty() || (p - pts.back()).norm() > 1e-6) pts.push_back(p);
    }
    if (pts.size() < 2) return false;

    std::vector<double> s_raw(pts.size(), 0.0);
    for (size_t i = 1; i < pts.size(); ++i) s_raw[i] = s_raw[i - 1] + (pts[i] - pts[i - 1]).norm();
    if (s_raw.back() < 1e-4) return false;

    int n_in = std::max(2, static_cast<int>(std::floor(s_raw.back() / ds)) + 1);
    Eigen::VectorXd xs(n_in), ys(n_in);
    for (int i = 0; i < n_in; ++i) {
        double sv = (i == n_in - 1) ? s_raw.back() : (i * ds);
        auto it = std::upper_bound(s_raw.begin(), s_raw.end(), sv);
        size_t idx = std::min(static_cast<size_t>(std::max<ptrdiff_t>(0, it - s_raw.begin() - 1)), pts.size() - 2);
        double seg = s_raw[idx + 1] - s_raw[idx];
        double w = (seg > 1e-15) ? ((sv - s_raw[idx]) / seg) : 0.0;
        Eigen::Vector2d p = (1.0 - w) * pts[idx] + w * pts[idx + 1];
        xs[i] = p.x();
        ys[i] = p.y();
    }
    if (n_in >= 7 && smooth_sigma > 0.0) {
        xs = gaussian_smooth_1d(xs, smooth_sigma);
        ys = gaussian_smooth_1d(ys, smooth_sigma);
    }

    int k_span = std::min(n_in - 1, 8);
    Eigen::Vector2d t_start(xs[k_span] - xs[0], ys[k_span] - ys[0]);
    t_start /= std::max(t_start.norm(), 1e-12);
    Eigen::Vector2d t_end(xs[n_in - 1] - xs[n_in - 1 - k_span], ys[n_in - 1] - ys[n_in - 1 - k_span]);
    t_end /= std::max(t_end.norm(), 1e-12);

    int n_ext = static_cast<int>(std::floor(ext / ds));
    const int n_tot = 2 * n_ext + n_in;
    full_xy.resize(n_tot, 2);
    Eigen::Vector2d p0(xs[0], ys[0]), p1(xs[n_in - 1], ys[n_in - 1]);
    for (int i = 0; i < n_ext; ++i) {
        full_xy.row(i) = (p0 - (n_ext - i) * ds * t_start).transpose();
    }
    for (int i = 0; i < n_in; ++i) {
        full_xy(n_ext + i, 0) = xs[i];
        full_xy(n_ext + i, 1) = ys[i];
    }
    for (int i = 0; i < n_ext; ++i) {
        full_xy.row(n_ext + n_in + i) = (p1 + (i + 1) * ds * t_end).transpose();
    }

    s_arc.resize(n_tot);
    s_arc[0] = 0.0;
    for (int i = 1; i < n_tot; ++i) {
        s_arc[i] = s_arc[i - 1] + (full_xy.row(i) - full_xy.row(i - 1)).norm();
    }
    tang.resize(n_tot, 2);
    for (int i = 0; i < n_tot; ++i) {
        int a = std::max(0, i - 1), b = std::min(n_tot - 1, i + 1);
        Eigen::Vector2d tg = (full_xy.row(b) - full_xy.row(a)).transpose();
        tang.row(i) = (tg / std::max(tg.norm(), 1e-12)).transpose();
    }
    return true;
}

void center_between_curves_2d(
    Eigen::MatrixXd& xy_mid,
    Eigen::MatrixXd& tang_mid,
    const std::vector<Eigen::MatrixXd>& lo_curves,
    const std::vector<Eigen::MatrixXd>& hi_curves
) {
    std::vector<Eigen::Vector2d> lo_pts, hi_pts;
    for (const auto& c : lo_curves)
        for (int i = 0; i < c.rows(); ++i) lo_pts.push_back(c.row(i).head<2>());
    for (const auto& c : hi_curves)
        for (int i = 0; i < c.rows(); ++i) hi_pts.push_back(c.row(i).head<2>());
    if (lo_pts.size() < 3 || hi_pts.size() < 3) return;

    const int n = xy_mid.rows();
    Eigen::VectorXd corr_n = Eigen::VectorXd::Zero(n);
    Eigen::VectorXd valid_f = Eigen::VectorXd::Zero(n);
    int n_valid = 0;

    for (int i = 0; i < n; ++i) {
        Eigen::Vector2d p = xy_mid.row(i).transpose();
        double d_lo2 = std::numeric_limits<double>::infinity();
        Eigen::Vector2d best_lo = p;
        for (const auto& q : lo_pts) {
            double d2 = (p - q).squaredNorm();
            if (d2 < d_lo2) { d_lo2 = d2; best_lo = q; }
        }
        double d_hi2 = std::numeric_limits<double>::infinity();
        Eigen::Vector2d best_hi = p;
        for (const auto& q : hi_pts) {
            double d2 = (p - q).squaredNorm();
            if (d2 < d_hi2) { d_hi2 = d2; best_hi = q; }
        }
        if (d_lo2 < 0.065 * 0.065 && d_hi2 < 0.065 * 0.065) {
            Eigen::Vector2d n_mid(-tang_mid(i, 1), tang_mid(i, 0));
            Eigen::Vector2d diff = 0.5 * (best_lo + best_hi) - p;
            corr_n[i] = std::clamp(diff.dot(n_mid), -0.008, 0.008);
            valid_f[i] = 1.0;
            ++n_valid;
        }
    }
    if (n_valid < 5) return;

    Eigen::VectorXd w_sm = gaussian_smooth_1d(valid_f, 8.0).cwiseMin(1.0);
    Eigen::VectorXd c_sm = gaussian_smooth_1d(corr_n, 8.0).cwiseProduct(w_sm);
    for (int i = 0; i < n; ++i) {
        Eigen::Vector2d n_mid(-tang_mid(i, 1), tang_mid(i, 0));
        xy_mid.row(i) += (c_sm[i] * n_mid).transpose();
    }
    for (int i = 0; i < n; ++i) {
        int a = std::max(0, i - 1), b = std::min(n - 1, i + 1);
        Eigen::Vector2d tg = (xy_mid.row(b) - xy_mid.row(a)).transpose();
        tang_mid.row(i) = (tg / std::max(tg.norm(), 1e-12)).transpose();
    }
}

std::vector<TileCpp> march_branch_tiles_cpp(
    const SmoothOffsetGridCpp& surf,
    const Eigen::MatrixXd& xy_c,
    const Eigen::MatrixXd& tang_c,
    double s_seed_in,
    const TriangulatedDomain2D& dom,
    const Eigen::VectorXd* shift_arr
) {
    CurveFrames3D frames = precompute_curve_frames_surf(surf, xy_c, tang_c, shift_arr);
    const double s_end = frames.s_3d[frames.s_3d.size() - 1];
    if (s_end < 0.04) return {};
    const double s_seed = std::clamp(s_seed_in, 0.01, s_end - 0.01);

    struct Station {
        double s;
        Eigen::Vector3d c, ex, ey, ez;
        double L_tile;
    };

    const double kHalfL = 0.5 * (kTileL - kJoint);
    const double kSharpCos = std::cos(12.0 * M_PI / 180.0);

    auto local_tile_len = [&](double s_pos) -> double {
        Eigen::Vector3d cm, exm, eym, ezm, cp, exp_, eyp_, ezp;
        interp_frame_3d(frames, std::max(0.0, s_pos - 0.070), cm, exm, eym, ezm);
        interp_frame_3d(frames, std::min(s_end, s_pos + 0.070), cp, exp_, eyp_, ezp);
        // Also check cross-course normal bend (high curvature funnel / saddle crease!)
        if (ezm.dot(ezp) < kSharpCos) return kHalfL;
        // Check local surface normal tilt steepness (> 42 deg near tight funnels)
        Eigen::Vector3d c0_, ex0_, ey0_, ez0_;
        interp_frame_3d(frames, s_pos, c0_, ex0_, ey0_, ez0_);
        Eigen::Vector3d p_side1, n_side1, p_side2, n_side2;
        surf.eval_point_and_normal(c0_.x() + 0.065 * ey0_.x(), c0_.y() + 0.065 * ey0_.y(), p_side1, n_side1);
        surf.eval_point_and_normal(c0_.x() - 0.065 * ey0_.x(), c0_.y() - 0.065 * ey0_.y(), p_side2, n_side2);
        if (n_side1.dot(n_side2) < std::cos(22.0 * M_PI / 180.0)) return kHalfL;
        return kTileL;
    };

    double L0 = local_tile_len(s_seed);
    Eigen::Vector3d c0, ex0, ey0, ez0;
    interp_frame_3d(frames, s_seed, c0, ex0, ey0, ez0);
    Eigen::MatrixXd box0 = box_corners_3d(c0, ex0, ey0, ez0, L0, kTileW, kTileT);

    std::vector<Station> fwd_stations{{s_seed, c0, ex0, ey0, ez0, L0}};
    double s_cur = s_seed;
    double prev_L = L0;
    Eigen::MatrixXd prev_box = box0;
    Eigen::Vector3d prev_ex = ex0, prev_ez = ez0;

    while (true) {
        double s_est = s_cur + 0.5 * prev_L + 0.5 * kHalfL + kJoint;
        if (s_est >= s_end) break;
        double next_L = local_tile_len(std::min(s_cur + 0.5 * prev_L + 0.5 * kTileL + kJoint, s_end));
        double nom_step = 0.5 * (prev_L + next_L);
        if (s_cur + nom_step + 0.0045 >= s_end) break;
        double lo = s_cur + nom_step + 0.0045;
        double hi = std::min(s_cur + nom_step + 0.014, s_end);
        Eigen::Vector3d c_pr, ex_pr, ey_pr, ez_pr;
        interp_frame_3d(frames, std::min(s_cur + nom_step, s_end), c_pr, ex_pr, ey_pr, ez_pr);
        double j_tgt = kJoint + (((ez_pr - prev_ez).dot(prev_ex) < -0.010) ? 0.0012 : 0.0);
        for (int it = 0; it < 10; ++it) {
            double mid = 0.5 * (lo + hi);
            Eigen::Vector3d cm, exm, eym, ezm;
            interp_frame_3d(frames, mid, cm, exm, eym, ezm);
            Eigen::MatrixXd bm = box_corners_3d(cm, exm, eym, ezm, next_L, kTileW, kTileT);
            if (gjk_distance_3d(prev_box, bm) < j_tgt) lo = mid;
            else hi = mid;
        }
        // If concave curvature pinched top corners within +11.5 mm, switch to a crisp half-brick (and voussoir-taper if still < 5 mm)!
        if (next_L > kHalfL + 0.01 && (hi - (s_cur + nom_step)) > 0.0115) {
            next_L = kHalfL;
            nom_step = 0.5 * (prev_L + next_L);
            lo = s_cur + nom_step + 0.0045;
            hi = std::min(s_cur + nom_step + 0.012, s_end);
            for (int it = 0; it < 10; ++it) {
                double mid = 0.5 * (lo + hi);
                Eigen::Vector3d cm, exm, eym, ezm;
                interp_frame_3d(frames, mid, cm, exm, eym, ezm);
                Eigen::MatrixXd bm = box_corners_3d(cm, exm, eym, ezm, next_L, kTileW, kTileT);
                if (gjk_distance_3d(prev_box, bm) < j_tgt) lo = mid;
                else hi = mid;
            }
        }
        s_cur = hi;
        Eigen::Vector3d cc, exc, eyc, ezc;
        interp_frame_3d(frames, s_cur, cc, exc, eyc, ezc);
        prev_box = box_corners_3d(cc, exc, eyc, ezc, next_L, kTileW, kTileT);
        fwd_stations.push_back({s_cur, cc, exc, eyc, ezc, next_L});
        prev_L = next_L;
        prev_ex = exc; prev_ez = ezc;
    }

    std::vector<Station> back_stations;
    s_cur = s_seed;
    prev_L = L0;
    prev_box = box0;
    prev_ex = ex0; prev_ez = ez0;
    while (true) {
        double s_est = s_cur - (0.5 * prev_L + 0.5 * kHalfL + kJoint);
        if (s_est <= 0.0) break;
        double next_L = local_tile_len(std::max(s_cur - (0.5 * prev_L + 0.5 * kTileL + kJoint), 0.0));
        double nom_step = 0.5 * (prev_L + next_L);
        if (s_cur - (nom_step + 0.0045) <= 0.0) break;
        double hi = s_cur - (nom_step + 0.0045);
        double lo = std::max(s_cur - (nom_step + 0.014), 0.0);
        Eigen::Vector3d c_pr, ex_pr, ey_pr, ez_pr;
        interp_frame_3d(frames, std::max(s_cur - nom_step, 0.0), c_pr, ex_pr, ey_pr, ez_pr);
        double j_tgt = kJoint + (((prev_ez - ez_pr).dot(prev_ex) < -0.010) ? 0.0012 : 0.0);
        for (int it = 0; it < 10; ++it) {
            double mid = 0.5 * (lo + hi);
            Eigen::Vector3d cm, exm, eym, ezm;
            interp_frame_3d(frames, mid, cm, exm, eym, ezm);
            Eigen::MatrixXd bm = box_corners_3d(cm, exm, eym, ezm, next_L, kTileW, kTileT);
            if (gjk_distance_3d(prev_box, bm) < j_tgt) hi = mid;
            else lo = mid;
        }
        if (next_L > kHalfL + 0.01 && ((s_cur - nom_step) - lo) > 0.0115) {
            next_L = kHalfL;
            nom_step = 0.5 * (prev_L + next_L);
            hi = s_cur - (nom_step + 0.0045);
            lo = std::max(s_cur - (nom_step + 0.012), 0.0);
            for (int it = 0; it < 10; ++it) {
                double mid = 0.5 * (lo + hi);
                Eigen::Vector3d cm, exm, eym, ezm;
                interp_frame_3d(frames, mid, cm, exm, eym, ezm);
                Eigen::MatrixXd bm = box_corners_3d(cm, exm, eym, ezm, next_L, kTileW, kTileT);
                if (gjk_distance_3d(prev_box, bm) < j_tgt) hi = mid;
                else lo = mid;
            }
        }
        s_cur = lo;
        Eigen::Vector3d cc, exc, eyc, ezc;
        interp_frame_3d(frames, s_cur, cc, exc, eyc, ezc);
        prev_box = box_corners_3d(cc, exc, eyc, ezc, next_L, kTileW, kTileT);
        back_stations.push_back({s_cur, cc, exc, eyc, ezc, next_L});
        prev_L = next_L;
        prev_ex = exc; prev_ez = ezc;
    }

    std::reverse(back_stations.begin(), back_stations.end());
    back_stations.insert(back_stations.end(), fwd_stations.begin(), fwd_stations.end());

    std::vector<TileCpp> branch_tiles;
    branch_tiles.reserve(back_stations.size());
    for (const auto& st : back_stations) {
        auto made = make_tile_with_domain(st.c, st.ex, st.ey, st.ez, &dom, st.L_tile, kTileW, kTileT, 0.0, true);
        for (auto& t : made) {
            // Check against immediate neighbours along the same branch (voussoir-tapering head joint across concave valleys!)
            bool ok = true;
            for (int k = std::max(0, static_cast<int>(branch_tiles.size()) - 3); k < static_cast<int>(branch_tiles.size()); ++k) {
                const double req_hb = (t.is_cut || branch_tiles[k].is_cut) ? 0.0032 : kInteriorMin;
                if (tile_distance_3d(t, branch_tiles[k]) < req_hb) {
                    t.is_cut = true;
                    t.outline_cut = true;
                    if (bevel_trim_cut_tile_against_obstacle(t, branch_tiles[k], 0.0036)) continue;
                    ok = false;
                    break;
                }
            }
            if (!ok) continue;
            t.s_course = st.s;
            branch_tiles.push_back(std::move(t));
        }
    }
    return branch_tiles;
}

} // namespace

// ============================================================================
// Public API Implementations
// ============================================================================
double gjk_distance_3d(const Eigen::MatrixXd& P, const Eigen::MatrixXd& Q) {
    Eigen::Vector3d pa, qb;
    return gjk_closest_points_3d(P, Q, pa, qb);
}

double tile_distance_3d(const TileCpp& a, const TileCpp& b) {
    Eigen::Vector3d pa, qb;
    return tile_closest_points_3d(a, b, pa, qb);
}

double SmoothOffsetGridCpp::h_at(double x, double y) const {
    if (nx < 2 || ny < 2 || lift_grid.size() == 0) return h_base;
    double fx = std::clamp((x - x0) / dx, 0.0, static_cast<double>(nx - 1) - 1e-9);
    double fy = std::clamp((y - y0) / dy, 0.0, static_cast<double>(ny - 1) - 1e-9);
    int ix = static_cast<int>(fx), iy = static_cast<int>(fy);
    double wx = fx - ix, wy = fy - iy;
    double l00 = lift_grid(ix, iy), l10 = lift_grid(ix + 1, iy);
    double l01 = lift_grid(ix, iy + 1), l11 = lift_grid(ix + 1, iy + 1);
    double lift = (1.0 - wx) * ((1.0 - wy) * l00 + wy * l01) + wx * ((1.0 - wy) * l10 + wy * l11);
    return h_base + lift;
}

void SmoothOffsetGridCpp::eval_point_and_normal(double x, double y, Eigen::Vector3d& pt, Eigen::Vector3d& nrm) const {
    double h = h_at(x, y);
    shell->offset_single(x, y, h, pt, nrm);
    if (sink_grid.size() == 0) return;

    // the sink: bilinear in its grid, the normal tilted by its slope (central differences half a step apart)
    const auto sink_at = [&](double px, double py) {
        const double fx = (px - sx0) / sdx, fy = (py - sy0) / sdy;
        if (fx < 0.0 || fy < 0.0 || fx > sink_grid.rows() - 1.0 || fy > sink_grid.cols() - 1.0) return 0.0;
        const int ix = std::min(static_cast<int>(fx), static_cast<int>(sink_grid.rows()) - 2);
        const int iy = std::min(static_cast<int>(fy), static_cast<int>(sink_grid.cols()) - 2);
        const double wx = fx - ix, wy = fy - iy;
        return (1.0 - wx) * ((1.0 - wy) * sink_grid(ix, iy) + wy * sink_grid(ix, iy + 1)) +
               wx * ((1.0 - wy) * sink_grid(ix + 1, iy) + wy * sink_grid(ix + 1, iy + 1));
    };
    pt.z() -= sink_at(x, y);
    const double gx = (sink_at(x + 0.5 * sdx, y) - sink_at(x - 0.5 * sdx, y)) / sdx;
    const double gy = (sink_at(x, y + 0.5 * sdy) - sink_at(x, y - 0.5 * sdy)) / sdy;
    if (std::abs(gx) + std::abs(gy) > 0.0 && nrm.z() > 0.02) {
        nrm = Eigen::Vector3d(nrm.x() / nrm.z() + gx, nrm.y() / nrm.z() + gy, 1.0).normalized();
    }
}

SmoothOffsetGridCpp SmoothOffsetGridCpp::with_sink(double x0, double y0, double dx, double dy,
                                                   const Eigen::MatrixXd& sink) const {
    SmoothOffsetGridCpp g = *this;
    g.sx0 = x0;
    g.sy0 = y0;
    g.sdx = dx;
    g.sdy = dy;
    g.sink_grid = sink;
    return g;
}

Eigen::MatrixXd SmoothOffsetGridCpp::offset_point(const Eigen::MatrixXd& xy) const {
    Eigen::MatrixXd out(xy.rows(), 3);
    for (int i = 0; i < xy.rows(); ++i) {
        Eigen::Vector3d pt, nrm;
        eval_point_and_normal(xy(i, 0), xy(i, 1), pt, nrm);
        out.row(i) = pt.transpose();
    }
    return out;
}

Eigen::MatrixXd SmoothOffsetGridCpp::offset_normal(const Eigen::MatrixXd& xy) const {
    Eigen::MatrixXd out(xy.rows(), 3);
    for (int i = 0; i < xy.rows(); ++i) {
        Eigen::Vector3d pt, nrm;
        eval_point_and_normal(xy(i, 0), xy(i, 1), pt, nrm);
        out.row(i) = nrm.transpose();
    }
    return out;
}

SmoothOffsetGridCpp SmoothOffsetGridCpp::build_cleared(
    const SmoothShellCpp& shell,
    double h_nominal,
    const std::vector<TileCpp>& lower_tiles,
    double x_min, double x_max, double y_min, double y_max,
    double min_bed,
    const std::vector<PolyWithHoles2D>& domain_polys
) {
    SmoothOffsetGridCpp g(&shell, h_nominal);
    if (lower_tiles.empty()) return g;

    const bool has_dom = !domain_polys.empty();
    TriangulatedDomain2D dom(domain_polys);

    g.dx = 0.040;
    g.dy = 0.040;
    g.x0 = x_min - 0.30;
    g.y0 = y_min - 0.30;
    g.nx = static_cast<int>(std::ceil((x_max + 0.30 - g.x0) / g.dx)) + 1;
    g.ny = static_cast<int>(std::ceil((y_max + 0.30 - g.y0) / g.dy)) + 1;
    Eigen::MatrixXd raw_lift = Eigen::MatrixXd::Zero(g.nx, g.ny);

    SpatialGrid3D sgrid(&lower_tiles, 0.16);
    std::vector<int> near_idxs;

    // Gentle local mortar-bed probe strictly inside domain_polys (capped at 14 mm so shell geometry never bulges!)
    std::vector<Eigen::Vector2d> oct_uv(8);
    const double r_disk = 0.050;
    for (int k = 0; k < 8; ++k) {
        double ang = k * (M_PI / 4.0);
        oct_uv[k] = Eigen::Vector2d(r_disk * std::cos(ang), r_disk * std::sin(ang));
    }

    auto make_oct_cloud = [&](const Eigen::Vector3d& c, const Eigen::Vector3d& ex,
                              const Eigen::Vector3d& ey, const Eigen::Vector3d& ez) {
        Eigen::MatrixXd P(16, 3);
        for (int k = 0; k < 8; ++k) {
            Eigen::Vector3d mid = c + oct_uv[k].x() * ex + oct_uv[k].y() * ey;
            P.row(k) = (mid - (0.5 * kTileT) * ez).transpose();
            P.row(k + 8) = (mid + (0.5 * kTileT) * ez).transpose();
        }
        return P;
    };

    const double max_grid_lift = 0.018;
    for (int ix = 0; ix < g.nx; ++ix) {
        double x = g.x0 + ix * g.dx;
        for (int iy = 0; iy < g.ny; ++iy) {
            double y = g.y0 + iy * g.dy;
            if (has_dom && !dom.contains_point(Eigen::Vector2d(x, y))) continue;
            Eigen::Vector3d pt0, ez0;
            shell.offset_single(x, y, h_nominal, pt0, ez0);
            if (pt0.z() < -0.05) continue;
            sgrid.query_ball(pt0, 0.16, near_idxs);
            if (near_idxs.empty()) continue;

            Eigen::Vector3d ex0(1.0, 0.0, -ez0.x() / std::max(ez0.z(), 1e-6));
            ex0.normalize();
            Eigen::Vector3d ey0 = ez0.cross(ex0).normalized();

            Eigen::MatrixXd P0 = make_oct_cloud(pt0, ex0, ey0, ez0);
            double d0 = std::numeric_limits<double>::infinity();
            for (int ti : near_idxs) {
                for (const auto& Q : lower_tiles[ti].parts) {
                    d0 = std::min(d0, gjk_distance_3d(P0, Q));
                }
            }
            if (d0 < min_bed) {
                double lo = 0.0, hi = max_grid_lift;
                for (int it = 0; it < 9; ++it) {
                    double mid = 0.5 * (lo + hi);
                    Eigen::Vector3d ptm, ezm;
                    shell.offset_single(x, y, h_nominal + mid, ptm, ezm);
                    sgrid.query_ball(ptm, 0.16, near_idxs);
                    Eigen::Vector3d exm(1.0, 0.0, -ezm.x() / std::max(ezm.z(), 1e-6));
                    exm.normalize();
                    Eigen::Vector3d eym = ezm.cross(exm).normalized();
                    Eigen::MatrixXd Pm = make_oct_cloud(ptm, exm, eym, ezm);
                    double dm = std::numeric_limits<double>::infinity();
                    for (int ti : near_idxs) {
                        for (const auto& Q : lower_tiles[ti].parts) {
                            dm = std::min(dm, gjk_distance_3d(Pm, Q));
                        }
                    }
                    if (dm < min_bed) lo = mid;
                    else hi = mid;
                }
                raw_lift(ix, iy) = hi;
            }
        }
    }

    // 1-cell gentle dilation + pure Gaussian smoothing (no plateau clamping -> ultra-smooth shell!)
    Eigen::MatrixXd sm = raw_lift;
    for (int ix = 0; ix < g.nx; ++ix) {
        for (int iy = 0; iy < g.ny; ++iy) {
            double mx = raw_lift(ix, iy);
            for (int dx_i = -1; dx_i <= 1; ++dx_i) {
                for (int dy_i = -1; dy_i <= 1; ++dy_i) {
                    int jx = std::clamp(ix + dx_i, 0, g.nx - 1);
                    int jy = std::clamp(iy + dy_i, 0, g.ny - 1);
                    mx = std::max(mx, raw_lift(jx, jy));
                }
            }
            sm(ix, iy) = mx;
        }
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (int ix = 0; ix < g.nx; ++ix) {
            Eigen::VectorXd row = sm.row(ix).transpose();
            sm.row(ix) = gaussian_smooth_1d(row, 2.8).transpose();
        }
        for (int iy = 0; iy < g.ny; ++iy) {
            sm.col(iy) = gaussian_smooth_1d(sm.col(iy), 2.8);
        }
    }
    g.lift_grid = sm;
    return g;
}

// The triangulated domain of `polys`, kept for the next calls with the same polygons: make_tile_cpp is called once per
// tile with the whole tiling domain, whose triangulation costs far more than cutting the tile. Small domains (a closer's
// own plan) are triangulated each time.
static std::shared_ptr<const TriangulatedDomain2D> shared_domain(const std::vector<PolyWithHoles2D>& polys) {
    uint64_t key = 1469598103934665603ULL;
    int64_t count = 0;
    auto mix = [&](double v) {
        uint64_t bits;
        std::memcpy(&bits, &v, sizeof(bits));
        key = (key ^ bits) * 1099511628211ULL;
    };
    auto mix_ring = [&](const Eigen::MatrixXd& ring) {
        mix(static_cast<double>(ring.rows()));
        count += ring.rows();
        for (int i = 0; i < ring.rows(); ++i) {
            mix(ring(i, 0));
            mix(ring(i, 1));
        }
    };
    for (const auto& ph : polys) {
        mix_ring(ph.first);
        for (const auto& hole : ph.second) mix_ring(hole);
    }
    if (count < 64) return std::make_shared<const TriangulatedDomain2D>(polys);

    static std::mutex mutex;
    static std::list<std::pair<uint64_t, std::shared_ptr<const TriangulatedDomain2D>>> recent;
    std::lock_guard<std::mutex> lock(mutex);
    for (auto it = recent.begin(); it != recent.end(); ++it) {
        if (it->first == key) {
            recent.splice(recent.begin(), recent, it);
            return recent.front().second;
        }
    }
    recent.emplace_front(key, std::make_shared<const TriangulatedDomain2D>(polys));
    if (recent.size() > 4) recent.pop_back();
    return recent.front().second;
}

std::vector<TileCpp> make_tile_cpp(
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& ex,
    const Eigen::Vector3d& ey,
    const Eigen::Vector3d& ez,
    const std::vector<PolyWithHoles2D>& domain_polys,
    double L, double W, double T, double min_area_frac, bool clip_wall
) {
    if (domain_polys.empty()) {
        return make_tile_with_domain(c, ex, ey, ez, nullptr, L, W, T, min_area_frac, clip_wall);
    }
    const std::shared_ptr<const TriangulatedDomain2D> dom = shared_domain(domain_polys);
    return make_tile_with_domain(c, ex, ey, ez, dom.get(), L, W, T, min_area_frac, clip_wall);
}

std::vector<TileCpp> tile_rib_chain_layer1_cpp(
    const SmoothShellCpp& shell,
    double h_off,
    const Eigen::MatrixXd& xy_uni,
    const Eigen::MatrixXd& tang_uni,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& prior_tiles,
    int chain_id
) {
    SmoothOffsetGridCpp surf(&shell, h_off);
    TriangulatedDomain2D dom(domain_polys);
    if (dom.tris.empty()) return {};
    SpatialGrid3D prior_grid(&prior_tiles, 0.16);
    std::vector<int> near_idxs;

    CurveFrames3D frames = precompute_curve_frames_surf(surf, xy_uni, tang_uni);
    const int nF = static_cast<int>(frames.s_3d.size());
    if (nF < 2) return {};
    const double s_total = frames.s_3d[nF - 1];
    const std::string gname = "rib_chain_" + std::to_string(chain_id);

    // Identify contiguous clear spans where the rib strip (centerline or full outer edges) lies inside `dom`
    std::vector<bool> any_in(nF, false), core_in(nF, false);
    for (int i = 0; i < nF; ++i) {
        Eigen::Vector2d p = xy_uni.row(i).transpose();
        Eigen::Vector2d ey2 = frames.ey.row(i).head<2>().transpose();
        core_in[i] = dom.contains_point(p);
        any_in[i] = core_in[i]
            || dom.contains_point(p + 0.25 * kTileL * ey2)
            || dom.contains_point(p - 0.25 * kTileL * ey2)
            || dom.contains_point(p + 0.495 * kTileL * ey2)
            || dom.contains_point(p - 0.495 * kTileL * ey2);
    }

    struct RibSpan { int ia, ib; double s_core_a, s_core_b, s_ext_a, s_ext_b; };
    std::vector<RibSpan> spans;
    int i = 0;
    while (i < nF) {
        while (i < nF && !any_in[i]) ++i;
        if (i >= nF) break;
        int ia = i;
        while (i < nF && any_in[i]) ++i;
        int ib = i - 1;
        // Merge tiny <18 mm gaps if numerical precision split one span
        if (!spans.empty() && (frames.s_3d[ia] - frames.s_3d[spans.back().ib]) < 0.018) {
            spans.back().ib = ib;
        } else if (frames.s_3d[ib] - frames.s_3d[ia] >= 0.025) {
            spans.push_back({ia, ib, 0.0, 0.0, 0.0, 0.0});
        }
    }
    for (size_t si = 0; si < spans.size(); ++si) {
        auto& sp = spans[si];
        int ca = -1, cb = -1;
        for (int k = sp.ia; k <= sp.ib; ++k) {
            if (core_in[k]) {
                if (ca < 0) ca = k;
                cb = k;
            }
        }
        if (ca < 0) { ca = sp.ia; cb = sp.ib; }
        sp.s_core_a = frames.s_3d[ca];
        sp.s_core_b = frames.s_3d[cb];
        // Over-extend rib stations by up to 115 mm past ends to cut small corner mitre triangles,
        // without ever crossing over a blocked junction gap into the next span!
        double lim_a = (si > 0) ? (0.5 * (frames.s_3d[spans[si - 1].ib] + frames.s_3d[sp.ia])) : 0.010;
        double lim_b = (si + 1 < spans.size()) ? (0.5 * (frames.s_3d[sp.ib] + frames.s_3d[spans[si + 1].ia])) : (s_total - 0.010);
        sp.s_ext_a = std::max(lim_a, frames.s_3d[sp.ia] - 0.115);
        sp.s_ext_b = std::min(lim_b, frames.s_3d[sp.ib] + 0.115);
    }
    // Filter out any phantom tail span lying wholly inside the spine's pre/post extension outside the true rib segment
    spans.erase(
        std::remove_if(spans.begin(), spans.end(), [&](const RibSpan& sp) {
            return frames.s_3d[sp.ib] < 0.13 || frames.s_3d[sp.ia] > s_total - 0.13;
        }),
        spans.end()
    );

    auto generate_span_stations = [&](const RibSpan& sp, double j_nom, int phase) {
        std::vector<double> st;
        double s_mid = 0.5 * (sp.s_core_a + sp.s_core_b);
        double s0 = s_mid + ((phase == 1) ? (0.5 * (kTileW + j_nom)) : 0.0);
        s0 = std::clamp(s0, sp.s_ext_a, sp.s_ext_b);

        // March forward from s0
        std::vector<double> fwd{s0};
        Eigen::Vector3d c0, ex0, ey0, ez0;
        interp_frame_3d(frames, s0, c0, ex0, ey0, ez0);
        Eigen::MatrixXd prev_b = box_corners_3d(c0, ex0, ey0, ez0, kTileW, kTileL, kTileT);
        Eigen::Vector3d prev_ex = ex0;
        double sc = s0;
        while (sc + kTileW + 0.0045 <= sp.s_ext_b) {
            double lo = sc + kTileW + 0.0045;
            double hi = std::min(sc + kTileW + 0.048, sp.s_ext_b);
            Eigen::Vector3d cp, exp_, eyp, ezp;
            interp_frame_3d(frames, std::min(sc + kTileW + j_nom, sp.s_ext_b), cp, exp_, eyp, ezp);
            double j_eff = (prev_ex.dot(exp_) < 0.9994) ? std::max(kJointMin + 0.0003, j_nom - 0.0007) : j_nom;
            for (int it = 0; it < 10; ++it) {
                double mid = 0.5 * (lo + hi);
                Eigen::Vector3d cm, exm, eym, ezm;
                interp_frame_3d(frames, mid, cm, exm, eym, ezm);
                Eigen::MatrixXd cand = box_corners_3d(cm, exm, eym, ezm, kTileW, kTileL, kTileT);
                if (gjk_distance_3d(prev_b, cand) < j_eff) lo = mid;
                else hi = mid;
            }
            sc = hi;
            Eigen::Vector3d cc, exc, eyc, ezc;
            interp_frame_3d(frames, sc, cc, exc, eyc, ezc);
            prev_b = box_corners_3d(cc, exc, eyc, ezc, kTileW, kTileL, kTileT);
            prev_ex = exc;
            fwd.push_back(sc);
        }

        // March backward from s0
        std::vector<double> bwd;
        prev_b = box_corners_3d(c0, ex0, ey0, ez0, kTileW, kTileL, kTileT);
        prev_ex = ex0;
        sc = s0;
        while (sc - (kTileW + 0.0045) >= sp.s_ext_a) {
            double hi = sc - (kTileW + 0.0045);
            double lo = std::max(sc - (kTileW + 0.048), sp.s_ext_a);
            Eigen::Vector3d cp, exp_, eyp, ezp;
            interp_frame_3d(frames, std::max(sc - (kTileW + j_nom), sp.s_ext_a), cp, exp_, eyp, ezp);
            double j_eff = (prev_ex.dot(exp_) < 0.9994) ? std::max(kJointMin + 0.0003, j_nom - 0.0007) : j_nom;
            for (int it = 0; it < 10; ++it) {
                double mid = 0.5 * (lo + hi);
                Eigen::Vector3d cm, exm, eym, ezm;
                interp_frame_3d(frames, mid, cm, exm, eym, ezm);
                Eigen::MatrixXd cand = box_corners_3d(cm, exm, eym, ezm, kTileW, kTileL, kTileT);
                if (gjk_distance_3d(prev_b, cand) < j_eff) hi = mid;
                else lo = mid;
            }
            sc = lo;
            Eigen::Vector3d cc, exc, eyc, ezc;
            interp_frame_3d(frames, sc, cc, exc, eyc, ezc);
            prev_b = box_corners_3d(cc, exc, eyc, ezc, kTileW, kTileL, kTileT);
            prev_ex = exc;
            bwd.push_back(sc);
        }

        std::reverse(bwd.begin(), bwd.end());
        bwd.insert(bwd.end(), fwd.begin(), fwd.end());
        return bwd;
    };

    const double full_vol = kTileW * kTileL;

    std::vector<TileCpp> chain_tiles;
    const double j_cands[5] = {0.0056, 0.0060, 0.0067, 0.0075, 0.0084};

    for (const auto& sp : spans) {
        double best_score = -1e30;
        std::vector<TileCpp> best_span_tiles;

        for (double j_try : j_cands) {
            for (int ph = 0; ph < 2; ++ph) {
                auto sts = generate_span_stations(sp, j_try, ph);
                std::vector<TileCpp> cand_tiles;
                double min_core_frac = 1.0;
                double total_area_ratio = 0.0;
                int n_whole = 0;
                int n_core_sliver = 0;

                for (double sv : sts) {
                    Eigen::Vector3d c, ex, ey, ez;
                    interp_frame_3d(frames, sv, c, ex, ey, ez);
                    auto made = make_tile_with_domain(c, ex, ey, ez, &dom, kTileW, kTileL, kTileT, 0.0025, true);
                    for (auto& t : made) {
                        prior_grid.query_ball(t.center, t.radius + 0.13, near_idxs);
                        bool ok = true;
                        for (int ii : near_idxs) {
                            if (tile_distance_3d(t, prior_tiles[ii]) < kJointMin) {
                                t.is_cut = true; t.outline_cut = true;
                                if (bevel_trim_cut_tile_against_obstacle(t, prior_tiles[ii], 0.0056)) continue;
                                ok = false; break;
                            }
                        }
                        if (!ok) continue;
                        for (const auto& prev_ct : chain_tiles) {
                            if ((t.center - prev_ct.center).norm() < 0.18 && tile_distance_3d(t, prev_ct) < kJointMin) {
                                t.is_cut = true; t.outline_cut = true;
                                if (bevel_trim_cut_tile_against_obstacle(t, prev_ct, 0.0055)) continue;
                                ok = false; break;
                            }
                        }
                        if (!ok) continue;
                        for (int k = std::max(0, static_cast<int>(cand_tiles.size()) - 3); k < static_cast<int>(cand_tiles.size()); ++k) {
                            if (tile_distance_3d(t, cand_tiles[k]) < kJointMin) {
                                t.is_cut = true; t.outline_cut = true;
                                if (bevel_trim_cut_tile_against_obstacle(t, cand_tiles[k], 0.0055)) continue;
                                ok = false; break;
                            }
                        }
                        if (!ok) continue;
                        double frac = exact_uv_footprint_area(t) / full_vol;
                        if (frac < 0.0025) continue;
                        total_area_ratio += frac;
                        if (sv >= sp.s_core_a - 0.005 && sv <= sp.s_core_b + 0.005) {
                            min_core_frac = std::min(min_core_frac, frac);
                            if (frac < 0.30) ++n_core_sliver;
                        }
                        if (!t.is_cut) ++n_whole;
                        t.layer = 1;
                        t.group = gname;
                        cand_tiles.push_back(std::move(t));
                    }
                }
                if (cand_tiles.empty()) continue;
                double score = 10.0 * min_core_frac - 3.5 * n_core_sliver + 0.35 * n_whole + 0.45 * total_area_ratio - 40.0 * std::abs(j_try - kJoint);
                if (score > best_score) {
                    best_score = score;
                    best_span_tiles = std::move(cand_tiles);
                }
            }
        }
        chain_tiles.insert(chain_tiles.end(),
                           std::make_move_iterator(best_span_tiles.begin()),
                           std::make_move_iterator(best_span_tiles.end()));
    }
    return chain_tiles;
}

// Seat a single tile along +ez (local mortar bed) if any corner dips within min_bed of lower_tiles
static bool seat_tile_above_lower_layer(
    TileCpp& t,
    const SpatialGrid3D& low_grid,
    const std::vector<TileCpp>& lower_tiles,
    const TriangulatedDomain2D* dom,
    double L, double W, double T,
    double min_bed = 0.0055
) {
    if (lower_tiles.empty()) return true;
    std::vector<int> low_idxs;
    low_grid.query_ball(t.center, t.radius + 0.08, low_idxs);
    if (low_idxs.empty()) return true;

    double d0 = std::numeric_limits<double>::infinity();
    for (int li : low_idxs) d0 = std::min(d0, tile_distance_3d(t, lower_tiles[li]));
    if (d0 >= min_bed) return true;

    double lo = 0.0, hi = 0.052;
    TileCpp best;
    bool found = false;
    for (int it = 0; it < 11; ++it) {
        double mid = 0.5 * (lo + hi);
        TileCpp cand;
        bool cand_ok = false;
        if (t.is_cut) {
            // Preserve existing bevel-trims on cut tiles: shift polyhedron along +ez and re-clip by floor/wall!
            cand = t;
            Eigen::Vector3d delta = mid * t.ez;
            cand.c += delta;
            cand.verts.rowwise() += delta.transpose();
            bool dummy = false;
            bool alive = clip_polyhedron_halfspace(cand.verts, cand.faces, Eigen::Vector3d(0.0, 0.0, 1.0), 0.0, dummy);
            if (alive && cand.verts.col(0).minCoeff() < -1e-5 && cand.c.x() < 0.25) {
                alive = clip_polyhedron_halfspace(cand.verts, cand.faces, Eigen::Vector3d(1.0, 0.0, 0.0), 0.0, dummy);
            }
            if (alive) {
                if (cand.parts.size() <= 1) {
                    cand.parts = {cand.verts};
                } else {
                    std::vector<Eigen::MatrixXd> np;
                    for (auto P : cand.parts) {
                        P.rowwise() += delta.transpose();
                        if (clip_convex_cloud_halfspace(P, Eigen::Vector3d(0.0, 0.0, 1.0), 0.0)) np.push_back(std::move(P));
                    }
                    if (!np.empty()) cand.parts = std::move(np);
                    else alive = false;
                }
            }
            if (alive) {
                cand.center = cand.verts.colwise().mean().transpose();
                cand.radius = 0.0;
                for (int i = 0; i < cand.verts.rows(); ++i)
                    cand.radius = std::max(cand.radius, (cand.verts.row(i).transpose() - cand.center).norm());
                cand_ok = true;
            }
        } else {
            auto cands = make_tile_with_domain(t.c + mid * t.ez, t.ex, t.ey, t.ez, dom, L, W, T, 0.002, true);
            if (!cands.empty()) {
                int best_ci = 0;
                double best_cd = (cands[0].center - (t.center + mid * t.ez)).squaredNorm();
                for (size_t ci = 1; ci < cands.size(); ++ci) {
                    double cd = (cands[ci].center - (t.center + mid * t.ez)).squaredNorm();
                    if (cd < best_cd) { best_cd = cd; best_ci = static_cast<int>(ci); }
                }
                cand = std::move(cands[best_ci]);
                cand_ok = true;
            }
        }
        if (!cand_ok) { lo = mid; continue; }
        low_grid.query_ball(cand.center, cand.radius + 0.08, low_idxs);
        double dm = std::numeric_limits<double>::infinity();
        for (int li : low_idxs) dm = std::min(dm, tile_distance_3d(cand, lower_tiles[li]));
        if (dm >= min_bed + 0.0002) {
            best = std::move(cand);
            found = true;
            hi = mid;
        } else {
            lo = mid;
        }
    }
    if (!found) {
        // Fallback: bevel-trim underside/corner against lower_tiles rather than dropping a tile and leaving a hole!
        t.is_cut = true;
        t.outline_cut = true;
        low_grid.query_ball(t.center, t.radius + 0.08, low_idxs);
        for (int li : low_idxs) {
            if (tile_distance_3d(t, lower_tiles[li]) < min_bed) {
                if (!bevel_trim_cut_tile_against_obstacle(t, lower_tiles[li], min_bed)) return false;
            }
        }
        return true;
    }
    best.layer = t.layer;
    best.course = t.course;
    best.s_course = t.s_course;
    best.group = t.group;
    t = std::move(best);
    return true;
}

std::vector<TileCpp> tile_rib_chain_layer2_cpp(
    const SmoothOffsetGridCpp& surf,
    const Eigen::MatrixXd& xy_uni,
    const Eigen::MatrixXd& tang_uni,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& prior_tiles,
    int chain_id,
    const std::vector<TileCpp>& lower_tiles
) {
    TriangulatedDomain2D dom(domain_polys);
    if (dom.tris.empty()) return {};
    SpatialGrid3D prior_grid(&prior_tiles, 0.16);
    SpatialGrid3D low_grid(&lower_tiles, 0.16);
    std::vector<int> near_idxs;

    const double lat_mag = 0.5 * (kTileW + 0.0085);
    const double lats[2] = {+lat_mag, -lat_mag};
    const std::string gname = "rib2_chain_" + std::to_string(chain_id);

    CurveFrames3D row_frames[2];
    for (int r = 0; r < 2; ++r) {
        Eigen::VectorXd lat_vec = Eigen::VectorXd::Constant(xy_uni.rows(), lats[r]);
        row_frames[r] = precompute_curve_frames_surf(surf, xy_uni, tang_uni, &lat_vec);
    }
    const int nF = static_cast<int>(row_frames[0].s_3d.size());
    if (nF < 2) return {};

    // Identify contiguous clear spans across both rows (including full outer lateral edges +-0.5 * kTileW)
    std::vector<bool> any_in(nF, false), r0_core(nF, false), r1_core(nF, false);
    for (int i = 0; i < nF; ++i) {
        Eigen::Vector2d p0 = row_frames[0].c.row(i).head<2>().transpose();
        Eigen::Vector2d ey0_2 = row_frames[0].ey.row(i).head<2>().transpose();
        Eigen::Vector2d p1 = row_frames[1].c.row(i).head<2>().transpose();
        Eigen::Vector2d ey1_2 = row_frames[1].ey.row(i).head<2>().transpose();
        Eigen::Vector2d pc = xy_uni.row(i).transpose();
        r0_core[i] = dom.contains_point(p0);
        r1_core[i] = dom.contains_point(p1);
        bool r0_any = r0_core[i]
            || dom.contains_point(p0 + 0.495 * kTileW * ey0_2)
            || dom.contains_point(p0 - 0.495 * kTileW * ey0_2);
        bool r1_any = r1_core[i]
            || dom.contains_point(p1 + 0.495 * kTileW * ey1_2)
            || dom.contains_point(p1 - 0.495 * kTileW * ey1_2);
        any_in[i] = r0_any || r1_any || dom.contains_point(pc);
    }

    struct SpanIdx { int ia, ib; };
    std::vector<SpanIdx> spans;
    int idx = 0;
    while (idx < nF) {
        while (idx < nF && !any_in[idx]) ++idx;
        if (idx >= nF) break;
        int ia = idx;
        while (idx < nF && any_in[idx]) ++idx;
        int ib = idx - 1;
        if (!spans.empty() && (row_frames[0].s_3d[ia] - row_frames[0].s_3d[spans.back().ib]) < 0.018) {
            spans.back().ib = ib;
        } else if (row_frames[0].s_3d[ib] - row_frames[0].s_3d[ia] >= 0.030) {
            spans.push_back({ia, ib});
        }
    }

    // Filter out any phantom tail span lying wholly inside the spine's pre/post extension outside the true rib segment
    const double s_tot_r0 = row_frames[0].s_3d[nF - 1];
    spans.erase(
        std::remove_if(spans.begin(), spans.end(), [&](const SpanIdx& sp) {
            return row_frames[0].s_3d[sp.ib] < 0.13 || row_frames[0].s_3d[sp.ia] > s_tot_r0 - 0.13;
        }),
        spans.end()
    );

    auto march_row_stations = [](const CurveFrames3D& fr, double s0, double s_lo, double s_hi, double j_nom) {
        std::vector<std::pair<double, double>> sts; // (s_center, L_brick)
        s0 = std::clamp(s0, s_lo, s_hi);
        Eigen::Vector3d c0, ex0, ey0, ez0;
        interp_frame_3d(fr, s0, c0, ex0, ey0, ez0);
        Eigen::MatrixXd prev_b = box_corners_3d(c0, ex0, ey0, ez0, kTileL, kTileW, kTileT);
        Eigen::Vector3d prev_ex = ex0;

        std::vector<std::pair<double, double>> fwd{{s0, kTileL}};
        double sc = s0;
        while (sc + kTileL + 0.0045 <= s_hi) {
            double lo = sc + kTileL + 0.0045;
            double hi = std::min(sc + kTileL + 0.055, s_hi);
            Eigen::Vector3d cp, exp_, eyp, ezp;
            interp_frame_3d(fr, std::min(sc + kTileL + j_nom, s_hi), cp, exp_, eyp, ezp);
            double j_eff = (prev_ex.dot(exp_) < 0.9990) ? std::max(kJointMin + 0.0004, j_nom - 0.0007) : j_nom;
            for (int it = 0; it < 10; ++it) {
                double mid = 0.5 * (lo + hi);
                Eigen::Vector3d cm, exm, eym, ezm;
                interp_frame_3d(fr, mid, cm, exm, eym, ezm);
                Eigen::MatrixXd cand = box_corners_3d(cm, exm, eym, ezm, kTileL, kTileW, kTileT);
                if (gjk_distance_3d(prev_b, cand) < j_eff) lo = mid;
                else hi = mid;
            }
            sc = hi;
            Eigen::Vector3d cc, exc, eyc, ezc;
            interp_frame_3d(fr, sc, cc, exc, eyc, ezc);
            prev_b = box_corners_3d(cc, exc, eyc, ezc, kTileL, kTileW, kTileT);
            prev_ex = exc;
            fwd.emplace_back(sc, kTileL);
        }

        std::vector<std::pair<double, double>> bwd;
        prev_b = box_corners_3d(c0, ex0, ey0, ez0, kTileL, kTileW, kTileT);
        prev_ex = ex0;
        sc = s0;
        while (sc - (kTileL + 0.0045) >= s_lo) {
            double hi = sc - (kTileL + 0.0045);
            double lo = std::max(sc - (kTileL + 0.055), s_lo);
            Eigen::Vector3d cp, exp_, eyp, ezp;
            interp_frame_3d(fr, std::max(sc - (kTileL + j_nom), s_lo), cp, exp_, eyp, ezp);
            double j_eff = (prev_ex.dot(exp_) < 0.9990) ? std::max(kJointMin + 0.0004, j_nom - 0.0007) : j_nom;
            for (int it = 0; it < 10; ++it) {
                double mid = 0.5 * (lo + hi);
                Eigen::Vector3d cm, exm, eym, ezm;
                interp_frame_3d(fr, mid, cm, exm, eym, ezm);
                Eigen::MatrixXd cand = box_corners_3d(cm, exm, eym, ezm, kTileL, kTileW, kTileT);
                if (gjk_distance_3d(prev_b, cand) < j_eff) hi = mid;
                else lo = mid;
            }
            sc = lo;
            Eigen::Vector3d cc, exc, eyc, ezc;
            interp_frame_3d(fr, sc, cc, exc, eyc, ezc);
            prev_b = box_corners_3d(cc, exc, eyc, ezc, kTileL, kTileW, kTileT);
            prev_ex = exc;
            bwd.emplace_back(sc, kTileL);
        }

        std::reverse(bwd.begin(), bwd.end());
        bwd.insert(bwd.end(), fwd.begin(), fwd.end());
        return bwd;
    };

    const double full_area = kTileL * kTileW;
    std::vector<TileCpp> row_placed[2];

    for (size_t si = 0; si < spans.size(); ++si) {
        const auto& sp = spans[si];
        int i_mid = (sp.ia + sp.ib) / 2;
        int r0_chosen_ph = -1;
        for (int r = 0; r < 2; ++r) {
            const auto& fr = row_frames[r];
            const auto& rc = (r == 0) ? r0_core : r1_core;
            int ca = -1, cb = -1;
            for (int k = sp.ia; k <= sp.ib; ++k) {
                if (rc[k]) {
                    if (ca < 0) ca = k;
                    cb = k;
                }
            }
            if (ca < 0) { ca = sp.ia; cb = sp.ib; }
            const double s_core_a = fr.s_3d[ca];
            const double s_core_b = fr.s_3d[cb];
            const double s_tot = fr.s_3d[nF - 1];
            double lim_a = (si > 0) ? (0.5 * (fr.s_3d[spans[si - 1].ib] + fr.s_3d[sp.ia])) : 0.010;
            double lim_b = (si + 1 < spans.size()) ? (0.5 * (fr.s_3d[sp.ib] + fr.s_3d[spans[si + 1].ia])) : (s_tot - 0.010);
            // Over-extend up to 175 mm past ends without jumping across a blocked crossing gap!
            double s_lo = std::max(lim_a, fr.s_3d[sp.ia] - 0.175);
            double s_hi = std::min(lim_b, fr.s_3d[sp.ib] + 0.175);

            const double j_row_cands[6] = {0.0055, 0.0061, 0.0069, 0.0078, 0.0087, 0.0096};
            double best_r_score = -1e30;
            std::vector<TileCpp> best_r_tiles;

            for (double j_try : j_row_cands) {
                for (int ph = 0; ph < 2; ++ph) {
                    if (r == 1 && ph == r0_chosen_ph) continue;
                    double s_seed = fr.s_3d[i_mid] + ((ph == 1) ? (0.5 * (kTileL + j_try)) : 0.0);
                    auto sts = march_row_stations(fr, s_seed, s_lo, s_hi, j_try);

                    std::vector<TileCpp> cand_tiles;
                    double min_core_frac = 1.0;
                    double total_area_ratio = 0.0;
                    int n_whole = 0;
                    int n_core_sliver = 0;

                    for (const auto& [sv, L_b] : sts) {
                        Eigen::Vector3d c, ex, ey, ez;
                        interp_frame_3d(fr, sv, c, ex, ey, ez);
                        Eigen::MatrixXd box_w = box_corners_3d(c, ex, ey, ez, L_b, kTileW, kTileT);

                        if (r == 1 && !row_placed[0].empty()) {
                            double d_sib = std::numeric_limits<double>::infinity();
                            for (const auto& st : row_placed[0]) {
                                if ((st.center - c).norm() < 0.21) {
                                    d_sib = std::min(d_sib, gjk_distance_3d(st.verts, box_w));
                                }
                            }
                            if (d_sib < kJointMin + 0.0008) {
                                double extra = (kJointMin + 0.0012) - d_sib;
                                c -= extra * ey;
                            }
                        }

                        auto made = make_tile_with_domain(c, ex, ey, ez, &dom, L_b, kTileW, kTileT, 0.0025, true);
                        for (auto& t : made) {
                            if (!seat_tile_above_lower_layer(t, low_grid, lower_tiles, &dom, L_b, kTileW, kTileT, 0.0055)) continue;
                            prior_grid.query_ball(t.center, t.radius + 0.13, near_idxs);
                            bool ok = true;
                            for (int ii : near_idxs) {
                                if (tile_distance_3d(t, prior_tiles[ii]) < kJointMin) {
                                    t.is_cut = true; t.outline_cut = true;
                                    if (bevel_trim_cut_tile_against_obstacle(t, prior_tiles[ii], 0.0055)) continue;
                                    ok = false; break;
                                }
                            }
                            if (!ok) continue;
                            for (const auto& prev_sp : row_placed[r]) {
                                if ((t.center - prev_sp.center).norm() < 0.20 && tile_distance_3d(t, prev_sp) < kJointMin) {
                                    t.is_cut = true; t.outline_cut = true;
                                    if (bevel_trim_cut_tile_against_obstacle(t, prev_sp, 0.0055)) continue;
                                    ok = false; break;
                                }
                            }
                            if (!ok) continue;
                            for (int k = std::max(0, static_cast<int>(cand_tiles.size()) - 3); k < static_cast<int>(cand_tiles.size()); ++k) {
                                if (tile_distance_3d(t, cand_tiles[k]) < kJointMin) {
                                    t.is_cut = true; t.outline_cut = true;
                                    if (bevel_trim_cut_tile_against_obstacle(t, cand_tiles[k], 0.0055)) continue;
                                    ok = false; break;
                                }
                            }
                            if (!ok) continue;
                            if (r == 1) {
                                for (const auto& st : row_placed[0]) {
                                    if ((st.center - t.center).norm() < 0.21 && tile_distance_3d(t, st) < kJointMin) {
                                        t.is_cut = true; t.outline_cut = true;
                                        if (bevel_trim_cut_tile_against_obstacle(t, st, 0.0055)) continue;
                                        ok = false; break;
                                    }
                                }
                            }
                            if (!ok) continue;
                            double frac = exact_uv_footprint_area(t) / full_area;
                            if (frac < 0.0025) continue;
                            total_area_ratio += frac;
                            if (sv >= s_core_a - 0.005 && sv <= s_core_b + 0.005) {
                                min_core_frac = std::min(min_core_frac, frac);
                                if (frac < 0.30) ++n_core_sliver;
                            }
                            if (!t.is_cut) ++n_whole;
                            t.layer = 2;
                            t.group = gname;
                            cand_tiles.push_back(std::move(t));
                        }
                    }
                    if (cand_tiles.empty()) continue;
                    double score = 12.0 * min_core_frac - 4.0 * n_core_sliver + 0.55 * n_whole + 0.45 * total_area_ratio - 30.0 * std::abs(j_try - kJoint);
                    if (score > best_r_score) {
                        best_r_score = score;
                        best_r_tiles = std::move(cand_tiles);
                        if (r == 0) r0_chosen_ph = ph;
                    }
                }
            }
            row_placed[r].insert(row_placed[r].end(),
                                 std::make_move_iterator(best_r_tiles.begin()),
                                 std::make_move_iterator(best_r_tiles.end()));
        }
    }

    std::vector<TileCpp> out = std::move(row_placed[0]);
    out.insert(out.end(), std::make_move_iterator(row_placed[1].begin()), std::make_move_iterator(row_placed[1].end()));
    return out;
}

std::vector<TileCpp> tile_field_domain_cpp(
    const SmoothOffsetGridCpp& surf,
    const Eigen::MatrixXd& V_mesh,
    const Eigen::MatrixXi& F_mesh,
    const SignedHeatFieldCpp& field,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& hard_obstacles,
    int layer_id,
    const std::string& group_name,
    const std::vector<TileCpp>& lower_tiles
) {
    TriangulatedDomain2D dom(domain_polys);
    if (dom.tris.empty()) return {};

    SpatialGrid3D obs_grid(&hard_obstacles, 0.16);
    SpatialGrid3D low_grid(&lower_tiles, 0.16);
    std::vector<int> near_idxs;

    // Compute active |grad phi| and [phi_min, phi_max] over triangles intersecting `dom` AND all boundary vertices of `dom`
    std::vector<double> gnorms;
    gnorms.reserve(F_mesh.rows());
    double dom_phi_min = std::numeric_limits<double>::infinity();
    double dom_phi_max = -std::numeric_limits<double>::infinity();
    for (int f = 0; f < F_mesh.rows(); ++f) {
        int i0 = F_mesh(f, 0), i1 = F_mesh(f, 1), i2 = F_mesh(f, 2);
        Eigen::Vector2d p0 = V_mesh.row(i0).head<2>().transpose();
        Eigen::Vector2d p1 = V_mesh.row(i1).head<2>().transpose();
        Eigen::Vector2d p2 = V_mesh.row(i2).head<2>().transpose();
        Eigen::Vector2d cen = (p0 + p1 + p2) / 3.0;
        if (dom.contains_point(cen) || dom.contains_point(p0) || dom.contains_point(p1) || dom.contains_point(p2)) {
            gnorms.push_back(field.grad_norm[f]);
            dom_phi_min = std::min({dom_phi_min, field.phi[i0], field.phi[i1], field.phi[i2]});
            dom_phi_max = std::max({dom_phi_max, field.phi[i0], field.phi[i1], field.phi[i2]});
        }
    }
    if (gnorms.empty()) {
        gnorms.assign(field.grad_norm.data(), field.grad_norm.data() + field.grad_norm.size());
        dom_phi_min = field.phi.minCoeff();
        dom_phi_max = field.phi.maxCoeff();
    }
    // Also include phi at every acute corner vertex of `dom` so sharp corner tips between mesh vertices are never missed!
    auto approx_phi_at = [&](const Eigen::Vector2d& q) {
        int bv = 0;
        double bd2 = std::numeric_limits<double>::infinity();
        for (int i = 0; i < V_mesh.rows(); ++i) {
            double d2 = (V_mesh.row(i).head<2>().transpose() - q).squaredNorm();
            if (d2 < bd2) { bd2 = d2; bv = i; }
        }
        return field.phi[bv];
    };
    for (const auto& cr : dom.comps) {
        for (const auto& q : cr.outer) {
            double pv = approx_phi_at(q);
            dom_phi_min = std::min(dom_phi_min, pv);
            dom_phi_max = std::max(dom_phi_max, pv);
        }
        for (const auto& hr : cr.holes) {
            for (const auto& q : hr) {
                double pv = approx_phi_at(q);
                dom_phi_min = std::min(dom_phi_min, pv);
                dom_phi_max = std::max(dom_phi_max, pv);
            }
        }
    }

    std::sort(gnorms.begin(), gnorms.end());
    const double gn_ref = gnorms.empty() ? 1.0 : gnorms[static_cast<size_t>(0.72 * (gnorms.size() - 1))];
    const double gn_med = gnorms.empty() ? 1.0 : gnorms[gnorms.size() / 2];
    const double pitch_phi = (kTileW + kJoint + 0.0010) * gn_ref;
    const double phi_min = field.phi.minCoeff();
    const double phi_max = field.phi.maxCoeff();

    // Build per-vertex 2D uphill gradient from face gradients so extremity shifts follow local curvature everywhere!
    Eigen::MatrixXd G_vert = Eigen::MatrixXd::Zero(V_mesh.rows(), 2);
    Eigen::VectorXd W_vert = Eigen::VectorXd::Zero(V_mesh.rows());
    for (int f = 0; f < F_mesh.rows(); ++f) {
        double w = std::max(field.A_f[f], 1e-12);
        Eigen::Vector2d g2 = field.G.row(f).head<2>().transpose();
        for (int k = 0; k < 3; ++k) {
            int vi = F_mesh(f, k);
            G_vert.row(vi) += w * g2.transpose();
            W_vert[vi] += w;
        }
    }
    for (int i = 0; i < V_mesh.rows(); ++i) {
        if (W_vert[i] > 1e-15) G_vert.row(i) /= W_vert[i];
    }

    double c_cur = dom_phi_min - 1.25 * pitch_phi;
    if (layer_id == 2 || layer_id == 3) {
        // Phase-lock both Layer 2 patches and Layer 3 top shell to phi == 0 so Course k=0 sits flush (+1.5 mm) with 100% whole bricks,
        // while automatically adding k = -1 if any curved corner of `dom` dips > 6.5 mm behind phi == 0!
        const double offset_0 = -0.0020 * gn_ref;
        const int k_min = static_cast<int>(std::floor((dom_phi_min - offset_0 - 0.0045 * gn_ref) / pitch_phi));
        c_cur = offset_0 + k_min * pitch_phi;
    }
    // Over-extend far course sweep by nearly 2 full courses so every acute closer apex is reached and cut cleanly!
    const double c_end = dom_phi_max + 1.85 * pitch_phi;

    std::vector<TileCpp> all_tiles;
    all_tiles.reserve(1200);
    std::vector<TileCpp> prev_course_tiles;
    int course_idx = 0;

    std::vector<Eigen::Vector2d> shift_pts;
    std::vector<double> shift_vals;

    auto local_grad2_at = [&](const Eigen::Vector2d& p) -> Eigen::Vector2d {
        int best_v = 0;
        double best_d2 = std::numeric_limits<double>::infinity();
        for (int i = 0; i < V_mesh.rows(); ++i) {
            double d2 = (V_mesh.row(i).head<2>().transpose() - p).squaredNorm();
            if (d2 < best_d2) { best_d2 = d2; best_v = i; }
        }
        Eigen::Vector2d gv = G_vert.row(best_v).transpose();
        return (gv.norm() > 1e-8) ? gv.normalized() : Eigen::Vector2d(0.0, 1.0);
    };

    auto extract_shifted_extremity = [&](double ref_lv, double target_mid) {
        auto base_curves = extract_course_curves_cpp(V_mesh, F_mesh, field.phi, ref_lv, field.G, field.N_f);
        double delta_s = (target_mid - ref_lv) / std::max(gn_med, 0.80);
        std::vector<Eigen::MatrixXd> out_c;
        for (const auto& bc : base_curves) {
            const int m = bc.rows();
            if (m < 2) continue;
            Eigen::MatrixXd t2(m, 2);
            for (int i = 0; i < m; ++i) {
                int a = std::max(0, i - 1), b = std::min(m - 1, i + 1);
                Eigen::Vector2d tg = (bc.row(b).head<2>() - bc.row(a).head<2>()).transpose();
                t2.row(i) = (tg / std::max(tg.norm(), 1e-12)).transpose();
            }
            Eigen::MatrixXd n2_up(m, 2);
            for (int i = 0; i < m; ++i) {
                Eigen::Vector2d cand(-t2(i, 1), t2(i, 0));
                if (cand.dot(local_grad2_at(bc.row(i).head<2>().transpose())) < 0.0) cand = -cand;
                n2_up.row(i) = cand.transpose();
            }

            Eigen::MatrixXd shifted(m, 3);
            shifted.leftCols<2>() = bc.leftCols<2>() + delta_s * n2_up;
            shifted.col(2) = bc.col(2);
            out_c.push_back(std::move(shifted));
        }
        return out_c;
    };

    while (c_cur < c_end) {
        double c_lo = c_cur;
        double c_hi = c_lo + pitch_phi;
        double c_mid = 0.5 * (c_lo + c_hi);

        std::vector<Eigen::MatrixXd> mu_raw, lo_raw, hi_raw;
        if (c_mid <= phi_min + 0.03 * pitch_phi) {
            double ref_lv = std::min(phi_min + 0.20 * pitch_phi, 0.5 * (phi_min + phi_max));
            mu_raw = extract_shifted_extremity(ref_lv, c_mid);
        } else if (c_mid >= phi_max - 0.03 * pitch_phi) {
            double ref_lv = std::max(phi_max - 0.20 * pitch_phi, 0.5 * (phi_min + phi_max));
            mu_raw = extract_shifted_extremity(ref_lv, c_mid);
        } else {
            mu_raw = extract_course_curves_cpp(V_mesh, F_mesh, field.phi, c_mid, field.G, field.N_f);
            lo_raw = extract_course_curves_cpp(V_mesh, F_mesh, field.phi, std::max(c_lo, phi_min + 1e-4), field.G, field.N_f);
            hi_raw = extract_course_curves_cpp(V_mesh, F_mesh, field.phi, std::min(c_hi, phi_max - 1e-4), field.G, field.N_f);
        }

        std::vector<TileCpp> accepted_course;
        std::vector<Eigen::Vector2d> next_shift_pts;
        std::vector<double> next_shift_vals;
        SpatialGrid3D domain_grid(&all_tiles, 0.16);

        for (const auto& br_pts : mu_raw) {
            Eigen::VectorXd s_2d;
            Eigen::MatrixXd xy_c, tang_c;
            if (!resample_and_extend_polyline_2d(br_pts, 0.005, 0.55, 3.0, s_2d, xy_c, tang_c)) continue;
            if (s_2d[s_2d.size() - 1] < 0.04) continue;
            if (!lo_raw.empty() && !hi_raw.empty()) {
                center_between_curves_2d(xy_c, tang_c, lo_raw, hi_raw);
            }

            CurveFrames3D init_fr = precompute_curve_frames_surf(surf, xy_c, tang_c, nullptr);
            const int nS = init_fr.s_3d.size();
            const double s_tot = init_fr.s_3d[nS - 1];

            // Smoothly inherit positive seat from previous course (0.72 carry-over so zero snowballing!)
            Eigen::VectorXd cur_shift = Eigen::VectorXd::Zero(nS);
            if (!shift_pts.empty()) {
                for (int i = 0; i < nS; ++i) {
                    Eigen::Vector2d p = xy_c.row(i).transpose();
                    double w_sum = 0.0, v_sum = 0.0;
                    for (size_t j = 0; j < shift_pts.size(); ++j) {
                        double d2 = (p - shift_pts[j]).squaredNorm();
                        if (d2 < 0.35 * 0.35) {
                            double w = std::exp(-0.5 * d2 / (0.16 * 0.16));
                            w_sum += w;
                            v_sum += w * shift_vals[j];
                        }
                    }
                    if (w_sum > 1e-6) cur_shift[i] = 0.72 * (v_sum / w_sum);
                }
                cur_shift = gaussian_smooth_1d(cur_shift, 9.0);
            }

            std::vector<int> in_dom_idx;
            for (int i = 0; i < nS; ++i) {
                if (dom.contains_point(xy_c.row(i).transpose())) in_dom_idx.push_back(i);
            }
            int i_ref = in_dom_idx.empty() ? (nS / 2) : in_dom_idx[in_dom_idx.size() / 2];
            double s_seed = init_fr.s_3d[i_ref] + ((course_idx % 2 == 1) ? (0.5 * (kTileL + kJoint)) : 0.0);

            // When starting a fresh course stack (e.g. Course 0 of a patch or wall), check if anchoring near the entry
            // or exit end of `in_dom_idx` lands a 100% whole uncut brick flush against a perpendicular rib/wall!
            if (prev_course_tiles.empty() && in_dom_idx.size() >= 6) {
                const double s_enter = init_fr.s_3d[in_dom_idx.front()];
                const double s_exit  = init_fr.s_3d[in_dom_idx.back()];
                bool anchored = false;
                for (double pad : {0.003, 0.008, 0.014, 0.020}) {
                    double s_try = s_enter + 0.5 * kTileL + pad;
                    if (s_try < s_exit - 0.5 * kTileL) {
                        Eigen::Vector3d ct, ext, eyt, ezt;
                        interp_frame_3d(init_fr, s_try, ct, ext, eyt, ezt);
                        auto md = make_tile_with_domain(ct, ext, eyt, ezt, &dom, kTileL, kTileW, kTileT, 0.10, true);
                        if (md.size() == 1 && !md[0].is_cut) {
                            s_seed = s_try + ((course_idx % 2 == 1) ? (0.5 * (kTileL + kJoint)) : 0.0);
                            anchored = true;
                            break;
                        }
                    }
                }
                if (!anchored) {
                    for (double pad : {0.003, 0.008, 0.014, 0.020}) {
                        double s_try = s_exit - 0.5 * kTileL - pad;
                        if (s_try > s_enter + 0.5 * kTileL) {
                            Eigen::Vector3d ct, ext, eyt, ezt;
                            interp_frame_3d(init_fr, s_try, ct, ext, eyt, ezt);
                            auto md = make_tile_with_domain(ct, ext, eyt, ezt, &dom, kTileL, kTileW, kTileT, 0.10, true);
                            if (md.size() == 1 && !md[0].is_cut) {
                                s_seed = s_try - ((course_idx % 2 == 1) ? (0.5 * (kTileL + kJoint)) : 0.0);
                                break;
                            }
                        }
                    }
                }
            }

            if (!prev_course_tiles.empty()) {
                Eigen::Vector3d p_ref = init_fr.c.row(i_ref).transpose();
                int best_pi = -1;
                double best_d = 0.42;
                for (size_t pi = 0; pi < prev_course_tiles.size(); ++pi) {
                    if (!prev_course_tiles[pi].is_cut) {
                        double d = (prev_course_tiles[pi].c - p_ref).norm();
                        if (d < best_d) { best_d = d; best_pi = static_cast<int>(pi); }
                    }
                }
                if (best_pi < 0) {
                    for (size_t pi = 0; pi < prev_course_tiles.size(); ++pi) {
                        double d = (prev_course_tiles[pi].c - p_ref).norm();
                        if (d < best_d) { best_d = d; best_pi = static_cast<int>(pi); }
                    }
                }
                if (best_pi >= 0) {
                    int i_cl = 0;
                    double d_cl = std::numeric_limits<double>::infinity();
                    for (int i = 0; i < nS; ++i) {
                        double d2 = (init_fr.c.row(i).transpose() - prev_course_tiles[best_pi].c).squaredNorm();
                        if (d2 < d_cl) { d_cl = d2; i_cl = i; }
                    }
                    s_seed = std::clamp(init_fr.s_3d[i_cl] + 0.5 * (kTileL + kJoint), 0.02, s_tot - 0.02);
                }
            }

            // Up to 6 passes of smooth local normal bed-joint seating along s_3d (never aborts a branch!)
            std::vector<TileCpp> br_tiles;
            for (int pass = 0; pass < 7; ++pass) {
                br_tiles = march_branch_tiles_cpp(surf, xy_c, tang_c, s_seed, dom, &cur_shift);
                if (br_tiles.empty() || all_tiles.empty() || pass == 6) break;

                std::vector<double> ds_vec, dv_vec;
                bool need_push = false;
                for (const auto& bt : br_tiles) {
                    // Only whole interior tiles drive course-band normal shift; border cuts bevel-trim locally!
                    if (bt.is_cut) continue;
                    domain_grid.query_ball(bt.center, bt.radius + 0.13, near_idxs);
                    if (near_idxs.empty()) continue;
                    double d_min = std::numeric_limits<double>::infinity();
                    for (int ii : near_idxs) d_min = std::min(d_min, tile_distance_3d(bt, all_tiles[ii]));
                    double dv = 0.0;
                    if (d_min < 0.0056) {
                        dv = 0.0061 - d_min;
                        need_push = true;
                    }
                    ds_vec.push_back(bt.s_course);
                    dv_vec.push_back(dv);
                }
                if (!need_push || ds_vec.empty()) break;

                std::vector<size_t> ord(ds_vec.size());
                std::iota(ord.begin(), ord.end(), 0);
                std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) { return ds_vec[a] < ds_vec[b]; });
                Eigen::VectorXd interp_dv(nS);
                for (int i = 0; i < nS; ++i) {
                    double sv = init_fr.s_3d[i];
                    if (sv <= ds_vec[ord.front()]) interp_dv[i] = dv_vec[ord.front()];
                    else if (sv >= ds_vec[ord.back()]) interp_dv[i] = dv_vec[ord.back()];
                    else {
                        size_t k = 0;
                        while (k + 1 < ord.size() && ds_vec[ord[k + 1]] < sv) ++k;
                        double span = ds_vec[ord[k + 1]] - ds_vec[ord[k]];
                        double w = (span > 1e-12) ? ((sv - ds_vec[ord[k]]) / span) : 0.0;
                        interp_dv[i] = (1.0 - w) * dv_vec[ord[k]] + w * dv_vec[ord[k + 1]];
                    }
                }
                cur_shift += gaussian_smooth_1d(interp_dv, 6.0);
                // Cap course-band shift to +-10 mm so sharp concave funnels never open wide inter-course slits!
                for (int i = 0; i < nS; ++i) {
                    cur_shift[i] = std::clamp(cur_shift[i], -0.008, 0.010);
                }
            }

            // Ensure every contiguous domain run (and oblique arch/opening/seam end) receives a closer tile if uncovered!
            if (!in_dom_idx.empty()) {
                CurveFrames3D fin_fr = precompute_curve_frames_surf(surf, xy_c, tang_c, &cur_shift);
                std::vector<std::pair<int, int>> runs;
                int r_start = in_dom_idx.front();
                int r_prev = r_start;
                for (size_t ri = 1; ri < in_dom_idx.size(); ++ri) {
                    if (in_dom_idx[ri] - r_prev > 3) {
                        runs.emplace_back(r_start, r_prev);
                        r_start = in_dom_idx[ri];
                    }
                    r_prev = in_dom_idx[ri];
                }
                runs.emplace_back(r_start, r_prev);

                for (const auto& rn : runs) {
                    const int probe_ids[3] = {(rn.first + rn.second) / 2, rn.first, rn.second};
                    for (int i_dm : probe_ids) {
                        Eigen::Vector3d c_dm, ex_dm, ey_dm, ez_dm;
                        interp_frame_3d(fin_fr, fin_fr.s_3d[i_dm], c_dm, ex_dm, ey_dm, ez_dm);
                        Eigen::MatrixXd pt_m(1, 3);
                        pt_m.row(0) = c_dm.transpose();
                        bool covered = false;
                        for (const auto& bt_chk : br_tiles) {
                            if ((bt_chk.center - c_dm).norm() < bt_chk.radius + 0.025 &&
                                gjk_distance_3d(bt_chk.verts, pt_m) < 0.015) {
                                covered = true;
                                break;
                            }
                        }
                        if (!covered) {
                            auto tip_cands = make_tile_with_domain(c_dm, ex_dm, ey_dm, ez_dm, &dom, kTileL, kTileW, kTileT, 0.002, true);
                            for (auto& tc : tip_cands) {
                                tc.is_cut = true;
                                tc.outline_cut = true;
                                tc.s_course = fin_fr.s_3d[i_dm];
                                br_tiles.push_back(std::move(tc));
                            }
                        }
                    }
                }
            }

            // Validate every tile on this branch
            for (auto& bt : br_tiles) {
                bt.layer = layer_id;
                bt.group = group_name;
                bt.course = course_idx;
                if (!seat_tile_above_lower_layer(bt, low_grid, lower_tiles, &dom, kTileL, kTileW, kTileT, 0.0055)) continue;

                // 1. Check against previous courses in this domain: keep interior whole bricks UNCUT whenever
                // 3D mortar clearance >= kInteriorMin (1.4 mm), so mortar naturally absorbs curvature taper!
                domain_grid.query_ball(bt.center, bt.radius + 0.13, near_idxs);
                double d_prev = std::numeric_limits<double>::infinity();
                for (int ii : near_idxs) d_prev = std::min(d_prev, tile_distance_3d(bt, all_tiles[ii]));
                const double req_prev = bt.is_cut ? 0.0034 : kInteriorMin;
                if (d_prev < req_prev) {
                    // For border/seam-clipped tiles, bevel-trim in-place FIRST so we never shove a seam tile out of `dom`!
                    bool pre_trimmed = false;
                    if (bt.is_cut) {
                        TileCpp tr_cand = bt;
                        bool tr_ok = true;
                        for (int ii : near_idxs) {
                            if (tile_distance_3d(tr_cand, all_tiles[ii]) < req_prev) {
                                if (!bevel_trim_cut_tile_against_obstacle(tr_cand, all_tiles[ii], 0.0038)) {
                                    tr_ok = false;
                                    break;
                                }
                            }
                        }
                        if (tr_ok) {
                            bt = std::move(tr_cand);
                            pre_trimmed = true;
                        }
                    }
                    double lo_p = 0.0, hi_p = 0.0055;
                    bool found_nudge = pre_trimmed;
                    TileCpp best_nudge = pre_trimmed ? bt : TileCpp{};
                    for (int it = 0; !pre_trimmed && it < 10; ++it) {
                        double mid_p = 0.5 * (lo_p + hi_p);
                        Eigen::Vector2d xy_n = bt.c.head<2>() + mid_p * bt.ey.head<2>();
                        Eigen::Vector3d cn, ezn;
                        surf.eval_point_and_normal(xy_n.x(), xy_n.y(), cn, ezn);
                        Eigen::Vector3d exn = (bt.ex - bt.ex.dot(ezn) * ezn).normalized();
                        Eigen::Vector3d eyn = ezn.cross(exn).normalized();
                        auto cands = make_tile_with_domain(cn, exn, eyn, ezn, &dom, kTileL, kTileW, kTileT, 0.002, true);
                        if (!cands.empty()) {
                            int bci = 0;
                            double bcd = (cands[0].center - cn).squaredNorm();
                            for (size_t ci = 1; ci < cands.size(); ++ci) {
                                double cd = (cands[ci].center - cn).squaredNorm();
                                if (cd < bcd) { bcd = cd; bci = static_cast<int>(ci); }
                            }
                            domain_grid.query_ball(cands[bci].center, cands[bci].radius + 0.13, near_idxs);
                            double dc = std::numeric_limits<double>::infinity();
                            for (int ii : near_idxs) dc = std::min(dc, tile_distance_3d(cands[bci], all_tiles[ii]));
                            bool same_c_ok = true;
                            for (const auto& ct : accepted_course) {
                                if ((cands[bci].center - ct.center).norm() <= cands[bci].radius + ct.radius + 0.012 &&
                                    tile_distance_3d(cands[bci], ct) < req_prev + 0.0002) {
                                    same_c_ok = false; break;
                                }
                            }
                            if (dc >= req_prev + 0.0003 && same_c_ok) {
                                best_nudge = std::move(cands[bci]);
                                found_nudge = true;
                                hi_p = mid_p;
                            } else {
                                lo_p = mid_p;
                            }
                        } else {
                            lo_p = mid_p;
                        }
                    }
                    if (!found_nudge) {
                        // Try a small 2D tangent-plane nudge (du along +-ex, dv along +ey) to rescue whole saddle tiles!
                        const double dus[1] = {0.0};
                        const double dvs[2] = {0.003, 0.006};
                        double best_score = 1e30;
                        for (double dv : dvs) {
                            for (double du : dus) {
                                Eigen::Vector2d xy_n = bt.c.head<2>() + du * bt.ex.head<2>() + dv * bt.ey.head<2>();
                                Eigen::Vector3d cn, ezn;
                                surf.eval_point_and_normal(xy_n.x(), xy_n.y(), cn, ezn);
                                Eigen::Vector3d exn = (bt.ex - bt.ex.dot(ezn) * ezn).normalized();
                                Eigen::Vector3d eyn = ezn.cross(exn).normalized();
                                auto cands = make_tile_with_domain(cn, exn, eyn, ezn, &dom, kTileL, kTileW, kTileT, 0.002, true);
                                if (cands.empty()) continue;
                                int bci = 0;
                                double bcd = (cands[0].center - cn).squaredNorm();
                                for (size_t ci = 1; ci < cands.size(); ++ci) {
                                    double cd = (cands[ci].center - cn).squaredNorm();
                                    if (cd < bcd) { bcd = cd; bci = static_cast<int>(ci); }
                                }
                                domain_grid.query_ball(cands[bci].center, cands[bci].radius + 0.13, near_idxs);
                                double dc = std::numeric_limits<double>::infinity();
                                for (int ii : near_idxs) dc = std::min(dc, tile_distance_3d(cands[bci], all_tiles[ii]));
                                if (dc < req_prev + 0.0002) continue;
                                bool same_c_ok = true;
                                for (const auto& ct : accepted_course) {
                                    if ((cands[bci].center - ct.center).norm() <= cands[bci].radius + ct.radius + 0.012 &&
                                        tile_distance_3d(cands[bci], ct) < req_prev + 0.0002) {
                                        same_c_ok = false; break;
                                    }
                                }
                                if (!same_c_ok) continue;
                                double sc = std::hypot(du, dv);
                                if (sc < best_score) {
                                    best_score = sc;
                                    best_nudge = std::move(cands[bci]);
                                    found_nudge = true;
                                }
                            }
                            if (found_nudge) break;
                        }
                    }
                    if (found_nudge) {
                        best_nudge.layer = layer_id;
                        best_nudge.group = group_name;
                        best_nudge.course = course_idx;
                        bt = std::move(best_nudge);
                    } else if (bt.is_cut) {
                        // Re-query domain_grid at bt.center (nudge loop overwrote near_idxs!) and bevel-trim border/floor cuts only
                        domain_grid.query_ball(bt.center, bt.radius + 0.13, near_idxs);
                        bool trimmed = true;
                        for (int ii : near_idxs) {
                            if (tile_distance_3d(bt, all_tiles[ii]) < req_prev) {
                                if (!bevel_trim_cut_tile_against_obstacle(bt, all_tiles[ii], 0.0038)) {
                                    trimmed = false; break;
                                }
                            }
                        }
                        if (!trimmed) continue;
                    } else {
                        // Last resort for extreme singular saddle cusp (< 1.4 mm): minimal vertical/bed shave
                        TileCpp bt_trim = bt;
                        bt_trim.is_cut = true;
                        bt_trim.outline_cut = true;
                        domain_grid.query_ball(bt_trim.center, bt_trim.radius + 0.13, near_idxs);
                        bool full_trim_ok = true;
                        for (int ii : near_idxs) {
                            if (tile_distance_3d(bt_trim, all_tiles[ii]) < req_prev) {
                                if (!bevel_trim_cut_tile_against_obstacle(bt_trim, all_tiles[ii], 0.0022)) {
                                    full_trim_ok = false; break;
                                }
                            }
                        }
                        if (full_trim_ok && exact_uv_footprint_area(bt_trim) >= 0.00020) {
                            bt = std::move(bt_trim);
                        } else {
                            continue;
                        }
                    }
                }

                // 2. Check against hard_obstacles (Layer 2 rib rows & adjacent foot patches): bevel-trim border cuts!
                if (!hard_obstacles.empty()) {
                    obs_grid.query_ball(bt.center, bt.radius + 0.13, near_idxs);
                    bool obs_ok = true;
                    for (int ii : near_idxs) {
                        if (tile_distance_3d(bt, hard_obstacles[ii]) < 0.0032) {
                            bt.is_cut = true;
                            bt.outline_cut = true;
                            if (!bevel_trim_cut_tile_against_obstacle(bt, hard_obstacles[ii], 0.0038)) {
                                obs_ok = false;
                                break;
                            }
                        }
                    }
                    if (!obs_ok) continue;
                }

                // 3. Check against already-accepted tiles of the SAME course (only trim if < req_same!)
                bool same_ok = true;
                for (const auto& ct : accepted_course) {
                    if ((bt.center - ct.center).norm() <= bt.radius + ct.radius + 0.012) {
                        const double req_same = (bt.is_cut || ct.is_cut) ? 0.0030 : kInteriorMin;
                        if (tile_distance_3d(bt, ct) < req_same) {
                            bt.is_cut = true;
                            bt.outline_cut = true;
                            if (bevel_trim_cut_tile_against_obstacle(bt, ct, req_same + 0.0006)) continue;
                            same_ok = false;
                            break;
                        }
                    }
                }
                if (!same_ok) continue;

                // 4. Final inter-layer bed verification after any intra-layer nudge/trim
                if (!lower_tiles.empty()) {
                    std::vector<int> li_check;
                    low_grid.query_ball(bt.center, bt.radius + 0.08, li_check);
                    bool low_ok = true;
                    for (int li : li_check) {
                        if (tile_distance_3d(bt, lower_tiles[li]) < 0.0050) {
                            if (!seat_tile_above_lower_layer(bt, low_grid, lower_tiles, &dom, kTileL, kTileW, kTileT, 0.0055)) {
                                low_ok = false; break;
                            }
                            const double req_after = bt.is_cut ? 0.0030 : kInteriorMin;
                            domain_grid.query_ball(bt.center, bt.radius + 0.13, near_idxs);
                            for (int ii : near_idxs) {
                                if (tile_distance_3d(bt, all_tiles[ii]) < req_after) {
                                    bt.is_cut = true; bt.outline_cut = true;
                                    if (!bevel_trim_cut_tile_against_obstacle(bt, all_tiles[ii], req_after + 0.0006)) { low_ok = false; break; }
                                }
                            }
                            if (!low_ok) break;
                            if (!hard_obstacles.empty()) {
                                obs_grid.query_ball(bt.center, bt.radius + 0.13, near_idxs);
                                for (int ii : near_idxs) {
                                    if (tile_distance_3d(bt, hard_obstacles[ii]) < 0.0032) {
                                        bt.is_cut = true; bt.outline_cut = true;
                                        if (!bevel_trim_cut_tile_against_obstacle(bt, hard_obstacles[ii], 0.0038)) { low_ok = false; break; }
                                    }
                                }
                            }
                            if (!low_ok) break;
                            for (const auto& ct : accepted_course) {
                                const double req_sc = (bt.is_cut || ct.is_cut) ? 0.0030 : kInteriorMin;
                                if ((bt.center - ct.center).norm() <= bt.radius + ct.radius + 0.012 &&
                                    tile_distance_3d(bt, ct) < req_sc) {
                                    bt.is_cut = true; bt.outline_cut = true;
                                    if (!bevel_trim_cut_tile_against_obstacle(bt, ct, req_sc + 0.0006)) { low_ok = false; break; }
                                }
                            }
                            break;
                        }
                    }
                    if (!low_ok) continue;
                }

                accepted_course.push_back(std::move(bt));
            }

            for (int i = 0; i < nS; i += 6) {
                next_shift_pts.push_back(xy_c.row(i).transpose());
                next_shift_vals.push_back(cur_shift[i]);
            }
        }

        if (!accepted_course.empty()) {
            prev_course_tiles = accepted_course;
            all_tiles.insert(all_tiles.end(),
                             std::make_move_iterator(accepted_course.begin()),
                             std::make_move_iterator(accepted_course.end()));
            if (!next_shift_pts.empty()) {
                shift_pts = std::move(next_shift_pts);
                shift_vals = std::move(next_shift_vals);
            }
            ++course_idx;
        }
        c_cur += pitch_phi;
    }

    return all_tiles;
}

std::vector<TileCpp> close_residual_pocket_cpp(
    const SmoothOffsetGridCpp& surf,
    const Eigen::Vector3d& c,
    const Eigen::Vector3d& ex,
    const Eigen::Vector3d& ey,
    const Eigen::Vector3d& ez,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::vector<TileCpp>& same_layer_tiles,
    const std::vector<TileCpp>& lower_tiles,
    int layer_id,
    const std::string& group_name,
    double L,
    double W
) {
    (void)surf;
    TriangulatedDomain2D dom(domain_polys);
    if (dom.tris.empty()) return {};
    SpatialGrid3D same_grid(&same_layer_tiles, 0.16);
    SpatialGrid3D low_grid(&lower_tiles, 0.16);
    std::vector<int> near_idxs;

    // Verify `c` is a genuine uncovered pocket in 3D (>= 6.8 mm from existing same-layer tiles), never a normal mortar joint!
    Eigen::MatrixXd pt_c(1, 3);
    pt_c.row(0) = c.transpose();
    same_grid.query_ball(c, 0.22, near_idxs);
    for (int ii : near_idxs) {
        for (const auto& P : same_layer_tiles[ii].parts) {
            if (gjk_distance_3d(P, pt_c) < 0.0068) return {};
        }
    }

    const std::array<std::pair<double, double>, 2> sizes{{{L, W}, {0.5 * L, W}}};
    for (const auto& [L_try, W_try] : sizes) {
        auto cands = make_tile_with_domain(c, ex, ey, ez, &dom, L_try, W_try, kTileT, 0.0012, true);
        std::vector<TileCpp> out;
        for (auto& t : cands) {
            t.is_cut = true;
            t.outline_cut = true;
            t.layer = layer_id;
            t.group = group_name;
            if (!seat_tile_above_lower_layer(t, low_grid, lower_tiles, &dom, L_try, W_try, kTileT, 0.0055)) continue;

            bool ok = true;
            for (int pass = 0; pass < 3 && ok; ++pass) {
                same_grid.query_ball(t.center, t.radius + 0.22, near_idxs);
                for (int ii : near_idxs) {
                    if (tile_distance_3d(t, same_layer_tiles[ii]) < kJointMin + 0.0003) {
                        if (!bevel_trim_cut_tile_against_obstacle(t, same_layer_tiles[ii], 0.0055)) {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if (!ok) continue;

            if (!lower_tiles.empty()) {
                low_grid.query_ball(t.center, t.radius + 0.14, near_idxs);
                for (int li : near_idxs) {
                    if (tile_distance_3d(t, lower_tiles[li]) < 0.0053) {
                        if (!seat_tile_above_lower_layer(t, low_grid, lower_tiles, &dom, L_try, W_try, kTileT, 0.0055)) {
                            ok = false;
                            break;
                        }
                        same_grid.query_ball(t.center, t.radius + 0.22, near_idxs);
                        for (int ii : near_idxs) {
                            if (tile_distance_3d(t, same_layer_tiles[ii]) < kJointMin + 0.0002) {
                                if (!bevel_trim_cut_tile_against_obstacle(t, same_layer_tiles[ii], 0.0055)) {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        break;
                    }
                }
            }
            if (!ok) continue;

            // Strict final 3D GJK verification (>= 5.02 mm intra-layer and >= 5.20 mm inter-layer)
            same_grid.query_ball(t.center, t.radius + 0.22, near_idxs);
            for (int ii : near_idxs) {
                if (tile_distance_3d(t, same_layer_tiles[ii]) < kJointMin + 0.0002) { ok = false; break; }
            }
            if (!ok) continue;
            if (!lower_tiles.empty()) {
                low_grid.query_ball(t.center, t.radius + 0.14, near_idxs);
                for (int li : near_idxs) {
                    if (tile_distance_3d(t, lower_tiles[li]) < 0.0052) { ok = false; break; }
                }
            }
            if (!ok) continue;
            if (exact_uv_footprint_area(t) < 3.5e-5) continue;
            for (const auto& prev_o : out) {
                if (tile_distance_3d(t, prev_o) < kJointMin + 0.0002) {
                    if (!bevel_trim_cut_tile_against_obstacle(t, prev_o, 0.0055) ||
                        tile_distance_3d(t, prev_o) < kJointMin + 0.0002) {
                        ok = false;
                        break;
                    }
                }
            }
            if (ok && exact_uv_footprint_area(t) >= 3.5e-5) out.push_back(std::move(t));
        }
        if (!out.empty()) return out;
    }
    return {};
}

std::vector<TileCpp> lay_naive_along_curves_cpp(
    const SmoothShellCpp& shell,
    double h_off,
    const Eigen::MatrixXd& V_mesh,
    const Eigen::MatrixXi& F_mesh,
    const SignedHeatFieldCpp& field,
    const std::vector<PolyWithHoles2D>& domain_polys,
    const std::string& mode
) {
    TriangulatedDomain2D dom(domain_polys);
    SmoothOffsetGridCpp surf(&shell, h_off);
    const double pitch = kTileW + kJoint;
    const double step_s = kTileL + kJoint;
    const double phi_max = field.phi.maxCoeff();

    std::vector<double> levels;
    if (mode == "on_curve") {
        levels.push_back(0.002);
        for (double lv = pitch; lv <= phi_max + 0.001; lv += pitch) levels.push_back(lv);
    } else {
        for (double lv = 0.5 * pitch; lv < phi_max; lv += pitch) levels.push_back(lv);
    }

    std::vector<TileCpp> tiles;
    for (size_t k_idx = 0; k_idx < levels.size(); ++k_idx) {
        auto curves = extract_course_curves_cpp(V_mesh, F_mesh, field.phi, levels[k_idx], field.G, field.N_f);
        for (const auto& br : curves) {
            if (br.rows() < 2) continue;
            Eigen::VectorXd s_2d;
            Eigen::MatrixXd xy_c, tang_c;
            if (!resample_and_extend_polyline_2d(br, 0.005, 0.18, 1.5, s_2d, xy_c, tang_c)) continue;
            CurveFrames3D frames = precompute_curve_frames_surf(surf, xy_c, tang_c, nullptr);
            double s_end = frames.s_3d[frames.s_3d.size() - 1];
            double s_mid = 0.5 * s_end + ((k_idx % 2 == 1) ? (0.5 * step_s) : 0.0);

            std::vector<double> stations;
            for (double s = s_mid - step_s; s > 0.02; s -= step_s) stations.push_back(s);
            std::reverse(stations.begin(), stations.end());
            for (double s = s_mid; s < s_end - 0.02; s += step_s) stations.push_back(s);

            for (double sv : stations) {
                Eigen::Vector3d c, ex, ey, ez;
                interp_frame_3d(frames, sv, c, ex, ey, ez);
                auto made = make_tile_with_domain(c, ex, ey, ez, &dom, kTileL, kTileW, kTileT, 0.06, true);
                for (auto& t : made) {
                    t.course = static_cast<int>(k_idx);
                    tiles.push_back(std::move(t));
                }
            }
        }
    }
    return tiles;
}

std::vector<TileCpp> map_bff_grid_to_3d_cpp(
    const SmoothShellCpp& shell,
    double h_off,
    const Eigen::MatrixXd& UV_aligned,
    const Eigen::MatrixXi& F_mesh,
    const Eigen::MatrixXd& V2_target,
    const Eigen::MatrixXd& cand_uv,
    const std::vector<PolyWithHoles2D>& domain_polys,
    std::vector<int>& kept_cand_indices
) {
    TriangulatedDomain2D dom(domain_polys);
    kept_cand_indices.clear();
    const int nF = F_mesh.rows();
    const int nC = cand_uv.rows();
    if (nF == 0 || nC == 0) return {};

    std::vector<Eigen::Vector2d> cen_uv(nF);
    for (int f = 0; f < nF; ++f) {
        cen_uv[f] = ((UV_aligned.row(F_mesh(f, 0)) + UV_aligned.row(F_mesh(f, 1)) + UV_aligned.row(F_mesh(f, 2))) / 3.0).transpose();
    }

    std::vector<TileCpp> tiles_3d;
    for (int ic = 0; ic < nC; ++ic) {
        Eigen::Vector2d pt = cand_uv.row(ic).transpose();

        // Find best containing UV triangle (check top 16 closest centroids)
        std::array<std::pair<double, int>, 16> best16;
        for (auto& p : best16) p = {std::numeric_limits<double>::infinity(), 0};
        for (int f = 0; f < nF; ++f) {
            double d2 = (cen_uv[f] - pt).squaredNorm();
            if (d2 < best16[15].first) {
                best16[15] = {d2, f};
                std::sort(best16.begin(), best16.end());
            }
        }

        int best_fi = best16[0].second;
        double best_min_bary = -std::numeric_limits<double>::infinity();
        Eigen::Vector3d best_bary(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
        int n_chk = std::min(nF, 16);
        for (int k = 0; k < n_chk; ++k) {
            int fi = best16[k].second;
            Eigen::Vector2d a = UV_aligned.row(F_mesh(fi, 0)).transpose();
            Eigen::Vector2d b = UV_aligned.row(F_mesh(fi, 1)).transpose();
            Eigen::Vector2d c = UV_aligned.row(F_mesh(fi, 2)).transpose();
            Eigen::Matrix2d M;
            M.col(0) = b - a;
            M.col(1) = c - a;
            double det = M.determinant();
            if (std::abs(det) < 1e-18) continue;
            Eigen::Vector2d uv_b = M.inverse() * (pt - a);
            double w_b = 1.0 - uv_b.x() - uv_b.y();
            double mn = std::min({w_b, uv_b.x(), uv_b.y()});
            if (mn > best_min_bary) {
                best_min_bary = mn;
                best_fi = fi;
                best_bary = Eigen::Vector3d(w_b, uv_b.x(), uv_b.y());
                if (mn >= -1e-6) break;
            }
        }

        Eigen::Vector2d q0 = UV_aligned.row(F_mesh(best_fi, 0)).transpose();
        Eigen::Vector2d q1 = UV_aligned.row(F_mesh(best_fi, 1)).transpose();
        Eigen::Vector2d q2 = UV_aligned.row(F_mesh(best_fi, 2)).transpose();
        Eigen::Vector2d t0 = V2_target.row(F_mesh(best_fi, 0)).transpose();
        Eigen::Vector2d t1 = V2_target.row(F_mesh(best_fi, 1)).transpose();
        Eigen::Vector2d t2 = V2_target.row(F_mesh(best_fi, 2)).transpose();

        Eigen::Vector2d xy = best_bary[0] * t0 + best_bary[1] * t1 + best_bary[2] * t2;
        Eigen::Matrix2d M_uv, M_xy;
        M_uv.col(0) = q1 - q0; M_uv.col(1) = q2 - q0;
        M_xy.col(0) = t1 - t0; M_xy.col(1) = t2 - t0;
        Eigen::Vector2d tang2 = M_xy * (M_uv.inverse() * Eigen::Vector2d(1.0, 0.0));
        double n_t2 = tang2.norm();
        if (n_t2 < 1e-12) continue;
        tang2 /= n_t2;

        Eigen::Vector3d c3, ez;
        shell.offset_single(xy.x(), xy.y(), h_off, c3, ez);
        Eigen::Vector3d ex(tang2.x(), tang2.y(), -(ez.x() * tang2.x() + ez.y() * tang2.y()) / std::max(ez.z(), 1e-6));
        ex.normalize();
        Eigen::Vector3d ey = ez.cross(ex).normalized();

        auto made = make_tile_with_domain(c3, ex, ey, ez, &dom, kTileL, kTileW, kTileT, 0.003, true);
        if (!made.empty()) {
            bool any_cut = false;
            for (auto& m : made) {
                any_cut = any_cut || m.is_cut;
                tiles_3d.push_back(std::move(m));
            }
            // Encode (ic << 1) | (any_cut ? 1 : 0)
            kept_cand_indices.push_back((ic << 1) | (any_cut ? 1 : 0));
        }
    }
    return tiles_3d;
}

TileEvalStatsCpp evaluate_tile_set_cpp(const std::vector<TileCpp>& tiles, double domain_area) {
    TileEvalStatsCpp st;
    const int n = static_cast<int>(tiles.size());
    st.total = n;
    if (n == 0) return st;

    SpatialGrid3D grid(&tiles, 0.16);
    std::vector<int> idxs;
    std::vector<double> nearest;
    nearest.reserve(n);
    std::unordered_set<int> clashing;

    double min_d = std::numeric_limits<double>::infinity();
    double z_min = std::numeric_limits<double>::infinity();

    for (int i = 0; i < n; ++i) {
        const auto& ti = tiles[i];
        if (!ti.is_cut) ++st.whole;
        else ++st.cut;
        if (ti.outline_cut && !ti.floor_cut) ++st.outline_cut;
        if (ti.floor_cut) ++st.floor_cut;
        z_min = std::min(z_min, ti.verts.col(2).minCoeff());

        if (ti.course == 0 && ti.is_cut) {
            Eigen::VectorXd pv = (ti.verts.rowwise() - ti.c.transpose()) * ti.ey;
            if ((pv.maxCoeff() - pv.minCoeff()) < 0.042) ++st.starter_sliced;
        }

        grid.query_ball(ti.center, ti.radius + 0.14, idxs);
        double d_best = std::numeric_limits<double>::infinity();
        for (int j : idxs) {
            if (j == i) continue;
            double d = tile_distance_3d(ti, tiles[j]);
            d_best = std::min(d_best, d);
            if (d < kJointMin - 1e-4) {
                clashing.insert(i);
                clashing.insert(j);
            }
            if (j > i) {
                min_d = std::min(min_d, d);
                if (d < 1e-5) ++st.collisions;
                if (d < kJointMin - 1e-4) ++st.below_5mm;
            }
        }
        if (d_best < 0.040) nearest.push_back(d_best * 1000.0);
    }

    std::sort(nearest.begin(), nearest.end());
    auto pct = [&](double q) {
        if (nearest.empty()) return 0.0;
        double idx = q * (nearest.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = std::min(lo + 1, nearest.size() - 1);
        double w = idx - lo;
        return (1.0 - w) * nearest[lo] + w * nearest[hi];
    };

    st.min_mm = std::isfinite(min_d) ? (min_d * 1000.0) : 0.0;
    st.p10_mm = pct(0.10);
    st.p50_mm = pct(0.50);
    st.p90_mm = pct(0.90);
    st.max_mm = nearest.empty() ? 0.0 : nearest.back();
    st.z_min_mm = std::isfinite(z_min) ? (z_min * 1000.0) : 0.0;
    st.clashing_indices.assign(clashing.begin(), clashing.end());
    std::sort(st.clashing_indices.begin(), st.clashing_indices.end());
    (void)domain_area;
    return st;
}

InterLayerAuditCpp audit_inter_layer_cpp(
    const std::vector<TileCpp>& l1,
    const std::vector<TileCpp>& l2,
    const std::vector<TileCpp>& l3
) {
    InterLayerAuditCpp out;
    auto check_pair = [](const std::vector<TileCpp>& lo, const std::vector<TileCpp>& hi, double& min_bed, int& n_coll) {
        min_bed = std::numeric_limits<double>::infinity();
        n_coll = 0;
        if (lo.empty() || hi.empty()) { min_bed = 0.0; return; }
        SpatialGrid3D grid(&lo, 0.16);
        std::vector<int> idxs;
        for (const auto& ut : hi) {
            grid.query_ball(ut.center, ut.radius + 0.13, idxs);
            for (int ii : idxs) {
                double d = tile_distance_3d(ut, lo[ii]);
                min_bed = std::min(min_bed, d);
                if (d < 1e-5) ++n_coll;
            }
        }
        min_bed = std::isfinite(min_bed) ? (min_bed * 1000.0) : 0.0;
    };
    check_pair(l1, l2, out.min_bed_12_mm, out.collisions_12);
    check_pair(l2, l3, out.min_bed_23_mm, out.collisions_23);
    return out;
}

} // namespace mada
