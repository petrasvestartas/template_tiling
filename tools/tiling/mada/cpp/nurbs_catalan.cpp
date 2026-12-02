#include "nurbs_catalan.hpp"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Constrained_Delaunay_triangulation_2.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>

namespace mada {

namespace {

// Piegl & Tiller NURBS Book Alg A2.2 / A2.3 for arbitrary degree p in [1, 6]
inline int find_span_general(const Eigen::VectorXd& U, int p, double u) {
    const int n = static_cast<int>(U.size()) - p - 2; // max control index = nu - 1
    if (u >= U[n + 1]) return n;
    if (u <= U[p]) return p;
    int low = p, high = n + 1;
    int mid = (low + high) / 2;
    while (u < U[mid] || u >= U[mid + 1]) {
        if (u < U[mid]) high = mid;
        else low = mid;
        mid = (low + high) / 2;
    }
    return mid;
}

inline void ders_basis_1st(const Eigen::VectorXd& U, int p, double u_in, int& span, double N0[8], double N1[8]) {
    const double u_lo = U[p] + 1e-12;
    const double u_hi = U[U.size() - p - 1] - 1e-12;
    const double u = std::clamp(u_in, u_lo, u_hi);
    span = find_span_general(U, p, u);

    double ndu[8][8] = {};
    double left[8] = {}, right[8] = {};
    ndu[0][0] = 1.0;
    for (int j = 1; j <= p; ++j) {
        left[j] = u - U[span + 1 - j];
        right[j] = U[span + j] - u;
        double saved = 0.0;
        for (int r = 0; r < j; ++r) {
            ndu[j][r] = right[r + 1] + left[j - r];
            double temp = ndu[r][j - 1] / ndu[j][r];
            ndu[r][j] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        ndu[j][j] = saved;
    }
    for (int j = 0; j <= p; ++j) N0[j] = ndu[j][p];

    for (int r = 0; r <= p; ++r) {
        double d = 0.0;
        int rk = r - 1;
        int pk = p - 1;
        if (r >= 1) {
            d += ndu[rk][pk] / ndu[pk + 1][rk];
        }
        if (r <= pk) {
            d -= ndu[r][pk] / ndu[pk + 1][r];
        }
        N1[r] = d * static_cast<double>(p);
    }
}

double signed_area_ring_2d(const std::vector<Eigen::Vector2d>& pts) {
    const size_t n = pts.size();
    if (n < 3) return 0.0;
    double a = 0.0;
    for (size_t i = 0; i < n; ++i) {
        size_t j = (i + 1) % n;
        a += pts[i].x() * pts[j].y() - pts[j].x() * pts[i].y();
    }
    return 0.5 * a;
}

double signed_area_mat_2d(const Eigen::MatrixXd& ring) {
    const int n = ring.rows();
    if (n < 3) return 0.0;
    double a = 0.0;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        a += ring(i, 0) * ring(j, 1) - ring(j, 0) * ring(i, 1);
    }
    return 0.5 * a;
}

Eigen::MatrixXd resample_uv_ring(const Eigen::MatrixXd& coords, double h_edge) {
    std::vector<Eigen::Vector2d> pts;
    pts.reserve(coords.rows());
    for (int i = 0; i < coords.rows(); ++i) {
        Eigen::Vector2d p = coords.row(i).head<2>();
        if (pts.empty() || (p - pts.back()).norm() > 1e-8) pts.push_back(p);
    }
    if (pts.size() > 1 && (pts.front() - pts.back()).norm() < 1e-8) pts.pop_back();

    std::vector<Eigen::Vector2d> out;
    const size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const Eigen::Vector2d& p = pts[i];
        const Eigen::Vector2d& q = pts[(i + 1) % n];
        double L = (q - p).norm();
        if (L < 1e-9) continue;
        int m = std::max(1, static_cast<int>(std::ceil(L / h_edge)));
        for (int k = 0; k < m; ++k) {
            out.push_back(p + (static_cast<double>(k) / m) * (q - p));
        }
    }
    Eigen::MatrixXd res(out.size(), 2);
    for (size_t i = 0; i < out.size(); ++i) res.row(i) = out[i];
    return res;
}

bool pt_in_ring_2d(const Eigen::Vector2d& pt, const Eigen::MatrixXd& ring) {
    bool inside = false;
    const int n = ring.rows();
    for (int i = 0, j = n - 1; i < n; j = i++) {
        double xi = ring(i, 0), yi = ring(i, 1);
        double xj = ring(j, 0), yj = ring(j, 1);
        bool intersect = ((yi > pt.y()) != (yj > pt.y())) &&
                         (pt.x() < (xj - xi) * (pt.y() - yi) / (yj - yi + 1e-30) + xi);
        if (intersect) inside = !inside;
    }
    return inside;
}

double sq_dist_pt_seg_2d(const Eigen::Vector2d& p, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    Eigen::Vector2d ab = b - a;
    double l2 = ab.squaredNorm();
    if (l2 < 1e-20) return (p - a).squaredNorm();
    double t = std::clamp((p - a).dot(ab) / l2, 0.0, 1.0);
    return (p - (a + t * ab)).squaredNorm();
}

// Lightweight UV domain clipper & point-in-domain accelerator using CGAL CDT
class DomainUV2D {
public:
    struct Tri2 { Eigen::Vector2d a, b, c; };
    std::vector<Tri2> tris;
    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> bnd_segs;

    explicit DomainUV2D(const std::vector<PolyWithHoles2D>& polys) {
        using K = CGAL::Exact_predicates_inexact_constructions_kernel;
        using Vb = CGAL::Triangulation_vertex_base_with_info_2<int, K>;
        using Fb = CGAL::Constrained_triangulation_face_base_2<K>;
        using Tds = CGAL::Triangulation_data_structure_2<Vb, Fb>;
        using CDT = CGAL::Constrained_Delaunay_triangulation_2<K, Tds, CGAL::Exact_predicates_tag>;
        using Point2 = CDT::Point;

        for (const auto& poly : polys) {
            if (poly.first.rows() < 3) continue;
            Eigen::MatrixXd outer = poly.first;
            if (outer.rows() > 1 && (outer.row(0) - outer.row(outer.rows() - 1)).norm() < 1e-9)
                outer = outer.topRows(outer.rows() - 1).eval();
            if (outer.rows() < 3) continue;
            if (signed_area_mat_2d(outer) < 0.0) outer = outer.colwise().reverse().eval();

            std::vector<Eigen::MatrixXd> holes;
            for (const auto& hr_in : poly.second) {
                Eigen::MatrixXd hr = hr_in;
                if (hr.rows() > 1 && (hr.row(0) - hr.row(hr.rows() - 1)).norm() < 1e-9)
                    hr = hr.topRows(hr.rows() - 1).eval();
                if (hr.rows() >= 3) {
                    if (signed_area_mat_2d(hr) > 0.0) hr = hr.colwise().reverse().eval();
                    holes.push_back(hr);
                }
            }

            CDT cdt;
            auto add_ring = [&](const Eigen::MatrixXd& r) {
                int m = r.rows();
                std::vector<CDT::Vertex_handle> vhs(m);
                for (int i = 0; i < m; ++i) vhs[i] = cdt.insert(Point2(r(i, 0), r(i, 1)));
                for (int i = 0; i < m; ++i) {
                    int j = (i + 1) % m;
                    if (vhs[i] != vhs[j]) cdt.insert_constraint(vhs[i], vhs[j]);
                    bnd_segs.emplace_back(r.row(i).transpose(), r.row(j).transpose());
                }
            };
            add_ring(outer);
            for (const auto& hr : holes) add_ring(hr);

            for (auto fit = cdt.finite_faces_begin(); fit != cdt.finite_faces_end(); ++fit) {
                Eigen::Vector2d p0(fit->vertex(0)->point().x(), fit->vertex(0)->point().y());
                Eigen::Vector2d p1(fit->vertex(1)->point().x(), fit->vertex(1)->point().y());
                Eigen::Vector2d p2(fit->vertex(2)->point().x(), fit->vertex(2)->point().y());
                double a2 = (p1.x() - p0.x()) * (p2.y() - p0.y()) - (p1.y() - p0.y()) * (p2.x() - p0.x());
                if (std::abs(a2) <= 1e-14) continue;
                Eigen::Vector2d cen = (p0 + p1 + p2) / 3.0;
                if (!pt_in_ring_2d(cen, outer)) continue;
                bool in_h = false;
                for (const auto& hr : holes) if (pt_in_ring_2d(cen, hr)) { in_h = true; break; }
                if (in_h) continue;
                if (a2 < 0.0) std::swap(p1, p2);
                tris.push_back({p0, p1, p2});
            }
        }
    }

    bool contains(const Eigen::Vector2d& p) const {
        for (const auto& t : tris) {
            Eigen::Vector2d e0 = t.b - t.a, e1 = t.c - t.b, e2 = t.a - t.c;
            if ((e0.x() * (p.y() - t.a.y()) - e0.y() * (p.x() - t.a.x())) >= -1e-10 &&
                (e1.x() * (p.y() - t.b.y()) - e1.y() * (p.x() - t.b.x())) >= -1e-10 &&
                (e2.x() * (p.y() - t.c.y()) - e2.y() * (p.x() - t.c.x())) >= -1e-10) {
                return true;
            }
        }
        return false;
    }

    static std::vector<Eigen::Vector2d> sutherland_hodgman_tri(
        const std::array<Eigen::Vector2d, 4>& quad,
        const Tri2& tri
    ) {
        std::vector<Eigen::Vector2d> poly(quad.begin(), quad.end());
        const Eigen::Vector2d tv[3] = {tri.a, tri.b, tri.c};
        for (int e = 0; e < 3; ++e) {
            if (poly.empty()) break;
            Eigen::Vector2d A = tv[e], B = tv[(e + 1) % 3];
            Eigen::Vector2d edge = B - A;
            Eigen::Vector2d n_in(-edge.y(), edge.x());
            std::vector<Eigen::Vector2d> nxt;
            size_t m = poly.size();
            for (size_t i = 0; i < m; ++i) {
                const auto& P = poly[i];
                const auto& Q = poly[(i + 1) % m];
                double dP = n_in.dot(P - A);
                double dQ = n_in.dot(Q - A);
                bool inP = dP >= -1e-12;
                bool inQ = dQ >= -1e-12;
                if (inP) nxt.push_back(P);
                if (inP != inQ) {
                    double t = std::clamp(dP / (dP - dQ), 0.0, 1.0);
                    nxt.push_back(P + t * (Q - P));
                }
            }
            poly = std::move(nxt);
        }
        return poly;
    }

    bool quad_strictly_inside(const std::array<Eigen::Vector2d, 4>& q) const {
        for (int i = 0; i < 4; ++i) if (!contains(q[i])) return false;
        Eigen::Vector2d cen = 0.25 * (q[0] + q[1] + q[2] + q[3]);
        if (!contains(cen)) return false;

        auto seg_inter = [](const Eigen::Vector2d& a, const Eigen::Vector2d& b,
                            const Eigen::Vector2d& c, const Eigen::Vector2d& d) {
            auto cr = [](const Eigen::Vector2d& u, const Eigen::Vector2d& v) { return u.x() * v.y() - u.y() * v.x(); };
            double d1 = cr(b - a, c - a), d2 = cr(b - a, d - a);
            double d3 = cr(d - c, a - c), d4 = cr(d - c, b - c);
            return ((d1 > 1e-10 && d2 < -1e-10) || (d1 < -1e-10 && d2 > 1e-10)) &&
                   ((d3 > 1e-10 && d4 < -1e-10) || (d3 < -1e-10 && d4 > 1e-10));
        };

        for (const auto& s : bnd_segs) {
            for (int e = 0; e < 4; ++e) {
                if (seg_inter(q[e], q[(e + 1) % 4], s.first, s.second)) return false;
            }
        }
        return true;
    }

    struct ClippedUV {
        std::vector<Eigen::Vector2d> outer_uv;
        std::vector<std::vector<Eigen::Vector2d>> convex_uv;
    };

    std::vector<ClippedUV> clip_quad(const std::array<Eigen::Vector2d, 4>& q) const {
        std::map<std::pair<int64_t, int64_t>, int> snap;
        std::vector<Eigen::Vector2d> pool;
        auto vid = [&](const Eigen::Vector2d& p) {
            std::pair<int64_t, int64_t> k{
                static_cast<int64_t>(std::llround(p.x() * 1e7)),
                static_cast<int64_t>(std::llround(p.y() * 1e7))
            };
            auto it = snap.find(k);
            if (it != snap.end()) return it->second;
            int id = static_cast<int>(pool.size());
            snap[k] = id;
            pool.push_back(p);
            return id;
        };

        std::vector<std::vector<int>> p_vids;
        std::vector<std::vector<Eigen::Vector2d>> p_uv;
        for (const auto& t : tris) {
            auto cp = sutherland_hodgman_tri(q, t);
            if (cp.size() < 3 || signed_area_ring_2d(cp) < 1e-10) continue;
            std::vector<int> ids;
            for (const auto& pt : cp) {
                int id = vid(pt);
                if (ids.empty() || ids.back() != id) ids.push_back(id);
            }
            if (ids.size() > 1 && ids.front() == ids.back()) ids.pop_back();
            if (ids.size() < 3) continue;
            std::vector<Eigen::Vector2d> c_uv;
            for (int id : ids) c_uv.push_back(pool[id]);
            if (signed_area_ring_2d(c_uv) < 1e-10) continue;
            p_vids.push_back(std::move(ids));
            p_uv.push_back(std::move(c_uv));
        }

        const int nP = static_cast<int>(p_vids.size());
        if (nP == 0) return {};
        std::vector<int> par(nP);
        std::iota(par.begin(), par.end(), 0);
        auto find_p = [&](auto& self, int x) -> int { return par[x] == x ? x : (par[x] = self(self, par[x])); };
        std::map<std::pair<int, int>, int> owner;
        std::set<std::pair<int, int>> canc;
        for (int pi = 0; pi < nP; ++pi) {
            const auto& pv = p_vids[pi];
            for (size_t k = 0; k < pv.size(); ++k) {
                int u = pv[k], v = pv[(k + 1) % pv.size()];
                auto rev = owner.find({v, u});
                if (rev != owner.end()) {
                    par[find_p(find_p, pi)] = find_p(find_p, rev->second);
                    canc.insert({u, v});
                    canc.insert({v, u});
                } else {
                    owner[{u, v}] = pi;
                }
            }
        }

        std::map<int, std::vector<int>> grps;
        for (int pi = 0; pi < nP; ++pi) grps[find_p(find_p, pi)].push_back(pi);

        std::vector<ClippedUV> res;
        for (const auto& kv : grps) {
            std::unordered_map<int, std::vector<int>> outs;
            for (int pi : kv.second) {
                const auto& pv = p_vids[pi];
                for (size_t k = 0; k < pv.size(); ++k) {
                    int u = pv[k], v = pv[(k + 1) % pv.size()];
                    if (!canc.count({u, v})) outs[u].push_back(v);
                }
            }
            std::set<std::pair<int, int>> used;
            std::vector<Eigen::Vector2d> best_loop;
            double best_a = 0.0;
            for (const auto& oe : outs) {
                for (int sv : oe.second) {
                    if (used.count({oe.first, sv})) continue;
                    std::vector<int> lids{oe.first};
                    used.insert({oe.first, sv});
                    int prev = oe.first, cur = sv;
                    for (int st = 0; st < 512; ++st) {
                        if (cur == oe.first) break;
                        lids.push_back(cur);
                        auto it = outs.find(cur);
                        if (it == outs.end() || it->second.empty()) break;
                        int nxt = -1;
                        if (it->second.size() == 1) nxt = it->second[0];
                        else {
                            Eigen::Vector2d din = (pool[cur] - pool[prev]).normalized();
                            double ba = 1e30;
                            for (int cd : it->second) {
                                if (used.count({cur, cd})) continue;
                                Eigen::Vector2d dout = (pool[cd] - pool[cur]).normalized();
                                double ang = std::atan2(din.x() * dout.y() - din.y() * dout.x(), din.dot(dout));
                                if (ang < ba) { ba = ang; nxt = cd; }
                            }
                        }
                        if (nxt < 0 || used.count({cur, nxt})) break;
                        used.insert({cur, nxt});
                        prev = cur; cur = nxt;
                    }
                    if (lids.size() >= 3) {
                        std::vector<Eigen::Vector2d> lp;
                        for (int id : lids) lp.push_back(pool[id]);
                        double a = signed_area_ring_2d(lp);
                        if (a > best_a) { best_a = a; best_loop = std::move(lp); }
                    }
                }
            }
            if (best_loop.size() >= 3 && best_a > 1e-10) {
                ClippedUV item;
                item.outer_uv = std::move(best_loop);
                for (int pi : kv.second) item.convex_uv.push_back(p_uv[pi]);
                res.push_back(std::move(item));
            }
        }
        return res;
    }
};

// Clip a 3D convex polyhedron against halfspace normal.dot(x) >= offset
bool clip_poly3d_halfspace(
    Eigen::MatrixXd& verts,
    std::vector<std::vector<int>>& faces,
    const Eigen::Vector3d& normal,
    double offset,
    bool& did_cut
) {
    const int nV = verts.rows();
    if (nV < 4 || faces.size() < 4) return false;
    Eigen::VectorXd vals = (verts * normal).array() - offset;
    if (vals.minCoeff() >= -1e-9) { did_cut = false; return true; }
    if (vals.maxCoeff() <= 1e-9) { did_cut = true; return false; }
    did_cut = true;

    std::vector<Eigen::Vector3d> nv(nV);
    for (int i = 0; i < nV; ++i) nv[i] = verts.row(i).transpose();
    std::map<std::pair<int, int>, int> ecut;
    auto cut_v = [&](int u, int v) {
        auto key = (u < v) ? std::make_pair(u, v) : std::make_pair(v, u);
        auto it = ecut.find(key);
        if (it != ecut.end()) return it->second;
        double t = std::clamp(vals[u] / (vals[u] - vals[v]), 0.0, 1.0);
        int id = static_cast<int>(nv.size());
        nv.push_back(nv[u] + t * (nv[v] - nv[u]));
        ecut[key] = id;
        return id;
    };

    std::vector<std::vector<int>> nfaces;
    std::vector<std::pair<int, int>> csegs;
    for (const auto& f : faces) {
        std::vector<int> cl;
        int ent = -1, ext = -1;
        size_t n = f.size();
        for (size_t i = 0; i < n; ++i) {
            int u = f[i], v = f[(i + 1) % n];
            bool iu = vals[u] >= -1e-12, iv = vals[v] >= -1e-12;
            if (iu) cl.push_back(u);
            if (iu != iv) {
                int w = cut_v(u, v);
                cl.push_back(w);
                if (iu && !iv) ext = w;
                else ent = w;
            }
        }
        std::vector<int> clean;
        for (int id : cl) if (clean.empty() || clean.back() != id) clean.push_back(id);
        if (clean.size() > 1 && clean.front() == clean.back()) clean.pop_back();
        if (clean.size() >= 3) nfaces.push_back(std::move(clean));
        if (ent >= 0 && ext >= 0 && ent != ext) csegs.emplace_back(ext, ent);
    }

    if (!csegs.empty()) {
        std::unordered_map<int, int> nxt;
        for (const auto& s : csegs) nxt[s.first] = s.second;
        std::vector<int> cap;
        int st = csegs[0].first, cur = st;
        for (size_t k = 0; k <= csegs.size() + 2; ++k) {
            cap.push_back(cur);
            auto it = nxt.find(cur);
            if (it == nxt.end() || it->second == st) break;
            cur = it->second;
        }
        if (cap.size() >= 3) {
            Eigen::Vector3d fn = Eigen::Vector3d::Zero();
            for (size_t i = 1; i + 1 < cap.size(); ++i)
                fn += (nv[cap[i]] - nv[cap[0]]).cross(nv[cap[i + 1]] - nv[cap[0]]);
            if (fn.dot(-normal) < 0.0) std::reverse(cap.begin(), cap.end());
            nfaces.push_back(std::move(cap));
        }
    }
    if (nfaces.size() < 4) return false;

    std::vector<int> remap(nv.size(), -1);
    std::vector<Eigen::Vector3d> compact;
    for (auto& f : nfaces) {
        for (int& vi : f) {
            if (remap[vi] < 0) {
                remap[vi] = static_cast<int>(compact.size());
                compact.push_back(nv[vi]);
            }
            vi = remap[vi];
        }
    }
    if (compact.size() < 4) return false;
    verts.resize(compact.size(), 3);
    for (size_t i = 0; i < compact.size(); ++i) verts.row(i) = compact[i].transpose();
    faces = std::move(nfaces);
    return true;
}

double polyhedron_volume(const Eigen::MatrixXd& verts, const std::vector<std::vector<int>>& faces) {
    if (verts.rows() < 4 || faces.size() < 4) return 0.0;
    Eigen::Vector3d p0 = verts.row(0).transpose();
    double v6 = 0.0;
    for (const auto& f : faces) {
        if (f.size() < 3) continue;
        Eigen::Vector3d a = verts.row(f[0]).transpose() - p0;
        for (size_t i = 1; i + 1 < f.size(); ++i) {
            Eigen::Vector3d b = verts.row(f[i]).transpose() - p0;
            Eigen::Vector3d c = verts.row(f[i + 1]).transpose() - p0;
            v6 += a.dot(b.cross(c));
        }
    }
    return std::abs(v6) / 6.0;
}

void update_tile_bounds(TileCpp& t) {
    t.center = t.verts.colwise().mean().transpose();
    double r2 = 0.0;
    for (int i = 0; i < t.verts.rows(); ++i)
        r2 = std::max(r2, (t.verts.row(i).transpose() - t.center).squaredNorm());
    t.radius = std::sqrt(r2);
}

bool bevel_trim_against_tile(TileCpp& t, const TileCpp& obs, double gap, double full_vol) {
    Eigen::Vector3d d_dir = t.center - obs.center;
    if (d_dir.norm() < 1e-9) return false;
    Eigen::Vector3d n_sep = (d_dir - d_dir.dot(t.ez) * t.ez);
    if (n_sep.norm() < 1e-6) n_sep = d_dir.normalized();
    else n_sep.normalize();

    double obs_sup = (obs.verts * n_sep).maxCoeff();
    double cut_off = obs_sup + gap + 0.0004;

    Eigen::MatrixXd nv = t.verts;
    auto nf = t.faces;
    bool did = false;
    if (!clip_poly3d_halfspace(nv, nf, n_sep, cut_off, did)) return false;
    if (polyhedron_volume(nv, nf) < 0.008 * full_vol) return false;

    std::vector<Eigen::MatrixXd> nparts;
    if (t.parts.size() <= 1) {
        nparts.push_back(nv);
    } else {
        for (const auto& pv : t.parts) {
            Eigen::VectorXd vals = (pv * n_sep).array() - cut_off;
            if (vals.maxCoeff() <= 1e-9) continue;
            if (vals.minCoeff() >= -1e-9) {
                nparts.push_back(pv);
            } else {
                std::vector<Eigen::Vector3d> pts;
                for (int i = 0; i < pv.rows(); ++i) {
                    if (vals[i] >= -1e-10) pts.push_back(pv.row(i).transpose());
                    for (int j = i + 1; j < pv.rows(); ++j) {
                        if ((vals[i] >= 0.0) != (vals[j] >= 0.0)) {
                            double s = std::clamp(vals[i] / (vals[i] - vals[j]), 0.0, 1.0);
                            pts.push_back((pv.row(i) + s * (pv.row(j) - pv.row(i))).transpose());
                        }
                    }
                }
                if (pts.size() >= 4) {
                    Eigen::MatrixXd pm(pts.size(), 3);
                    for (size_t k = 0; k < pts.size(); ++k) pm.row(k) = pts[k].transpose();
                    nparts.push_back(std::move(pm));
                }
            }
        }
        if (nparts.empty()) nparts.push_back(nv);
    }

    t.verts = std::move(nv);
    t.faces = std::move(nf);
    t.parts = std::move(nparts);
    t.is_cut = true;
    t.outline_cut = true;
    update_tile_bounds(t);
    return tile_distance_3d(t, obs) >= gap - 0.0006;
}

// Extract contours on (V_mesh, UV_mesh, F_mesh) returning both 3D points and UV coordinates
struct NurbsContourBranch {
    Eigen::MatrixXd P3;     // (m, 3)
    Eigen::MatrixXd UV;     // (m, 2)
    bool is_closed = false;
};

std::vector<NurbsContourBranch> extract_nurbs_contours(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXd& UV,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXd& phi,
    double level,
    const Eigen::MatrixXd& G_face,
    const Eigen::MatrixXd& N_face
) {
    const int nF = F.rows();
    const double eps = 1e-9;

    struct Pt5 { Eigen::Vector3d p3; Eigen::Vector2d uv; };
    std::map<std::pair<int64_t, int64_t>, int> snap_map;
    std::vector<Pt5> nodes;

    auto get_node = [&](const Eigen::Vector3d& p3, const Eigen::Vector2d& uv) {
        std::pair<int64_t, int64_t> key{
            static_cast<int64_t>(std::llround(uv.x() * 1e6)),
            static_cast<int64_t>(std::llround(uv.y() * 1e6))
        };
        auto it = snap_map.find(key);
        if (it != snap_map.end()) return it->second;
        int id = static_cast<int>(nodes.size());
        snap_map[key] = id;
        nodes.push_back({p3, uv});
        return id;
    };

    struct Seg { int a, b; Eigen::Vector3d dir_ref; };
    std::vector<Seg> segs;

    for (int f = 0; f < nF; ++f) {
        int vs[3] = {F(f, 0), F(f, 1), F(f, 2)};
        double vals[3] = {phi[vs[0]] - level, phi[vs[1]] - level, phi[vs[2]] - level};
        for (int k = 0; k < 3; ++k) if (std::abs(vals[k]) < eps) vals[k] = eps;
        if ((vals[0] > 0 && vals[1] > 0 && vals[2] > 0) ||
            (vals[0] < 0 && vals[1] < 0 && vals[2] < 0)) continue;

        int ids[2];
        int cnt = 0;
        for (int e = 0; e < 3 && cnt < 2; ++e) {
            int i0 = e, i1 = (e + 1) % 3;
            if ((vals[i0] > 0) != (vals[i1] > 0)) {
                double t = vals[i0] / (vals[i0] - vals[i1]);
                Eigen::Vector3d p3 = ((1.0 - t) * V.row(vs[i0]) + t * V.row(vs[i1])).transpose();
                Eigen::Vector2d uv = ((1.0 - t) * UV.row(vs[i0]) + t * UV.row(vs[i1])).transpose();
                ids[cnt++] = get_node(p3, uv);
            }
        }
        if (cnt == 2 && ids[0] != ids[1]) {
            Eigen::Vector3d gf = G_face.row(f).transpose();
            Eigen::Vector3d nf = N_face.row(f).transpose();
            Eigen::Vector3d dref = gf.cross(nf); // ex x ey = ez -> ey = +G (uphill!)
            if ((nodes[ids[1]].p3 - nodes[ids[0]].p3).dot(dref) < 0.0) std::swap(ids[0], ids[1]);
            segs.push_back({ids[0], ids[1], dref});
        }
    }

    if (segs.empty()) return {};

    std::unordered_map<int, std::vector<int>> adj;
    std::unordered_map<int, int> in_deg, out_deg;
    for (size_t si = 0; si < segs.size(); ++si) {
        adj[segs[si].a].push_back(static_cast<int>(si));
        out_deg[segs[si].a]++;
        in_deg[segs[si].b]++;
    }

    std::vector<bool> used(segs.size(), false);
    std::vector<NurbsContourBranch> branches;

    auto trace_from = [&](int start_v) {
        while (true) {
            auto it = adj.find(start_v);
            if (it == adj.end()) break;
            int first_s = -1;
            for (int si : it->second) if (!used[si]) { first_s = si; break; }
            if (first_s < 0) break;

            std::vector<int> chain{segs[first_s].a, segs[first_s].b};
            used[first_s] = true;
            int cur = segs[first_s].b;
            for (int step = 0; step < 4096; ++step) {
                auto jt = adj.find(cur);
                if (jt == adj.end()) break;
                int nxt_s = -1;
                for (int si : jt->second) if (!used[si]) { nxt_s = si; break; }
                if (nxt_s < 0) break;
                used[nxt_s] = true;
                cur = segs[nxt_s].b;
                chain.push_back(cur);
                if (cur == chain.front()) break;
            }
            if (chain.size() >= 3) {
                bool closed = (chain.front() == chain.back()) ||
                              ((nodes[chain.front()].p3 - nodes[chain.back()].p3).norm() < 0.025);
                int m = static_cast<int>(chain.size());
                NurbsContourBranch br;
                br.P3.resize(m, 3);
                br.UV.resize(m, 2);
                for (int k = 0; k < m; ++k) {
                    br.P3.row(k) = nodes[chain[k]].p3.transpose();
                    br.UV.row(k) = nodes[chain[k]].uv.transpose();
                }
                br.is_closed = closed;
                branches.push_back(std::move(br));
            }
        }
    };

    // First trace open chains from true start vertices (in_deg == 0), then closed loops
    for (const auto& kv : out_deg) {
        if (in_deg[kv.first] == 0) trace_from(kv.first);
    }
    for (const auto& s : segs) {
        trace_from(s.a);
    }
    return branches;
}

Eigen::VectorXd smooth_1d_vec(const Eigen::VectorXd& x, double sigma, bool periodic) {
    const int n = x.size();
    if (n <= 2 || sigma <= 0.0) return x;
    int rad = std::max(1, static_cast<int>(std::ceil(3.0 * sigma)));
    Eigen::VectorXd k(2 * rad + 1);
    for (int i = -rad; i <= rad; ++i) k[i + rad] = std::exp(-0.5 * (i * i) / (sigma * sigma));
    k /= k.sum();

    Eigen::VectorXd out(n);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int j = -rad; j <= rad; ++j) {
            int idx = periodic ? ((i + j) % n + n) % n : std::clamp(i + j, 0, n - 1);
            acc += k[j + rad] * x[idx];
        }
        out[i] = acc;
    }
    return out;
}

} // namespace

// ============================================================================
// NurbsSurface3DCpp Implementation
// ============================================================================
NurbsSurface3DCpp::NurbsSurface3DCpp(
    int p_, int q_,
    const Eigen::VectorXd& ku_, const Eigen::VectorXd& kv_,
    const Eigen::MatrixXd& Px_, const Eigen::MatrixXd& Py_,
    const Eigen::MatrixXd& Pz_, const Eigen::MatrixXd& W_
) : p(p_), q(q_), ku(ku_), kv(kv_), Px(Px_), Py(Py_), Pz(Pz_), W(W_) {}

void NurbsSurface3DCpp::eval_jet_single(
    double u, double v,
    Eigen::Vector3d& S,
    Eigen::Vector3d& Su,
    Eigen::Vector3d& Sv,
    Eigen::Vector3d& N
) const {
    const double u_lo = ku[p];
    const double u_hi = ku[ku.size() - p - 1];
    const double v_lo = kv[q];
    const double v_hi = kv[kv.size() - q - 1];
    const double u_c = std::clamp(u, u_lo, u_hi);
    const double v_c = std::clamp(v, v_lo, v_hi);

    int su = 0, sv = 0;
    double Nu0[8] = {}, Nu1[8] = {};
    double Nv0[8] = {}, Nv1[8] = {};
    ders_basis_1st(ku, p, u_c, su, Nu0, Nu1);
    ders_basis_1st(kv, q, v_c, sv, Nv0, Nv1);

    Eigen::Vector3d A = Eigen::Vector3d::Zero();
    Eigen::Vector3d Au = Eigen::Vector3d::Zero();
    Eigen::Vector3d Av = Eigen::Vector3d::Zero();
    double w = 0.0, wu = 0.0, wv = 0.0;

    for (int a = 0; a <= p; ++a) {
        int iu = su - p + a;
        for (int b = 0; b <= q; ++b) {
            int iv = sv - q + b;
            double wij = W(iu, iv);
            Eigen::Vector3d Pij(Px(iu, iv), Py(iu, iv), Pz(iu, iv));
            double b00 = Nu0[a] * Nv0[b] * wij;
            double b10 = Nu1[a] * Nv0[b] * wij;
            double b01 = Nu0[a] * Nv1[b] * wij;
            A += b00 * Pij;
            Au += b10 * Pij;
            Av += b01 * Pij;
            w += b00;
            wu += b10;
            wv += b01;
        }
    }

    const double inv_w = 1.0 / std::max(w, 1e-15);
    S = A * inv_w;
    Su = (Au - wu * S) * inv_w;
    Sv = (Av - wv * S) * inv_w;

    // C1 linear tangent-plane extrapolation beyond clamped NURBS knot boundaries so
    // extended boundary stripes and extremity courses never collapse onto the edge!
    const double du_ext = u - u_c;
    const double dv_ext = v - v_c;
    if (std::abs(du_ext) > 1e-12 || std::abs(dv_ext) > 1e-12) {
        S += du_ext * Su + dv_ext * Sv;
    }

    Eigen::Vector3d cr = Su.cross(Sv);
    double cn = cr.norm();
    if (cn > 1e-10) {
        N = cr / cn;
    } else {
        // Fallback near polar singularity
        double du = 1e-4 * (ku[ku.size() - 1] - ku[0]);
        double dv = 1e-4 * (kv[kv.size() - 1] - kv[0]);
        double u_nud = std::clamp(u_c + ((u_c < 0.5 * (u_lo + u_hi)) ? du : -du), u_lo + 1e-6, u_hi - 1e-6);
        double v_nud = std::clamp(v_c + ((v_c < 0.5 * (v_lo + v_hi)) ? dv : -dv), v_lo + 1e-6, v_hi - 1e-6);
        Eigen::Vector3d Sn, Sun, Svn, Nn;
        eval_jet_single(u_nud, v_nud, Sn, Sun, Svn, Nn);
        N = Nn;
    }
}

void NurbsSurface3DCpp::offset_single(double u, double v, double h, Eigen::Vector3d& pt, Eigen::Vector3d& nrm) const {
    Eigen::Vector3d S, Su, Sv;
    eval_jet_single(u, v, S, Su, Sv, nrm);
    pt = S + h * nrm;
}

Eigen::MatrixXd NurbsSurface3DCpp::eval_points(const Eigen::MatrixXd& uv) const {
    Eigen::MatrixXd out(uv.rows(), 3);
    for (int i = 0; i < uv.rows(); ++i) {
        Eigen::Vector3d S, Su, Sv, N;
        eval_jet_single(uv(i, 0), uv(i, 1), S, Su, Sv, N);
        out.row(i) = S.transpose();
    }
    return out;
}

Eigen::MatrixXd NurbsSurface3DCpp::eval_normals(const Eigen::MatrixXd& uv) const {
    Eigen::MatrixXd out(uv.rows(), 3);
    for (int i = 0; i < uv.rows(); ++i) {
        Eigen::Vector3d S, Su, Sv, N;
        eval_jet_single(uv(i, 0), uv(i, 1), S, Su, Sv, N);
        out.row(i) = N.transpose();
    }
    return out;
}

Eigen::MatrixXd NurbsSurface3DCpp::eval_offset_points(const Eigen::MatrixXd& uv, double h) const {
    Eigen::MatrixXd out(uv.rows(), 3);
    for (int i = 0; i < uv.rows(); ++i) {
        Eigen::Vector3d pt, nrm;
        offset_single(uv(i, 0), uv(i, 1), h, pt, nrm);
        out.row(i) = pt.transpose();
    }
    return out;
}

Eigen::MatrixXd NurbsSurface3DCpp::eval_offset_normals(const Eigen::MatrixXd& uv, double h) const {
    (void)h;
    return eval_normals(uv);
}

NurbsMeshData mesh_nurbs_uv_cgal(
    const NurbsSurface3DCpp& surf,
    const Eigen::MatrixXd& outer_uv_in,
    const std::vector<Eigen::MatrixXd>& holes_uv_in,
    double offset,
    double h_uv,
    double h_edge_uv
) {
    using K = CGAL::Exact_predicates_inexact_constructions_kernel;
    using Vb = CGAL::Triangulation_vertex_base_with_info_2<int, K>;
    using Fb = CGAL::Constrained_triangulation_face_base_2<K>;
    using Tds = CGAL::Triangulation_data_structure_2<Vb, Fb>;
    using CDT = CGAL::Constrained_Delaunay_triangulation_2<K, Tds, CGAL::Exact_predicates_tag>;
    using Point2 = CDT::Point;

    Eigen::MatrixXd outer = resample_uv_ring(outer_uv_in, h_edge_uv);
    if (signed_area_mat_2d(outer) < 0.0) outer = outer.colwise().reverse().eval();

    std::vector<Eigen::MatrixXd> holes;
    for (const auto& hr_in : holes_uv_in) {
        Eigen::MatrixXd hr = resample_uv_ring(hr_in, h_edge_uv);
        if (hr.rows() >= 3) {
            if (signed_area_mat_2d(hr) > 0.0) hr = hr.colwise().reverse().eval();
            holes.push_back(hr);
        }
    }

    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> bsegs;
    auto add_segs = [&](const Eigen::MatrixXd& r) {
        int m = r.rows();
        for (int i = 0; i < m; ++i)
            bsegs.emplace_back(r.row(i).transpose(), r.row((i + 1) % m).transpose());
    };
    add_segs(outer);
    for (const auto& hr : holes) add_segs(hr);

    const double u0 = outer.col(0).minCoeff(), u1 = outer.col(0).maxCoeff();
    const double v0 = outer.col(1).minCoeff(), v1 = outer.col(1).maxCoeff();
    const double dv = h_uv * std::sqrt(3.0) * 0.5;
    const double min_sq = std::pow(0.55 * std::min(h_uv, h_edge_uv), 2);

    std::vector<Eigen::Vector2d> ipts;
    int r_idx = 0;
    for (double v = v0 + 0.5 * dv; v < v1; v += dv, ++r_idx) {
        double ush = (r_idx % 2 == 1) ? (0.5 * h_uv) : 0.0;
        for (double u = u0 + 0.5 * h_uv + ush; u < u1; u += h_uv) {
            Eigen::Vector2d p(u, v);
            if (!pt_in_ring_2d(p, outer)) continue;
            bool inh = false;
            for (const auto& hr : holes) if (pt_in_ring_2d(p, hr)) { inh = true; break; }
            if (inh) continue;
            bool close = false;
            for (const auto& s : bsegs) if (sq_dist_pt_seg_2d(p, s.first, s.second) < min_sq) { close = true; break; }
            if (!close) ipts.push_back(p);
        }
    }

    CDT cdt;
    auto ins_ring = [&](const Eigen::MatrixXd& r) {
        int m = r.rows();
        std::vector<CDT::Vertex_handle> vhs(m);
        for (int i = 0; i < m; ++i) vhs[i] = cdt.insert(Point2(r(i, 0), r(i, 1)));
        for (int i = 0; i < m; ++i) {
            int j = (i + 1) % m;
            if (vhs[i] != vhs[j]) cdt.insert_constraint(vhs[i], vhs[j]);
        }
        return vhs;
    };
    auto outer_vhs = ins_ring(outer);
    std::vector<std::vector<CDT::Vertex_handle>> hole_vhs;
    for (const auto& hr : holes) hole_vhs.push_back(ins_ring(hr));
    for (const auto& p : ipts) cdt.insert(Point2(p.x(), p.y()));

    int vc = 0;
    std::vector<Eigen::Vector2d> uv_all;
    for (auto vit = cdt.finite_vertices_begin(); vit != cdt.finite_vertices_end(); ++vit) {
        vit->info() = vc++;
        uv_all.emplace_back(vit->point().x(), vit->point().y());
    }

    std::vector<Eigen::Vector3i> f_valid;
    std::vector<bool> in_vf(vc, false);
    for (auto fit = cdt.finite_faces_begin(); fit != cdt.finite_faces_end(); ++fit) {
        int i0 = fit->vertex(0)->info(), i1 = fit->vertex(1)->info(), i2 = fit->vertex(2)->info();
        Eigen::Vector2d p0 = uv_all[i0], p1 = uv_all[i1], p2 = uv_all[i2];
        double a2 = (p1.x() - p0.x()) * (p2.y() - p0.y()) - (p1.y() - p0.y()) * (p2.x() - p0.x());
        if (std::abs(a2) <= 1e-14) continue;
        Eigen::Vector2d cen = (p0 + p1 + p2) / 3.0;
        if (!pt_in_ring_2d(cen, outer)) continue;
        bool inh = false;
        for (const auto& hr : holes) if (pt_in_ring_2d(cen, hr)) { inh = true; break; }
        if (inh) continue;
        if (a2 < 0.0) std::swap(i1, i2);
        f_valid.emplace_back(i0, i1, i2);
        in_vf[i0] = in_vf[i1] = in_vf[i2] = true;
    }

    std::vector<int> used(vc, -1);
    int ucnt = 0;
    std::vector<Eigen::Vector2d> final_uv;
    auto reg = [&](const std::vector<CDT::Vertex_handle>& vhs) {
        for (const auto& vh : vhs) {
            int vi = vh->info();
            if (in_vf[vi] && used[vi] == -1) { used[vi] = ucnt++; final_uv.push_back(uv_all[vi]); }
        }
    };
    reg(outer_vhs);
    for (const auto& hv : hole_vhs) reg(hv);
    for (const auto& tr : f_valid) {
        for (int k = 0; k < 3; ++k) {
            int vi = tr[k];
            if (used[vi] == -1) { used[vi] = ucnt++; final_uv.push_back(uv_all[vi]); }
        }
    }

    NurbsMeshData out;
    out.UV.resize(final_uv.size(), 2);
    for (size_t i = 0; i < final_uv.size(); ++i) out.UV.row(i) = final_uv[i].transpose();
    out.V = surf.eval_offset_points(out.UV, offset);
    out.F.resize(f_valid.size(), 3);
    for (size_t i = 0; i < f_valid.size(); ++i) {
        out.F(i, 0) = used[f_valid[i][0]];
        out.F(i, 1) = used[f_valid[i][1]];
        out.F(i, 2) = used[f_valid[i][2]];
    }
    out.outer_uv = outer;
    out.holes_uv = holes;
    return out;
}

// ============================================================================
// General 3D Rational NURBS Catalan / Guastavino Course Tiler
// ============================================================================
std::vector<TileCpp> tile_nurbs_courses_cpp(
    const NurbsSurface3DCpp& surf,
    double h_off,
    const Eigen::MatrixXd& V_mesh,
    const Eigen::MatrixXd& UV_mesh,
    const Eigen::MatrixXi& F_mesh,
    const SignedHeatFieldCpp& field,
    const std::vector<PolyWithHoles2D>& uv_domain_polys,
    const Eigen::MatrixXd& clip_planes_3d,
    double tile_L,
    double tile_W,
    double tile_T,
    double joint_nom,
    double joint_min,
    double course_phase,
    bool cross_oriented,
    const std::vector<TileCpp>& hard_obstacles,
    const std::vector<TileCpp>& lower_tiles,
    double min_bed,
    int layer_id,
    const std::string& group_name
) {
    DomainUV2D dom_uv(uv_domain_polys);
    if (dom_uv.tris.empty()) return {};

    // Tile dimensions relative to contour tangent (L_along along contour, W_band across course band)
    const double L_along = cross_oriented ? tile_W : tile_L;
    const double W_band  = cross_oriented ? tile_L : tile_W;
    const double full_vol = tile_L * tile_W * tile_T;

    // Build spatial hash for hard_obstacles and lower_tiles via simple radius cell grid
    const double cell_sz = std::max(0.22, 1.4 * std::hypot(tile_L, tile_W));
    auto pack3 = [](int x, int y, int z) -> int64_t {
        return (static_cast<int64_t>(x & 0x1FFFFF) << 42) |
               (static_cast<int64_t>(y & 0x1FFFFF) << 21) |
               static_cast<int64_t>(z & 0x1FFFFF);
    };
    struct Hash3D {
        const std::vector<TileCpp>* list = nullptr;
        double cs = 0.25;
        std::unordered_map<int64_t, std::vector<int>> buckets;
        Hash3D(const std::vector<TileCpp>* l, double c) : list(l), cs(c) {
            if (!l) return;
            for (size_t i = 0; i < l->size(); ++i) insert(static_cast<int>(i), (*l)[i]);
        }
        void insert(int idx, const TileCpp& t) {
            auto p3 = [](int x, int y, int z) -> int64_t {
                return (static_cast<int64_t>(x & 0x1FFFFF) << 42) |
                       (static_cast<int64_t>(y & 0x1FFFFF) << 21) |
                       static_cast<int64_t>(z & 0x1FFFFF);
            };
            int x0 = static_cast<int>(std::floor((t.center.x() - t.radius) / cs));
            int x1 = static_cast<int>(std::floor((t.center.x() + t.radius) / cs));
            int y0 = static_cast<int>(std::floor((t.center.y() - t.radius) / cs));
            int y1 = static_cast<int>(std::floor((t.center.y() + t.radius) / cs));
            int z0 = static_cast<int>(std::floor((t.center.z() - t.radius) / cs));
            int z1 = static_cast<int>(std::floor((t.center.z() + t.radius) / cs));
            for (int ix = x0; ix <= x1; ++ix)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int iz = z0; iz <= z1; ++iz)
                        buckets[p3(ix, iy, iz)].push_back(idx);
        }
        void query(const Eigen::Vector3d& c, double r, std::vector<int>& out) const {
            out.clear();
            if (!list || list->empty()) return;
            auto p3 = [](int x, int y, int z) -> int64_t {
                return (static_cast<int64_t>(x & 0x1FFFFF) << 42) |
                       (static_cast<int64_t>(y & 0x1FFFFF) << 21) |
                       static_cast<int64_t>(z & 0x1FFFFF);
            };
            int x0 = static_cast<int>(std::floor((c.x() - r) / cs));
            int x1 = static_cast<int>(std::floor((c.x() + r) / cs));
            int y0 = static_cast<int>(std::floor((c.y() - r) / cs));
            int y1 = static_cast<int>(std::floor((c.y() + r) / cs));
            int z0 = static_cast<int>(std::floor((c.z() - r) / cs));
            int z1 = static_cast<int>(std::floor((c.z() + r) / cs));
            for (int ix = x0; ix <= x1; ++ix)
                for (int iy = y0; iy <= y1; ++iy)
                    for (int iz = z0; iz <= z1; ++iz) {
                        auto it = buckets.find(p3(ix, iy, iz));
                        if (it != buckets.end()) {
                            for (int id : it->second) {
                                const auto& item = (*list)[id];
                                if ((item.center - c).squaredNorm() <= std::pow(r + item.radius, 2))
                                    out.push_back(id);
                            }
                        }
                    }
            std::sort(out.begin(), out.end());
            out.erase(std::unique(out.begin(), out.end()), out.end());
        }
    };
    (void)pack3;

    Hash3D obs_hash(&hard_obstacles, cell_sz);
    Hash3D low_hash(&lower_tiles, cell_sz);

    auto make_nurbs_tile = [&](
        const Eigen::Vector2d& uv0,
        const Eigen::Vector3d& ex_along,
        double extra_lift,
        std::vector<TileCpp>& out_made
    ) {
        out_made.clear();
        Eigen::Vector3d S0, Su, Sv, ez;
        surf.eval_jet_single(uv0.x(), uv0.y(), S0, Su, Sv, ez);
        Eigen::Vector3d c3 = S0 + (h_off + extra_lift) * ez;

        Eigen::Vector3d t_al = (ex_along - ex_along.dot(ez) * ez);
        if (t_al.norm() < 1e-9) return;
        t_al.normalize();
        Eigen::Vector3d t_up = ez.cross(t_al).normalized();

        // Intrinsic tile axes (ex = long axis tile_L, ey = short axis tile_W)
        Eigen::Vector3d ex = cross_oriented ? t_up : t_al;
        Eigen::Vector3d ey = cross_oriented ? (-t_al) : t_up;

        // First-fundamental-form affine bijection between local tangent (x_loc, y_loc) and (du, dv)
        Eigen::Matrix<double, 3, 2> J;
        J.col(0) = Su;
        J.col(1) = Sv;
        Eigen::Matrix2d G2 = J.transpose() * J;
        G2(0, 0) += 1e-10;
        G2(1, 1) += 1e-10;
        Eigen::Matrix<double, 3, 2> E_xy;
        E_xy.col(0) = ex;
        E_xy.col(1) = ey;
        Eigen::Matrix2d M_loc_to_uv = G2.inverse() * (J.transpose() * E_xy); // duv = M * [x_loc, y_loc]
        if (std::abs(M_loc_to_uv.determinant()) < 1e-14) return;
        Eigen::Matrix2d M_uv_to_loc = M_loc_to_uv.inverse();

        const double hx = 0.5 * tile_L, hy = 0.5 * tile_W;
        const std::array<Eigen::Vector2d, 4> loc_q{{
            Eigen::Vector2d(-hx, -hy),
            Eigen::Vector2d( hx, -hy),
            Eigen::Vector2d( hx,  hy),
            Eigen::Vector2d(-hx,  hy)
        }};
        std::array<Eigen::Vector2d, 4> uv_q;
        for (int i = 0; i < 4; ++i) uv_q[i] = uv0 + M_loc_to_uv * loc_q[i];
        if (signed_area_ring_2d(std::vector<Eigen::Vector2d>(uv_q.begin(), uv_q.end())) < 0.0) {
            std::swap(uv_q[1], uv_q[3]);
        }

        struct RawPiece {
            std::vector<Eigen::Vector2d> outer_loc;
            std::vector<std::vector<Eigen::Vector2d>> parts_loc;
            bool uv_cut = false;
        };
        std::vector<RawPiece> pieces;

        if (dom_uv.quad_strictly_inside(uv_q)) {
            RawPiece rp;
            rp.outer_loc.assign(loc_q.begin(), loc_q.end());
            rp.parts_loc.push_back(rp.outer_loc);
            rp.uv_cut = false;
            pieces.push_back(std::move(rp));
        } else {
            auto clipped = dom_uv.clip_quad(uv_q);
            for (const auto& cp : clipped) {
                RawPiece rp;
                for (const auto& puv : cp.outer_uv) rp.outer_loc.push_back(M_uv_to_loc * (puv - uv0));
                if (signed_area_ring_2d(rp.outer_loc) < 0.0) std::reverse(rp.outer_loc.begin(), rp.outer_loc.end());
                if (signed_area_ring_2d(rp.outer_loc) < 0.006 * tile_L * tile_W) continue;
                for (const auto& cv : cp.convex_uv) {
                    std::vector<Eigen::Vector2d> cloc;
                    for (const auto& puv : cv) cloc.push_back(M_uv_to_loc * (puv - uv0));
                    if (signed_area_ring_2d(cloc) < 0.0) std::reverse(cloc.begin(), cloc.end());
                    if (signed_area_ring_2d(cloc) > 1e-8) rp.parts_loc.push_back(std::move(cloc));
                }
                rp.uv_cut = true;
                pieces.push_back(std::move(rp));
            }
        }

        for (const auto& rp : pieces) {
            const int m = static_cast<int>(rp.outer_loc.size());
            if (m < 3) continue;
            Eigen::MatrixXd verts(2 * m, 3);
            for (int i = 0; i < m; ++i) {
                Eigen::Vector3d mid = c3 + rp.outer_loc[i].x() * ex + rp.outer_loc[i].y() * ey;
                verts.row(i) = (mid - 0.5 * tile_T * ez).transpose();
                verts.row(m + i) = (mid + 0.5 * tile_T * ez).transpose();
            }
            std::vector<std::vector<int>> faces;
            std::vector<int> bot(m), top(m);
            for (int i = 0; i < m; ++i) { bot[i] = m - 1 - i; top[i] = m + i; }
            faces.push_back(std::move(bot));
            faces.push_back(std::move(top));
            for (int i = 0; i < m; ++i) {
                int j = (i + 1) % m;
                faces.push_back({i, j, m + j, m + i});
            }

            bool outline_cut = rp.uv_cut;
            bool floor_cut = false;
            bool survived = true;

            for (int pi = 0; pi < clip_planes_3d.rows(); ++pi) {
                Eigen::Vector3d pn = clip_planes_3d.row(pi).head<3>().transpose();
                double pd = clip_planes_3d(pi, 3);
                double pnorm = pn.norm();
                if (pnorm < 1e-12) continue;
                pn /= pnorm; pd /= pnorm;
                bool did = false;
                if (!clip_poly3d_halfspace(verts, faces, pn, pd, did)) {
                    survived = false;
                    break;
                }
                if (did) {
                    if ( pn.z() > 0.94 && std::abs(pd) < 0.02) floor_cut = true;
                    else outline_cut = true;
                }
            }
            if (!survived) continue;
            if (polyhedron_volume(verts, faces) < 0.006 * full_vol) continue;

            std::vector<Eigen::MatrixXd> parts3d;
            if (!rp.uv_cut || rp.parts_loc.size() <= 1) {
                parts3d.push_back(verts);
            } else {
                for (const auto& cv : rp.parts_loc) {
                    int mc = static_cast<int>(cv.size());
                    Eigen::MatrixXd pv(2 * mc, 3);
                    for (int i = 0; i < mc; ++i) {
                        Eigen::Vector3d mid = c3 + cv[i].x() * ex + cv[i].y() * ey;
                        pv.row(i) = (mid - 0.5 * tile_T * ez).transpose();
                        pv.row(mc + i) = (mid + 0.5 * tile_T * ez).transpose();
                    }
                    std::vector<std::vector<int>> pf;
                    std::vector<int> pb(mc), pt(mc);
                    for (int i = 0; i < mc; ++i) { pb[i] = mc - 1 - i; pt[i] = mc + i; }
                    pf.push_back(std::move(pb)); pf.push_back(std::move(pt));
                    for (int i = 0; i < mc; ++i) pf.push_back({i, (i + 1) % mc, mc + (i + 1) % mc, mc + i});
                    bool ok_p = true;
                    for (int pi = 0; pi < clip_planes_3d.rows(); ++pi) {
                        Eigen::Vector3d pn = clip_planes_3d.row(pi).head<3>().transpose();
                        double pd = clip_planes_3d(pi, 3);
                        double pnorm = pn.norm();
                        if (pnorm < 1e-12) continue;
                        pn /= pnorm; pd /= pnorm;
                        bool d_tmp = false;
                        if (!clip_poly3d_halfspace(pv, pf, pn, pd, d_tmp)) { ok_p = false; break; }
                    }
                    if (ok_p && pv.rows() >= 4) parts3d.push_back(std::move(pv));
                }
                if (parts3d.empty()) parts3d.push_back(verts);
            }

            TileCpp t;
            t.c = c3; t.ex = ex; t.ey = ey; t.ez = ez;
            t.verts = std::move(verts);
            t.faces = std::move(faces);
            t.parts = std::move(parts3d);
            t.outline_cut = outline_cut;
            t.floor_cut = floor_cut;
            t.is_cut = outline_cut || floor_cut;
            t.layer = layer_id;
            t.group = group_name;
            update_tile_bounds(t);
            out_made.push_back(std::move(t));
        }
    };

    auto whole_box_at = [&](const Eigen::Vector2d& uv0, const Eigen::Vector3d& ex_along) {
        Eigen::Vector3d S0, Su, Sv, ez;
        surf.eval_jet_single(uv0.x(), uv0.y(), S0, Su, Sv, ez);
        Eigen::Vector3d c3 = S0 + h_off * ez;
        Eigen::Vector3d t_al = (ex_along - ex_along.dot(ez) * ez).normalized();
        Eigen::Vector3d t_up = ez.cross(t_al).normalized();
        Eigen::Vector3d ex = cross_oriented ? t_up : t_al;
        Eigen::Vector3d ey = cross_oriented ? (-t_al) : t_up;
        const double hx = 0.5 * tile_L, hy = 0.5 * tile_W, hz = 0.5 * tile_T;
        Eigen::MatrixXd V(8, 3);
        const double sx[4] = {-hx, hx, hx, -hx};
        const double sy[4] = {-hy, -hy, hy, hy};
        for (int i = 0; i < 4; ++i) {
            Eigen::Vector3d mid = c3 + sx[i] * ex + sy[i] * ey;
            V.row(i) = (mid - hz * ez).transpose();
            V.row(i + 4) = (mid + hz * ez).transpose();
        }
        return V;
    };

    // Determine course pitch in phi (75th percentile |grad phi| ensures course bands rarely pinch -> zero dropped tiles!)
    std::vector<double> gnorms(field.grad_norm.data(), field.grad_norm.data() + field.grad_norm.size());
    std::sort(gnorms.begin(), gnorms.end());
    const double gn_ref = gnorms.empty() ? 1.0 : gnorms[static_cast<size_t>(0.76 * (gnorms.size() - 1))];
    const double pitch_phi = (W_band + joint_nom + 0.0018) * gn_ref;
    const double phi_min = field.phi.minCoeff();
    const double phi_max = field.phi.maxCoeff();

    double c_cur = phi_min - (1.0 + course_phase) * pitch_phi;
    const double c_end = phi_max + 1.65 * pitch_phi;

    std::vector<TileCpp> all_tiles;
    all_tiles.reserve(2400);
    Hash3D self_hash(&all_tiles, cell_sz);
    std::vector<int> near_idxs;
    int course_idx = 0;
    std::vector<Eigen::Vector3d> prev_shift_p3;
    std::vector<double> prev_shift_d;

    while (c_cur < c_end) {
        double c_mid = c_cur + 0.5 * pitch_phi;
        std::vector<NurbsContourBranch> branches;

        if (c_mid > phi_min + 0.02 * pitch_phi && c_mid < phi_max - 0.02 * pitch_phi) {
            branches = extract_nurbs_contours(V_mesh, UV_mesh, F_mesh, field.phi, c_mid, field.G, field.N_f);
        } else {
            // Shift nearest interior contour along intrinsic surface uphill normal in UV
            double ref_lv = (c_mid <= phi_min + 0.02 * pitch_phi)
                                ? std::min(phi_min + 0.18 * pitch_phi, 0.5 * (phi_min + phi_max))
                                : std::max(phi_max - 0.18 * pitch_phi, 0.5 * (phi_min + phi_max));
            double delta_3d = (c_mid - ref_lv) / std::max(gn_ref, 0.75);
            auto ref_brs = extract_nurbs_contours(V_mesh, UV_mesh, F_mesh, field.phi, ref_lv, field.G, field.N_f);
            for (auto& rb : ref_brs) {
                int m = rb.UV.rows();
                if (m < 2) continue;
                NurbsContourBranch sb;
                sb.UV.resize(m, 2);
                sb.P3.resize(m, 3);
                sb.is_closed = rb.is_closed;
                for (int i = 0; i < m; ++i) {
                    int ia = rb.is_closed ? ((i - 1 + m) % m) : std::max(0, i - 1);
                    int ib = rb.is_closed ? ((i + 1) % m) : std::min(m - 1, i + 1);
                    Eigen::Vector3d S0, Su, Sv, ez;
                    surf.eval_jet_single(rb.UV(i, 0), rb.UV(i, 1), S0, Su, Sv, ez);
                    Eigen::Vector3d t_al = (rb.P3.row(ib) - rb.P3.row(ia)).transpose();
                    t_al = (t_al - t_al.dot(ez) * ez);
                    if (t_al.norm() < 1e-9) { sb.UV.row(i) = rb.UV.row(i); sb.P3.row(i) = rb.P3.row(i); continue; }
                    t_al.normalize();
                    Eigen::Vector3d t_up = ez.cross(t_al).normalized();
                    Eigen::Matrix<double, 3, 2> J; J.col(0) = Su; J.col(1) = Sv;
                    Eigen::Matrix2d G2 = J.transpose() * J; G2(0, 0) += 1e-10; G2(1, 1) += 1e-10;
                    Eigen::Vector2d duv = G2.inverse() * (J.transpose() * (delta_3d * t_up));
                    Eigen::Vector2d uvn = rb.UV.row(i).transpose() + duv;
                    Eigen::Vector3d ptn, nrmn;
                    surf.offset_single(uvn.x(), uvn.y(), h_off, ptn, nrmn);
                    sb.UV.row(i) = uvn.transpose();
                    sb.P3.row(i) = ptn.transpose();
                }
                branches.push_back(std::move(sb));
            }
        }

        std::vector<TileCpp> course_accepted;
        std::vector<Eigen::Vector3d> next_shift_p3;
        std::vector<double> next_shift_d;

        for (const auto& br : branches) {
            if (br.P3.rows() < 2) continue;

            // Resample to uniform 5 mm 3D arc-length along offset surface (extending open ends by 1.35 * L_along)
            Eigen::MatrixXd raw_uv = br.UV;
            Eigen::MatrixXd raw_p3 = surf.eval_offset_points(raw_uv, h_off);
            const bool closed = br.is_closed && (raw_p3.rows() >= 3) && ((raw_p3.row(0) - raw_p3.row(raw_p3.rows() - 1)).norm() < 0.04);

            if (!closed) {
                const double ext_len = 1.35 * L_along;
                int m0 = raw_uv.rows();
                // Pick nearest point at least 2 cm away along the branch (or fallback to adjacent vertex) for stable tangent
                int ks = 1;
                while (ks + 1 < m0 && (raw_p3.row(ks) - raw_p3.row(0)).norm() < 0.025) ++ks;
                int ke = m0 - 2;
                while (ke > 0 && (raw_p3.row(m0 - 1) - raw_p3.row(ke)).norm() < 0.025) --ke;

                Eigen::Vector3d d3_start = (raw_p3.row(ks) - raw_p3.row(0)).transpose();
                Eigen::Vector3d d3_end   = (raw_p3.row(m0 - 1) - raw_p3.row(ke)).transpose();
                double ls = d3_start.norm(), le = d3_end.norm();
                if (ls > 1e-4 && le > 1e-4) {
                    Eigen::Vector2d duv_start = (raw_uv.row(ks) - raw_uv.row(0)).transpose() / ls;
                    Eigen::Vector2d duv_end   = (raw_uv.row(m0 - 1) - raw_uv.row(ke)).transpose() / le;
                    // Guard against degenerate UV jumps
                    const double max_duv_per_m = 4.0 * std::max(
                        surf.ku[surf.ku.size() - surf.p - 1] - surf.ku[surf.p],
                        surf.kv[surf.kv.size() - surf.q - 1] - surf.kv[surf.q]
                    );
                    if (duv_start.norm() > max_duv_per_m) duv_start *= (max_duv_per_m / duv_start.norm());
                    if (duv_end.norm() > max_duv_per_m) duv_end *= (max_duv_per_m / duv_end.norm());

                    int n_ext = std::max(4, static_cast<int>(std::ceil(ext_len / 0.015)));
                    Eigen::MatrixXd ext_uv(m0 + 2 * n_ext, 2);
                    for (int k = 0; k < n_ext; ++k) {
                        double d = ext_len * (1.0 - static_cast<double>(k) / n_ext);
                        ext_uv.row(k) = (raw_uv.row(0).transpose() - d * duv_start).transpose();
                    }
                    ext_uv.middleRows(n_ext, m0) = raw_uv;
                    for (int k = 0; k < n_ext; ++k) {
                        double d = ext_len * (static_cast<double>(k + 1) / n_ext);
                        ext_uv.row(n_ext + m0 + k) = (raw_uv.row(m0 - 1).transpose() + d * duv_end).transpose();
                    }
                    raw_uv = std::move(ext_uv);
                    raw_p3 = surf.eval_offset_points(raw_uv, h_off);
                }
            } else {
                // Ensure closed loop wraps cleanly without duplicate endpoint before interpolation
                if ((raw_p3.row(0) - raw_p3.row(raw_p3.rows() - 1)).norm() > 1e-6) {
                    Eigen::MatrixXd cuv(raw_uv.rows() + 1, 2);
                    cuv.topRows(raw_uv.rows()) = raw_uv;
                    cuv.row(raw_uv.rows()) = raw_uv.row(0);
                    raw_uv = std::move(cuv);
                    raw_p3 = surf.eval_offset_points(raw_uv, h_off);
                }
            }

            const int mR = raw_p3.rows();
            Eigen::VectorXd s_cum(mR);
            s_cum[0] = 0.0;
            for (int i = 1; i < mR; ++i) s_cum[i] = s_cum[i - 1] + (raw_p3.row(i) - raw_p3.row(i - 1)).norm();
            const double S_tot_raw = s_cum[mR - 1];
            if (S_tot_raw < 0.15 * L_along) continue;

            const double ds_samp = 0.005;
            const int nS = std::clamp(static_cast<int>(std::ceil(S_tot_raw / ds_samp)), 8, 8000);
            Eigen::MatrixXd uv_s(nS, 2);
            for (int i = 0; i < nS; ++i) {
                double target = (closed ? (S_tot_raw * i / nS) : (S_tot_raw * i / (nS - 1)));
                int k = 0;
                while (k + 1 < mR - 1 && s_cum[k + 1] < target) ++k;
                double span = std::max(s_cum[k + 1] - s_cum[k], 1e-12);
                double w = std::clamp((target - s_cum[k]) / span, 0.0, 1.0);
                uv_s.row(i) = (1.0 - w) * raw_uv.row(k) + w * raw_uv.row(k + 1);
            }
            uv_s.col(0) = smooth_1d_vec(uv_s.col(0), 3.5, closed);
            uv_s.col(1) = smooth_1d_vec(uv_s.col(1), 3.5, closed);

            Eigen::MatrixXd p3_s = surf.eval_offset_points(uv_s, h_off);
            Eigen::MatrixXd tang3_s(nS, 3);
            Eigen::VectorXd s_arc(nS + (closed ? 1 : 0));
            s_arc[0] = 0.0;
            for (int i = 1; i < nS; ++i) s_arc[i] = s_arc[i - 1] + (p3_s.row(i) - p3_s.row(i - 1)).norm();
            if (closed) s_arc[nS] = s_arc[nS - 1] + (p3_s.row(0) - p3_s.row(nS - 1)).norm();
            const double S_loop = s_arc[s_arc.size() - 1];

            for (int i = 0; i < nS; ++i) {
                int ia = closed ? ((i - 1 + nS) % nS) : std::max(0, i - 1);
                int ib = closed ? ((i + 1) % nS) : std::min(nS - 1, i + 1);
                Eigen::Vector3d tg = (p3_s.row(ib) - p3_s.row(ia)).transpose();
                tang3_s.row(i) = (tg / std::max(tg.norm(), 1e-12)).transpose();
            }

            auto eval_at_s = [&](double s_val, Eigen::Vector2d& uv_out, Eigen::Vector3d& tg_out) {
                if (closed) {
                    double sw = std::fmod(s_val, S_loop);
                    if (sw < 0.0) sw += S_loop;
                    int k = 0;
                    while (k + 1 < nS && s_arc[k + 1] < sw) ++k;
                    int kn = (k + 1) % nS;
                    double sp = std::max(s_arc[k + 1] - s_arc[k], 1e-12);
                    double w = std::clamp((sw - s_arc[k]) / sp, 0.0, 1.0);
                    uv_out = ((1.0 - w) * uv_s.row(k) + w * uv_s.row(kn)).transpose();
                    tg_out = ((1.0 - w) * tang3_s.row(k) + w * tang3_s.row(kn)).transpose().normalized();
                } else {
                    double sc = std::clamp(s_val, 0.0, S_loop);
                    int k = 0;
                    while (k + 1 < nS - 1 && s_arc[k + 1] < sc) ++k;
                    double sp = std::max(s_arc[k + 1] - s_arc[k], 1e-12);
                    double w = std::clamp((sc - s_arc[k]) / sp, 0.0, 1.0);
                    uv_out = ((1.0 - w) * uv_s.row(k) + w * uv_s.row(k + 1)).transpose();
                    tg_out = ((1.0 - w) * tang3_s.row(k) + w * tang3_s.row(k + 1)).transpose().normalized();
                }
            };

            // Generate candidate tile positions along this branch
            std::vector<double> cand_s;
            bool closed_integer_ring = false;

            if (closed && S_loop >= 1.8 * L_along) {
                // Try exact integer whole-tile ring first (authentic Guastavino self-supporting dome hoop!)
                int n_est = std::max(3, static_cast<int>(std::round(S_loop / (L_along + joint_nom))));
                for (int n_try : {n_est, n_est - 1, n_est + 1}) {
                    if (n_try < 3) continue;
                    double step = S_loop / n_try;
                    double phase = ((course_idx + layer_id) % 2 == 1) ? (0.5 * step) : (0.25 * step * (layer_id - 1));
                    bool ring_ok = true;
                    std::vector<Eigen::MatrixXd> boxes(n_try);
                    for (int k = 0; k < n_try; ++k) {
                        Eigen::Vector2d uvk; Eigen::Vector3d tgk;
                        eval_at_s(phase + k * step, uvk, tgk);
                        boxes[k] = whole_box_at(uvk, tgk);
                    }
                    double min_g = 1e30, max_g = 0.0;
                    for (int k = 0; k < n_try; ++k) {
                        double g = gjk_distance_3d(boxes[k], boxes[(k + 1) % n_try]);
                        min_g = std::min(min_g, g);
                        max_g = std::max(max_g, g);
                    }
                    if (min_g >= joint_min + 0.0002 && max_g <= joint_nom + 0.022) {
                        for (int k = 0; k < n_try; ++k) cand_s.push_back(phase + k * step);
                        closed_integer_ring = true;
                        break;
                    }
                }
            }

            if (!closed_integer_ring) {
                // March symmetrically from midpoint (open arch) or around loop with exact 3D GJK spacing
                double s0 = closed ? (((course_idx + layer_id) % 2 == 1) ? 0.5 * (L_along + joint_nom) : 0.0)
                                   : (0.5 * S_loop + (((course_idx + layer_id) % 2 == 1) ? 0.5 * (L_along + joint_nom) : 0.0));
                if (closed) {
                    cand_s.push_back(s0);
                    Eigen::Vector2d uv_p; Eigen::Vector3d tg_p;
                    eval_at_s(s0, uv_p, tg_p);
                    Eigen::MatrixXd prev_b = whole_box_at(uv_p, tg_p);
                    Eigen::MatrixXd first_b = prev_b;
                    double sc = s0;
                    while (sc + L_along + joint_min < s0 + S_loop - 0.18 * L_along) {
                        double lo = sc + L_along + joint_min;
                        double hi = std::min(sc + L_along + 0.065, s0 + S_loop);
                        for (int it = 0; it < 10; ++it) {
                            double mid = 0.5 * (lo + hi);
                            Eigen::Vector2d uvm; Eigen::Vector3d tgm;
                            eval_at_s(mid, uvm, tgm);
                            if (gjk_distance_3d(prev_b, whole_box_at(uvm, tgm)) < joint_nom) lo = mid;
                            else hi = mid;
                        }
                        sc = hi;
                        eval_at_s(sc, uv_p, tg_p);
                        Eigen::MatrixXd cb = whole_box_at(uv_p, tg_p);
                        if (sc > s0 + S_loop - 0.95 * L_along) {
                            cand_s.push_back(sc); // closer key tile bevel-trimmed against both neighbours!
                            break;
                        }
                        cand_s.push_back(sc);
                        prev_b = std::move(cb);
                    }
                    // If an unfilled closure gap > 0.22 * L_along remains between sc and s0 + S_loop, insert a key closer!
                    double rem_arc = (s0 + S_loop) - sc - L_along;
                    if (rem_arc > 0.16 * L_along) {
                        cand_s.push_back(0.5 * (sc + s0 + S_loop));
                    }
                } else {
                    cand_s.push_back(s0);
                    // Forward
                    {
                        Eigen::Vector2d uvp; Eigen::Vector3d tgp;
                        eval_at_s(s0, uvp, tgp);
                        Eigen::MatrixXd pb = whole_box_at(uvp, tgp);
                        double sc = s0;
                        while (sc + L_along + joint_min <= S_loop) {
                            double lo = sc + L_along + joint_min;
                            double hi = std::min(sc + L_along + 0.065, S_loop);
                            for (int it = 0; it < 10; ++it) {
                                double mid = 0.5 * (lo + hi);
                                Eigen::Vector2d uvm; Eigen::Vector3d tgm;
                                eval_at_s(mid, uvm, tgm);
                                if (gjk_distance_3d(pb, whole_box_at(uvm, tgm)) < joint_nom) lo = mid;
                                else hi = mid;
                            }
                            if (hi >= S_loop - 1e-4 && gjk_distance_3d(pb, whole_box_at(uv_s.row(nS - 1).transpose(), tang3_s.row(nS - 1).transpose())) < joint_min) break;
                            sc = hi;
                            cand_s.push_back(sc);
                            eval_at_s(sc, uvp, tgp);
                            pb = whole_box_at(uvp, tgp);
                        }
                    }
                    // Backward
                    {
                        Eigen::Vector2d uvp; Eigen::Vector3d tgp;
                        eval_at_s(s0, uvp, tgp);
                        Eigen::MatrixXd pb = whole_box_at(uvp, tgp);
                        double sc = s0;
                        std::vector<double> back_s;
                        while (sc - (L_along + joint_min) >= 0.0) {
                            double hi = sc - (L_along + joint_min);
                            double lo = std::max(0.0, sc - (L_along + 0.065));
                            for (int it = 0; it < 10; ++it) {
                                double mid = 0.5 * (lo + hi);
                                Eigen::Vector2d uvm; Eigen::Vector3d tgm;
                                eval_at_s(mid, uvm, tgm);
                                if (gjk_distance_3d(pb, whole_box_at(uvm, tgm)) < joint_nom) hi = mid;
                                else lo = mid;
                            }
                            if (lo <= 1e-4 && gjk_distance_3d(pb, whole_box_at(uv_s.row(0).transpose(), tang3_s.row(0).transpose())) < joint_min) break;
                            sc = lo;
                            back_s.push_back(sc);
                            eval_at_s(sc, uvp, tgp);
                            pb = whole_box_at(uvp, tgp);
                        }
                        std::reverse(back_s.begin(), back_s.end());
                        back_s.insert(back_s.end(), cand_s.begin(), cand_s.end());
                        cand_s = std::move(back_s);
                    }
                }
            }

            // Instantiate, seat above lower layer, nudge/bevel-trim against prior courses & obstacles
            std::vector<TileCpp> branch_accepted;
            for (double sv : cand_s) {
                Eigen::Vector2d uv_base; Eigen::Vector3d tg0;
                eval_at_s(sv, uv_base, tg0);

                // Smoothly inherit 70% of previous course's uphill shift so pinching never snowballs or drops tiles!
                double inherited_up = 0.0;
                Eigen::Vector3d S_b, Su_b, Sv_b, ez_b;
                surf.eval_jet_single(uv_base.x(), uv_base.y(), S_b, Su_b, Sv_b, ez_b);
                Eigen::Vector3d t_al_b = (tg0 - tg0.dot(ez_b) * ez_b).normalized();
                Eigen::Vector3d t_up_b = ez_b.cross(t_al_b).normalized();
                Eigen::Matrix<double, 3, 2> J_b; J_b.col(0) = Su_b; J_b.col(1) = Sv_b;
                Eigen::Matrix2d G2_b = J_b.transpose() * J_b; G2_b(0, 0) += 1e-10; G2_b(1, 1) += 1e-10;
                Eigen::Vector2d duv_up = G2_b.inverse() * (J_b.transpose() * t_up_b);

                if (!prev_shift_p3.empty()) {
                    double ws = 0.0, vs = 0.0;
                    for (size_t j = 0; j < prev_shift_p3.size(); ++j) {
                        double d2 = (S_b - prev_shift_p3[j]).squaredNorm();
                        if (d2 < 0.55 * 0.55) {
                            double w = std::exp(-0.5 * d2 / (0.24 * 0.24));
                            ws += w; vs += w * prev_shift_d[j];
                        }
                    }
                    if (ws > 1e-6) inherited_up = 0.72 * (vs / ws);
                }
                Eigen::Vector2d uv0 = uv_base + inherited_up * duv_up;
                double total_up = inherited_up;

                std::vector<TileCpp> made;
                make_nurbs_tile(uv0, tg0, 0.0, made);

                for (auto& bt : made) {
                    bt.course = course_idx;
                    bt.s_course = sv;
                    double cur_lift = 0.0;

                    auto seat_bt_above_lower = [&](TileCpp& tile_ref, const Eigen::Vector2d& uv_at, double& lift_ref, bool preserve_trim) -> bool {
                        if (lower_tiles.empty()) return true;
                        low_hash.query(tile_ref.center, tile_ref.radius + 0.09, near_idxs);
                        double d_low = 1e30;
                        for (int li : near_idxs) d_low = std::min(d_low, tile_distance_3d(tile_ref, lower_tiles[li]));
                        if (d_low >= min_bed) return true;

                        double lo_z = lift_ref, hi_z = std::max(lift_ref + 0.048, 0.055);
                        bool seated = false;
                        TileCpp best_t;
                        double best_z = lift_ref;
                        for (int it = 0; it < 10; ++it) {
                            double mid_z = 0.5 * (lo_z + hi_z);
                            TileCpp cand;
                            bool ok_c = false;
                            if (preserve_trim && tile_ref.is_cut) {
                                cand = tile_ref;
                                Eigen::Vector3d delta = (mid_z - lift_ref) * tile_ref.ez;
                                cand.c += delta;
                                cand.verts.rowwise() += delta.transpose();
                                bool alive_c = true;
                                for (int pi = 0; pi < clip_planes_3d.rows(); ++pi) {
                                    Eigen::Vector3d pn = clip_planes_3d.row(pi).head<3>().transpose();
                                    double pd = clip_planes_3d(pi, 3);
                                    double pnorm = pn.norm();
                                    if (pnorm < 1e-12) continue;
                                    pn /= pnorm; pd /= pnorm;
                                    bool did_c = false;
                                    if (!clip_poly3d_halfspace(cand.verts, cand.faces, pn, pd, did_c)) {
                                        alive_c = false; break;
                                    }
                                }
                                if (alive_c && polyhedron_volume(cand.verts, cand.faces) >= 0.006 * full_vol) {
                                    cand.parts = {cand.verts};
                                    update_tile_bounds(cand);
                                    ok_c = true;
                                }
                            } else {
                                std::vector<TileCpp> cmade;
                                make_nurbs_tile(uv_at, tg0, mid_z, cmade);
                                if (!cmade.empty()) {
                                    int bci = 0;
                                    double bcd = (cmade[0].center - tile_ref.center).squaredNorm();
                                    for (size_t ci = 1; ci < cmade.size(); ++ci) {
                                        double cd = (cmade[ci].center - tile_ref.center).squaredNorm();
                                        if (cd < bcd) { bcd = cd; bci = static_cast<int>(ci); }
                                    }
                                    cand = std::move(cmade[bci]);
                                    ok_c = true;
                                }
                            }
                            if (ok_c) {
                                low_hash.query(cand.center, cand.radius + 0.09, near_idxs);
                                double dm = 1e30;
                                for (int li : near_idxs) dm = std::min(dm, tile_distance_3d(cand, lower_tiles[li]));
                                if (dm >= min_bed + 0.0002) {
                                    best_t = std::move(cand);
                                    best_z = mid_z;
                                    seated = true;
                                    hi_z = mid_z;
                                } else lo_z = mid_z;
                            } else lo_z = mid_z;
                        }
                        if (!seated) return false;
                        best_t.course = course_idx;
                        best_t.s_course = sv;
                        tile_ref = std::move(best_t);
                        lift_ref = best_z;
                        return true;
                    };

                    // 1. Inter-layer mortar bed seating along +ez
                    if (!seat_bt_above_lower(bt, uv0, cur_lift, false)) continue;

                    // 2. Intra-layer previous-course check (nudge uphill along intrinsic +t_up while preserving cur_lift!)
                    self_hash.query(bt.center, bt.radius + 0.06, near_idxs);
                    double d_prev = 1e30;
                    for (int ii : near_idxs) d_prev = std::min(d_prev, tile_distance_3d(bt, all_tiles[ii]));
                    Eigen::Vector2d uv_cur = uv0;
                    if (d_prev < joint_min) {
                        Eigen::Vector3d S0, Su, Sv, ez;
                        surf.eval_jet_single(uv0.x(), uv0.y(), S0, Su, Sv, ez);
                        Eigen::Vector3d t_al = (tg0 - tg0.dot(ez) * ez).normalized();
                        Eigen::Vector3d t_up = ez.cross(t_al).normalized();
                        Eigen::Matrix<double, 3, 2> J; J.col(0) = Su; J.col(1) = Sv;
                        Eigen::Matrix2d G2 = J.transpose() * J; G2(0, 0) += 1e-10; G2(1, 1) += 1e-10;
                        Eigen::Vector2d duv_unit = G2.inverse() * (J.transpose() * t_up);

                        double lo_p = 0.0, hi_p = 0.075;
                        bool nudged = false;
                        TileCpp best_n;
                        double best_mid_p = 0.0;
                        for (int it = 0; it < 10; ++it) {
                            double mid_p = 0.5 * (lo_p + hi_p);
                            std::vector<TileCpp> cmade;
                            make_nurbs_tile(uv0 + mid_p * duv_unit, tg0, cur_lift, cmade);
                            if (!cmade.empty()) {
                                int bci = 0;
                                double bcd = (cmade[0].center - bt.center).squaredNorm();
                                for (size_t ci = 1; ci < cmade.size(); ++ci) {
                                    double cd = (cmade[ci].center - bt.center).squaredNorm();
                                    if (cd < bcd) { bcd = cd; bci = static_cast<int>(ci); }
                                }
                                self_hash.query(cmade[bci].center, cmade[bci].radius + 0.06, near_idxs);
                                double dm = 1e30;
                                for (int ii : near_idxs) dm = std::min(dm, tile_distance_3d(cmade[bci], all_tiles[ii]));
                                if (dm >= joint_min + 0.0003) {
                                    best_n = std::move(cmade[bci]);
                                    best_mid_p = mid_p;
                                    nudged = true;
                                    hi_p = mid_p;
                                } else lo_p = mid_p;
                            } else lo_p = mid_p;
                        }
                        if (nudged) {
                            best_n.course = course_idx;
                            best_n.s_course = sv;
                            bt = std::move(best_n);
                            uv_cur = uv0 + best_mid_p * duv_unit;
                            total_up += best_mid_p;
                        } else {
                            // Re-query self_hash at bt.center (nudge loop overwrote near_idxs!) and bevel-trim cleanly
                            self_hash.query(bt.center, bt.radius + 0.06, near_idxs);
                            bool ok_tr = true;
                            for (int ii : near_idxs) {
                                if (tile_distance_3d(bt, all_tiles[ii]) < joint_min &&
                                    !bevel_trim_against_tile(bt, all_tiles[ii], joint_min + 0.0005, full_vol)) {
                                    ok_tr = false; break;
                                }
                            }
                            if (!ok_tr) continue;
                        }
                    }

                    // 3. Hard obstacles (adjacent groin/cloister webs or arch lips)
                    if (!hard_obstacles.empty()) {
                        obs_hash.query(bt.center, bt.radius + 0.06, near_idxs);
                        bool obs_ok = true;
                        for (int oi : near_idxs) {
                            if (tile_distance_3d(bt, hard_obstacles[oi]) < joint_min) {
                                if (!bevel_trim_against_tile(bt, hard_obstacles[oi], joint_min + 0.0005, full_vol)) {
                                    obs_ok = false; break;
                                }
                            }
                        }
                        if (!obs_ok) continue;
                    }

                    // 4. Same-course & ring-closure check (bevel-trim closer key if closing a non-integer loop or branch!)
                    bool same_ok = true;
                    for (const auto& ct : branch_accepted) {
                        if ((bt.center - ct.center).norm() <= bt.radius + ct.radius + 0.02 &&
                            tile_distance_3d(bt, ct) < joint_min) {
                            if (bevel_trim_against_tile(bt, ct, joint_min + 0.0006, full_vol)) continue;
                            same_ok = false;
                            break;
                        }
                    }
                    if (!same_ok) continue;
                    for (const auto& ct : course_accepted) {
                        if ((bt.center - ct.center).norm() <= bt.radius + ct.radius + 0.02 &&
                            tile_distance_3d(bt, ct) < joint_min) {
                            if (bevel_trim_against_tile(bt, ct, joint_min + 0.0006, full_vol)) continue;
                            same_ok = false;
                            break;
                        }
                    }
                    if (!same_ok) continue;

                    // 5. Final lower-layer check: re-seat smoothly along +ez if nudge/trim dipped near lower layer!
                    if (!lower_tiles.empty()) {
                        if (!seat_bt_above_lower(bt, uv_cur, cur_lift, true)) continue;
                        // Re-verify intra-layer after final re-seating
                        self_hash.query(bt.center, bt.radius + 0.06, near_idxs);
                        bool final_ok = true;
                        for (int ii : near_idxs) {
                            if (tile_distance_3d(bt, all_tiles[ii]) < joint_min) {
                                if (!bevel_trim_against_tile(bt, all_tiles[ii], joint_min + 0.0005, full_vol)) { final_ok = false; break; }
                            }
                        }
                        if (!final_ok) continue;
                        if (!hard_obstacles.empty()) {
                            obs_hash.query(bt.center, bt.radius + 0.06, near_idxs);
                            for (int oi : near_idxs) {
                                if (tile_distance_3d(bt, hard_obstacles[oi]) < joint_min) {
                                    if (!bevel_trim_against_tile(bt, hard_obstacles[oi], joint_min + 0.0005, full_vol)) { final_ok = false; break; }
                                }
                            }
                        }
                        if (!final_ok) continue;
                        for (const auto& ct : branch_accepted) {
                            if ((bt.center - ct.center).norm() <= bt.radius + ct.radius + 0.02 &&
                                tile_distance_3d(bt, ct) < joint_min) {
                                if (!bevel_trim_against_tile(bt, ct, joint_min + 0.0006, full_vol)) { final_ok = false; break; }
                            }
                        }
                        if (!final_ok) continue;
                        for (const auto& ct : course_accepted) {
                            if ((bt.center - ct.center).norm() <= bt.radius + ct.radius + 0.02 &&
                                tile_distance_3d(bt, ct) < joint_min) {
                                if (!bevel_trim_against_tile(bt, ct, joint_min + 0.0006, full_vol)) { final_ok = false; break; }
                            }
                        }
                        if (!final_ok) continue;
                    }

                    branch_accepted.push_back(std::move(bt));
                    next_shift_p3.push_back(S_b);
                    next_shift_d.push_back(total_up);
                }
            }

            for (auto& t : branch_accepted) course_accepted.push_back(std::move(t));
        }

        if (!course_accepted.empty()) {
            for (auto& t : course_accepted) {
                int idx = static_cast<int>(all_tiles.size());
                all_tiles.push_back(std::move(t));
                self_hash.insert(idx, all_tiles.back());
            }
            if (!next_shift_p3.empty()) {
                prev_shift_p3 = std::move(next_shift_p3);
                prev_shift_d = std::move(next_shift_d);
            }
            ++course_idx;
        }
        c_cur += pitch_phi;
    }

    return all_tiles;
}

std::vector<TileCpp> tile_nurbs_spine_rib_cpp(
    const NurbsSurface3DCpp& surf,
    double h_off,
    const Eigen::MatrixXd& uv_spine,
    const std::vector<PolyWithHoles2D>& uv_domain_polys,
    const Eigen::MatrixXd& clip_planes_3d,
    double tile_along,
    double tile_across,
    double tile_T,
    double joint_nom,
    double joint_min,
    double phase_shift,
    double lateral_offset,
    const std::vector<TileCpp>& prior_tiles,
    const std::vector<TileCpp>& lower_tiles,
    double min_bed,
    int layer_id,
    const std::string& group_name
) {
    if (uv_spine.rows() < 2) return {};
    DomainUV2D dom_uv(uv_domain_polys);
    const double full_vol = tile_along * tile_across * tile_T;

    Eigen::MatrixXd p3_raw = surf.eval_offset_points(uv_spine, h_off);
    const int m0 = p3_raw.rows();
    Eigen::VectorXd s_cum(m0);
    s_cum[0] = 0.0;
    for (int i = 1; i < m0; ++i) s_cum[i] = s_cum[i - 1] + (p3_raw.row(i) - p3_raw.row(i - 1)).norm();
    const double S_tot = s_cum[m0 - 1];
    if (S_tot < 0.35 * tile_along) return {};

    const int nS = std::max(8, static_cast<int>(std::ceil(S_tot / 0.005)));
    Eigen::MatrixXd uv_s(nS, 2);
    for (int i = 0; i < nS; ++i) {
        double target = S_tot * i / (nS - 1);
        int k = 0;
        while (k + 1 < m0 - 1 && s_cum[k + 1] < target) ++k;
        double sp = std::max(s_cum[k + 1] - s_cum[k], 1e-12);
        double w = std::clamp((target - s_cum[k]) / sp, 0.0, 1.0);
        uv_s.row(i) = (1.0 - w) * uv_spine.row(k) + w * uv_spine.row(k + 1);
    }

    Eigen::MatrixXd p3_s = surf.eval_offset_points(uv_s, h_off);
    Eigen::MatrixXd tg_s(nS, 3);
    Eigen::VectorXd s_arc(nS);
    s_arc[0] = 0.0;
    for (int i = 1; i < nS; ++i) s_arc[i] = s_arc[i - 1] + (p3_s.row(i) - p3_s.row(i - 1)).norm();
    for (int i = 0; i < nS; ++i) {
        int ia = std::max(0, i - 1), ib = std::min(nS - 1, i + 1);
        Eigen::Vector3d d = (p3_s.row(ib) - p3_s.row(ia)).transpose();
        tg_s.row(i) = (d / std::max(d.norm(), 1e-12)).transpose();
    }
    const double S_end = s_arc[nS - 1];

    auto eval_s = [&](double sv, Eigen::Vector2d& uvo, Eigen::Vector3d& tgo) {
        double sc = std::clamp(sv, 0.0, S_end);
        int k = 0;
        while (k + 1 < nS - 1 && s_arc[k + 1] < sc) ++k;
        double sp = std::max(s_arc[k + 1] - s_arc[k], 1e-12);
        double w = std::clamp((sc - s_arc[k]) / sp, 0.0, 1.0);
        Eigen::Vector2d uv_base = ((1.0 - w) * uv_s.row(k) + w * uv_s.row(k + 1)).transpose();
        tgo = ((1.0 - w) * tg_s.row(k) + w * tg_s.row(k + 1)).transpose().normalized();
        if (std::abs(lateral_offset) > 1e-7) {
            Eigen::Vector3d S0, Su, Sv, ez;
            surf.eval_jet_single(uv_base.x(), uv_base.y(), S0, Su, Sv, ez);
            Eigen::Vector3d tal = (tgo - tgo.dot(ez) * ez).normalized();
            Eigen::Vector3d tup = ez.cross(tal).normalized();
            Eigen::Matrix<double, 3, 2> J; J.col(0) = Su; J.col(1) = Sv;
            Eigen::Matrix2d G2 = J.transpose() * J; G2(0, 0) += 1e-10; G2(1, 1) += 1e-10;
            uv_base += G2.inverse() * (J.transpose() * (lateral_offset * tup));
        }
        uvo = uv_base;
    };

    auto box_at = [&](const Eigen::Vector2d& uvo, const Eigen::Vector3d& tgo, double extra_z, TileCpp& t_out) -> bool {
        Eigen::Vector3d S0, Su, Sv, ez;
        surf.eval_jet_single(uvo.x(), uvo.y(), S0, Su, Sv, ez);
        Eigen::Vector3d c3 = S0 + (h_off + extra_z) * ez;
        Eigen::Vector3d ex = (tgo - tgo.dot(ez) * ez);
        if (ex.norm() < 1e-9) return false;
        ex.normalize();
        Eigen::Vector3d ey = ez.cross(ex).normalized();

        const double hx = 0.5 * tile_along, hy = 0.5 * tile_across;
        std::vector<Eigen::Vector2d> ring_loc = {{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}};
        bool uv_cut = false;
        if (!dom_uv.tris.empty()) {
            Eigen::Matrix<double, 3, 2> J; J.col(0) = Su; J.col(1) = Sv;
            Eigen::Matrix2d G2 = J.transpose() * J; G2(0, 0) += 1e-10; G2(1, 1) += 1e-10;
            Eigen::Matrix<double, 3, 2> Exy; Exy.col(0) = ex; Exy.col(1) = ey;
            Eigen::Matrix2d M_l2u = G2.inverse() * (J.transpose() * Exy);
            if (std::abs(M_l2u.determinant()) < 1e-14) return false;
            Eigen::Matrix2d M_u2l = M_l2u.inverse();
            std::array<Eigen::Vector2d, 4> uvq;
            for (int i = 0; i < 4; ++i) uvq[i] = uvo + M_l2u * ring_loc[i];
            if (signed_area_ring_2d(std::vector<Eigen::Vector2d>(uvq.begin(), uvq.end())) < 0.0) std::swap(uvq[1], uvq[3]);
            if (!dom_uv.quad_strictly_inside(uvq)) {
                auto cl = dom_uv.clip_quad(uvq);
                if (cl.empty()) return false;
                ring_loc.clear();
                for (const auto& puv : cl[0].outer_uv) ring_loc.push_back(M_u2l * (puv - uvo));
                if (signed_area_ring_2d(ring_loc) < 0.0) std::reverse(ring_loc.begin(), ring_loc.end());
                if (signed_area_ring_2d(ring_loc) < 0.008 * tile_along * tile_across) return false;
                uv_cut = true;
            }
        }

        int m = static_cast<int>(ring_loc.size());
        Eigen::MatrixXd verts(2 * m, 3);
        for (int i = 0; i < m; ++i) {
            Eigen::Vector3d mid = c3 + ring_loc[i].x() * ex + ring_loc[i].y() * ey;
            verts.row(i) = (mid - 0.5 * tile_T * ez).transpose();
            verts.row(m + i) = (mid + 0.5 * tile_T * ez).transpose();
        }
        std::vector<std::vector<int>> faces;
        std::vector<int> bot(m), top(m);
        for (int i = 0; i < m; ++i) { bot[i] = m - 1 - i; top[i] = m + i; }
        faces.push_back(std::move(bot)); faces.push_back(std::move(top));
        for (int i = 0; i < m; ++i) faces.push_back({i, (i + 1) % m, m + (i + 1) % m, m + i});

        bool outline_cut = uv_cut, floor_cut = false;
        for (int pi = 0; pi < clip_planes_3d.rows(); ++pi) {
            Eigen::Vector3d pn = clip_planes_3d.row(pi).head<3>().transpose();
            double pd = clip_planes_3d(pi, 3);
            double nrm = pn.norm();
            if (nrm < 1e-12) continue;
            pn /= nrm; pd /= nrm;
            bool did = false;
            if (!clip_poly3d_halfspace(verts, faces, pn, pd, did)) return false;
            if (did) {
                if (pn.z() > 0.94 && std::abs(pd) < 0.02) floor_cut = true;
                else outline_cut = true;
            }
        }
        if (polyhedron_volume(verts, faces) < 0.008 * full_vol) return false;

        t_out.c = c3; t_out.ex = ex; t_out.ey = ey; t_out.ez = ez;
        t_out.verts = verts;
        t_out.faces = std::move(faces);
        t_out.parts = {verts};
        t_out.outline_cut = outline_cut;
        t_out.floor_cut = floor_cut;
        t_out.is_cut = outline_cut || floor_cut;
        t_out.layer = layer_id;
        t_out.group = group_name;
        update_tile_bounds(t_out);
        return true;
    };

    std::vector<TileCpp> out;
    double sc = std::max(0.0, 0.5 * tile_along + phase_shift);
    bool has_prev = false;
    Eigen::MatrixXd prev_box;

    while (sc <= S_end + 0.45 * tile_along) {
        if (has_prev) {
            double lo = sc + tile_along + joint_min;
            double hi = std::min(sc + tile_along + 0.065, S_end + 0.5 * tile_along);
            if (lo > S_end + 0.45 * tile_along) break;
            for (int it = 0; it < 10; ++it) {
                double mid = 0.5 * (lo + hi);
                Eigen::Vector2d uvm; Eigen::Vector3d tgm;
                eval_s(mid, uvm, tgm);
                TileCpp tm;
                if (box_at(uvm, tgm, 0.0, tm) && gjk_distance_3d(prev_box, tm.verts) < joint_nom) lo = mid;
                else hi = mid;
            }
            sc = hi;
        }

        Eigen::Vector2d uvo; Eigen::Vector3d tgo;
        eval_s(sc, uvo, tgo);
        TileCpp t;
        if (!box_at(uvo, tgo, 0.0, t)) { sc += tile_along + joint_nom; continue; }
        prev_box = t.verts;
        has_prev = true;

        // Seat above lower_tiles if needed
        if (!lower_tiles.empty()) {
            double dl = 1e30;
            for (const auto& lt : lower_tiles) {
                if ((lt.center - t.center).squaredNorm() <= std::pow(lt.radius + t.radius + 0.05, 2))
                    dl = std::min(dl, tile_distance_3d(t, lt));
            }
            if (dl < min_bed) {
                double lo = 0.0, hi = 0.025;
                bool ok_s = false;
                TileCpp best_s;
                for (int it = 0; it < 8; ++it) {
                    double mid = 0.5 * (lo + hi);
                    TileCpp ts;
                    if (box_at(uvo, tgo, mid, ts)) {
                        double dm = 1e30;
                        for (const auto& lt : lower_tiles) {
                            if ((lt.center - ts.center).squaredNorm() <= std::pow(lt.radius + ts.radius + 0.05, 2))
                                dm = std::min(dm, tile_distance_3d(ts, lt));
                        }
                        if (dm >= min_bed + 0.0002) { best_s = std::move(ts); ok_s = true; hi = mid; }
                        else lo = mid;
                    } else lo = mid;
                }
                if (!ok_s) continue;
                t = std::move(best_s);
            }
        }

        // Check / bevel-trim against prior_tiles (boss intersections, crossing ribs, arch ends)
        bool ok_p = true;
        for (const auto& pt : prior_tiles) {
            if ((pt.center - t.center).squaredNorm() <= std::pow(pt.radius + t.radius + 0.03, 2)) {
                if (tile_distance_3d(t, pt) < joint_min) {
                    if (!bevel_trim_against_tile(t, pt, joint_min + 0.0005, full_vol)) { ok_p = false; break; }
                }
            }
        }
        if (!ok_p) continue;
        for (size_t k = 0; k < out.size(); ++k) {
            if ((out[k].center - t.center).squaredNorm() <= std::pow(out[k].radius + t.radius + 0.03, 2) &&
                tile_distance_3d(t, out[k]) < joint_min) {
                if (!bevel_trim_against_tile(t, out[k], joint_min + 0.0005, full_vol)) { ok_p = false; break; }
            }
        }
        if (!ok_p) continue;

        out.push_back(std::move(t));
    }
    return out;
}

std::vector<TileCpp> build_clipped_masonry_blocks_cpp(
    const Eigen::MatrixXd& centers,
    const Eigen::MatrixXd& exs,
    const Eigen::MatrixXd& eys,
    const Eigen::MatrixXd& ezs,
    const Eigen::MatrixXd& dims,
    const std::vector<Eigen::MatrixXd>& block_planes,
    const std::vector<TileCpp>& prior_tiles,
    const std::vector<TileCpp>& lower_tiles,
    double joint_min,
    double min_bed,
    int layer_id,
    const std::string& group_name
) {
    const int nB = static_cast<int>(centers.rows());
    std::vector<TileCpp> out;
    out.reserve(nB);

    for (int bi = 0; bi < nB; ++bi) {
        Eigen::Vector3d c = centers.row(bi).transpose();
        Eigen::Vector3d ex = exs.row(bi).transpose().normalized();
        Eigen::Vector3d ey = eys.row(bi).transpose().normalized();
        Eigen::Vector3d ez = ezs.row(bi).transpose().normalized();
        double L = dims(bi, 0), W = dims(bi, 1), T = dims(bi, 2);
        double full_vol = L * W * T;
        if (full_vol <= 1e-9) continue;

        double hx = 0.5 * L, hy = 0.5 * W, hz = 0.5 * T;
        Eigen::MatrixXd verts(8, 3);
        const double sx[4] = {-hx, hx, hx, -hx};
        const double sy[4] = {-hy, -hy, hy, hy};
        for (int i = 0; i < 4; ++i) {
            Eigen::Vector3d mid = c + sx[i] * ex + sy[i] * ey;
            verts.row(i)     = (mid - hz * ez).transpose();
            verts.row(i + 4) = (mid + hz * ez).transpose();
        }
        std::vector<std::vector<int>> faces = {
            {3, 2, 1, 0}, {4, 5, 6, 7},
            {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}
        };

        bool outline_cut = false, floor_cut = false, alive = true;
        if (bi < static_cast<int>(block_planes.size())) {
            const auto& pls = block_planes[bi];
            for (int pi = 0; pi < pls.rows(); ++pi) {
                Eigen::Vector3d pn = pls.row(pi).head<3>().transpose();
                double pd = pls(pi, 3);
                double nrm = pn.norm();
                if (nrm < 1e-12) continue;
                pn /= nrm; pd /= nrm;
                bool did = false;
                if (!clip_poly3d_halfspace(verts, faces, pn, pd, did)) { alive = false; break; }
                if (did) {
                    if (pn.z() > 0.94 && std::abs(pd) < 0.02) floor_cut = true;
                    else outline_cut = true;
                }
            }
        }
        if (!alive) continue;
        if (polyhedron_volume(verts, faces) < 0.006 * full_vol) continue;

        TileCpp t;
        t.c = c; t.ex = ex; t.ey = ey; t.ez = ez;
        t.verts = std::move(verts);
        t.faces = std::move(faces);
        t.parts = {t.verts};
        t.outline_cut = outline_cut;
        t.floor_cut = floor_cut;
        t.is_cut = outline_cut || floor_cut;
        t.layer = layer_id;
        t.group = group_name;
        update_tile_bounds(t);

        // Trim cleanly against any colliding lower-layer vault tiles (e.g. curved extrados of L2) along their surface normal +ez!
        bool ok = true;
        for (int pass = 0; pass < 3 && ok; ++pass) {
            bool trimmed_any = false;
            for (const auto& lt : lower_tiles) {
                if ((lt.center - t.center).squaredNorm() > std::pow(lt.radius + t.radius + 0.04, 2)) continue;
                if (tile_distance_3d(t, lt) < min_bed) {
                    Eigen::Vector3d n_up = lt.ez.normalized();
                    if (n_up.z() < 0.0) n_up = -n_up;
                    double sup = (lt.verts * n_up).maxCoeff() + min_bed + 0.0005;
                    bool did = false;
                    if (!clip_poly3d_halfspace(t.verts, t.faces, n_up, sup, did)) { ok = false; break; }
                    if (polyhedron_volume(t.verts, t.faces) < 0.008 * full_vol) { ok = false; break; }
                    t.parts = {t.verts};
                    t.is_cut = true;
                    t.outline_cut = true;
                    update_tile_bounds(t);
                    trimmed_any = true;
                }
            }
            if (!trimmed_any) break;
        }
        if (!ok) continue;

        // Verify final clearance against all lower_tiles
        for (const auto& lt : lower_tiles) {
            if ((lt.center - t.center).squaredNorm() > std::pow(lt.radius + t.radius + 0.04, 2)) continue;
            if (tile_distance_3d(t, lt) < min_bed - 0.0004) { ok = false; break; }
        }
        if (!ok) continue;

        // Check & bevel-trim against prior_tiles and already-placed blocks in this layer
        auto check_obs = [&](const std::vector<TileCpp>& list) {
            for (const auto& pt : list) {
                if ((pt.center - t.center).squaredNorm() > std::pow(pt.radius + t.radius + 0.04, 2)) continue;
                if (tile_distance_3d(t, pt) < joint_min) {
                    if (!bevel_trim_against_tile(t, pt, joint_min + 0.0005, full_vol)) { ok = false; break; }
                }
            }
        };
        check_obs(prior_tiles);
        if (!ok) continue;
        check_obs(out);
        if (!ok) continue;

        // Final sanity verify
        for (const auto& pt : prior_tiles) {
            if ((pt.center - t.center).squaredNorm() <= std::pow(pt.radius + t.radius + 0.03, 2) &&
                tile_distance_3d(t, pt) < joint_min - 0.0004) { ok = false; break; }
        }
        for (const auto& pt : out) {
            if ((pt.center - t.center).squaredNorm() <= std::pow(pt.radius + t.radius + 0.03, 2) &&
                tile_distance_3d(t, pt) < joint_min - 0.0004) { ok = false; break; }
        }
        if (!ok) continue;

        out.push_back(std::move(t));
    }
    return out;
}

std::vector<std::pair<double, int>> audit_multi_layers_cpp(
    const std::vector<std::vector<TileCpp>>& layers
) {
    std::vector<std::pair<double, int>> res;
    for (size_t k = 0; k + 1 < layers.size(); ++k) {
        const auto& LA = layers[k];
        const auto& LB = layers[k + 1];
        double min_d = std::numeric_limits<double>::infinity();
        int cols = 0;
        for (const auto& a : LA) {
            for (const auto& b : LB) {
                if ((a.center - b.center).squaredNorm() > std::pow(a.radius + b.radius + 0.05, 2)) continue;
                double d = tile_distance_3d(a, b);
                min_d = std::min(min_d, d);
                if (d < 1e-4) ++cols;
            }
        }
        if (!std::isfinite(min_d)) min_d = 0.0;
        res.emplace_back(min_d * 1000.0, cols);
    }
    return res;
}

} // namespace mada
