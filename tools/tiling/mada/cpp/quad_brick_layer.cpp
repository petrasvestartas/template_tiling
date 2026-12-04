#include "quad_brick_layer.hpp"

#include "clipper2/clipper.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <map>
#include <numeric>
#include <set>
#include <unordered_map>
#include <utility>

namespace mada {

namespace {

using Clipper2Lib::FillRule;
using Clipper2Lib::PathD;
using Clipper2Lib::PathsD;
using Clipper2Lib::PointD;
using Ring = std::vector<Eigen::Vector2d>;
using Vec2 = Eigen::Vector2d;
using Vec3 = Eigen::Vector3d;

constexpr int kPrecision = 7;                       // Clipper's decimal places: a tenth of a micrometre
constexpr double kMitreLimit = 5.0;                 // as shapely's buffer
constexpr double kSlip = 0.020;                     // the narrowest piece cut to close a pocket inside: a 2 cm slip
const std::map<std::string, int> kRank = {{"closer", 0}, {"fitted", 1}, {"half", 1}, {"brick", 2}};

// ======================================================================================================================
// plan polygons: Clipper paths, outer rings counter-clockwise and holes clockwise, filled by winding
// ======================================================================================================================

double ring_area(const Ring& ring) {
    double a = 0.0;
    for (size_t i = 0, n = ring.size(); i < n; ++i) {
        const Vec2& p = ring[i];
        const Vec2& q = ring[(i + 1) % n];
        a += p.x() * q.y() - q.x() * p.y();
    }
    return 0.5 * a;
}

PathD path_of(const Ring& ring) {
    PathD path;
    path.reserve(ring.size());
    for (const Vec2& p : ring) path.emplace_back(p.x(), p.y());
    return path;
}

Ring ring_of(const PathD& path) {
    Ring ring;
    ring.reserve(path.size());
    for (const PointD& p : path) ring.emplace_back(p.x, p.y);
    return ring;
}

Ring ring_of(const Eigen::MatrixXd& m) {
    Ring ring;
    for (int i = 0; i < m.rows(); ++i) {
        Vec2 p(m(i, 0), m(i, 1));
        if (ring.empty() || (p - ring.back()).norm() > 1e-9) ring.push_back(p);
    }
    if (ring.size() > 1 && (ring.front() - ring.back()).norm() < 1e-9) ring.pop_back();
    return ring;
}

Ring oriented(Ring ring, bool ccw) {
    if ((ring_area(ring) > 0.0) != ccw) std::reverse(ring.begin(), ring.end());
    return ring;
}

PathsD paths_of(const std::vector<PolyWithHoles2D>& polys) {
    PathsD paths;
    for (const PolyWithHoles2D& poly : polys) {
        Ring outer = ring_of(poly.first);
        if (outer.size() < 3) continue;
        paths.push_back(path_of(oriented(outer, true)));
        for (const Eigen::MatrixXd& hole : poly.second) {
            Ring h = ring_of(hole);
            if (h.size() >= 3) paths.push_back(path_of(oriented(h, false)));
        }
    }
    return paths;
}

/// A ring made a valid region, as shapely's make_valid: its linework filled even-odd.
PathsD valid(const Ring& ring) {
    if (ring.size() < 3) return {};
    return Clipper2Lib::Union(PathsD{path_of(ring)}, FillRule::EvenOdd, kPrecision);
}

PathsD unite(const PathsD& a) { return Clipper2Lib::Union(a, FillRule::NonZero, kPrecision); }

PathsD intersect(const PathsD& a, const PathsD& b) {
    if (a.empty() || b.empty()) return {};
    return Clipper2Lib::Intersect(a, b, FillRule::NonZero, kPrecision);
}

PathsD subtract(const PathsD& a, const PathsD& b) {
    if (a.empty() || b.empty()) return a;
    return Clipper2Lib::Difference(a, b, FillRule::NonZero, kPrecision);
}

PathsD buffer(const PathsD& a, double d, bool round = false) {
    if (a.empty()) return {};
    return Clipper2Lib::InflatePaths(a, d, round ? Clipper2Lib::JoinType::Round : Clipper2Lib::JoinType::Miter,
                                     Clipper2Lib::EndType::Polygon, kMitreLimit, kPrecision, round ? 1e-4 : 0.0);
}

double area(const PathsD& a) {
    double s = 0.0;
    for (const PathD& p : a) s += Clipper2Lib::Area(p);
    return s;
}

/// One polygon of a region: its outer ring and holes.
struct Part {
    PathD outer;
    PathsD holes;
    double area = 0.0;
    bool empty() const { return outer.size() < 3; }
    PathsD paths() const {
        PathsD p{outer};
        p.insert(p.end(), holes.begin(), holes.end());
        return p;
    }
};

void collect_parts(const Clipper2Lib::PolyPathD& node, std::vector<Part>& out) {
    for (const auto& child : node) {
        Part part;
        part.outer = child->Polygon();
        part.area = std::abs(Clipper2Lib::Area(part.outer));
        for (const auto& hole : *child) {
            part.holes.push_back(hole->Polygon());
            part.area -= std::abs(Clipper2Lib::Area(hole->Polygon()));
            collect_parts(*hole, out);
        }
        if (part.outer.size() >= 3 && part.area > 0.0) {
            if (Clipper2Lib::Area(part.outer) < 0.0) std::reverse(part.outer.begin(), part.outer.end());
            for (PathD& h : part.holes) {
                if (Clipper2Lib::Area(h) > 0.0) std::reverse(h.begin(), h.end());
            }
            out.push_back(std::move(part));
        }
    }
}

/// The polygons of a region, as shapely's get_parts.
std::vector<Part> parts_of(const PathsD& a) {
    std::vector<Part> out;
    if (a.empty()) return out;
    Clipper2Lib::PolyTreeD tree;
    Clipper2Lib::BooleanOp(Clipper2Lib::ClipType::Union, FillRule::NonZero, a, PathsD{}, tree, kPrecision);
    collect_parts(tree, out);
    return out;
}

Part largest(const PathsD& a) {
    std::vector<Part> parts = parts_of(a);
    if (parts.empty()) return Part();
    return *std::max_element(parts.begin(), parts.end(), [](const Part& p, const Part& q) { return p.area < q.area; });
}

bool contains(const PathsD& a, const Vec2& q) {
    int winding = 0;
    for (const PathD& p : a) {
        if (Clipper2Lib::PointInPolygon(PointD(q.x(), q.y()), p) == Clipper2Lib::PointInPolygonResult::IsInside) {
            winding += Clipper2Lib::Area(p) > 0.0 ? 1 : -1;
        }
    }
    return winding != 0;
}

Ring convex_hull(std::vector<Vec2> pts) {
    std::sort(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) {
        return a.x() < b.x() || (a.x() == b.x() && a.y() < b.y());
    });
    pts.erase(std::unique(pts.begin(), pts.end(), [](const Vec2& a, const Vec2& b) { return (a - b).norm() < 1e-12; }),
              pts.end());
    if (pts.size() < 3) return pts;
    auto cross = [](const Vec2& o, const Vec2& a, const Vec2& b) {
        return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x());
    };
    Ring hull(2 * pts.size());
    size_t k = 0;
    for (size_t i = 0; i < pts.size(); ++i) {
        while (k >= 2 && cross(hull[k - 2], hull[k - 1], pts[i]) <= 1e-14) --k;
        hull[k++] = pts[i];
    }
    for (size_t i = pts.size() - 1, t = k + 1; i > 0; --i) {
        while (k >= t && cross(hull[k - 2], hull[k - 1], pts[i - 1]) <= 1e-14) --k;
        hull[k++] = pts[i - 1];
    }
    hull.resize(k - 1);
    return hull;
}

/// A point inside a polygon: the middle of its widest stretch along the horizontal line through its middle, as
/// shapely's representative_point.
Vec2 inner_point(const Part& part) {
    double y0 = std::numeric_limits<double>::max(), y1 = -y0;
    for (const PointD& p : part.outer) {
        y0 = std::min(y0, p.y);
        y1 = std::max(y1, p.y);
    }
    const double y = 0.5 * (y0 + y1);
    std::vector<double> xs;
    for (const PathD& ring : part.paths()) {
        for (size_t i = 0, n = ring.size(); i < n; ++i) {
            const PointD& a = ring[i];
            const PointD& b = ring[(i + 1) % n];
            if ((a.y <= y && b.y > y) || (b.y <= y && a.y > y)) xs.push_back(a.x + (y - a.y) / (b.y - a.y) * (b.x - a.x));
        }
    }
    std::sort(xs.begin(), xs.end());
    Vec2 best(part.outer[0].x, part.outer[0].y);
    double width = -1.0;
    for (size_t i = 0; i + 1 < xs.size(); i += 2) {
        if (xs[i + 1] - xs[i] > width) {
            width = xs[i + 1] - xs[i];
            best = Vec2(0.5 * (xs[i] + xs[i + 1]), y);
        }
    }
    return best;
}

std::vector<PolyWithHoles2D> polys_of(const std::vector<Part>& parts) {
    std::vector<PolyWithHoles2D> polys;
    auto matrix = [](const PathD& path) {
        Eigen::MatrixXd m(path.size(), 2);
        for (size_t i = 0; i < path.size(); ++i) m.row(i) << path[i].x, path[i].y;
        return m;
    };
    for (const Part& part : parts) {
        std::vector<Eigen::MatrixXd> holes;
        for (const PathD& h : part.holes) holes.push_back(matrix(h));
        polys.emplace_back(matrix(part.outer), holes);
    }
    return polys;
}

/// The triangles of a simple polygon by ear clipping (counter-clockwise ring, no holes).
std::vector<Ring> triangles(Ring ring) {
    std::vector<Ring> out;
    ring = oriented(ring, true);
    std::vector<int> idx(ring.size());
    std::iota(idx.begin(), idx.end(), 0);
    auto cross = [](const Vec2& o, const Vec2& a, const Vec2& b) {
        return (a.x() - o.x()) * (b.y() - o.y()) - (a.y() - o.y()) * (b.x() - o.x());
    };
    int guard = 0;
    while (idx.size() > 3 && guard++ < 10000) {
        bool cut = false;
        for (size_t i = 0; i < idx.size(); ++i) {
            const Vec2& a = ring[idx[(i + idx.size() - 1) % idx.size()]];
            const Vec2& b = ring[idx[i]];
            const Vec2& c = ring[idx[(i + 1) % idx.size()]];
            if (cross(a, b, c) <= 1e-14) continue;
            bool empty = true;
            for (size_t j = 0; j < idx.size() && empty; ++j) {
                const Vec2& p = ring[idx[j]];
                if (idx[j] == idx[i] || (p - a).norm() < 1e-12 || (p - c).norm() < 1e-12) continue;
                empty = !(cross(a, b, p) >= 0.0 && cross(b, c, p) >= 0.0 && cross(c, a, p) >= 0.0);
            }
            if (!empty) continue;
            out.push_back({a, b, c});
            idx.erase(idx.begin() + static_cast<long>(i));
            cut = true;
            break;
        }
        if (!cut) break;
    }
    if (idx.size() == 3) out.push_back({ring[idx[0]], ring[idx[1]], ring[idx[2]]});
    return out;
}

// ======================================================================================================================
// convex parts in 3D
// ======================================================================================================================

/// The faces of the convex hull of a small point set, each an outward polygon (vertex indices into P), and its volume.
struct Hull {
    std::vector<std::vector<int>> faces;
    std::vector<int> vertices;
    double volume = 0.0;
    bool ok = false;
};

Hull convex_hull_3d(const Eigen::MatrixXd& P) {
    Hull hull;
    const int n = static_cast<int>(P.rows());
    if (n < 4) return hull;
    const Vec3 centre = P.colwise().mean().transpose();
    double scale = 0.0;
    for (int i = 0; i < n; ++i) scale = std::max(scale, (P.row(i).transpose() - centre).norm());
    const double eps = 1e-9 * std::max(scale, 1e-3);
    std::vector<std::pair<Vec3, double>> planes;
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            for (int k = j + 1; k < n; ++k) {
                const Vec3 a = (P.row(j) - P.row(i)).transpose();
                const Vec3 b = (P.row(k) - P.row(i)).transpose();
                Vec3 nrm = a.cross(b);
                const double len = nrm.norm();
                if (len < 1e-14) continue;
                nrm /= len;
                double off = nrm.dot(P.row(i).transpose());
                double lo = 0.0, hi = 0.0;
                for (int m = 0; m < n; ++m) {
                    const double s = nrm.dot(P.row(m).transpose()) - off;
                    lo = std::min(lo, s);
                    hi = std::max(hi, s);
                }
                if (hi > eps && lo < -eps) continue;
                if (hi > eps) {
                    nrm = -nrm;
                    off = -off;
                }
                bool seen = false;
                for (const auto& pl : planes) {
                    if (pl.first.dot(nrm) > 1.0 - 1e-9 && std::abs(pl.second - off) < eps) {
                        seen = true;
                        break;
                    }
                }
                if (!seen) planes.emplace_back(nrm, off);
            }
        }
    }
    if (planes.size() < 4) return hull;
    std::set<int> used;
    for (const auto& [nrm, off] : planes) {
        std::vector<int> on;
        for (int m = 0; m < n; ++m) {
            if (std::abs(nrm.dot(P.row(m).transpose()) - off) <= eps) on.push_back(m);
        }
        Vec3 u = (P.row(on[1]) - P.row(on[0])).transpose();
        u = (u - u.dot(nrm) * nrm).normalized();
        const Vec3 v = nrm.cross(u);
        Vec3 o = Vec3::Zero();
        for (int m : on) o += P.row(m).transpose();
        o /= static_cast<double>(on.size());
        std::vector<std::pair<double, int>> around;
        std::vector<Vec2> flat;
        for (int m : on) flat.emplace_back((P.row(m).transpose() - o).dot(u), (P.row(m).transpose() - o).dot(v));
        const Ring ring = convex_hull(flat);
        std::vector<int> face;
        for (const Vec2& q : ring) {
            for (size_t t = 0; t < on.size(); ++t) {
                if ((flat[t] - q).norm() < 1e-12) {
                    face.push_back(on[t]);
                    break;
                }
            }
        }
        if (face.size() < 3) continue;
        for (int m : face) used.insert(m);
        // counter-clockwise about the outward normal (u, v, nrm is right-handed)
        hull.faces.push_back(face);
        const Vec3 a = P.row(face[0]).transpose();
        for (size_t t = 1; t + 1 < face.size(); ++t) {
            const Vec3 b = P.row(face[t]).transpose();
            const Vec3 c = P.row(face[t + 1]).transpose();
            hull.volume += (a - centre).dot((b - centre).cross(c - centre)) / 6.0;
        }
    }
    hull.vertices.assign(used.begin(), used.end());
    hull.ok = hull.faces.size() >= 4 && hull.volume > 0.0;
    return hull;
}

/// A tile made of convex parts, with the frame and flags of `tile`, cut (as quad_bricks.tile_from_parts).
TileCpp tile_from_parts(const TileCpp& tile, const std::vector<Eigen::MatrixXd>& parts) {
    TileCpp made;
    int rows = 0;
    for (const Eigen::MatrixXd& p : parts) rows += static_cast<int>(p.rows());
    made.verts.resize(rows, 3);
    int offset = 0;
    for (const Eigen::MatrixXd& p : parts) {
        made.verts.block(offset, 0, p.rows(), 3) = p;
        const Hull hull = convex_hull_3d(p);
        for (const std::vector<int>& f : hull.faces) {
            std::vector<int> face;
            for (int v : f) face.push_back(v + offset);
            made.faces.push_back(face);
        }
        offset += static_cast<int>(p.rows());
    }
    made.parts = parts;
    made.center = made.verts.colwise().mean().transpose();
    made.radius = 0.0;
    for (int i = 0; i < made.verts.rows(); ++i) made.radius = std::max(made.radius, (made.verts.row(i).transpose() - made.center).norm());
    made.c = tile.c;
    made.ex = tile.ex;
    made.ey = tile.ey;
    made.ez = tile.ez;
    made.is_cut = true;
    made.outline_cut = tile.outline_cut;
    made.floor_cut = tile.floor_cut;
    made.layer = tile.layer;
    made.group = tile.group;
    return made;
}

double volume_of(const Eigen::MatrixXd& P) {
    const Hull hull = convex_hull_3d(P);
    return hull.ok ? hull.volume : 0.0;
}

/// The tile cut by the plane that keeps it `gap` off the obstacle and removes the least (quad_bricks.fit_cut); false
/// if nothing keeps a quarter of it.
bool fit_cut(const TileCpp& tile, const TileCpp& obstacle, double gap, bool bevel, TileCpp& out) {
    const Vec3 ez = tile.ez;
    const Vec3 away = tile.center - obstacle.center;
    double full = 0.0;
    for (const Eigen::MatrixXd& p : tile.parts) full += volume_of(p);
    double best_volume = 0.25 * full;
    std::vector<Eigen::MatrixXd> best;
    std::vector<Vec3> candidates;
    for (const Vec3& a : {obstacle.ex, obstacle.ey, tile.ex, tile.ey, away}) candidates.push_back(a - a.dot(ez) * ez);
    if (bevel) {
        candidates.push_back(obstacle.ez);
        candidates.push_back(away);
    }
    for (const Vec3& a : candidates) {
        if (a.norm() < 1e-9) continue;
        Vec3 n = a.normalized();
        if (n.dot(away) <= 0.0) n = -n;
        double h = -std::numeric_limits<double>::max();
        for (int i = 0; i < obstacle.verts.rows(); ++i) h = std::max(h, n.dot(obstacle.verts.row(i).transpose()));
        h += gap;
        std::vector<Eigen::MatrixXd> kept;
        double volume = 0.0;
        for (const Eigen::MatrixXd& P : tile.parts) {
            Eigen::VectorXd s = P * n;
            s.array() -= h;
            if ((s.array() <= 1e-9).all()) continue;
            Eigen::MatrixXd Q = P;
            if ((s.array() < 0.0).any()) {
                const Hull hull = convex_hull_3d(P);
                std::vector<Vec3> pts;
                for (int i = 0; i < P.rows(); ++i) {
                    if (s(i) >= 0.0) pts.push_back(P.row(i).transpose());
                }
                std::set<std::pair<int, int>> edges;
                for (const std::vector<int>& f : hull.faces) {
                    for (size_t t = 0; t < f.size(); ++t) {
                        const int i = f[t], j = f[(t + 1) % f.size()];
                        edges.insert({std::min(i, j), std::max(i, j)});
                    }
                }
                for (const auto& [i, j] : edges) {
                    if (s(i) * s(j) < 0.0) {
                        pts.push_back(P.row(i).transpose() + s(i) / (s(i) - s(j)) * (P.row(j) - P.row(i)).transpose());
                    }
                }
                Q.resize(static_cast<long>(pts.size()), 3);
                for (size_t t = 0; t < pts.size(); ++t) Q.row(static_cast<long>(t)) = pts[t].transpose();
            }
            const Hull hull = convex_hull_3d(Q);
            if (!hull.ok) continue;
            Eigen::MatrixXd V(static_cast<long>(hull.vertices.size()), 3);
            for (size_t t = 0; t < hull.vertices.size(); ++t) V.row(static_cast<long>(t)) = Q.row(hull.vertices[t]);
            kept.push_back(V);
            volume += hull.volume;
        }
        if (!kept.empty() && volume > best_volume) {
            best = kept;
            best_volume = volume;
        }
    }
    if (best.empty()) return false;
    out = tile_from_parts(tile, best);
    return true;
}

// ======================================================================================================================
// neighbours: a hash grid over points
// ======================================================================================================================

class PointGrid {
public:
    PointGrid(const std::vector<Vec3>& points, double cell) : _points(points), _cell(cell) {
        for (size_t i = 0; i < points.size(); ++i) _buckets[key(points[i])].push_back(static_cast<int>(i));
    }

    std::vector<int> ball(const Vec3& p, double r) const {
        std::vector<int> out;
        const int x0 = coord(p.x() - r), x1 = coord(p.x() + r);
        const int y0 = coord(p.y() - r), y1 = coord(p.y() + r);
        const int z0 = coord(p.z() - r), z1 = coord(p.z() + r);
        for (int x = x0; x <= x1; ++x) {
            for (int y = y0; y <= y1; ++y) {
                for (int z = z0; z <= z1; ++z) {
                    auto it = _buckets.find(pack(x, y, z));
                    if (it == _buckets.end()) continue;
                    for (int i : it->second) {
                        if ((_points[i] - p).squaredNorm() <= r * r) out.push_back(i);
                    }
                }
            }
        }
        std::sort(out.begin(), out.end());
        return out;
    }

    /// Every pair i < j closer than r.
    std::vector<std::pair<int, int>> pairs(double r) const {
        std::vector<std::pair<int, int>> out;
        for (size_t i = 0; i < _points.size(); ++i) {
            for (int j : ball(_points[i], r)) {
                if (j > static_cast<int>(i)) out.emplace_back(static_cast<int>(i), j);
            }
        }
        return out;
    }

private:
    int coord(double v) const { return static_cast<int>(std::floor(v / _cell)); }
    static int64_t pack(int x, int y, int z) {
        return (static_cast<int64_t>(x & 0x1FFFFF) << 42) | (static_cast<int64_t>(y & 0x1FFFFF) << 21) |
               static_cast<int64_t>(z & 0x1FFFFF);
    }
    int64_t key(const Vec3& p) const { return pack(coord(p.x()), coord(p.y()), coord(p.z())); }

    std::vector<Vec3> _points;
    double _cell;
    std::unordered_map<int64_t, std::vector<int>> _buckets;
};

// ======================================================================================================================
// the layer surface
// ======================================================================================================================

Vec3 lift(const SmoothOffsetGridCpp& surf, const Vec3& p) {
    Vec3 q, n;
    surf.eval_point_and_normal(p.x(), p.y(), q, n);
    return q;
}

Vec3 normal(const SmoothOffsetGridCpp& surf, const Vec3& p) {
    Vec3 q, n;
    surf.eval_point_and_normal(p.x(), p.y(), q, n);
    return n;
}

/// The closest point on the layer surface: two steps along the normal, then onto it.
Vec3 project(const SmoothOffsetGridCpp& surf, Vec3 x) {
    for (int k = 0; k < 2; ++k) {
        Vec3 q, n;
        surf.eval_point_and_normal(x.x(), x.y(), q, n);
        x -= (x - q).dot(n) * n;
    }
    return lift(surf, x);
}

/// How far a flat tile `length` long on the frame (c, ex, ez) would rock on the layer surface: the range of the
/// surface over the tile less its best plane.
double rocking(const SmoothOffsetGridCpp& surf, const Vec3& c, const Vec3& ex, const Vec3& ez, double length,
               double width) {
    const Vec3 ey = ez.cross(ex);
    Eigen::MatrixXd A(21, 3);
    Eigen::VectorXd h(21);
    int k = 0;
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 7; ++j) {
            const double u = (-0.5 + j / 6.0) * length, v = (-0.5 + 0.5 * i) * width;
            const Vec3 p = c + u * ex + v * ey;
            A.row(k) << 1.0, u, v;
            h(k) = (lift(surf, p) - p).dot(ez);
            ++k;
        }
    }
    const Eigen::VectorXd fit = A.colPivHouseholderQr().solve(h);
    const Eigen::VectorXd r = h - A * fit;
    return r.maxCoeff() - r.minCoeff();
}

/// Best-fit 3 x 2 orthonormal frame of a cell onto its centred template.
Eigen::Matrix<double, 3, 2> best_frame(const Eigen::MatrixXd& P, const Eigen::MatrixXd& tmpl) {
    const Eigen::RowVector3d mp = P.colwise().mean();
    const Eigen::RowVector2d mt = tmpl.colwise().mean();
    Eigen::Matrix<double, 3, 2> M = Eigen::Matrix<double, 3, 2>::Zero();
    for (int k = 0; k < P.rows(); ++k) {
        const Eigen::Vector3d p = (P.row(k) - mp).transpose();
        const Eigen::RowVector2d t = tmpl.row(k) - mt;
        M += p * t;
    }
    Eigen::JacobiSVD<Eigen::Matrix<double, 3, 2>> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
    return svd.matrixU().leftCols<2>() * svd.matrixV().transpose();
}

Eigen::MatrixXd rows_of(const Eigen::MatrixXd& X, const std::vector<int>& idx) {
    Eigen::MatrixXd out(static_cast<long>(idx.size()), 3);
    for (size_t i = 0; i < idx.size(); ++i) out.row(static_cast<long>(i)) = X.row(idx[i]);
    return out;
}

/// The plane resting on samples (u, v, h) of the surface under a tile: the least lift t at (0, 0) with slopes (a, b)
/// of at most 0.3, t + a u + b v >= h everywhere (a linear program, solved by nested ternary searches on the convex
/// lift).
bool rest_plane(const std::vector<Vec2>& uv, const std::vector<double>& h, double& t, double& a, double& b) {
    auto lift_at = [&](double sa, double sb) {
        double m = -std::numeric_limits<double>::max();
        for (size_t i = 0; i < uv.size(); ++i) m = std::max(m, h[i] - sa * uv[i].x() - sb * uv[i].y());
        return m;
    };
    auto inner = [&](double sa, double& sb) {
        double lo = -0.3, hi = 0.3;
        for (int k = 0; k < 60; ++k) {
            const double m1 = lo + (hi - lo) / 3.0, m2 = hi - (hi - lo) / 3.0;
            if (lift_at(sa, m1) <= lift_at(sa, m2)) hi = m2;
            else lo = m1;
        }
        sb = 0.5 * (lo + hi);
        return lift_at(sa, sb);
    };
    double lo = -0.3, hi = 0.3, sb = 0.0;
    for (int k = 0; k < 60; ++k) {
        const double m1 = lo + (hi - lo) / 3.0, m2 = hi - (hi - lo) / 3.0;
        double b1, b2;
        if (inner(m1, b1) <= inner(m2, b2)) hi = m2;
        else lo = m1;
    }
    a = 0.5 * (lo + hi);
    t = inner(a, sb);
    b = sb;
    return std::isfinite(t);
}

/// Whether two tiles lie over each other, as quad_bricks.lying_over: less than 30 degrees apart, their top faces seen
/// along the mean of their normals overlapping by more than 5 cm2, so one shows an edge above the other even where the
/// two do not touch, which a clash test does not see.
bool lies_over(const TileCpp& a, const TileCpp& b) {
    const double turn = a.ez.dot(b.ez);
    if (std::abs(turn) <= 0.8660254037844386) return false;
    const Vec3 n = (a.ez + (turn > 0.0 ? 1.0 : -1.0) * b.ez).normalized();
    const Vec3 e1 = n.cross(Vec3(0.3, 0.5, 0.8)).normalized();
    const Vec3 e2 = n.cross(e1);
    auto top = [&](const TileCpp& t) {
        PathsD hulls;
        for (const Eigen::MatrixXd& p : t.parts) {
            std::vector<Vec2> pts;
            for (int k = 0; k < p.rows(); ++k) {
                const Vec3 q = p.row(k).transpose();
                if ((q - t.c).dot(t.ez) > 0.0) pts.emplace_back(q.dot(e1), q.dot(e2));
            }
            if (pts.size() < 3) continue;
            const Ring h = convex_hull(pts);
            if (h.size() >= 3) hulls.push_back(path_of(oriented(h, true)));
        }
        return unite(hulls);
    };
    return std::abs(area(intersect(top(a), top(b)))) > 5e-4;
}

}  // namespace

// ======================================================================================================================
// QuadBrickLayer
// ======================================================================================================================

QuadBrickLayer::QuadBrickLayer(const Eigen::MatrixXd& X, const std::vector<QuadBrickCells>& groups,
                               const std::vector<PolyWithHoles2D>& region, const SmoothOffsetGridCpp& surf,
                               const std::vector<TileCpp>& lower, double gap, int iters,
                               const std::vector<PolyWithHoles2D>& held, const QuadBrickSizes& sizes)
    : X(X), groups(groups), region(region), surf(surf), lower(lower), gap(gap), iters(iters), held(held), sizes(sizes) {

    // singular points: the vertices where other than four quads meet
    const std::vector<bool> singular = compute_singular();

    // rocking and bent bricks: a brick that would rock on its bed, or whose long side bends round a singular vertex,
    // as two half bats on its own two quads
    const std::vector<QuadBrickCells> cells = compute_split(singular);

    // laid: a frame and an outline per cell touching the region, fitted at the singular points
    std::vector<Laid> laid = compute_laid(cells, singular);

    // settled: bricks and halves into even joints, side by side ones turned parallel
    compute_settled(laid);

    // closers: their cell less every neighbouring tile grown by a joint
    compute_closers(laid);

    // made: the tiles cut exactly at the outline, each with the blank it is cut from
    std::vector<TileCpp> tiles;
    std::vector<std::string> kinds;
    std::vector<Blank> blanks;
    compute_made(laid, tiles, kinds, blanks);

    // bedded: every tile rested on its bed and seated above the layer below, those that cannot lie left out
    compute_bedded(tiles, kinds, blanks);

    // bevelled: a tile still closer than 5.2 mm to the layer below cut to 5.5 mm off it
    compute_bevelled(tiles);

    // fitted: cut back in 3D where still tighter than step 4 accepts
    compute_fitted(tiles, kinds);

    // unclashed: of two pieces closer than 1 mm the smaller cut back or dropped
    compute_unclashed(tiles, kinds);

    // pockets: closers where a piece worth cutting fits
    compute_pockets(tiles, kinds);

    // loose closers left out
    compute_loose(tiles, kinds);

    _tiles = std::move(tiles);
    _kinds = std::move(kinds);
}

std::vector<bool> QuadBrickLayer::compute_singular() const {
    std::unordered_map<int64_t, int> halfedges;
    std::vector<int> valence(X.rows(), 0);
    int face = 0;
    auto add = [&](const std::vector<int>& f) {
        for (size_t i = 0; i < f.size(); ++i) {
            halfedges[(static_cast<int64_t>(f[i]) << 32) | static_cast<uint32_t>(f[(i + 1) % f.size()])] = face;
            valence[f[i]] += 1;
        }
        ++face;
    };
    for (const QuadBrickCells& g : groups) {
        for (int r = 0; r < g.cells.rows(); ++r) {
            if (g.kind == "brick") {
                const int u = g.cells(r, 0), v = g.cells(r, 1), a = g.cells(r, 2), b = g.cells(r, 3), c = g.cells(r, 4),
                          d = g.cells(r, 5);
                add({b, u, v, a});
                add({u, c, d, v});
            } else {
                std::vector<int> f(g.cells.cols());
                for (int k = 0; k < g.cells.cols(); ++k) f[k] = g.cells(r, k);
                add(f);
            }
        }
    }
    std::vector<bool> boundary(X.rows(), false);
    for (const auto& [key, f] : halfedges) {
        const int a = static_cast<int>(key >> 32), b = static_cast<int>(key & 0xFFFFFFFF);
        if (!halfedges.count((static_cast<int64_t>(b) << 32) | static_cast<uint32_t>(a))) boundary[a] = boundary[b] = true;
    }
    std::vector<bool> singular(X.rows(), false);
    for (int i = 0; i < X.rows(); ++i) singular[i] = !boundary[i] && valence[i] > 0 && valence[i] != 4;
    return singular;
}

std::vector<QuadBrickCells> QuadBrickLayer::compute_split(const std::vector<bool>& singular) const {
    std::vector<QuadBrickCells> laid;
    std::vector<std::array<int, 4>> split;
    for (const QuadBrickCells& g : groups) {
        if (g.kind != "brick") {
            laid.push_back(g);
            continue;
        }
        std::vector<int> keep;
        for (int r = 0; r < g.cells.rows(); ++r) {
            std::vector<int> idx(6);
            for (int k = 0; k < 6; ++k) idx[k] = g.cells(r, k);
            const Eigen::MatrixXd P = rows_of(X, idx);
            const Eigen::Matrix<double, 3, 2> R = best_frame(P, g.tmpl);
            const Vec3 c = lift(surf, P.colwise().mean().transpose());
            const Vec3 ez = normal(surf, c);
            const Vec3 ex = (R.col(0) - R.col(0).dot(ez) * ez).normalized();
            const bool rocks = rocking(surf, c, ex, ez, sizes.tile_l, sizes.tile_w) > sizes.rock || singular[idx[0]] ||
                               singular[idx[1]];
            if (rocks) {
                split.push_back({idx[3], idx[0], idx[1], idx[2]});
                split.push_back({idx[0], idx[4], idx[5], idx[1]});
            } else {
                keep.push_back(r);
            }
        }
        QuadBrickCells kept{g.kind, Eigen::MatrixXi(static_cast<long>(keep.size()), 6), g.tmpl};
        for (size_t i = 0; i < keep.size(); ++i) kept.cells.row(static_cast<long>(i)) = g.cells.row(keep[i]);
        laid.push_back(kept);
    }
    if (!split.empty()) {
        Eigen::MatrixXi more(static_cast<long>(split.size()), 4);
        for (size_t i = 0; i < split.size(); ++i) {
            for (int k = 0; k < 4; ++k) more(static_cast<long>(i), k) = split[i][k];
        }
        auto halves = std::find_if(laid.begin(), laid.end(), [](const QuadBrickCells& g) { return g.kind == "half"; });
        if (halves != laid.end()) {
            Eigen::MatrixXi both(halves->cells.rows() + more.rows(), 4);
            both << halves->cells, more;
            halves->cells = both;
        } else {
            Eigen::MatrixXd half(4, 2);
            half << -1, -1, 1, -1, 1, 1, -1, 1;
            laid.push_back({"half", more, 0.5 * sizes.cell * half});
        }
    }
    laid.erase(std::remove_if(laid.begin(), laid.end(), [](const QuadBrickCells& g) { return g.cells.rows() == 0; }),
               laid.end());
    return laid;
}

std::vector<QuadBrickLayer::Laid> QuadBrickLayer::compute_laid(const std::vector<QuadBrickCells>& cells,
                                                               const std::vector<bool>& singular) const {
    const PathsD domain = paths_of(region);
    const PathsD hold = paths_of(held);
    std::set<std::pair<int, int>> closer_sides;
    for (const QuadBrickCells& g : cells) {
        if (g.kind != "closer") continue;
        for (int r = 0; r < g.cells.rows(); ++r) {
            for (int k = 0; k < g.cells.cols(); ++k) {
                const int a = g.cells(r, k), b = g.cells(r, (k + 1) % g.cells.cols());
                closer_sides.insert({std::min(a, b), std::max(a, b)});
            }
        }
    }
    const std::vector<Vec2> unit_square{{-0.5, -0.5}, {0.5, -0.5}, {0.5, 0.5}, {-0.5, 0.5}};
    std::vector<Laid> laid;
    for (const QuadBrickCells& g : cells) {
        const bool brick = g.kind == "brick";
        const double L = brick ? sizes.tile_l : sizes.half_l;
        const long n = g.cells.rows();
        std::vector<Laid> mine(n);
        std::vector<char> made(n, 0);
#pragma omp parallel for schedule(dynamic, 16)
        for (long r = 0; r < n; ++r) {
            std::vector<int> idx(g.cells.cols());
            for (int k = 0; k < g.cells.cols(); ++k) idx[k] = g.cells(r, k);
            const Eigen::MatrixXd P = rows_of(X, idx);
            const Eigen::Matrix<double, 3, 2> R = best_frame(P, g.tmpl);
            Vec3 c = lift(surf, P.colwise().mean().transpose());
            const Vec3 ez = normal(surf, c);
            std::vector<int> ring = idx;
            if (brick) ring = {idx[3], idx[0], idx[4], idx[5], idx[1], idx[2]};
            Ring outline;
            for (int v : ring) outline.emplace_back(X(v, 0), X(v, 1));
            const PathsD cell_plan = valid(outline);
            const double cell_area = std::abs(area(cell_plan));
            const double in_area = std::abs(area(intersect(cell_plan, domain)));
            if (in_area <= 1e-12) continue;
            const bool inside = cell_area - in_area < 1e-10;
            Vec3 ex = (R.col(0) - R.col(0).dot(ez) * ez).normalized();
            Vec3 ey = ez.cross(ex);
            const bool in_zone = !hold.empty() && contains(hold, c.head<2>());
            bool at_singular = false;
            if (g.kind != "closer" && inside && !in_zone) {
                double zmin = std::numeric_limits<double>::max();
                for (int v : ring) zmin = std::min(zmin, X(v, 2));
                if (zmin > 0.03) {
                    for (size_t k = 0; k < ring.size() && !at_singular; ++k) {
                        const int a = ring[k], b = ring[(k + 1) % ring.size()];
                        at_singular = singular[a] || closer_sides.count({std::min(a, b), std::max(a, b)}) > 0;
                    }
                }
            }
            Laid one;
            one.kind = g.kind;
            Ring local;
            for (int v : ring) {
                const Vec3 d = X.row(v).transpose() - c;
                local.emplace_back(d.dot(ex), d.dot(ey));
            }
            if (g.kind == "closer") {
                one.shape = local;
            } else if (at_singular) {
                // a cell at a singular point: the cell less half a joint all round, as much of it as its tile covers,
                // laid whole where less than fit_cut of it stands out of the cell, else cut to it
                const Part cell = largest(buffer(valid(local), -0.5 * gap));
                Part piece;
                Vec2 centre(0.0, 0.0), axis(1.0, 0.0);
                if (!cell.empty()) {
                    for (int step = 0; step < 60; ++step) {
                        const double a = step * 3.0 * M_PI / 180.0;
                        const Vec2 du(std::cos(a), std::sin(a)), dv(-std::sin(a), std::cos(a));
                        double u0 = 1e9, u1 = -1e9, v0 = 1e9, v1 = -1e9;
                        for (const PointD& p : cell.outer) {
                            const Vec2 q(p.x, p.y);
                            u0 = std::min(u0, q.dot(du));
                            u1 = std::max(u1, q.dot(du));
                            v0 = std::min(v0, q.dot(dv));
                            v1 = std::max(v1, q.dot(dv));
                        }
                        const Vec2 o(0.5 * (u0 + u1), 0.5 * (v0 + v1));
                        Ring rect;
                        for (const Vec2& s : unit_square) {
                            const Vec2 q = o + Vec2(s.x() * L, s.y() * sizes.tile_w);
                            rect.push_back(q.x() * du + q.y() * dv);
                        }
                        const Part cover = largest(intersect(cell.paths(), PathsD{path_of(rect)}));
                        if (cover.area > piece.area) {
                            piece = cover;
                            centre = o.x() * du + o.y() * dv;
                            axis = du;
                        }
                    }
                }
                if (piece.area < 5e-4) continue;
                if (piece.area > (1.0 - sizes.fit_cut) * L * sizes.tile_w) {
                    c = c + centre.x() * ex + centre.y() * ey;
                    ex = axis.x() * ex + axis.y() * ey;
                    for (const Vec2& s : unit_square) one.shape.emplace_back(s.x() * L, s.y() * sizes.tile_w);
                } else {
                    one.shape = ring_of(piece.outer);
                    one.kind = "fitted";
                }
            } else {
                for (const Vec2& s : unit_square) one.shape.emplace_back(s.x() * L, s.y() * sizes.tile_w);
            }
            one.c = c;
            one.ex = ex;
            one.ez = ez;
            one.edge = !inside;
            one.fixed = in_zone || at_singular;
            mine[r] = one;
            made[r] = 1;
        }
        for (long r = 0; r < n; ++r) {
            if (made[r]) laid.push_back(std::move(mine[r]));
        }
    }
    return laid;
}

void QuadBrickLayer::compute_settled(std::vector<Laid>& laid) const {
    // the bricks, halves and fitted tiles (held as their convex outline); closers are cut later to what is left
    std::vector<int> m;
    for (size_t i = 0; i < laid.size(); ++i) {
        if (laid[i].kind != "closer") m.push_back(static_cast<int>(i));
    }
    const int n = static_cast<int>(m.size());
    if (n == 0) return;
    std::vector<Ring> S(n);
    std::vector<Vec3> c(n), ex(n), ez(n), c0(n);
    std::vector<bool> fixed(n), hold(n);
    std::vector<double> radius(n, 0.0);
    for (int i = 0; i < n; ++i) {
        const Laid& t = laid[m[i]];
        S[i] = t.kind == "fitted" ? convex_hull(t.shape) : t.shape;
        c[i] = c0[i] = t.c;
        ex[i] = t.ex;
        ez[i] = t.ez;
        fixed[i] = t.fixed;
        hold[i] = t.edge || t.fixed;
        for (const Vec2& p : S[i]) radius[i] = std::max(radius[i], p.norm());
    }
    const double reach = 0.025, anchor = 0.01, rmax = *std::max_element(radius.begin(), radius.end());
    const int pull_until = static_cast<int>(0.75 * iters);
    const double T = sizes.tile_t;
    std::vector<std::pair<int, int>> pairs;
    for (int it = 0; it < iters; ++it) {
        if (it % 25 == 0) {
            pairs.clear();
            for (const auto& [i, j] : PointGrid(c, 2.0 * rmax + reach).pairs(2.0 * rmax + reach)) {
                if ((c[i] - c[j]).norm() < radius[i] + radius[j] + reach) pairs.emplace_back(i, j);
            }
        }
        const long np = static_cast<long>(pairs.size());
        std::vector<double> push(np, 0.0), pull(np, 0.0), delta(np, 0.0);
        std::vector<char> facing(np, 0), aligning(np, 0);
        std::vector<Vec3> d3(np, Vec3::Zero());
#pragma omp parallel for schedule(static)
        for (long p = 0; p < np; ++p) {
            const int I = pairs[p].first, J = pairs[p].second;
            const Vec3 eyI = ez[I].cross(ex[I]), eyJ = ez[J].cross(ex[J]);
            const Vec3 nrm = (ez[I] + ez[J]).normalized();
            const Vec3 e1 = (ex[I] - ex[I].dot(nrm) * nrm).normalized();
            const Vec3 e2 = nrm.cross(e1);
            const Vec3 o = 0.5 * (c[I] + c[J]);
            auto flat = [&](int t, const Vec3& eyt) {
                Ring out;
                for (const Vec2& s : S[t]) {
                    const Vec3 q = c[t] + s.x() * ex[t] + s.y() * eyt - o;
                    out.emplace_back(q.dot(e1), q.dot(e2));
                }
                return out;
            };
            const Ring A = flat(I, eyI), B = flat(J, eyJ);
            double best = -1e3, best_ab = 0.0, best_ba = 0.0;
            Vec2 axis(1.0, 0.0);
            for (const Ring* outline : {&A, &B}) {
                for (size_t k = 0; k < outline->size(); ++k) {
                    const Vec2 d = (*outline)[(k + 1) % outline->size()] - (*outline)[k];
                    Vec2 ax(d.y(), -d.x());
                    if (ax.norm() <= 1e-9) continue;
                    ax.normalize();
                    double amin = 1e3, amax = -1e3, bmin = 1e3, bmax = -1e3;
                    for (const Vec2& q : A) {
                        amin = std::min(amin, q.dot(ax));
                        amax = std::max(amax, q.dot(ax));
                    }
                    for (const Vec2& q : B) {
                        bmin = std::min(bmin, q.dot(ax));
                        bmax = std::max(bmax, q.dot(ax));
                    }
                    const double sab = bmin - amax, sba = amin - bmax;
                    if (std::max(sab, sba) > best) {
                        best = std::max(sab, sba);
                        best_ab = sab;
                        best_ba = sba;
                        axis = ax;
                    }
                }
            }
            const double s = best;
            const Vec2 direction = axis * (best_ab >= best_ba ? 1.0 : -1.0);
            const Vec2 side(-axis.y(), axis.x());
            double ta0 = 1e3, ta1 = -1e3, tb0 = 1e3, tb1 = -1e3;
            for (const Vec2& q : A) {
                ta0 = std::min(ta0, q.dot(side));
                ta1 = std::max(ta1, q.dot(side));
            }
            for (const Vec2& q : B) {
                tb0 = std::min(tb0, q.dot(side));
                tb1 = std::max(tb1, q.dot(side));
            }
            facing[p] = std::min(ta1, tb1) - std::max(ta0, tb0) > 0.020;
            const double tilt = std::sqrt(std::clamp(0.5 * (1.0 - ez[I].dot(ez[J])), 0.0, 1.0));
            const double need = gap + T * tilt;
            push[p] = std::max(need - s, 0.0);
            pull[p] = (facing[p] && s > need + 0.001 && s < reach && it < pull_until) ? s - need - 0.0005 : 0.0;
            d3[p] = direction.x() * e1 + direction.y() * e2;
            const double theta = std::atan2(ex[J].dot(e2), ex[J].dot(e1));
            double dl = std::fmod(theta + 0.25 * M_PI, 0.5 * M_PI);
            if (dl < 0.0) dl += 0.5 * M_PI;
            delta[p] = dl - 0.25 * M_PI;
            aligning[p] = facing[p] && std::abs(delta[p]) < 12.0 * M_PI / 180.0 && s < reach && it < pull_until;
        }
        double push_max = 0.0, pull_max = 0.0;
        for (long p = 0; p < np; ++p) {
            push_max = std::max(push_max, push[p]);
            pull_max = std::max(pull_max, pull[p]);
        }
        if (push_max < 1e-5 && (it >= pull_until || pull_max < 1e-4)) break;

        std::vector<Vec3> move(n, Vec3::Zero());
        std::vector<int> count(n, 0), turns(n, 0);
        std::vector<double> turn(n, 0.0);
        for (long p = 0; p < np; ++p) {
            const int I = pairs[p].first, J = pairs[p].second;
            const double push_i = (fixed[I] && !fixed[J]) ? 0.0 : (fixed[J] && !fixed[I]) ? 1.0 : 0.5;
            const double push_j = (fixed[J] && !fixed[I]) ? 0.0 : (fixed[I] && !fixed[J]) ? 1.0 : 0.5;
            const double share_i = hold[I] ? 0.0 : hold[J] ? 1.0 : 0.5;
            const double share_j = hold[J] ? 0.0 : hold[I] ? 1.0 : 0.5;
            move[J] += d3[p] * (push_j * push[p] - share_j * pull[p]);
            move[I] -= d3[p] * (push_i * push[p] - share_i * pull[p]);
            if (push[p] > 0.0 || pull[p] > 0.0) {
                count[I] += 1;
                count[J] += 1;
            }
            if (aligning[p]) {
                if (!hold[I]) turn[I] += 0.5 * delta[p];
                if (!hold[J]) turn[J] -= 0.5 * delta[p];
                turns[I] += 1;
                turns[J] += 1;
            }
        }
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i) {
            c[i] = project(surf, c[i] + move[i] / std::max(count[i], 1) - anchor * (c[i] - c0[i]));
            ez[i] = normal(surf, c[i]);
            const double a = 0.5 * turn[i] / std::max(turns[i], 1);
            const Vec3 ey = ez[i].cross(ex[i]);
            Vec3 e = std::cos(a) * ex[i] + std::sin(a) * ey;
            e -= e.dot(ez[i]) * ez[i];
            ex[i] = e.normalized();
        }
    }
    for (int i = 0; i < n; ++i) {
        laid[m[i]].c = c[i];
        laid[m[i]].ex = ex[i];
        laid[m[i]].ez = ez[i];
    }
}

void QuadBrickLayer::compute_closers(std::vector<Laid>& laid) const {
    std::vector<Vec3> centres;
    for (const Laid& t : laid) centres.push_back(t.c);
    const PointGrid grid(centres, 0.25);
    const long n = static_cast<long>(laid.size());
    std::vector<Ring> shapes(n);
#pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < n; ++i) {
        const Laid& t = laid[i];
        if (t.kind != "closer") continue;
        const Vec3 ey = t.ez.cross(t.ex);
        PathsD piece = valid(t.shape);
        for (int j : grid.ball(t.c, sizes.tile_l + 1.5 * sizes.cell)) {
            const Laid& o = laid[j];
            if (o.kind == "closer") continue;
            const Vec3 oy = o.ez.cross(o.ex);
            Ring neighbour;
            for (const Vec2& s : o.shape) {
                const Vec3 q = o.c + s.x() * o.ex + s.y() * oy - t.c;
                neighbour.emplace_back(q.dot(t.ex), q.dot(ey));
            }
            const double tilt = std::sqrt(std::max(0.0, 0.5 * (1.0 - t.ez.dot(o.ez))));
            piece = subtract(piece, buffer(valid(neighbour), gap + sizes.tile_t * tilt + 0.0005));
        }
        const Part part = largest(piece);
        shapes[i] = part.area > 5e-4 ? ring_of(part.outer) : Ring();
    }
    for (long i = 0; i < n; ++i) {
        if (laid[i].kind == "closer") laid[i].shape = shapes[i];
    }
}

std::vector<TileCpp> QuadBrickLayer::remake(const Blank& blank, const Vec3& c, const Vec3& ex, const Vec3& ey,
                                            const Vec3& ez) const {
    if (!blank.outline) {
        return make_tile_cpp(c, ex, ey, ez, blank.plan, blank.length, blank.width, sizes.tile_t, blank.min_frac, true);
    }
    const Ring hull = convex_hull(blank.ring);
    std::vector<Ring> flats;
    if (std::abs(ring_area(hull)) - std::abs(ring_area(blank.ring)) < 1e-5) flats.push_back(hull);
    else flats = triangles(blank.ring);
    std::vector<Eigen::MatrixXd> parts;
    for (const Ring& q : flats) {
        if (q.size() < 3 || std::abs(ring_area(q)) <= 1e-7) continue;
        Eigen::MatrixXd part(2 * q.size(), 3);
        for (size_t k = 0; k < q.size(); ++k) {
            const Vec3 f = c + q[k].x() * ex + q[k].y() * ey;
            part.row(static_cast<long>(k)) = (f - 0.5 * sizes.tile_t * ez).transpose();
            part.row(static_cast<long>(q.size() + k)) = (f + 0.5 * sizes.tile_t * ez).transpose();
        }
        parts.push_back(part);
    }
    if (parts.empty()) return {};
    TileCpp frame;
    frame.c = c;
    frame.ex = ex;
    frame.ey = ey;
    frame.ez = ez;
    frame.layer = 3;
    frame.group = "closer";
    return {tile_from_parts(frame, parts)};
}

void QuadBrickLayer::compute_made(const std::vector<Laid>& laid, std::vector<TileCpp>& tiles,
                                  std::vector<std::string>& kinds, std::vector<Blank>& blanks) const {
    const PathsD domain = paths_of(region);
    auto plan_blank = [&](const std::vector<Part>& plan, const Vec2& xy) {
        Blank blank;
        std::vector<Vec2> pts;
        for (const Part& part : plan) {
            for (const PointD& p : part.outer) pts.emplace_back(p.x, p.y);
        }
        double size = 0.0;
        for (const Vec2& p : convex_hull(pts)) size = std::max(size, (p - xy).norm());
        blank.plan = polys_of(plan);
        blank.length = blank.width = 2.0 * size + 0.05;
        blank.min_frac = 0.0;
        return blank;
    };
    const long n = static_cast<long>(laid.size());
    std::vector<std::vector<std::tuple<TileCpp, std::string, Blank>>> out(n);
#pragma omp parallel for schedule(dynamic, 8)
    for (long i = 0; i < n; ++i) {
        const Laid& t = laid[i];
        if (t.shape.empty()) continue;
        const Vec3 ey = t.ez.cross(t.ex);
        Blank blank;
        if (t.kind == "closer") {
            Ring plan_ring;
            for (const Vec2& s : t.shape) plan_ring.push_back((t.c + s.x() * t.ex + s.y() * ey).head<2>());
            const PathsD plan = intersect(valid(plan_ring), domain);
            if (std::abs(area(plan)) < 5e-5) continue;
            blank = plan_blank(parts_of(plan), t.c.head<2>());
        } else if (t.kind == "fitted") {
            blank.outline = true;
            blank.ring = t.shape;
        } else {
            blank.plan = region;
            blank.length = t.kind == "brick" ? sizes.tile_l : sizes.half_l;
            blank.width = sizes.tile_w;
            blank.min_frac = 0.0018;
        }
        const std::vector<TileCpp> made = remake(blank, t.c, t.ex, ey, t.ez);
        for (TileCpp tile : made) {
            Blank tile_blank = blank;
            if (made.size() > 1) {
                // a tile cut in two by a crease slit: each piece laid on the tangent plane of its own side, cut to its
                // own plan
                PathsD hulls;
                for (const Eigen::MatrixXd& p : tile.parts) {
                    std::vector<Vec2> pts;
                    for (int k = 0; k < p.rows(); ++k) pts.emplace_back(p(k, 0), p(k, 1));
                    hulls.push_back(path_of(oriented(convex_hull(pts), true)));
                }
                const std::vector<Part> plan = parts_of(unite(hulls));
                if (plan.empty()) continue;
                Vec2 centroid(0.0, 0.0);
                double total = 0.0;
                for (const Part& part : plan) {
                    const Ring r = ring_of(part.outer);
                    const double a = ring_area(r);
                    Vec2 cg(0.0, 0.0);
                    for (size_t k = 0; k < r.size(); ++k) {
                        const Vec2& p = r[k];
                        const Vec2& q = r[(k + 1) % r.size()];
                        cg += (p + q) * (p.x() * q.y() - q.x() * p.y());
                    }
                    centroid += cg / 6.0;
                    total += a;
                }
                centroid /= total;
                PathsD plan_paths;
                for (const Part& part : plan) {
                    const PathsD p = part.paths();
                    plan_paths.insert(plan_paths.end(), p.begin(), p.end());
                }
                const Vec2 xy = contains(plan_paths, centroid) ? centroid : inner_point(plan[0]);
                const Vec3 p3(xy.x(), xy.y(), 0.0);
                const Vec3 pc = lift(surf, p3), pz = normal(surf, p3);
                const Vec3 px = (t.ex - t.ex.dot(pz) * pz).normalized();
                tile_blank = plan_blank(plan, xy);
                const std::vector<TileCpp> pieces = make_tile_cpp(pc, px, pz.cross(px), pz, tile_blank.plan,
                                                                  tile_blank.length, tile_blank.width, sizes.tile_t,
                                                                  tile_blank.min_frac, true);
                if (pieces.empty()) continue;
                tile = *std::max_element(pieces.begin(), pieces.end(), [](const TileCpp& a, const TileCpp& b) {
                    return a.verts.rows() < b.verts.rows();
                });
            }
            tile.layer = 3;
            tile.group = t.kind;
            out[i].emplace_back(tile, t.kind, tile_blank);
        }
    }
    for (long i = 0; i < n; ++i) {
        for (auto& [tile, kind, blank] : out[i]) {
            tiles.push_back(std::move(tile));
            kinds.push_back(kind);
            blanks.push_back(std::move(blank));
        }
    }
}

TileCpp QuadBrickLayer::rest_on_bed(const TileCpp& tile, const Blank& blank) const {
    const Vec3 c = tile.c, ex = tile.ex, ey = tile.ey, ez = tile.ez;
    PathsD hulls;
    for (const Eigen::MatrixXd& p : tile.parts) {
        std::vector<Vec2> pts;
        for (int k = 0; k < p.rows(); ++k) {
            const Vec3 d = p.row(k).transpose() - c;
            pts.emplace_back(d.dot(ex), d.dot(ey));
        }
        const Ring h = convex_hull(pts);
        if (h.size() >= 3) hulls.push_back(path_of(oriented(h, true)));
    }
    const std::vector<Part> foot = parts_of(unite(hulls));
    if (foot.empty()) return tile;
    PathsD foot_paths;
    double u0 = 1e9, v0 = 1e9, u1 = -1e9, v1 = -1e9;
    for (const Part& part : foot) {
        for (const PointD& p : part.outer) {
            u0 = std::min(u0, p.x);
            u1 = std::max(u1, p.x);
            v0 = std::min(v0, p.y);
            v1 = std::max(v1, p.y);
        }
        const PathsD p = part.paths();
        foot_paths.insert(foot_paths.end(), p.begin(), p.end());
    }
    std::vector<Vec2> uv;
    for (double v = v0 + 0.008; v < v1; v += 0.02) {
        for (double u = u0 + 0.008; u < u1; u += 0.02) {
            if (contains(foot_paths, Vec2(u, v))) uv.emplace_back(u, v);
        }
    }
    if (foot.size() == 1) {
        for (const PointD& p : foot[0].outer) uv.emplace_back(p.x, p.y);
    }
    if (uv.size() < 4) return tile;
    Vec2 o(0.0, 0.0);
    for (const Vec2& q : uv) o += q;
    o /= static_cast<double>(uv.size());
    std::vector<double> h(uv.size());
    for (size_t k = 0; k < uv.size(); ++k) {
        const Vec3 P = c + uv[k].x() * ex + uv[k].y() * ey;
        h[k] = (lift(surf, P) - P).dot(ez);
        uv[k] -= o;
    }
    double t, a, b;
    if (!rest_plane(uv, h, t, a, b)) return tile;
    if (std::abs(t - a * o.x() - b * o.y()) < 2e-4 && std::abs(a) < 2e-3 && std::abs(b) < 2e-3) return tile;
    const Vec3 n = (ez - a * ex - b * ey).normalized();
    const Vec3 nx = (ex - ex.dot(n) * n).normalized();
    const Vec3 target = c + (t - a * o.x() - b * o.y()) * ez;
    const std::vector<TileCpp> pieces = remake(blank, target, nx, n.cross(nx), n);
    if (pieces.empty()) return tile;
    TileCpp rested = *std::min_element(pieces.begin(), pieces.end(), [&](const TileCpp& p, const TileCpp& q) {
        return (p.center - tile.center).norm() < (q.center - tile.center).norm();
    });
    rested.layer = tile.layer;
    rested.group = tile.group;
    return rested;
}

double QuadBrickLayer::lower_distance(const TileCpp& tile) const {
    double d = 1.0;
    for (const TileCpp& o : lower) {
        if ((o.center - tile.center).norm() > tile.radius + 0.12) continue;
        d = std::min(d, tile_distance_3d(tile, o));
    }
    return d;
}

bool QuadBrickLayer::seat(TileCpp& tile, const Blank& blank) const {
    for (int k = 0; k < 8; ++k) {
        const double d = lower_distance(tile);
        if (d >= 0.0055) break;
        const Vec3 dz = tile.ez * (0.006 - d);
        const std::vector<TileCpp> pieces = remake(blank, tile.c + dz, tile.ex, tile.ey, tile.ez);
        if (pieces.empty()) return false;
        const Vec3 target = tile.center + dz;
        TileCpp lifted = *std::min_element(pieces.begin(), pieces.end(), [&](const TileCpp& p, const TileCpp& q) {
            return (p.center - target).norm() < (q.center - target).norm();
        });
        lifted.layer = tile.layer;
        lifted.group = tile.group;
        tile = lifted;
    }
    return true;
}

void QuadBrickLayer::compute_bedded(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds,
                                    std::vector<Blank>& blanks) const {
    const long n = static_cast<long>(tiles.size());
    std::vector<TileCpp> rested(n), seated(n);
    std::vector<char> ok(n, 0);
#pragma omp parallel for schedule(dynamic, 8)
    for (long k = 0; k < n; ++k) {
        rested[k] = rest_on_bed(tiles[k], blanks[k]);
        seated[k] = rested[k];
        ok[k] = seat(seated[k], blanks[k]);
    }
    std::vector<TileCpp> kept;
    std::vector<std::string> kept_kinds;
    std::vector<Blank> kept_blanks;
    for (long k = 0; k < n; ++k) {
        if (!ok[k]) continue;
        const Vec3 C = rested[k].c;
        const double rest_lift = (C - lift(surf, C)).dot(normal(surf, C));
        const double tilt = std::acos(std::clamp(rested[k].ez.dot(tiles[k].ez), -1.0, 1.0)) * 180.0 / M_PI;
        if (tilt <= sizes.lie_tilt && rest_lift + (seated[k].c - C).norm() <= sizes.lie_lift) {
            kept.push_back(seated[k]);
            kept_kinds.push_back(kinds[k]);
            kept_blanks.push_back(blanks[k]);
        }
    }
    tiles = std::move(kept);
    kinds = std::move(kept_kinds);
    blanks = std::move(kept_blanks);
}

void QuadBrickLayer::compute_bevelled(std::vector<TileCpp>& tiles) const {
    const long n = static_cast<long>(tiles.size());
#pragma omp parallel for schedule(dynamic, 8)
    for (long k = 0; k < n; ++k) {
        for (const TileCpp& o : lower) {
            if ((o.center - tiles[k].center).norm() > tiles[k].radius + 0.12) continue;
            if (tile_distance_3d(tiles[k], o) < 0.0052) {
                TileCpp made;
                if (fit_cut(tiles[k], o, 0.0055, true, made)) tiles[k] = made;
            }
        }
    }
}

void QuadBrickLayer::compute_fitted(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds) const {
    auto need = [&](int i, int j) { return (tiles[i].is_cut || tiles[j].is_cut) ? 0.0034 : 0.0014; };
    auto smaller_first = [&](int i, int j) {
        const std::pair<int, double> a{kRank.at(kinds[i]), volume_of(tiles[i].verts)};
        const std::pair<int, double> b{kRank.at(kinds[j]), volume_of(tiles[j].verts)};
        return a <= b ? std::make_pair(i, j) : std::make_pair(j, i);
    };
    for (int round = 0; round < 4; ++round) {
        std::vector<Vec3> C;
        double rmax = 0.0;
        for (const TileCpp& t : tiles) {
            C.push_back(t.center);
            rmax = std::max(rmax, t.radius);
        }
        std::vector<std::pair<int, int>> tight;
        {
            const auto near = PointGrid(C, 2.0 * rmax + 0.004).pairs(2.0 * rmax + 0.004);
            std::vector<char> is_tight(near.size(), 0);
#pragma omp parallel for schedule(dynamic, 64)
            for (long p = 0; p < static_cast<long>(near.size()); ++p) {
                const auto [i, j] = near[p];
                if ((C[i] - C[j]).norm() >= tiles[i].radius + tiles[j].radius + 0.004) continue;
                is_tight[p] = tile_distance_3d(tiles[i], tiles[j]) < need(i, j);
            }
            for (size_t p = 0; p < near.size(); ++p) {
                if (is_tight[p]) tight.push_back(near[p]);
            }
        }
        if (tight.empty()) break;
        for (const auto& [i, j] : tight) {
            if (tile_distance_3d(tiles[i], tiles[j]) >= need(i, j)) continue;
            auto [k, o] = smaller_first(i, j);
            TileCpp made;
            bool cut = fit_cut(tiles[k], tiles[o], 0.0038, false, made);
            if (!cut) {
                std::swap(k, o);
                cut = fit_cut(tiles[k], tiles[o], 0.0038, false, made);
            }
            if (cut) tiles[k] = made;
        }
    }
}

void QuadBrickLayer::compute_unclashed(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds) const {
    for (int round = 0; round < 3; ++round) {
        std::vector<Vec3> C;
        double rmax = 0.0;
        for (const TileCpp& t : tiles) {
            C.push_back(t.center);
            rmax = std::max(rmax, t.radius);
        }
        std::vector<std::pair<int, int>> clashes;
        for (const auto& [i, j] : PointGrid(C, 2.0 * rmax + 0.002).pairs(2.0 * rmax + 0.002)) {
            if ((C[i] - C[j]).norm() < tiles[i].radius + tiles[j].radius + 0.002 &&
                tile_distance_3d(tiles[i], tiles[j]) < 0.001) {
                clashes.emplace_back(i, j);
            }
        }
        if (clashes.empty()) break;
        std::set<int> dropped;
        for (const auto& [i, j] : clashes) {
            if (dropped.count(i) || dropped.count(j) || tile_distance_3d(tiles[i], tiles[j]) >= 0.001) continue;
            const std::pair<int, double> a{kRank.at(kinds[i]), volume_of(tiles[i].verts)};
            const std::pair<int, double> b{kRank.at(kinds[j]), volume_of(tiles[j].verts)};
            const int k = a <= b ? i : j, o = a <= b ? j : i;
            TileCpp made;
            if (fit_cut(tiles[k], tiles[o], 0.0038, false, made)) tiles[k] = made;
            else dropped.insert(k);
        }
        std::vector<TileCpp> kept;
        std::vector<std::string> kept_kinds;
        for (size_t i = 0; i < tiles.size(); ++i) {
            if (dropped.count(static_cast<int>(i))) continue;
            kept.push_back(std::move(tiles[i]));
            kept_kinds.push_back(kinds[i]);
        }
        tiles = std::move(kept);
        kinds = std::move(kept_kinds);
    }
}

void QuadBrickLayer::compute_pockets(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds) const {
    const PathsD domain = paths_of(region);
    const double slip_area = sizes.tile_l * sizes.tile_w / 30.0;
    const PathsD boundary_band = subtract(buffer(domain, 0.05), buffer(domain, -0.02, true));

    // pass after pass until one closes nothing, as a mason fills a pocket: in every pocket left a piece of at most a
    // tile, on the pocket's middle and turned the way that covers more of it, checked against the laid tiles; the new
    // pieces checked against each other afterwards, so a pocket larger than a tile is closed piece by piece; a piece
    // that would lie over a tile is left out and its plan kept from later passes, which close the rest of its pocket
    PathsD blocked;
    for (int pass = 0; pass < 12; ++pass) {
        PathsD footprints;
        for (const TileCpp& t : tiles) {
            std::vector<Vec2> pts;
            for (int k = 0; k < t.verts.rows(); ++k) pts.emplace_back(t.verts(k, 0), t.verts(k, 1));
            const Ring h = convex_hull(pts);
            if (h.size() >= 3) footprints.push_back(path_of(oriented(h, true)));
        }
        const PathsD covered = unite(buffer(footprints, 0.004));
        const std::vector<Part> holes = parts_of(subtract(subtract(domain, covered), blocked));
        const int n_laid = static_cast<int>(tiles.size());
        std::vector<Vec3> centres;
        for (const TileCpp& t : tiles) centres.push_back(t.center);
        const PointGrid tree(centres, 0.25);

        const long nh = static_cast<long>(holes.size());
        std::vector<std::vector<TileCpp>> found(nh);
#pragma omp parallel for schedule(dynamic, 4)
        for (long hi = 0; hi < nh; ++hi) {
            const Part& hole = holes[hi];
            if (hole.area < 2e-4) continue;
            const PathsD hole_paths = hole.paths();
            const PathsD shrunk = buffer(hole_paths, -0.004);
            if (std::abs(area(shrunk)) <= 0.0) continue;
            const Part core = largest(shrunk);
            if (core.empty()) continue;
            const Vec2 xy = inner_point(core);
            const Vec3 p3(xy.x(), xy.y(), 0.0);
            const Vec3 c = lift(surf, p3), ez = normal(surf, p3);
            if (c.z() < 0.002) continue;
            int nearest = 0;
            double best = std::numeric_limits<double>::max();
            for (int j : tree.ball(c, 0.6)) {
                if ((centres[j] - c).norm() < best) {
                    best = (centres[j] - c).norm();
                    nearest = j;
                }
            }
            Vec3 ex = tiles[nearest].ex;
            ex = (ex - ex.dot(ez) * ez).normalized();
            const Vec3 ey = ez.cross(ex);
            std::vector<TileCpp> made;
            const bool at_outline = std::abs(area(intersect(hole_paths, boundary_band))) > 0.0;
            if (at_outline) {
                const Part piece = largest(buffer(hole_paths, -0.0025));
                const double slope = std::max(ez.z(), 0.2);
                if (!piece.empty() && piece.area / slope >= sizes.tile_l * sizes.tile_w / 30.0 &&
                    std::abs(area(buffer(piece.paths(), -0.5 * sizes.edge_width * slope))) > 0.0) {
                    // a tile on the pocket's middle, cut at the outline: along the nearest tile or turned, the way
                    // its plan covers more of the pocket
                    Vec3 bx = ex, by = ey;
                    double covered_most = -1.0;
                    for (int turn = 0; turn < 2; ++turn) {
                        const Vec3 ux = turn ? ey : ex, uy = turn ? Vec3(-ex) : ey;
                        Ring plan;
                        for (const Vec2& s : {Vec2(-1, -1), Vec2(1, -1), Vec2(1, 1), Vec2(-1, 1)}) {
                            const Vec3 q = c + 0.5 * s.x() * sizes.tile_l * ux + 0.5 * s.y() * sizes.tile_w * uy;
                            plan.emplace_back(q.x(), q.y());
                        }
                        const double a = std::abs(area(intersect(PathsD{path_of(oriented(plan, true))}, piece.paths())));
                        if (a > covered_most) {
                            covered_most = a;
                            bx = ux;
                            by = uy;
                        }
                    }
                    Blank blank;
                    blank.plan = polys_of({piece});
                    blank.length = sizes.tile_l;
                    blank.width = sizes.tile_w;
                    for (TileCpp tile : make_tile_cpp(c, bx, by, ez, blank.plan, blank.length, blank.width,
                                                      sizes.tile_t, 0.0, true)) {
                        tile.layer = 3;
                        tile.group = "closer";
                        TileCpp rested = rest_on_bed(tile, blank);
                        if (seat(rested, blank)) made.push_back(rested);
                    }
                }
            } else {
                std::vector<int> near;
                for (int j : tree.ball(c, 0.45)) {
                    if (j < n_laid) near.push_back(j);
                }
                Ring ring;
                const Ring outer = ring_of(hole.outer);
                for (size_t k = 0; k < outer.size(); ++k) {
                    const Vec2& a = outer[k];
                    const Vec2& b = outer[(k + 1) % outer.size()];
                    const int steps = std::max(1, static_cast<int>(std::ceil((b - a).norm() / 0.01)));
                    for (int s = 0; s < steps; ++s) ring.push_back(a + (b - a) * (static_cast<double>(s) / steps));
                }
                Ring local;
                for (const Vec2& p : ring) {
                    const Vec3 q = lift(surf, Vec3(p.x(), p.y(), 0.0)) - c;
                    local.emplace_back(q.dot(ex), q.dot(ey));
                }
                const PathsD pocket = buffer(valid(local), 0.025);
                PathsD neighbours;
                for (int j : near) {
                    for (const Eigen::MatrixXd& p : tiles[j].parts) {
                        std::vector<Vec2> pts;
                        for (int k = 0; k < p.rows(); ++k) {
                            const Vec3 d = p.row(k).transpose() - c;
                            pts.emplace_back(d.dot(ex), d.dot(ey));
                        }
                        const Ring h = convex_hull(pts);
                        if (h.size() >= 3) neighbours.push_back(path_of(oriented(h, true)));
                    }
                }
                PathsD piece = subtract(pocket, buffer(unite(neighbours), 0.006));
                for (int attempt = 0; attempt < 3; ++attempt) {
                    // the open part of the pocket within a tile on the frame's middle, along the nearest tile or turned,
                    // the way that covers more; within a half where no whole tile's piece lies flat on the surface
                    Part open_part;
                    Ring outline;
                    double rise = 0.0;
                    for (const double length : {sizes.tile_l, sizes.half_l}) {
                        for (int turn = 0; turn < 2; ++turn) {
                            const double hu = 0.5 * (turn ? sizes.tile_w : length);
                            const double hv = 0.5 * (turn ? length : sizes.tile_w);
                            const PathsD tile_rect{
                                path_of(Ring{Vec2(-hu, -hv), Vec2(hu, -hv), Vec2(hu, hv), Vec2(-hu, hv)})};
                            const PathsD cut = intersect(piece, tile_rect);
                            const PathsD opened = buffer(buffer(cut, -0.5 * kSlip), 0.5 * kSlip - 0.0005);
                            const Part part = largest(intersect(opened, cut));
                            if (part.empty() || part.area <= open_part.area) continue;
                            const Ring part_outline = ring_of(Clipper2Lib::SimplifyPath(part.outer, 0.001, true));
                            if (part_outline.size() < 3) continue;
                            double part_rise = 0.0;
                            for (const Vec2& q : part_outline) {
                                const Vec3 P = c + q.x() * ex + q.y() * ey;
                                part_rise = std::max(part_rise, (lift(surf, P) - P).dot(ez));
                            }
                            if (part_rise > sizes.lie_lift) continue;
                            open_part = part;
                            outline = part_outline;
                            rise = part_rise;
                        }
                        if (!open_part.empty()) break;
                    }
                    if (open_part.empty() || open_part.area < slip_area) break;
                    if (std::abs(ring_area(outline)) < slip_area) break;
                    Blank blank;
                    blank.outline = true;
                    blank.ring = outline;
                    std::vector<TileCpp> made_piece = remake(blank, c + rise * ez, ex, ey, ez);
                    if (made_piece.empty()) break;
                    TileCpp tile = made_piece[0];
                    const double low = lower_distance(tile);
                    if (low < 0.0055) tile = remake(blank, c + (rise + 0.006 - low) * ez, ex, ey, ez)[0];
                    double clear = 1.0;
                    for (int j : tree.ball(c, 0.45)) clear = std::min(clear, tile_distance_3d(tile, tiles[j]));
                    if (clear >= 0.003) {
                        made.push_back(tile);
                        break;
                    }
                    piece = buffer(PathsD{open_part.outer}, -(0.0045 - clear));
                }
            }
            found[hi] = made;
        }
        int added = 0, blocked_now = 0;
        for (long hi = 0; hi < nh; ++hi) {
            for (const TileCpp& tile : found[hi]) {
                double clear = 1.0;
                bool over = false;
                for (size_t j = 0; j < tiles.size(); ++j) {
                    const double apart = (tiles[j].center - tile.center).norm();
                    if (apart < 0.45 + tile.radius) clear = std::min(clear, tile_distance_3d(tile, tiles[j]));
                    if (apart < tiles[j].radius + tile.radius && !over) over = lies_over(tile, tiles[j]);
                }
                if (clear >= 0.003 && !over) {
                    tiles.push_back(tile);
                    kinds.push_back("closer");
                    ++added;
                } else if (over) {
                    std::vector<Vec2> pts;
                    for (int k = 0; k < tile.verts.rows(); ++k) pts.emplace_back(tile.verts(k, 0), tile.verts(k, 1));
                    const Ring h = convex_hull(pts);
                    if (h.size() >= 3) {
                        blocked.push_back(path_of(oriented(h, true)));
                        ++blocked_now;
                    }
                }
            }
        }
        if (added == 0 && blocked_now == 0) break;
    }
}

void QuadBrickLayer::compute_loose(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds) const {
    std::vector<TileCpp> kept;
    std::vector<std::string> kept_kinds;
    for (size_t k = 0; k < tiles.size(); ++k) {
        double off = 0.0;
        if (kinds[k] == "closer") {
            for (int i = 0; i < tiles[k].verts.rows(); ++i) {
                const Vec3 v = tiles[k].verts.row(i).transpose();
                off = std::max(off, std::abs((v - lift(surf, v)).dot(normal(surf, v))));
            }
        }
        if (off <= 0.030) {
            kept.push_back(std::move(tiles[k]));
            kept_kinds.push_back(kinds[k]);
        }
    }
    tiles = std::move(kept);
    kinds = std::move(kept_kinds);
}

std::pair<std::vector<TileCpp>, std::vector<std::string>> lay_quad_bricks_cpp(
    const Eigen::MatrixXd& X, const std::vector<QuadBrickCells>& groups, const std::vector<PolyWithHoles2D>& region,
    const SmoothOffsetGridCpp& surf, const std::vector<TileCpp>& lower, double gap, int iters,
    const std::vector<PolyWithHoles2D>& held, const QuadBrickSizes& sizes) {
    const QuadBrickLayer layer(X, groups, region, surf, lower, gap, iters, held, sizes);
    return {layer.tiles(), layer.kinds()};
}

}  // namespace mada
