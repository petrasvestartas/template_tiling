#include "shell_cgal.hpp"

#include <CGAL/Exact_predicates_inexact_constructions_kernel.h>
#include <CGAL/Constrained_Delaunay_triangulation_2.h>
#include <CGAL/Triangulation_vertex_base_with_info_2.h>
#include <Eigen/SparseCholesky>
#include <algorithm>
#include <cmath>
#include <map>

namespace mada {

namespace {

// Piegl & Tiller NURBS Book Alg A2.3: cubic (p=3) B-spline basis functions and derivatives up to order 2
inline int find_span_cubic(const Eigen::VectorXd& U, double u) {
    const int n = static_cast<int>(U.size()) - 5; // max control index = nu - 1
    if (u >= U[n + 1]) return n;
    if (u <= U[3]) return 3;
    int low = 3, high = n + 1;
    int mid = (low + high) / 2;
    while (u < U[mid] || u >= U[mid + 1]) {
        if (u < U[mid]) high = mid;
        else low = mid;
        mid = (low + high) / 2;
    }
    return mid;
}

inline void cubic_ders_basis(const Eigen::VectorXd& U, double u_in, int& span, double ders[3][4]) {
    const double u_lo = U[3] + 1e-12;
    const double u_hi = U[U.size() - 4] - 1e-12;
    const double u = std::clamp(u_in, u_lo, u_hi);
    span = find_span_cubic(U, u);

    double ndu[4][4] = {};
    double left[4] = {}, right[4] = {};
    ndu[0][0] = 1.0;
    for (int j = 1; j <= 3; ++j) {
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
    for (int j = 0; j <= 3; ++j) ders[0][j] = ndu[j][3];

    double a[2][4] = {};
    for (int r = 0; r <= 3; ++r) {
        int s1 = 0, s2 = 1;
        a[0][0] = 1.0;
        for (int k = 1; k <= 2; ++k) {
            double d = 0.0;
            int rk = r - k;
            int pk = 3 - k;
            if (r >= k) {
                a[s2][0] = a[s1][0] / ndu[pk + 1][rk];
                d = a[s2][0] * ndu[rk][pk];
            }
            int j1 = (rk >= -1) ? 1 : -rk;
            int j2 = (r - 1 <= pk) ? (k - 1) : (3 - r);
            for (int j = j1; j <= j2; ++j) {
                a[s2][j] = (a[s1][j] - a[s1][j - 1]) / ndu[pk + 1][rk + j];
                d += a[s2][j] * ndu[rk + j][pk];
            }
            if (r <= pk) {
                a[s2][k] = -a[s1][k - 1] / ndu[pk + 1][r];
                d += a[s2][k] * ndu[r][pk];
            }
            ders[k][r] = d;
            std::swap(s1, s2);
        }
    }
    for (int j = 0; j <= 3; ++j) {
        ders[1][j] *= 3.0;
        ders[2][j] *= 6.0;
    }
}

Eigen::SparseMatrix<double> gram_1d(const Eigen::VectorXd& ku, int deriv) {
    // 5-point Gauss-Legendre quadrature on [-1, 1]
    static const double xg[5] = {-0.9061798459386640, -0.5384693101056831, 0.0, 0.5384693101056831, 0.9061798459386640};
    static const double wg[5] = {0.2369268850561891, 0.4786286704993665, 0.5688888888888889, 0.4786286704993665, 0.2369268850561891};

    const int nu = static_cast<int>(ku.size()) - 4;
    Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nu, nu);
    for (int s = 3; s < static_cast<int>(ku.size()) - 4; ++s) {
        double a = ku[s], b = ku[s + 1];
        if (b - a <= 1e-14) continue;
        double half = 0.5 * (b - a), mid = 0.5 * (a + b);
        for (int q = 0; q < 5; ++q) {
            double pt = mid + half * xg[q];
            double wt = half * wg[q];
            int sp = 0;
            double ders[3][4];
            cubic_ders_basis(ku, pt, sp, ders);
            for (int r1 = 0; r1 < 4; ++r1)
                for (int r2 = 0; r2 < 4; ++r2)
                    G(sp - 3 + r1, sp - 3 + r2) += wt * ders[deriv][r1] * ders[deriv][r2];
        }
    }
    return G.sparseView(1e-16, 1.0);
}

Eigen::SparseMatrix<double> kronecker_sparse(const Eigen::SparseMatrix<double>& A, const Eigen::SparseMatrix<double>& B) {
    const int rA = A.rows(), cA = A.cols(), rB = B.rows(), cB = B.cols();
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(A.nonZeros() * B.nonZeros());
    for (int ka = 0; ka < A.outerSize(); ++ka) {
        for (Eigen::SparseMatrix<double>::InnerIterator ita(A, ka); ita; ++ita) {
            for (int kb = 0; kb < B.outerSize(); ++kb) {
                for (Eigen::SparseMatrix<double>::InnerIterator itb(B, kb); itb; ++itb) {
                    trips.emplace_back(ita.row() * rB + itb.row(), ita.col() * cB + itb.col(), ita.value() * itb.value());
                }
            }
        }
    }
    Eigen::SparseMatrix<double> K(rA * rB, cA * cB);
    K.setFromTriplets(trips.begin(), trips.end());
    return K;
}

Eigen::SparseMatrix<double> design_2d(const Eigen::MatrixXd& xy, const Eigen::VectorXd& ku, const Eigen::VectorXd& kv, int du = 0, int dv = 0) {
    const int n = xy.rows();
    const int nu = static_cast<int>(ku.size()) - 4;
    const int nv = static_cast<int>(kv.size()) - 4;
    std::vector<Eigen::Triplet<double>> trips;
    trips.reserve(n * 16);
    for (int i = 0; i < n; ++i) {
        int su = 0, sv = 0;
        double du_arr[3][4], dv_arr[3][4];
        cubic_ders_basis(ku, xy(i, 0), su, du_arr);
        cubic_ders_basis(kv, xy(i, 1), sv, dv_arr);
        for (int a = 0; a < 4; ++a) {
            double bu = du_arr[du][a];
            if (std::abs(bu) < 1e-16) continue;
            for (int b = 0; b < 4; ++b) {
                double bv = dv_arr[dv][b];
                if (std::abs(bv) < 1e-16) continue;
                trips.emplace_back(i, (su - 3 + a) * nv + (sv - 3 + b), bu * bv);
            }
        }
    }
    Eigen::SparseMatrix<double> B(n, nu * nv);
    B.setFromTriplets(trips.begin(), trips.end());
    return B;
}

double signed_area_2d(const Eigen::MatrixXd& ring) {
    const int n = ring.rows();
    if (n < 3) return 0.0;
    double a = 0.0;
    for (int i = 0; i < n; ++i) {
        int j = (i + 1) % n;
        a += ring(i, 0) * ring(j, 1) - ring(j, 0) * ring(i, 1);
    }
    return 0.5 * a;
}

Eigen::MatrixXd canonical_resample_ring(const Eigen::MatrixXd& coords, double h_edge) {
    std::vector<Eigen::Vector2d> pts;
    pts.reserve(coords.rows());
    for (int i = 0; i < coords.rows(); ++i) {
        Eigen::Vector2d p = coords.row(i).head<2>();
        if (pts.empty() || (p - pts.back()).norm() > 1e-7) pts.push_back(p);
    }
    if (pts.size() > 1 && (pts.front() - pts.back()).norm() < 1e-7) pts.pop_back();

    std::vector<Eigen::Vector2d> out;
    const size_t n = pts.size();
    for (size_t i = 0; i < n; ++i) {
        const Eigen::Vector2d& p = pts[i];
        const Eigen::Vector2d& q = pts[(i + 1) % n];
        double L = (q - p).norm();
        if (L < 1e-8) continue;
        int m = std::max(1, static_cast<int>(std::ceil(L / h_edge)));
        if (m == 1) {
            out.push_back(p);
            continue;
        }
        bool fwd = (p.x() < q.x()) || (p.x() == q.x() && p.y() <= q.y());
        Eigen::Vector2d a = fwd ? p : q;
        Eigen::Vector2d b = fwd ? q : p;
        if (fwd) {
            for (int k = 0; k < m; ++k)
                out.push_back(a + (static_cast<double>(k) / m) * (b - a));
        } else {
            for (int k = m; k > 0; --k)
                out.push_back(a + (static_cast<double>(k) / m) * (b - a));
        }
    }
    Eigen::MatrixXd res(out.size(), 2);
    for (size_t i = 0; i < out.size(); ++i) res.row(i) = out[i];
    return res;
}

bool point_in_ring(const Eigen::Vector2d& pt, const Eigen::MatrixXd& ring) {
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

double sq_dist_point_seg(const Eigen::Vector2d& p, const Eigen::Vector2d& a, const Eigen::Vector2d& b) {
    Eigen::Vector2d ab = b - a;
    double l2 = ab.squaredNorm();
    if (l2 < 1e-20) return (p - a).squaredNorm();
    double t = std::clamp((p - a).dot(ab) / l2, 0.0, 1.0);
    return (p - (a + t * ab)).squaredNorm();
}

} // namespace

SmoothShellCpp::SmoothShellCpp(const Eigen::VectorXd& ku_, const Eigen::VectorXd& kv_, const Eigen::MatrixXd& C_)
    : ku(ku_), kv(kv_), C(C_) {}

SmoothShellCpp SmoothShellCpp::fit(
    const Eigen::MatrixXd& sup_xy, const Eigen::VectorXd& sup_z,
    const Eigen::MatrixXd& close_xy, const Eigen::VectorXd& close_z,
    const Eigen::MatrixXd& int_xy, const Eigen::VectorXd& int_z,
    const Eigen::MatrixXd& rib_xy, const Eigen::VectorXd& rib_z,
    const Eigen::MatrixXd& prin_xy, const Eigen::MatrixXd& prin_d, const Eigen::MatrixXd& prin_n,
    const Eigen::MatrixXd& all_X,
    double h_knot, double w_sup, double w_node, double w_rib, double w_bend, double w_prin
) {
    const double pad = 0.50;
    const double x0 = all_X.col(0).minCoeff() - pad;
    const double x1 = all_X.col(0).maxCoeff() + pad;
    const double y0 = all_X.col(1).minCoeff() - pad;
    const double y1 = all_X.col(1).maxCoeff() + pad;
    const int nx_sp = static_cast<int>(std::ceil((x1 - x0) / h_knot));
    const int ny_sp = static_cast<int>(std::ceil((y1 - y0) / h_knot));

    Eigen::VectorXd ku(nx_sp + 7), kv(ny_sp + 7);
    ku.head<3>().setConstant(x0);
    ku.segment(3, nx_sp + 1) = Eigen::VectorXd::LinSpaced(nx_sp + 1, x0, x1);
    ku.tail<3>().setConstant(x1);

    kv.head<3>().setConstant(y0);
    kv.segment(3, ny_sp + 1) = Eigen::VectorXd::LinSpaced(ny_sp + 1, y0, y1);
    kv.tail<3>().setConstant(y1);

    const int nu = static_cast<int>(ku.size()) - 4;
    const int nv = static_cast<int>(kv.size()) - 4;

    auto Gu0 = gram_1d(ku, 0), Gu1 = gram_1d(ku, 1), Gu2 = gram_1d(ku, 2);
    auto Gv0 = gram_1d(kv, 0), Gv1 = gram_1d(kv, 1), Gv2 = gram_1d(kv, 2);
    Eigen::SparseMatrix<double> H_bend =
        kronecker_sparse(Gu2, Gv0) + 2.0 * kronecker_sparse(Gu1, Gv1) + kronecker_sparse(Gu0, Gv2);
    Eigen::SparseMatrix<double> H_reg = 1e-6 * kronecker_sparse(Gu0, Gv0);

    auto B_sup = design_2d(sup_xy, ku, kv);
    auto B_close = design_2d(close_xy, ku, kv);
    auto B_int = design_2d(int_xy, ku, kv);
    auto B_rib = design_2d(rib_xy, ku, kv);

    auto B_xx = design_2d(prin_xy, ku, kv, 2, 0);
    auto B_xy = design_2d(prin_xy, ku, kv, 1, 1);
    auto B_yy = design_2d(prin_xy, ku, kv, 0, 2);

    Eigen::VectorXd cxx = prin_d.col(0).cwiseProduct(prin_n.col(0));
    Eigen::VectorXd cxy = prin_d.col(0).cwiseProduct(prin_n.col(1)) + prin_d.col(1).cwiseProduct(prin_n.col(0));
    Eigen::VectorXd cyy = prin_d.col(1).cwiseProduct(prin_n.col(1));

    Eigen::SparseMatrix<double> B_torsion =
        cxx.asDiagonal() * B_xx + cxy.asDiagonal() * B_xy + cyy.asDiagonal() * B_yy;

    const double ds_w = 0.025;
    Eigen::SparseMatrix<double> A =
        w_sup * (B_sup.transpose() * B_sup)
        + (0.5 * w_sup) * (B_close.transpose() * B_close)
        + w_node * (B_int.transpose() * B_int)
        + (w_rib * ds_w) * (B_rib.transpose() * B_rib)
        + w_bend * H_bend
        + (w_prin * ds_w) * (B_torsion.transpose() * B_torsion)
        + H_reg;

    Eigen::VectorXd rhs =
        w_sup * (B_sup.transpose() * sup_z)
        + (0.5 * w_sup) * (B_close.transpose() * close_z)
        + w_node * (B_int.transpose() * int_z)
        + (w_rib * ds_w) * (B_rib.transpose() * rib_z);

    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> chol;
    chol.compute(A);
    Eigen::VectorXd c_vec = chol.solve(rhs);

    Eigen::MatrixXd C_mat(nu, nv);
    for (int i = 0; i < nu; ++i)
        for (int j = 0; j < nv; ++j)
            C_mat(i, j) = c_vec[i * nv + j];

    return SmoothShellCpp(ku, kv, C_mat);
}

void SmoothShellCpp::eval_jet_single(
    double x, double y, double& f, double& fx, double& fy, double& fxx, double& fxy, double& fyy
) const {
    int su = 0, sv = 0;
    double du[3][4], dv[3][4];
    cubic_ders_basis(ku, x, su, du);
    cubic_ders_basis(kv, y, sv, dv);
    f = fx = fy = fxx = fxy = fyy = 0.0;
    for (int a = 0; a < 4; ++a) {
        for (int b = 0; b < 4; ++b) {
            double cab = C(su - 3 + a, sv - 3 + b);
            f   += cab * du[0][a] * dv[0][b];
            fx  += cab * du[1][a] * dv[0][b];
            fy  += cab * du[0][a] * dv[1][b];
            fxx += cab * du[2][a] * dv[0][b];
            fxy += cab * du[1][a] * dv[1][b];
            fyy += cab * du[0][a] * dv[2][b];
        }
    }
}

double SmoothShellCpp::eval_f_single(double x, double y) const {
    int su = 0, sv = 0;
    double du[3][4], dv[3][4];
    cubic_ders_basis(ku, x, su, du);
    cubic_ders_basis(kv, y, sv, dv);
    double val = 0.0;
    for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b)
            val += C(su - 3 + a, sv - 3 + b) * du[0][a] * dv[0][b];
    return val;
}

Eigen::Vector3d SmoothShellCpp::normal_single(double x, double y) const {
    double fv, fx, fy, fxx, fxy, fyy;
    eval_jet_single(x, y, fv, fx, fy, fxx, fxy, fyy);
    Eigen::Vector3d n(-fx, -fy, 1.0);
    return n.normalized();
}

void SmoothShellCpp::offset_single(double x, double y, double h, Eigen::Vector3d& pt, Eigen::Vector3d& nrm) const {
    if (std::abs(h) < 1e-12) {
        double fv, fx, fy, fxx, fxy, fyy;
        eval_jet_single(x, y, fv, fx, fy, fxx, fxy, fyy);
        nrm = Eigen::Vector3d(-fx, -fy, 1.0).normalized();
        pt = Eigen::Vector3d(x, y, fv);
        return;
    }
    // foot point q of the normal offset: q + h n(q) lies straight above or below (x, y)
    double qx = x, qy = y;
    for (int it = 0; it < 7; ++it) {
        Eigen::Vector3d n = normal_single(qx, qy);
        qx = x - h * n.x();
        qy = y - h * n.y();
    }
    nrm = normal_single(qx, qy);
    double fq = eval_f_single(qx, qy);
    pt = Eigen::Vector3d(x, y, fq + h * nrm.z());

    // where the surface curves tighter than the offset (a valley narrower than h) the normal offset folds over itself
    // and the iteration above lands on the wrong sheet: there the offset is the envelope of the balls of radius |h|
    // centred on the surface, z(x, y) = max over |q - p| <= |h| of f(q) + sqrt(h^2 - |q - p|^2) (min for h < 0)
    const double r = std::abs(h);
    const double s = h > 0.0 ? 1.0 : -1.0;
    auto ball = [&](double ux, double uy, double& d2) {
        d2 = (ux - x) * (ux - x) + (uy - y) * (uy - y);
        return s * eval_f_single(ux, uy) + std::sqrt(std::max(r * r - d2, 0.0));
    };
    double d2 = 0.0;
    double best_g = s * pt.z();
    double bx = qx, by = qy;
    bool higher = false;
    for (int k = 0; k < 8; ++k) {
        const double a = k * (M_PI / 4.0);
        const double ux = x + 0.75 * r * std::cos(a), uy = y + 0.75 * r * std::sin(a);
        const double g = ball(ux, uy, d2);
        if (g > best_g + 1e-7) {
            best_g = g;
            bx = ux;
            by = uy;
            higher = true;
        }
    }
    if (!higher) return;

    // the highest ball: gradient ascent on g inside the disk, from the best probe
    double step_len = 0.25 * r;
    for (int it = 0; it < 40 && step_len > 1e-6 * r; ++it) {
        double fv, fx, fy, fxx, fxy, fyy;
        eval_jet_single(bx, by, fv, fx, fy, fxx, fxy, fyy);
        const double dd = std::max(std::sqrt(std::max(r * r - ((bx - x) * (bx - x) + (by - y) * (by - y)), 0.0)), 1e-3 * r);
        const double gx = s * fx - (bx - x) / dd;
        const double gy = s * fy - (by - y) / dd;
        const double gn = std::hypot(gx, gy);
        if (gn < 1e-12) break;
        double ux = bx + step_len * gx / gn, uy = by + step_len * gy / gn;
        const double du = std::hypot(ux - x, uy - y);
        if (du > 0.999 * r) {
            ux = x + (ux - x) * 0.999 * r / du;
            uy = y + (uy - y) * 0.999 * r / du;
        }
        const double g = ball(ux, uy, d2);
        if (g > best_g) {
            best_g = g;
            bx = ux;
            by = uy;
            step_len *= 1.2;
        } else {
            step_len *= 0.5;
        }
    }
    const Eigen::Vector3d foot(bx, by, eval_f_single(bx, by));
    pt = Eigen::Vector3d(x, y, s * best_g);
    const Eigen::Vector3d dir = s * (pt - foot);
    nrm = dir.norm() > 1e-12 ? Eigen::Vector3d(dir.normalized()) : normal_single(bx, by);
}

Eigen::VectorXd SmoothShellCpp::f(const Eigen::MatrixXd& xy, int du_ord, int dv_ord) const {
    const int n = xy.rows();
    Eigen::VectorXd out(n);
    for (int i = 0; i < n; ++i) {
        int su = 0, sv = 0;
        double du[3][4], dv[3][4];
        cubic_ders_basis(ku, xy(i, 0), su, du);
        cubic_ders_basis(kv, xy(i, 1), sv, dv);
        double val = 0.0;
        for (int a = 0; a < 4; ++a)
            for (int b = 0; b < 4; ++b)
                val += C(su - 3 + a, sv - 3 + b) * du[du_ord][a] * dv[dv_ord][b];
        out[i] = val;
    }
    return out;
}

Eigen::MatrixXd SmoothShellCpp::point(const Eigen::MatrixXd& xy) const {
    const int n = xy.rows();
    Eigen::MatrixXd out(n, 3);
    for (int i = 0; i < n; ++i) {
        out(i, 0) = xy(i, 0);
        out(i, 1) = xy(i, 1);
        out(i, 2) = eval_f_single(xy(i, 0), xy(i, 1));
    }
    return out;
}

Eigen::MatrixXd SmoothShellCpp::grad(const Eigen::MatrixXd& xy) const {
    const int n = xy.rows();
    Eigen::MatrixXd out(n, 2);
    for (int i = 0; i < n; ++i) {
        double fv, fx, fy, fxx, fxy, fyy;
        eval_jet_single(xy(i, 0), xy(i, 1), fv, fx, fy, fxx, fxy, fyy);
        out(i, 0) = fx;
        out(i, 1) = fy;
    }
    return out;
}

Eigen::MatrixXd SmoothShellCpp::normal(const Eigen::MatrixXd& xy) const {
    const int n = xy.rows();
    Eigen::MatrixXd out(n, 3);
    for (int i = 0; i < n; ++i) out.row(i) = normal_single(xy(i, 0), xy(i, 1));
    return out;
}

Eigen::MatrixXd SmoothShellCpp::offset_point(const Eigen::MatrixXd& xy, double h) const {
    const int n = xy.rows();
    Eigen::MatrixXd out(n, 3);
    for (int i = 0; i < n; ++i) {
        Eigen::Vector3d pt, nrm;
        offset_single(xy(i, 0), xy(i, 1), h, pt, nrm);
        out.row(i) = pt;
    }
    return out;
}

Eigen::MatrixXd SmoothShellCpp::offset_normal(const Eigen::MatrixXd& xy, double h) const {
    const int n = xy.rows();
    Eigen::MatrixXd out(n, 3);
    for (int i = 0; i < n; ++i) {
        Eigen::Vector3d pt, nrm;
        offset_single(xy(i, 0), xy(i, 1), h, pt, nrm);
        out.row(i) = nrm;
    }
    return out;
}

Eigen::VectorXd SmoothShellCpp::geodesic_torsion(const Eigen::MatrixXd& xy, const Eigen::MatrixXd& d2) const {
    const int n = xy.rows();
    Eigen::VectorXd out(n);
    for (int i = 0; i < n; ++i) {
        Eigen::Vector2d dir = d2.row(i).head<2>().normalized();
        double fv, fx, fy, fxx, fxy, fyy;
        eval_jet_single(xy(i, 0), xy(i, 1), fv, fx, fy, fxx, fxy, fyy);
        Eigen::Vector3d T(dir.x(), dir.y(), fx * dir.x() + fy * dir.y());
        T.normalize();
        Eigen::Vector3d N = Eigen::Vector3d(-fx, -fy, 1.0).normalized();
        Eigen::Vector3d B = N.cross(T).normalized();
        double denom = std::sqrt(1.0 + fx * fx + fy * fy);
        double ii_tb = (fxx * T.x() * B.x() + fxy * (T.x() * B.y() + T.y() * B.x()) + fyy * T.y() * B.y()) / denom;
        out[i] = -ii_tb;
    }
    return out;
}

MeshData mesh_polygon_cgal(
    const Eigen::MatrixXd& outer_xy,
    const std::vector<Eigen::MatrixXd>& holes_xy,
    const SmoothShellCpp& shell,
    double offset,
    double h_mesh,
    double h_edge
) {
    using K = CGAL::Exact_predicates_inexact_constructions_kernel;
    using Vb = CGAL::Triangulation_vertex_base_with_info_2<int, K>;
    using Fb = CGAL::Constrained_triangulation_face_base_2<K>;
    using Tds = CGAL::Triangulation_data_structure_2<Vb, Fb>;
    using Itag = CGAL::Exact_predicates_tag;
    using CDT = CGAL::Constrained_Delaunay_triangulation_2<K, Tds, Itag>;
    using Point2 = CDT::Point;

    Eigen::MatrixXd outer = canonical_resample_ring(outer_xy, h_edge);
    if (signed_area_2d(outer) < 0.0) outer = outer.colwise().reverse().eval();

    std::vector<Eigen::MatrixXd> holes;
    for (const auto& hr_in : holes_xy) {
        Eigen::MatrixXd hr = canonical_resample_ring(hr_in, h_edge);
        if (hr.rows() >= 3) {
            if (signed_area_2d(hr) > 0.0) hr = hr.colwise().reverse().eval();
            holes.push_back(hr);
        }
    }

    // Collect all boundary segments for fast clearance check
    std::vector<std::pair<Eigen::Vector2d, Eigen::Vector2d>> bnd_segs;
    auto add_ring_segs = [&](const Eigen::MatrixXd& r) {
        int m = r.rows();
        for (int i = 0; i < m; ++i)
            bnd_segs.emplace_back(r.row(i).transpose(), r.row((i + 1) % m).transpose());
    };
    add_ring_segs(outer);
    for (const auto& hr : holes) add_ring_segs(hr);

    // Generate hexagonal interior point lattice strictly inside polygon
    const double x0 = outer.col(0).minCoeff(), x1 = outer.col(0).maxCoeff();
    const double y0 = outer.col(1).minCoeff(), y1 = outer.col(1).maxCoeff();
    const double dy = h_mesh * std::sqrt(3.0) * 0.5;
    const double min_clear_sq = std::pow(0.55 * std::min(h_mesh, h_edge), 2);

    std::vector<Eigen::Vector2d> int_pts;
    int row_idx = 0;
    for (double y = y0 + 0.5 * dy; y < y1; y += dy, ++row_idx) {
        double x_shift = (row_idx % 2 == 1) ? (0.5 * h_mesh) : 0.0;
        for (double x = x0 + 0.5 * h_mesh + x_shift; x < x1; x += h_mesh) {
            Eigen::Vector2d p(x, y);
            if (!point_in_ring(p, outer)) continue;
            bool in_hole = false;
            for (const auto& hr : holes) {
                if (point_in_ring(p, hr)) { in_hole = true; break; }
            }
            if (in_hole) continue;
            bool too_close = false;
            for (const auto& seg : bnd_segs) {
                if (sq_dist_point_seg(p, seg.first, seg.second) < min_clear_sq) {
                    too_close = true;
                    break;
                }
            }
            if (!too_close) int_pts.push_back(p);
        }
    }

    CDT cdt;
    auto insert_ring = [&](const Eigen::MatrixXd& r) {
        int m = r.rows();
        std::vector<CDT::Vertex_handle> vhs(m);
        for (int i = 0; i < m; ++i) vhs[i] = cdt.insert(Point2(r(i, 0), r(i, 1)));
        for (int i = 0; i < m; ++i) {
            int j = (i + 1) % m;
            if (vhs[i] != vhs[j]) cdt.insert_constraint(vhs[i], vhs[j]);
        }
        return vhs;
    };
    auto outer_vhs = insert_ring(outer);
    std::vector<std::vector<CDT::Vertex_handle>> hole_vhs;
    for (const auto& hr : holes) hole_vhs.push_back(insert_ring(hr));
    for (const auto& p : int_pts) cdt.insert(Point2(p.x(), p.y()));

    // Extract vertices & interior faces
    int v_counter = 0;
    std::vector<Eigen::Vector2d> v2_all;
    for (auto vit = cdt.finite_vertices_begin(); vit != cdt.finite_vertices_end(); ++vit) {
        vit->info() = v_counter++;
        v2_all.emplace_back(vit->point().x(), vit->point().y());
    }

    std::vector<Eigen::Vector3i> faces_valid;
    std::vector<bool> in_valid_face(v_counter, false);

    for (auto fit = cdt.finite_faces_begin(); fit != cdt.finite_faces_end(); ++fit) {
        int i0 = fit->vertex(0)->info();
        int i1 = fit->vertex(1)->info();
        int i2 = fit->vertex(2)->info();
        Eigen::Vector2d p0 = v2_all[i0], p1 = v2_all[i1], p2 = v2_all[i2];
        double a2 = (p1.x() - p0.x()) * (p2.y() - p0.y()) - (p1.y() - p0.y()) * (p2.x() - p0.x());
        if (std::abs(a2) <= 1e-13) continue;
        Eigen::Vector2d cen = (p0 + p1 + p2) / 3.0;
        if (!point_in_ring(cen, outer)) continue;
        bool in_hole = false;
        for (const auto& hr : holes) {
            if (point_in_ring(cen, hr)) { in_hole = true; break; }
        }
        if (in_hole) continue;
        if (a2 < 0.0) std::swap(i1, i2);
        faces_valid.emplace_back(i0, i1, i2);
        in_valid_face[i0] = in_valid_face[i1] = in_valid_face[i2] = true;
    }

    // Order outer boundary vertices first (0..nb-1), then hole boundaries, then interior vertices
    std::vector<int> used(v_counter, -1);
    int used_count = 0;
    std::vector<Eigen::Vector2d> final_v2;
    auto register_vhs = [&](const std::vector<CDT::Vertex_handle>& vhs) {
        for (const auto& vh : vhs) {
            int vi = vh->info();
            if (in_valid_face[vi] && used[vi] == -1) {
                used[vi] = used_count++;
                final_v2.push_back(v2_all[vi]);
            }
        }
    };
    register_vhs(outer_vhs);
    for (const auto& hv : hole_vhs) register_vhs(hv);
    for (const auto& tri : faces_valid) {
        for (int k = 0; k < 3; ++k) {
            int vi = tri[k];
            if (used[vi] == -1) {
                used[vi] = used_count++;
                final_v2.push_back(v2_all[vi]);
            }
        }
    }

    Eigen::MatrixXd V2_mat(final_v2.size(), 2);
    for (size_t i = 0; i < final_v2.size(); ++i) V2_mat.row(i) = final_v2[i];

    MeshData out;
    out.V = shell.offset_point(V2_mat, offset);
    out.F.resize(faces_valid.size(), 3);
    for (size_t i = 0; i < faces_valid.size(); ++i) {
        out.F(i, 0) = used[faces_valid[i][0]];
        out.F(i, 1) = used[faces_valid[i][1]];
        out.F(i, 2) = used[faces_valid[i][2]];
    }
    out.outer_resampled = outer;
    out.holes_resampled = holes;
    return out;
}

} // namespace mada
