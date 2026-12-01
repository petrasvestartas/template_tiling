#include "shm_bff_bridge.hpp"

#include "geometrycentral/surface/exact_geodesics.h"
#include "geometrycentral/surface/manifold_surface_mesh.h"
#include "geometrycentral/surface/signed_heat_method.h"
#include "geometrycentral/surface/vertex_position_geometry.h"

#include "bff/mesh/MeshIO.h"
#include "bff/project/Bff.h"
#include "bff/project/Distortion.h"

#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>
#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <unordered_map>
#include <unordered_set>

namespace mada {

namespace {

using GCMesh = geometrycentral::surface::ManifoldSurfaceMesh;
using GCGeom = geometrycentral::surface::VertexPositionGeometry;

void build_gc_mesh(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    std::unique_ptr<GCMesh>& mesh,
    std::unique_ptr<GCGeom>& geom
) {
    const int nF = F.rows();
    std::vector<std::vector<size_t>> polys(nF, std::vector<size_t>(3));
    for (int i = 0; i < nF; ++i) {
        polys[i][0] = static_cast<size_t>(F(i, 0));
        polys[i][1] = static_cast<size_t>(F(i, 1));
        polys[i][2] = static_cast<size_t>(F(i, 2));
    }
    mesh = std::make_unique<GCMesh>(polys);
    geom = std::make_unique<GCGeom>(*mesh);
    for (size_t i = 0; i < mesh->nVertices(); ++i) {
        geom->inputVertexPositions[mesh->vertex(i)] =
            geometrycentral::Vector3{V(i, 0), V(i, 1), V(i, 2)};
    }
}

void compute_face_frames_and_grad(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXd& phi,
    Eigen::MatrixXd& G,
    Eigen::MatrixXd& N_f,
    Eigen::VectorXd& A_f,
    Eigen::VectorXd& grad_norm
) {
    const int nF = F.rows();
    G.resize(nF, 3);
    N_f.resize(nF, 3);
    A_f.resize(nF);
    grad_norm.resize(nF);

    for (int fi = 0; fi < nF; ++fi) {
        int i0 = F(fi, 0), i1 = F(fi, 1), i2 = F(fi, 2);
        Eigen::Vector3d p0 = V.row(i0), p1 = V.row(i1), p2 = V.row(i2);
        Eigen::Vector3d n_raw = (p1 - p0).cross(p2 - p0);
        double dblA = std::max(n_raw.norm(), 1e-15);
        Eigen::Vector3d nf = n_raw / dblA;
        N_f.row(fi) = nf;
        A_f[fi] = 0.5 * dblA;

        Eigen::Vector3d g0 = nf.cross(p2 - p1) / dblA;
        Eigen::Vector3d g1 = nf.cross(p0 - p2) / dblA;
        Eigen::Vector3d g2 = nf.cross(p1 - p0) / dblA;
        Eigen::Vector3d gf = phi[i0] * g0 + phi[i1] * g1 + phi[i2] * g2;
        G.row(fi) = gf;
        grad_norm[fi] = gf.norm();
    }
}

// Polish scalar field phi via eikonal_iters rounds of Crouzeix-Raviart unit-gradient smoothing + Poisson re-integration
void polish_eikonal_gc(
    GCMesh& mesh,
    GCGeom& geom,
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::vector<std::vector<int>>& level_chains,
    const Eigen::VectorXcd& pen_diag,
    const Eigen::VectorXcd& rhs_X,
    double iso_weight,
    int eikonal_iters,
    Eigen::VectorXd& phi
) {
    if (eikonal_iters <= 0) return;

    geom.requireEdgeIndices();
    geom.requireFaceIndices();
    geom.requireVertexIndices();
    geom.requireEdgeLengths();
    geom.requireCrouzeixRaviartConnectionLaplacian();
    geom.requireCrouzeixRaviartMassMatrix();
    geom.requireCotanLaplacian();

    const int nV = static_cast<int>(mesh.nVertices());
    const int nE = static_cast<int>(mesh.nEdges());
    const int nF = F.rows();

    double h_sum = 0.0;
    for (auto e : mesh.edges()) h_sum += geom.edgeLengths[e];
    double h_mean = h_sum / std::max(nE, 1);
    double t_sm = 6.0 * h_mean * h_mean;

    Eigen::SparseMatrix<std::complex<double>> M_cr = geom.crouzeixRaviartMassMatrix.cast<std::complex<double>>();
    Eigen::SparseMatrix<std::complex<double>> A_sm = M_cr + t_sm * geom.crouzeixRaviartConnectionLaplacian;
    if (pen_diag.size() == nE) {
        for (int ei = 0; ei < nE; ++ei) {
            if (std::abs(pen_diag[ei]) > 0.0) A_sm.coeffRef(ei, ei) += 0.25 * pen_diag[ei];
        }
    }
    A_sm.makeCompressed();
    Eigen::SparseLU<Eigen::SparseMatrix<std::complex<double>>> lu_sm;
    lu_sm.compute(A_sm);

    // Build Poisson + level-set constancy operator
    std::vector<Eigen::Triplet<double>> iso_trips;
    int pin_v = 0;
    bool has_pin = false;
    for (const auto& ch : level_chains) {
        if (!has_pin && !ch.empty()) {
            pin_v = ch[0];
            has_pin = true;
        }
        for (size_t k = 0; k + 1 < ch.size(); ++k) {
            int a = ch[k], b = ch[k + 1];
            double Lab = std::max((V.row(b) - V.row(a)).norm(), 1e-4);
            double w = iso_weight / Lab;
            iso_trips.emplace_back(a, a, w);
            iso_trips.emplace_back(b, b, w);
            iso_trips.emplace_back(a, b, -w);
            iso_trips.emplace_back(b, a, -w);
        }
    }
    iso_trips.emplace_back(pin_v, pin_v, 1e6);
    Eigen::SparseMatrix<double> L_iso(nV, nV);
    L_iso.setFromTriplets(iso_trips.begin(), iso_trips.end());
    Eigen::SparseMatrix<double> A_pos = geom.cotanLaplacian + L_iso;
    A_pos.makeCompressed();
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> chol_pos;
    chol_pos.compute(A_pos);

    // Precompute canonical edge basis in each face: for halfedge he in face f,
    // e1 = +-normalize(vec(he)) matching e.halfedge(), e2 = N_f x e1
    for (int it = 0; it < eikonal_iters; ++it) {
        Eigen::MatrixXd G_f, N_f;
        Eigen::VectorXd A_f, gn;
        compute_face_frames_and_grad(V, F, phi, G_f, N_f, A_f, gn);

        Eigen::VectorXcd X_init = Eigen::VectorXcd::Zero(nE);
        Eigen::VectorXd cnt = Eigen::VectorXd::Zero(nE);

        for (auto f : mesh.faces()) {
            int fi = static_cast<int>(geom.faceIndices[f]);
            Eigen::Vector3d y_u = G_f.row(fi).transpose() / std::max(gn[fi], 1e-8);
            Eigen::Vector3d nf = N_f.row(fi).transpose();
            for (auto he : f.adjacentHalfedges()) {
                int ei = static_cast<int>(geom.edgeIndices[he.edge()]);
                int va = static_cast<int>(geom.vertexIndices[he.tailVertex()]);
                int vb = static_cast<int>(geom.vertexIndices[he.tipVertex()]);
                Eigen::Vector3d e1 = (V.row(vb) - V.row(va)).transpose().normalized();
                if (!he.orientation()) e1 = -e1;
                Eigen::Vector3d e2 = nf.cross(e1);
                X_init[ei] += std::complex<double>(y_u.dot(e1), y_u.dot(e2));
                cnt[ei] += 1.0;
            }
        }
        for (int ei = 0; ei < nE; ++ei) {
            if (cnt[ei] > 0.0) X_init[ei] /= cnt[ei];
        }

        Eigen::VectorXcd rhs_sm = M_cr * X_init;
        if (rhs_X.size() == nE) rhs_sm += 0.25 * rhs_X;
        Eigen::VectorXcd X_sm = lu_sm.solve(rhs_sm);

        // Sample smoothed unit vector Y3 at face barycenters and integrate divergence
        Eigen::VectorXd div = Eigen::VectorXd::Zero(nV);
        for (auto f : mesh.faces()) {
            int fi = static_cast<int>(geom.faceIndices[f]);
            Eigen::Vector3d nf = N_f.row(fi).transpose();
            Eigen::Vector3d w3 = Eigen::Vector3d::Zero();
            for (auto he : f.adjacentHalfedges()) {
                int ei = static_cast<int>(geom.edgeIndices[he.edge()]);
                int va = static_cast<int>(geom.vertexIndices[he.tailVertex()]);
                int vb = static_cast<int>(geom.vertexIndices[he.tipVertex()]);
                Eigen::Vector3d e1 = (V.row(vb) - V.row(va)).transpose().normalized();
                if (!he.orientation()) e1 = -e1;
                Eigen::Vector3d e2 = nf.cross(e1);
                w3 += X_sm[ei].real() * e1 + X_sm[ei].imag() * e2;
            }
            Eigen::Vector3d y3 = w3 / std::max(w3.norm(), 1e-12);
            int i0 = F(fi, 0), i1 = F(fi, 1), i2 = F(fi, 2);
            Eigen::Vector3d p0 = V.row(i0), p1 = V.row(i1), p2 = V.row(i2);
            div[i0] += 0.5 * y3.dot(nf.cross(p2 - p1));
            div[i1] += 0.5 * y3.dot(nf.cross(p0 - p2));
            div[i2] += 0.5 * y3.dot(nf.cross(p1 - p0));
        }
        phi = chol_pos.solve(div);
    }
}

} // namespace

SignedHeatFieldCpp solve_signed_heat_curves_gc(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::vector<std::vector<int>>& signed_vertex_chains,
    double t_coef,
    bool preserve_normals,
    bool multiple_level_sets,
    int eikonal_iters
) {
    std::unique_ptr<GCMesh> mesh;
    std::unique_ptr<GCGeom> geom;
    build_gc_mesh(V, F, mesh, geom);

    std::vector<geometrycentral::surface::Curve> curves;
    for (const auto& ch : signed_vertex_chains) {
        if (ch.size() < 2) continue;
        geometrycentral::surface::Curve c;
        c.isSigned = true;
        for (int vi : ch) {
            c.nodes.emplace_back(mesh->vertex(static_cast<size_t>(vi)));
        }
        curves.push_back(std::move(c));
    }

    geometrycentral::surface::SignedHeatSolver solver(*geom, t_coef);
    geometrycentral::SignedHeatOptions opts;
    opts.preserveSourceNormals = preserve_normals;
    opts.levelSetConstraint = multiple_level_sets
        ? geometrycentral::LevelSetConstraint::Multiple
        : geometrycentral::LevelSetConstraint::ZeroSet;

    auto dist_vd = solver.computeDistance(curves, opts);
    Eigen::VectorXd phi(V.rows());
    for (int i = 0; i < V.rows(); ++i) {
        phi[i] = dist_vd[mesh->vertex(static_cast<size_t>(i))];
    }

    if (eikonal_iters > 0) {
        Eigen::VectorXcd empty_c;
        polish_eikonal_gc(*mesh, *geom, V, F, signed_vertex_chains, empty_c, empty_c, 8.0, eikonal_iters, phi);
    }
    phi.array() -= phi.minCoeff();

    SignedHeatFieldCpp res;
    res.phi = phi;
    compute_face_frames_and_grad(V, F, res.phi, res.G, res.N_f, res.A_f, res.grad_norm);
    return res;
}

SignedHeatFieldCpp solve_guided_signed_heat_gc(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXi& edge_u,
    const Eigen::VectorXi& edge_v,
    const Eigen::MatrixXd& edge_g3,
    const Eigen::VectorXd& edge_weights,
    const std::vector<std::vector<int>>& level_chains,
    double t_mult,
    double iso_weight,
    int eikonal_iters
) {
    std::unique_ptr<GCMesh> mesh;
    std::unique_ptr<GCGeom> geom;
    build_gc_mesh(V, F, mesh, geom);

    geom->requireEdgeIndices();
    geom->requireFaceIndices();
    geom->requireVertexIndices();
    geom->requireCrouzeixRaviartConnectionLaplacian();
    geom->requireCrouzeixRaviartMassMatrix();
    geom->requireCotanLaplacian();

    const int nV = static_cast<int>(mesh->nVertices());
    const int nE = static_cast<int>(mesh->nEdges());
    const int nF = F.rows();

    Eigen::MatrixXd G_tmp, N_f;
    Eigen::VectorXd A_f, gn_tmp, zero_phi = Eigen::VectorXd::Zero(nV);
    compute_face_frames_and_grad(V, F, zero_phi, G_tmp, N_f, A_f, gn_tmp);

    // Map undirected vertex pair (min, max) -> GC edge
    std::map<std::pair<int, int>, geometrycentral::surface::Edge> pair_to_edge;
    for (auto e : mesh->edges()) {
        int a = static_cast<int>(geom->vertexIndices[e.firstVertex()]);
        int b = static_cast<int>(geom->vertexIndices[e.secondVertex()]);
        if (a > b) std::swap(a, b);
        pair_to_edge[{a, b}] = e;
    }

    Eigen::VectorXcd rhs_X = Eigen::VectorXcd::Zero(nE);
    Eigen::VectorXcd pen_diag = Eigen::VectorXcd::Zero(nE);

    for (int k = 0; k < edge_u.size(); ++k) {
        int a = edge_u[k], b = edge_v[k];
        if (a > b) std::swap(a, b);
        auto it = pair_to_edge.find({a, b});
        if (it == pair_to_edge.end()) continue;
        auto e = it->second;
        int ei = static_cast<int>(geom->edgeIndices[e]);
        auto he = e.halfedge();
        if (!he.isInterior()) he = he.twin();
        int fi = static_cast<int>(geom->faceIndices[he.face()]);
        Eigen::Vector3d nf = N_f.row(fi).transpose();

        Eigen::Vector3d g3 = edge_g3.row(k).transpose();
        Eigen::Vector3d gt = g3 - g3.dot(nf) * nf;
        double gn = gt.norm();
        if (gn < 1e-12) continue;
        gt /= gn;

        int va = static_cast<int>(geom->vertexIndices[he.tailVertex()]);
        int vb = static_cast<int>(geom->vertexIndices[he.tipVertex()]);
        Eigen::Vector3d e1 = (V.row(vb) - V.row(va)).transpose().normalized();
        if (!he.orientation()) e1 = -e1;
        Eigen::Vector3d e2 = nf.cross(e1);

        double w_e = edge_weights[k];
        std::complex<double> z_dir(gt.dot(e1), gt.dot(e2));
        pen_diag[ei] += w_e;
        rhs_X[ei] += w_e * z_dir;
    }

    Eigen::Vector3d bbox = V.colwise().maxCoeff() - V.colwise().minCoeff();
    double diam = bbox.norm();
    // Note: geometry-central's crouzeixRaviartConnectionLaplacian uses weight = 4 * cot,
    // which is 2x our Python 2*cot convention, so t = 0.5 * t_mult * diam^2 matches identically.
    double t = 0.5 * t_mult * diam * diam;

    Eigen::SparseMatrix<std::complex<double>> M_cr = geom->crouzeixRaviartMassMatrix.cast<std::complex<double>>();
    Eigen::SparseMatrix<std::complex<double>> A_vec = M_cr + t * geom->crouzeixRaviartConnectionLaplacian;
    for (int ei = 0; ei < nE; ++ei) {
        if (std::abs(pen_diag[ei]) > 0.0) A_vec.coeffRef(ei, ei) += pen_diag[ei];
    }
    A_vec.makeCompressed();

    Eigen::SparseLU<Eigen::SparseMatrix<std::complex<double>>> lu_vec;
    lu_vec.compute(A_vec);
    Eigen::VectorXcd X_e = lu_vec.solve(rhs_X);

    // Build Poisson + level-set constancy operator
    std::vector<Eigen::Triplet<double>> iso_trips;
    int pin_v = (!level_chains.empty() && !level_chains[0].empty()) ? level_chains[0][0] : 0;
    for (const auto& ch : level_chains) {
        for (size_t k = 0; k + 1 < ch.size(); ++k) {
            int a = ch[k], b = ch[k + 1];
            double Lab = std::max((V.row(b) - V.row(a)).norm(), 1e-4);
            double w = iso_weight / Lab;
            iso_trips.emplace_back(a, a, w);
            iso_trips.emplace_back(b, b, w);
            iso_trips.emplace_back(a, b, -w);
            iso_trips.emplace_back(b, a, -w);
        }
    }
    iso_trips.emplace_back(pin_v, pin_v, 1e6);
    Eigen::SparseMatrix<double> L_iso(nV, nV);
    L_iso.setFromTriplets(iso_trips.begin(), iso_trips.end());
    Eigen::SparseMatrix<double> A_pos = geom->cotanLaplacian + L_iso;
    A_pos.makeCompressed();
    Eigen::SimplicialLDLT<Eigen::SparseMatrix<double>> chol_pos;
    chol_pos.compute(A_pos);

    Eigen::VectorXd div = Eigen::VectorXd::Zero(nV);
    for (auto f : mesh->faces()) {
        int fi = static_cast<int>(geom->faceIndices[f]);
        Eigen::Vector3d nf = N_f.row(fi).transpose();
        Eigen::Vector3d w3 = Eigen::Vector3d::Zero();
        for (auto he : f.adjacentHalfedges()) {
            int ei = static_cast<int>(geom->edgeIndices[he.edge()]);
            int va = static_cast<int>(geom->vertexIndices[he.tailVertex()]);
            int vb = static_cast<int>(geom->vertexIndices[he.tipVertex()]);
            Eigen::Vector3d e1 = (V.row(vb) - V.row(va)).transpose().normalized();
            if (!he.orientation()) e1 = -e1;
            Eigen::Vector3d e2 = nf.cross(e1);
            w3 += X_e[ei].real() * e1 + X_e[ei].imag() * e2;
        }
        Eigen::Vector3d y3 = w3 / std::max(w3.norm(), 1e-12);
        int i0 = F(fi, 0), i1 = F(fi, 1), i2 = F(fi, 2);
        Eigen::Vector3d p0 = V.row(i0), p1 = V.row(i1), p2 = V.row(i2);
        div[i0] += 0.5 * y3.dot(nf.cross(p2 - p1));
        div[i1] += 0.5 * y3.dot(nf.cross(p0 - p2));
        div[i2] += 0.5 * y3.dot(nf.cross(p1 - p0));
    }

    Eigen::VectorXd phi = chol_pos.solve(div);
    if (eikonal_iters > 0) {
        polish_eikonal_gc(*mesh, *geom, V, F, level_chains, pen_diag, rhs_X, iso_weight, eikonal_iters, phi);
    }
    phi.array() -= phi.minCoeff();

    SignedHeatFieldCpp res;
    res.phi = phi;
    compute_face_frames_and_grad(V, F, res.phi, res.G, res.N_f, res.A_f, res.grad_norm);
    return res;
}

Eigen::VectorXd exact_geodesic_distance_gc(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const std::vector<int>& source_verts
) {
    std::unique_ptr<GCMesh> mesh;
    std::unique_ptr<GCGeom> geom;
    build_gc_mesh(V, F, mesh, geom);

    std::vector<geometrycentral::surface::Vertex> sources;
    sources.reserve(source_verts.size());
    for (int vi : source_verts) {
        if (vi >= 0 && vi < V.rows()) {
            sources.push_back(mesh->vertex(static_cast<size_t>(vi)));
        }
    }

    geometrycentral::surface::GeodesicAlgorithmExact mmp(*mesh, *geom);
    mmp.propagate(sources);
    auto d_vd = mmp.getDistanceFunction();

    Eigen::VectorXd dist(V.rows());
    for (int i = 0; i < V.rows(); ++i) {
        dist[i] = d_vd[mesh->vertex(static_cast<size_t>(i))];
    }
    return dist;
}

SignedHeatFieldCpp evaluate_scalar_field_gradients(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXd& phi
) {
    SignedHeatFieldCpp res;
    res.phi = phi;
    compute_face_frames_and_grad(V, F, phi, res.G, res.N_f, res.A_f, res.grad_norm);
    return res;
}

std::vector<Eigen::MatrixXd> extract_course_curves_cpp(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXd& phi,
    double level,
    const Eigen::MatrixXd& G_face,
    const Eigen::MatrixXd& N_face
) {
    const int nV = phi.size();
    const int nF = F.rows();
    Eigen::VectorXd d = phi.array() - level;
    for (int i = 0; i < nV; ++i) {
        if (std::abs(d[i]) < 1e-12) d[i] = 1e-12;
    }

    using EdgeKey = std::pair<int, int>;
    std::map<EdgeKey, int> key_to_id;
    std::vector<Eigen::Vector3d> node_pts;
    std::vector<std::vector<int>> adj;
    std::map<std::pair<int, int>, int> seg_face;

    auto get_edge_node = [&](int u, int v) -> int {
        if (u > v) std::swap(u, v);
        EdgeKey k{u, v};
        auto it = key_to_id.find(k);
        if (it != key_to_id.end()) return it->second;
        double alpha = d[u] / (d[u] - d[v]);
        Eigen::Vector3d pt = (1.0 - alpha) * V.row(u).transpose() + alpha * V.row(v).transpose();
        int id = static_cast<int>(node_pts.size());
        key_to_id[k] = id;
        node_pts.push_back(pt);
        adj.emplace_back();
        return id;
    };

    for (int fi = 0; fi < nF; ++fi) {
        int i0 = F(fi, 0), i1 = F(fi, 1), i2 = F(fi, 2);
        bool s0 = d[i0] > 0.0, s1 = d[i1] > 0.0, s2 = d[i2] > 0.0;
        if (s0 == s1 && s1 == s2) continue;

        int crossed[3];
        int nc = 0;
        const int pairs[3][2] = {{i0, i1}, {i1, i2}, {i2, i0}};
        for (int e = 0; e < 3; ++e) {
            int u = pairs[e][0], v = pairs[e][1];
            if ((d[u] > 0.0) != (d[v] > 0.0)) {
                crossed[nc++] = get_edge_node(u, v);
            }
        }
        if (nc == 2 && crossed[0] != crossed[1]) {
            int a = crossed[0], b = crossed[1];
            adj[a].push_back(b);
            adj[b].push_back(a);
            seg_face[{a, b}] = fi;
            seg_face[{b, a}] = fi;
        }
    }

    const int nN = static_cast<int>(node_pts.size());
    if (nN == 0) return {};

    std::vector<int> starts;
    starts.reserve(nN);
    for (int i = 0; i < nN; ++i) if (adj[i].size() == 1) starts.push_back(i);
    for (int i = 0; i < nN; ++i) if (adj[i].size() >= 2) starts.push_back(i);

    std::vector<bool> visited(nN, false);
    std::vector<Eigen::MatrixXd> polylines;
    const bool has_orient = (G_face.rows() == nF && N_face.rows() == nF);

    for (int st : starts) {
        if (visited[st] || adj[st].empty()) continue;
        bool is_closed = adj[st].size() >= 2;
        std::vector<int> chain;
        chain.push_back(st);
        visited[st] = true;
        int cur = st;
        while (true) {
            int nxt = -1;
            for (int cand : adj[cur]) {
                if (!visited[cand]) { nxt = cand; break; }
            }
            if (nxt < 0) break;
            chain.push_back(nxt);
            visited[nxt] = true;
            cur = nxt;
        }
        if (is_closed && chain.size() >= 3) {
            for (int cand : adj[cur]) {
                if (cand == st) { chain.push_back(st); break; }
            }
        }
        if (chain.size() >= 2) {
            if (has_orient) {
                double orient_sum = 0.0;
                for (size_t k = 0; k + 1 < chain.size(); ++k) {
                    auto it = seg_face.find({chain[k], chain[k + 1]});
                    if (it != seg_face.end()) {
                        int fi = it->second;
                        Eigen::Vector3d nf_v = N_face.row(fi).head<3>().transpose();
                        Eigen::Vector3d gf_v = G_face.row(fi).head<3>().transpose();
                        // Orient contour along (G x N) so right-handed tile frame has ey = N x ex = +G (uphill!)
                        Eigen::Vector3d t_dir = gf_v.cross(nf_v);
                        orient_sum += t_dir.dot(node_pts[chain[k + 1]] - node_pts[chain[k]]);
                    }
                }
                if (orient_sum < 0.0) std::reverse(chain.begin(), chain.end());
            }
            Eigen::MatrixXd pts(chain.size(), 3);
            for (size_t k = 0; k < chain.size(); ++k) pts.row(k) = node_pts[chain[k]];
            polylines.push_back(std::move(pts));
        }
    }
    return polylines;
}

StripeMeshesCpp build_stripe_meshes_cpp(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F,
    const Eigen::VectorXd& phi,
    double pitch
) {
    const int k_min = static_cast<int>(std::floor(phi.minCoeff() / pitch));
    const int k_max = static_cast<int>(std::ceil(phi.maxCoeff() / pitch));

    std::vector<Eigen::Vector3d> ev_v, od_v;
    std::vector<Eigen::Vector3i> ev_f, od_f;

    auto clip_half = [](const std::vector<Eigen::Vector3d>& pts, const std::vector<double>& vals,
                        double thresh, bool keep_ge,
                        std::vector<Eigen::Vector3d>& out_p, std::vector<double>& out_v) {
        out_p.clear();
        out_v.clear();
        const size_t n = pts.size();
        for (size_t i = 0; i < n; ++i) {
            const auto& p1 = pts[i];
            const auto& p2 = pts[(i + 1) % n];
            double v1 = vals[i], v2 = vals[(i + 1) % n];
            bool in1 = keep_ge ? (v1 >= thresh) : (v1 <= thresh);
            bool in2 = keep_ge ? (v2 >= thresh) : (v2 <= thresh);
            if (in1) {
                out_p.push_back(p1);
                out_v.push_back(v1);
            }
            if (in1 != in2 && std::abs(v2 - v1) > 1e-14) {
                double t = (thresh - v1) / (v2 - v1);
                out_p.push_back(p1 + t * (p2 - p1));
                out_v.push_back(thresh);
            }
        }
    };

    std::vector<Eigen::Vector3d> pts0(3), pa, pb;
    std::vector<double> vals0(3), va, vb;

    for (int fi = 0; fi < F.rows(); ++fi) {
        for (int c = 0; c < 3; ++c) {
            int vi = F(fi, c);
            pts0[c] = V.row(vi).transpose();
            vals0[c] = phi[vi];
        }
        int lo = static_cast<int>(std::floor(std::min({vals0[0], vals0[1], vals0[2]}) / pitch));
        int hi = static_cast<int>(std::floor(std::max({vals0[0], vals0[1], vals0[2]}) / pitch));
        for (int k = std::max(lo, k_min); k <= std::min(hi, k_max); ++k) {
            clip_half(pts0, vals0, k * pitch, true, pa, va);
            if (pa.size() < 3) continue;
            clip_half(pa, va, (k + 1) * pitch, false, pb, vb);
            if (pb.size() < 3) continue;
            auto& tv = ((k % 2 + 2) % 2 == 0) ? ev_v : od_v;
            auto& tf = ((k % 2 + 2) % 2 == 0) ? ev_f : od_f;
            int base = static_cast<int>(tv.size());
            for (const auto& p : pb) tv.push_back(p);
            for (size_t j = 1; j + 1 < pb.size(); ++j) {
                tf.emplace_back(base, base + static_cast<int>(j), base + static_cast<int>(j + 1));
            }
        }
    }

    StripeMeshesCpp out;
    out.even_V.resize(ev_v.size(), 3);
    for (size_t i = 0; i < ev_v.size(); ++i) out.even_V.row(i) = ev_v[i];
    out.even_F.resize(ev_f.size(), 3);
    for (size_t i = 0; i < ev_f.size(); ++i) out.even_F.row(i) = ev_f[i];
    out.odd_V.resize(od_v.size(), 3);
    for (size_t i = 0; i < od_v.size(); ++i) out.odd_V.row(i) = od_v[i];
    out.odd_F.resize(od_f.size(), 3);
    for (size_t i = 0; i < od_f.size(); ++i) out.odd_F.row(i) = od_f[i];
    return out;
}

BffResultCpp flatten_patch_bff_cpp(
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXi& F
) {
    const int nV = V.rows();
    const int nF = F.rows();

    // 1. Build upstream bff::PolygonSoup -> bff::Model
    bff::PolygonSoup soup;
    soup.positions.resize(nV);
    for (int i = 0; i < nV; ++i) {
        soup.positions[i] = bff::Vector(V(i, 0), V(i, 1), V(i, 2));
    }
    soup.indices.resize(3 * nF);
    for (int f = 0; f < nF; ++f) {
        soup.indices[3 * f + 0] = F(f, 0);
        soup.indices[3 * f + 1] = F(f, 1);
        soup.indices[3 * f + 2] = F(f, 2);
    }

    bff::Model model;
    std::vector<std::pair<int, int>> uncuttable;
    std::string err;
    if (!bff::MeshIO::buildModel(uncuttable, soup, model, err) || model.size() == 0) {
        throw std::runtime_error("BFF buildModel failed: " + err);
    }

    // 2. Flatten via upstream bff::BFF::flatten (u|_dM = 0 isometric-boundary / minimal-area-distortion)
    bff::Mesh& mesh = model[0];
    bff::BFF bff_solver(mesh);
    int nBnd = 0;
    for (bff::WedgeCIter w : mesh.cutBoundary()) { (void)w; ++nBnd; }
    bff::DenseMatrix u_zero(nBnd, 1);
    if (!bff_solver.flatten(u_zero, true)) {
        throw std::runtime_error("BFF::flatten failed");
    }

    // Also run upstream Distortion::computeQuasiConformalError to validate
    (void)bff::Distortion::computeQuasiConformalError(model);
    (void)bff::Distortion::computeAreaScaling(model);

    // 3. Extract physical-metre UV coordinates (multiply normalized UV by mesh.radius)
    Eigen::MatrixXd UV = Eigen::MatrixXd::Zero(nV, 2);
    for (bff::FaceCIter f = mesh.faces.begin(); f != mesh.faces.end(); ++f) {
        if (f->fillsHole) continue;
        bff::HalfEdgeCIter he = f->halfEdge();
        do {
            bff::VertexCIter v = he->vertex();
            int vIdx = (v->referenceIndex == -1) ? v->index : v->referenceIndex;
            int origIdx = model.globalVertexIndex(0, vIdx);
            const bff::Vector& uv = he->next()->corner()->uv;
            if (origIdx >= 0 && origIdx < nV) {
                UV(origIdx, 0) = uv.x * mesh.radius;
                UV(origIdx, 1) = uv.y * mesh.radius;
            }
            he = he->next();
        } while (he != f->halfEdge());
    }

    // Ensure orientation matches CCW faces of (V, F) in 2D
    double signed_area_2d = 0.0;
    for (int f = 0; f < nF; ++f) {
        Eigen::Vector2d q0 = UV.row(F(f, 0)), q1 = UV.row(F(f, 1)), q2 = UV.row(F(f, 2));
        signed_area_2d += (q1.x() - q0.x()) * (q2.y() - q0.y()) - (q1.y() - q0.y()) * (q2.x() - q0.x());
    }
    if (signed_area_2d < 0.0) {
        UV.col(0) = -UV.col(0);
    }
    Eigen::RowVector2d uv_mean = UV.colwise().mean();
    UV.rowwise() -= uv_mean;

    // 4. Ordered CCW boundary vertex loop from F
    std::map<std::pair<int, int>, int> edge_cnt;
    for (int f = 0; f < nF; ++f) {
        for (int k = 0; k < 3; ++k) {
            int a = F(f, k), b = F(f, (k + 1) % 3);
            if (a > b) std::swap(a, b);
            edge_cnt[{a, b}]++;
        }
    }
    std::unordered_map<int, int> nxt_bnd;
    int min_bv = nV;
    for (int f = 0; f < nF; ++f) {
        for (int k = 0; k < 3; ++k) {
            int u = F(f, k), v = F(f, (k + 1) % 3);
            int a = std::min(u, v), b = std::max(u, v);
            if (edge_cnt[{a, b}] == 1) {
                nxt_bnd[u] = v;
                min_bv = std::min(min_bv, u);
            }
        }
    }
    std::vector<int> b_loop;
    if (!nxt_bnd.empty()) {
        int cur = min_bv;
        for (size_t step = 0; step <= nxt_bnd.size(); ++step) {
            b_loop.push_back(cur);
            auto it = nxt_bnd.find(cur);
            if (it == nxt_bnd.end() || it->second == min_bv) break;
            cur = it->second;
        }
    }

    // 5. Per-face exact quasi-conformal & log-area distortion metrics (matching Distortion.cpp)
    BffResultCpp out;
    out.UV = UV;
    out.b_verts.resize(b_loop.size());
    for (size_t i = 0; i < b_loop.size(); ++i) out.b_verts[i] = b_loop[i];
    out.A_3d.resize(nF);
    out.qc_face.resize(nF);
    out.log_scale_face.resize(nF);

    double tot_a = 0.0, qc_sum = 0.0, log2_sum = 0.0, max_qc = 1.0;
    int n_flips = 0;
    std::vector<double> lin_scales(nF);

    for (int f = 0; f < nF; ++f) {
        Eigen::Vector3d p0 = V.row(F(f, 0)), p1 = V.row(F(f, 1)), p2 = V.row(F(f, 2));
        Eigen::Vector2d q0 = UV.row(F(f, 0)), q1 = UV.row(F(f, 1)), q2 = UV.row(F(f, 2));

        Eigen::Vector3d u1 = p1 - p0, u2 = p2 - p0;
        Eigen::Vector2d v1 = q1 - q0, v2 = q2 - q0;

        double p1_x = std::max(u1.norm(), 1e-15);
        Eigen::Vector3d e1 = u1 / p1_x;
        double p2_x = u2.dot(e1);
        Eigen::Vector3d e2_raw = u2 - p2_x * e1;
        double p2_y = std::max(e2_raw.norm(), 1e-15);

        double area_3d = 0.5 * std::max(u1.cross(u2).norm(), 1e-15);
        double dblA_2d = v1.x() * v2.y() - v1.y() * v2.x();
        if (dblA_2d <= 0.0) ++n_flips;
        double area_2d = 0.5 * std::max(std::abs(dblA_2d), 1e-20);

        Eigen::Vector2d Ss = v1 / p1_x;
        Eigen::Vector2d St = (v2 - (p2_x / p1_x) * v1) / p2_y;
        double a = Ss.squaredNorm();
        double b = Ss.dot(St);
        double c = St.squaredNorm();
        double disc = std::sqrt(std::max((a - c) * (a - c) + 4.0 * b * b, 0.0));
        double Gamma = std::sqrt(std::max(0.5 * (a + c + disc), 1e-20));
        double gamma = std::sqrt(std::max(0.5 * (a + c - disc), 1e-20));
        double qc = Gamma / std::max(gamma, 1e-12);
        double log_s = 0.5 * std::log(area_2d / area_3d);

        out.A_3d[f] = area_3d;
        out.qc_face[f] = qc;
        out.log_scale_face[f] = log_s;
        lin_scales[f] = std::exp(log_s);

        tot_a += area_3d;
        qc_sum += qc * area_3d;
        log2_sum += log_s * log_s * area_3d;
        max_qc = std::max(max_qc, qc);
    }

    std::sort(lin_scales.begin(), lin_scales.end());
    auto pct = [&](double q) {
        if (lin_scales.empty()) return 1.0;
        double idx = q * (lin_scales.size() - 1);
        size_t lo = static_cast<size_t>(std::floor(idx));
        size_t hi = std::min(lo + 1, lin_scales.size() - 1);
        double w = idx - lo;
        return (1.0 - w) * lin_scales[lo] + w * lin_scales[hi];
    };

    out.mean_qc = qc_sum / std::max(tot_a, 1e-15);
    out.max_qc = max_qc;
    out.rms_log_scale = std::sqrt(log2_sum / std::max(tot_a, 1e-15));
    out.linear_scale_p5 = pct(0.05);
    out.linear_scale_p95 = pct(0.95);
    out.flipped_triangles = n_flips;
    return out;
}

} // namespace mada
