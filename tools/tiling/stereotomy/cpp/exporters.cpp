#include "exporters.hpp"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace stereotomy {

std::string export_limit_analysis_txt(
    const std::vector<BrickSolid>& bricks,
    const std::string& path,
    double interface_tol
) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open LA export path: " + path);
    out << std::fixed << std::setprecision(6);

    out << "# PoliBrick Limit Analysis Export (C++ Laika Kernel)\n";
    out << "# BLOCKS " << bricks.size() << "\n\n";

    // Nodes
    std::vector<int> v_offsets;
    v_offsets.reserve(bricks.size());
    int nid = 1;
    out << "NODES\n";
    for (const auto& b : bricks) {
        v_offsets.push_back(nid);
        for (const auto& p : b.vertices) {
            out << nid++ << " " << p[0] << " " << p[1] << " " << p[2] << "\n";
        }
    }

    // Elements
    out << "\nELEMENTS\n";
    for (size_t i = 0; i < bricks.size(); ++i) {
        const auto& b = bricks[i];
        const size_t nv = b.vertices.size();
        const std::string etype = (nv == 8) ? "Hexa8" : (nv == 6 ? "Wedge6" : ("Poly" + std::to_string(nv)));
        out << (i + 1) << " " << etype << " " << b.brick_type << " " << b.layer;
        for (size_t k = 0; k < nv; ++k) {
            out << " " << (v_offsets[i] + static_cast<int>(k));
        }
        out << "\n";
    }

    // Interfaces via Laika SpatialRTree
    SpatialRTree<int, double, 3> rtree;
    std::vector<std::array<double, 3>> los(bricks.size()), his(bricks.size());
    for (size_t i = 0; i < bricks.size(); ++i) {
        auto [lo, hi] = bricks[i].aabb_bounds();
        los[i] = lo;
        his[i] = hi;
        rtree.insert(lo.data(), hi.data(), static_cast<int>(i));
    }

    out << "\nINTERFACES\n";
    int iface_id = 1;
    for (size_t i = 0; i < bricks.size(); ++i) {
        double qmin[3] = {los[i][0] - interface_tol, los[i][1] - interface_tol, los[i][2] - interface_tol};
        double qmax[3] = {his[i][0] + interface_tol, his[i][1] + interface_tol, his[i][2] + interface_tol};
        std::vector<Vector> ni;
        std::vector<Point> ci;
        bricks[i].face_normals_and_centers(ni, ci);

        rtree.search(qmin, qmax, [&](const int& j_raw) -> bool {
            const size_t j = static_cast<size_t>(j_raw);
            if (j <= i) return true;
            std::vector<Vector> nj;
            std::vector<Point> cj;
            bricks[j].face_normals_and_centers(nj, cj);
            double best_d = interface_tol + 1.0;
            Point mid_pt(0.0, 0.0, 0.0);
            Vector best_n(0.0, 0.0, 1.0);
            for (size_t a = 0; a < ni.size(); ++a) {
                for (size_t b = 0; b < nj.size(); ++b) {
                    if (vec_dot(ni[a], nj[b]) > -0.75) continue;
                    const double d = std::abs(vec_dot(cj[b] - ci[a], ni[a]));
                    if (d <= interface_tol && vec_len(cj[b] - ci[a]) < 0.35 && d < best_d) {
                        best_d = d;
                        mid_pt = Point(0.5 * (ci[a][0] + cj[b][0]), 0.5 * (ci[a][1] + cj[b][1]), 0.5 * (ci[a][2] + cj[b][2]));
                        best_n = ni[a];
                    }
                }
            }
            if (best_d <= interface_tol) {
                out << iface_id++ << " " << (i + 1) << " " << (j + 1) << " "
                    << mid_pt[0] << " " << mid_pt[1] << " " << mid_pt[2] << " "
                    << best_n[0] << " " << best_n[1] << " " << best_n[2] << " " << best_d << "\n";
            }
            return true;
        });
    }
    return path;
}

std::string export_fem_obj(
    const std::vector<BrickSolid>& bricks,
    const std::string& path
) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open FEM OBJ path: " + path);
    out << std::fixed << std::setprecision(6);
    out << "# PoliBrick FEM Mesh Export (C++ Laika Kernel)\n";
    int v_off = 1;
    for (size_t i = 0; i < bricks.size(); ++i) {
        const auto& b = bricks[i];
        out << "g brick_" << i << "_" << b.brick_type << "_L" << b.layer << "\n";
        for (const auto& p : b.vertices) {
            out << "v " << p[0] << " " << p[1] << " " << p[2] << "\n";
        }
        for (const auto& f : b.faces) {
            if (f.size() < 3) continue;
            for (size_t k = 1; k + 1 < f.size(); ++k) {
                out << "f " << (v_off + f[0]) << " " << (v_off + f[k]) << " " << (v_off + f[k + 1]) << "\n";
            }
        }
        v_off += static_cast<int>(b.vertices.size());
    }
    return path;
}

std::string export_dem_txt(
    const std::vector<BrickSolid>& bricks,
    const std::string& path
) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open DEM export path: " + path);
    out << std::fixed << std::setprecision(6);
    out << "# PoliBrick DEM Export (3DEC-compatible vertex blocks, C++ Laika Kernel)\n";
    out << "N_BLOCKS " << bricks.size() << "\n";
    for (size_t i = 0; i < bricks.size(); ++i) {
        const auto& b = bricks[i];
        out << "BLOCK " << (i + 1) << " TYPE " << b.brick_type << " LAYER " << b.layer
            << " VERTS " << b.vertices.size() << " FACES " << b.faces.size() << "\n";
        for (const auto& p : b.vertices) {
            out << "  V " << p[0] << " " << p[1] << " " << p[2] << "\n";
        }
        for (const auto& f : b.faces) {
            out << "  F";
            for (int idx : f) out << " " << idx;
            out << "\n";
        }
    }
    return path;
}

} // namespace stereotomy
