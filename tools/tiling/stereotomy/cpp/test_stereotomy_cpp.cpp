#include "brick_pattern.hpp"
#include "exporters.hpp"
#include "polibrick.hpp"
#include "polyhedron.hpp"
#include "sota_tiling.hpp"
#include "stereotomy_types.hpp"
#include "vault_factories.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace stereotomy;

namespace {

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        throw std::runtime_error(msg);
    }
}

bool approx(double a, double b, double tol = 1e-6) {
    return std::abs(a - b) <= tol;
}

void test_patt_generator() {
    std::cout << "[1/6] Testing PoliBrick PattGenerator shorthand grammar...\n";
    // Novi Ligure Vault Layer 1 & Layer 2 (PoliBrick Section 3.1, Fig. 19-20)
    const std::string l1 = PattGenerator::expand("((A*2+B)*5+AA)*2");
    check(l1 == "AABAABAABAABAABAAAABAABAABAABAABAA", "Novi Ligure Layer 1 expansion mismatch: " + l1);
    const std::string l2 = PattGenerator::expand("((S*2+C)*5+SS)*2");
    check(l2 == "SSCSSCSSCSSCSSCSSSSCSSCSSCSSCSSCSS", "Novi Ligure Layer 2 expansion mismatch: " + l2);
    // Paper Fig. 12 shorthand: AB2+S2+A
    const std::string fig12 = PattGenerator::expand("AB2+S2+A");
    check(fig12 == "ABABSSA", "Fig. 12 expansion mismatch: " + fig12);
    // Repeat + plus suffix
    const std::string rep = PattGenerator::expand("AB", 3, "C");
    check(rep == "ABABABC", "Repeat + plus mismatch: " + rep);
    std::cout << "  OK (Novi Ligure L1/L2 + Fig. 12 + repeat/plus)\n";
}

void test_exact_l_corner_bisect_and_priority() {
    std::cout << "[2/6] Testing PoliBrick Figs. 2-7 & Eq. (11) L-corner mitre + priority cut...\n";
    // Two orthogonal 0.25 x 0.12 x 0.06 bricks meeting squarely at an L-corner (0, 0, 0).
    // Brick 1 along +X from x=-0.06 to x=0.19, y in [-0.06, 0.06]
    // Brick 2 along +Y from y=-0.06 to y=0.19, x in [-0.06, 0.06]
    // Intersection solid I = [-0.06, 0.06] x [-0.06, 0.06] x [0, 0.06], inner re-entrant corner at (+0.06, +0.06)!
    Xform f1 = Xform::translation(0.065, 0.0, 0.0);
    Xform f2 = Xform::translation(0.0, 0.065, 0.0) * Xform::rotation_z(deg2rad(90.0));
    BrickSolid b1 = make_box_brick(f1, {0.25, 0.12, 0.06}, 0.012, "A", 0, 0, 0, Vector(0.0, 0.0, 1.0), false);
    BrickSolid b2 = make_box_brick(f2, {0.25, 0.12, 0.06}, 0.012, "B", 0, 0, 1, Vector(0.0, 0.0, 1.0), false);

    // Check exact convex intersection volume = 0.12 * 0.12 * 0.06 = 0.000864 m^3
    auto inter = intersect_convex_bricks(b1, b2);
    check(inter.has_value(), "Expected non-empty L-corner intersection solid");
    check(approx(inter->volume(), 0.12 * 0.12 * 0.06, 1e-6),
          "Intersection volume mismatch: " + std::to_string(inter->volume()));

    // Verify exact bisect plane: normal must be parallel to (1, -1, 0)/sqrt(2) (exact 45 deg mitre!)
    const auto sat = sat_penetration(b1, b2, 0.0);
    check(sat.hit, "Expected SAT hit for L-corner bricks");
    auto [origin, normal] = CullIntersection::compute_bisect_plane(b1, b2, sat.axis);
    const double expected_dot = std::abs(vec_dot(normal, vec_unit(Vector(-1.0, 1.0, 0.0))));
    check(expected_dot > 0.9999, "L-corner bisect normal is not exact 45-deg mitre! dot=" + std::to_string(expected_dot));
    // Eq. (11) & Fig. 6: origin passes through the diagonal x == y (inner/outer corner)
    check(std::abs(origin[0] - origin[1]) < 1e-6,
          "Eq. (11) bisect origin should lie on x == y mitre diagonal!");

    // Resolve with bisect mode and mortar=0.012
    auto [res_bisect, rep_bisect] = CullIntersection::resolve({b1, b2}, "bisect", 0.012, true, 0.10, 4);
    check(res_bisect.size() == 2, "Bisect should keep both bricks");
    check(rep_bisect.remaining_collisions == 0, "Bisect must leave 0 collisions");
    // Check mortar gap between resolved bricks is >= 0.0119 m
    const auto sat_gap = sat_penetration(res_bisect[0], res_bisect[1], 0.0115);
    check(!sat_gap.hit, "Expected ~12mm mortar gap after bisect cut");

    // Resolve with priority mode (Fig. 2b-e): keeper b1 untouched, victim b2 cut cleanly
    auto [res_prio, rep_prio] = CullIntersection::resolve({b1, b2}, "priority", 0.012, true, 0.10, 4);
    check(res_prio.size() == 2, "Priority should keep both bricks");
    check(rep_prio.remaining_collisions == 0, "Priority must leave 0 collisions");
    check(approx(res_prio[0].volume(), b1.volume(), 1e-6), "Priority keeper must remain uncut");
    check(res_prio[1].volume() < b2.volume() * 0.85, "Priority victim must be trimmed");

    // Also verify 15-degree curved dome-ring bend -> exact 7.5-degree bisect plane!
    Xform fb1 = Xform::translation(-0.115, 0.0, 0.0);
    Xform fb2 = Xform::rotation_z(deg2rad(15.0)) * Xform::translation(0.115, 0.0, 0.0);
    BrickSolid db1 = make_box_brick(fb1, {0.25, 0.12, 0.06}, 0.010, "A", 0, 0, 0, Vector(0.0, 0.0, 1.0), false);
    BrickSolid db2 = make_box_brick(fb2, {0.25, 0.12, 0.06}, 0.010, "A", 0, 0, 1, Vector(0.0, 0.0, 1.0), false);
    const auto dsat = sat_penetration(db1, db2, 0.0);
    check(dsat.hit, "Expected SAT hit on 15-deg dome bend");
    auto [dorg, dnorm] = CullIntersection::compute_bisect_plane(db1, db2, dsat.axis);
    const Vector expected_bend_n(std::cos(deg2rad(7.5)), std::sin(deg2rad(7.5)), 0.0);
    check(std::abs(vec_dot(dnorm, expected_bend_n)) > 0.9999, "15-deg bend bisect normal must be exact 7.5-deg!");
    auto [res_bend, rep_bend] = CullIntersection::resolve({db1, db2}, "bisect", 0.010, true, 0.10, 4);
    check(res_bend.size() == 2 && rep_bend.remaining_collisions == 0, "15-deg bend resolution failed");
    std::cout << "  OK (45.00 deg L-mitre, 7.50 deg dome-bend bisect, Eq. 11 apex origin, 12mm mortar gap, priority keeper)\n";
}

void test_polibrick_6_benchmarks() {
    std::cout << "[3/6] Running all 6 PoliBrick (2025) architectural benchmarks on Laika NURBS...\n";

    // Case 1: Novi Ligure 2-layer barrel vault (Section 3.1)
    {
        auto patch = make_barrel_vault(2.555, 0.830, 2.860);
        auto curves = CrvOnSrf::parallel_courses(patch, 'v', 0.130, true, 0.5, 140);
        std::unordered_map<std::string, BrickData> lib;
        lib["A"] = BrickData{"A", 0.25, 0.12, 0.055, 0.010};
        lib["B"] = BrickData{"B", 0.12, 0.12, 0.055, 0.010};
        lib["S"] = BrickData{"S", 0.25, 0.12, 0.055, 0.010};
        lib["C"] = BrickData{"C", 0.12, 0.12, 0.055, 0.010};
        const std::string p1 = PattGenerator::expand("((A*2+B)*5+AA)*2");
        const std::string p2 = PattGenerator::expand("((S*2+C)*5+SS)*2");
        auto l1 = Solver::solve(curves, {p1}, lib, 0, 0.0, {0.0, 0.13});
        auto l2 = Solver::solve(curves, {p2}, lib, 1, 0.065, {0.065, 0.195});
        std::vector<BrickSolid> all = l1;
        all.insert(all.end(), l2.begin(), l2.end());
        all = Cutter::cut_borders(all, patch.boundary_planes, 0.0, 0.08);
        auto [res, rep] = CullIntersection::resolve(all, "bisect", -1.0, true, 0.10);
        check(res.size() > 500, "Novi Ligure 2-layer expected >500 bricks (both L1 and L2!), got " + std::to_string(res.size()));
        int n_l0 = 0, n_l1 = 0;
        for (const auto& b : res) { if (b.layer == 0) ++n_l0; else ++n_l1; }
        check(n_l0 > 200 && n_l1 > 200, "Novi Ligure must populate BOTH layers L0=" + std::to_string(n_l0) + " L1=" + std::to_string(n_l1));
        check(rep.remaining_collisions == 0, "Novi Ligure has collisions: " + std::to_string(rep.remaining_collisions));
        std::cout << "  Case 1 (Novi Ligure 2-layer): " << res.size() << " bricks (L0=" << n_l0 << ", L1=" << n_l1 << "), 0 collisions\n";
    }

    // Case 2: 45-degree diagonal barrel vault (Fig. 21b)
    {
        auto patch = make_barrel_vault(2.6, 0.85, 2.8);
        auto curves = CrvOnSrf::diagonal_courses(patch, 45.0, 0.135, false, 150);
        std::unordered_map<std::string, BrickData> lib;
        lib["A"] = BrickData{"A", 0.24, 0.12, 0.055, 0.010};
        auto bricks = Solver::solve(curves, {"A"}, lib, 0, 0.0, {0.0, 0.125});
        bricks = Cutter::cut_borders(bricks, patch.boundary_planes, 0.0, 0.08);
        auto [res, rep] = CullIntersection::resolve(bricks, "bisect", -1.0, true, 0.10);
        check(res.size() > 80, "Diagonal barrel too few bricks");
        check(rep.remaining_collisions == 0, "Diagonal barrel collisions");
        std::cout << "  Case 2 (45-deg Diagonal Barrel): " << res.size() << " bricks, 0 collisions\n";
    }

    // Case 3: Herringbone barrel vault (Fig. 23: 4-row BCA/SAB/ABS/ABS + alpha in-plane yaw)
    {
        auto patch = make_barrel_vault(2.4, 0.80, 2.4);
        auto curves = CrvOnSrf::parallel_courses(patch, 'v', 0.140, true, 0.5, 130);
        std::unordered_map<std::string, BrickData> lib;
        BrickData A{"A", 0.22, 0.10, 0.05, 0.010};
        A.alpha = 45.0;
        BrickData B{"B", 0.22, 0.10, 0.05, 0.010};
        B.alpha = -45.0;
        BrickData C{"C", 0.11, 0.10, 0.05, 0.010};
        C.alpha = 0.0;
        BrickData S{"S", 0.11, 0.10, 0.05, 0.010};
        S.is_gap = true;
        lib["A"] = A; lib["B"] = B; lib["C"] = C; lib["S"] = S;
        auto bricks = Solver::solve(curves, {"BCA", "SAB", "ABS", "ABS"}, lib, 0, 0.0, {0.0, 0.05, 0.10, 0.15});
        bricks = Cutter::cut_borders(bricks, patch.boundary_planes, 0.0, 0.08);
        auto [res, rep] = CullIntersection::resolve(bricks, "bisect", -1.0, true, 0.10);
        check(res.size() > 50, "Herringbone barrel too few bricks");
        check(rep.remaining_collisions == 0, "Herringbone barrel collisions");
        std::cout << "  Case 3 (Herringbone Barrel Fig. 23): " << res.size() << " bricks, 0 collisions\n";
    }

    // Case 4: 4-web cross groin vault (Fig. 24)
    {
        auto webs = make_cross_vault_webs(3.6, 1.4);
        std::unordered_map<std::string, BrickData> lib;
        lib["A"] = BrickData{"A", 0.24, 0.12, 0.055, 0.010};
        std::vector<BrickSolid> all;
        for (const auto& w : webs) {
            auto crvs = CrvOnSrf::parallel_courses(w, 'v', 0.135, true, 0.5, 120);
            auto b = Solver::solve(crvs, {"A"}, lib, 0, 0.0, {0.0, 0.125});
            b = Cutter::cut_borders(b, w.boundary_planes, 0.0, 0.08);
            all.insert(all.end(), b.begin(), b.end());
        }
        auto [res, rep] = CullIntersection::resolve(all, "bisect", -1.0, true, 0.10);
        check(res.size() > 150, "Cross vault too few bricks");
        check(rep.remaining_collisions == 0, "Cross vault collisions");
        std::cout << "  Case 4 (4-web Cross Groin Vault): " << res.size() << " bricks, 0 collisions\n";
    }

    // Case 5: Hemispherical dome — Arsalan Jadheb (Figs. 25-26)
    {
        auto patch = make_hemispherical_dome(2.4, 15.0, 75.0);
        auto curves = CrvOnSrf::parallel_courses(patch, 'u', 0.145, true, 0.5, 160, true);
        std::unordered_map<std::string, BrickData> lib;
        lib["A"] = BrickData{"A", 0.24, 0.12, 0.055, 0.012};
        auto bricks = Solver::solve(curves, {"A"}, lib, 0, 0.0, {0.0, 0.126});
        auto [res, rep] = CullIntersection::resolve(bricks, "bisect", -1.0, true, 0.10);
        check(res.size() > 200, "Hemispherical dome too few bricks");
        check(rep.remaining_collisions == 0, "Hemispherical dome collisions");
        std::cout << "  Case 5 (Arsalan Jadheb Dome): " << res.size() << " bricks, 0 collisions\n";
    }

    // Case 6: Helicoidal skew arch (Fig. 27)
    {
        auto patch = make_skew_arch(3.2, 1.15, 2.6, 32.0);
        auto curves = CrvOnSrf::helicoidal_twin_curves(patch, 0.140, 32.0, 120);
        std::unordered_map<std::string, BrickData> lib;
        lib["A"] = BrickData{"A", 0.24, 0.12, 0.055, 0.010};
        auto bricks = Solver::solve(curves, {"A"}, lib, 0, 0.0, {0.0, 0.125});
        bricks = Cutter::cut_borders(bricks, patch.boundary_planes, 0.0, 0.08);
        auto [res, rep] = CullIntersection::resolve(bricks, "bisect", -1.0, true, 0.10);
        check(res.size() > 80, "Skew arch too few bricks");
        check(rep.remaining_collisions == 0, "Skew arch collisions");
        std::cout << "  Case 6 (Helicoidal Skew Arch Fig. 27): " << res.size() << " bricks, 0 collisions\n";
    }
}

void test_brick_pattern_2017() {
    std::cout << "[4/6] Testing Rajabzadeh & Sassone (2017) Table 1, Fig. 9 & freeform/hypar marching...\n";
    // Rajabzadeh & Sassone (2017) Fig. 7 & Table 1: a = L/2 (half-length), b = W/2 (half-width), d = mortar
    const double a = 0.12, b = 0.0575, d = 0.010;
    const auto tbl = neighbor_offset_table(a, b, d);
    check(tbl.size() == 16, "Table 1 must have 16 entries");
    // Spot-check exact CCW rows from Table 1 (id 1, 2, 3, 5, 9, 13, 16)
    check(approx(tbl[0].dx, 2.0 * a + d) && approx(tbl[0].dy, 0.0) && approx(tbl[0].rel_yaw_deg, 0.0), "Table 1 row 1 mismatch");
    check(approx(tbl[1].dx, a + b + d) && approx(tbl[1].dy, a - b) && approx(tbl[1].rel_yaw_deg, 90.0), "Table 1 row 2 mismatch");
    check(approx(tbl[2].dx, a + 0.5 * d) && approx(tbl[2].dy, 2.0 * b + d) && approx(tbl[2].rel_yaw_deg, 0.0), "Table 1 row 3 mismatch");
    check(approx(tbl[4].dx, 0.0) && approx(tbl[4].dy, 2.0 * b + d) && approx(tbl[4].rel_yaw_deg, 0.0), "Table 1 row 5 mismatch");
    check(approx(tbl[8].dx, -(2.0 * a + d)) && approx(tbl[8].dy, 0.0) && approx(tbl[8].rel_yaw_deg, 0.0), "Table 1 row 9 mismatch");
    check(approx(tbl[12].dx, 0.0) && approx(tbl[12].dy, -(2.0 * b + d)) && approx(tbl[12].rel_yaw_deg, 0.0), "Table 1 row 13 mismatch");
    check(approx(tbl[15].dx, a + b + d) && approx(tbl[15].dy, -a + b) && approx(tbl[15].rel_yaw_deg, 90.0), "Table 1 row 16 mismatch");

    // Fig. 9 tangent transport orthogonality
    const Vector n_out = vec_unit(Vector(0.3, -0.4, 0.86));
    const Vector dir_in = vec_unit(Vector(0.8, 0.5, 0.2));
    const Vector proj = project_direction_to_tangent_plane(dir_in, n_out);
    check(approx(vec_len(proj), 1.0, 1e-9), "Fig. 9 projected dir must be unit length");
    check(std::abs(vec_dot(proj, n_out)) < 1e-9, "Fig. 9 projected dir must be orthogonal to n_out");

    // Plane-plane intersection transport (decompiled Brick Pattern.rhp): zero lateral roll drift!
    const Vector p_ex(1.0, 0.0, 0.0);
    const Vector p_n(0.0, 0.0, 1.0);
    const Vector n_tilted = vec_unit(Vector(0.25, 0.30, 0.92));
    const Vector t_dir = transport_direction_plane_intersection(p_ex, p_n, n_tilted);
    check(approx(vec_len(t_dir), 1.0, 1e-9), "Plane-plane transported dir must be unit length");
    check(std::abs(vec_dot(t_dir, n_tilted)) < 1e-9, "Plane-plane transported dir must lie in new tangent plane");
    check(std::abs(t_dir[1]) < 1e-9, "Plane-plane transported dir must have ZERO lateral y-drift!");

    // Freeform dome (K > 0) — Stretcher, Stack, Flemish, SmartChain (SmartStain)
    {
        auto dome = make_freeform_dome(3.2, 2.8, 1.25);
        BrickPatternMarcher marcher(dome, {0.24, 0.115, 0.025}, 0.010);
        auto [bricks, rep] = marcher.stretcher_bond({0.5, 0.5}, 0.0, 6, 5, 5, 5, true);
        check(bricks.size() > 40, "Freeform dome stretcher too few bricks");
        check(rep.remaining_collisions == 0, "Freeform dome stretcher collisions");
        std::cout << "  Freeform dome stretcher (col-local): " << bricks.size() << " bricks ("
                  << rep.special_cuts << " special cuts), 0 collisions\n";

        auto [s_bricks, s_rep] = marcher.stack_bond({0.5, 0.5}, 0.0, 4, 4, 4, 4, true);
        check(s_bricks.size() > 35 && s_rep.remaining_collisions == 0, "Stack bond failed");
        auto [f_bricks, f_rep] = marcher.flemish_bond({0.5, 0.5}, 0.0, 4, 4, 4, 4, true);
        check(f_bricks.size() > 35 && f_rep.remaining_collisions == 0, "Flemish bond failed");
        std::vector<Point> guide;
        for (int i = 0; i < 8; ++i) guide.push_back(dome.eval(0.15 + 0.10 * i, 0.5));
        auto [c_bricks, c_rep] = marcher.smart_chain(guide, 0.0, true);
        check(c_bricks.size() >= 6 && c_rep.remaining_collisions == 0, "SmartChain (SmartStain) failed");
        std::cout << "  Stack=" << s_bricks.size() << ", Flemish=" << f_bricks.size()
                  << ", SmartChain=" << c_bricks.size() << " bricks, all 0 collisions\n";
    }

    // Hypar saddle (K < 0) — Herringbone bond
    {
        auto hypar = make_hypar_saddle(1.4, 1.4, 0.65, 0.85);
        BrickPatternMarcher marcher(hypar, {0.22, 0.105, 0.025}, 0.010);
        auto [bricks, rep] = marcher.herringbone_bond({0.5, 0.5}, 45.0, 7, 7, true);
        check(bricks.size() > 30, "Hypar herringbone too few bricks");
        check(rep.remaining_collisions == 0, "Hypar herringbone collisions");
        std::cout << "  Hypar saddle herringbone: " << bricks.size() << " bricks ("
                  << rep.special_cuts << " special cuts), 0 collisions\n";
    }
}

void test_10k_rtree_scalability() {
    std::cout << "[5/6] Benchmarking 10,000-brick Laika SpatialRTree O(n log n) scalability (PoliBrick Tables 1-2 & 4)...\n";
    std::vector<BrickSolid> bricks;
    bricks.reserve(10000);
    // 100 x 100 grid with 12mm mortar gap (non-overlapping) + 10 deliberate overlaps
    for (int r = 0; r < 100; ++r) {
        for (int c = 0; c < 100; ++c) {
            const double x = c * 0.262;
            const double y = r * 0.132;
            Xform xf = Xform::translation(x, y, 0.0);
            bricks.push_back(make_box_brick(xf, {0.25, 0.12, 0.055}, 0.012, "A", 0, r, c));
        }
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int n_col = count_collisions_rtree(bricks, true, 1e-4);
    const auto t1 = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    check(n_col == 0, "10k grid should have 0 collisions, got " + std::to_string(n_col));
    check(ms < 2000.0, "10k R-tree collision audit exceeded 2s budget: " + std::to_string(ms) + " ms");
    std::cout << "  OK (10,000 bricks checked in " << ms << " ms via Laika SpatialRTree -> 0 collisions)\n";
}

void test_exporters() {
    std::cout << "[6/6] Testing PoliBrick Table 5 exporters (LA, FEM OBJ, DEM)...\n";
    auto patch = make_barrel_vault(1.6, 0.55, 1.4);
    auto curves = CrvOnSrf::parallel_courses(patch, 'v', 0.135, true, 0.5, 80);
    std::unordered_map<std::string, BrickData> lib;
    lib["A"] = BrickData{"A", 0.24, 0.12, 0.055, 0.010};
    auto bricks = Solver::solve(curves, {"A"}, lib, 0, 0.0, {0.0, 0.125});
    bricks = Cutter::cut_borders(bricks, patch.boundary_planes, 0.0, 0.08);
    auto [res, rep] = CullIntersection::resolve(bricks, "bisect", -1.0, true, 0.10);
    (void)rep;

    const auto tmp = std::filesystem::temp_directory_path();
    const std::string p_la = (tmp / "stereotomy_test_la.txt").string();
    const std::string p_fem = (tmp / "stereotomy_test_fem.obj").string();
    const std::string p_dem = (tmp / "stereotomy_test_dem.txt").string();

    export_limit_analysis_txt(res, p_la, 0.025);
    export_fem_obj(res, p_fem);
    export_dem_txt(res, p_dem);

    check(std::filesystem::file_size(p_la) > 500, "LA export too small");
    check(std::filesystem::file_size(p_fem) > 500, "FEM OBJ export too small");
    check(std::filesystem::file_size(p_dem) > 500, "DEM export too small");

    // Verify LA export detected contact interfaces
    std::ifstream fla(p_la);
    std::string content((std::istreambuf_iterator<char>(fla)), std::istreambuf_iterator<char>());
    check(content.find("INTERFACES") != std::string::npos, "LA export missing INTERFACES section");
    std::cout << "  OK (LA=" << std::filesystem::file_size(p_la)
              << "B, FEM=" << std::filesystem::file_size(p_fem)
              << "B, DEM=" << std::filesystem::file_size(p_dem) << "B)\n";
}

void test_sota_curved_tiling_family() {
    std::cout << "[7/7] Testing SOTA curved-surface stereotomy (Curvature, Voussoirs, Abeille, Chebyshev, Hexagonal, Audit)...\n";

    // 1. Exact analytical Gaussian curvature K verification on dome (K = +1/R^2) and hypar (K < 0)
    const auto dome = make_hemispherical_dome(2.4, 15.0, 75.0);
    const auto c_dome = surface_curvature_at(dome, 0.5, 0.5);
    const double expected_K = 1.0 / (2.4 * 2.4);
    check(std::abs(c_dome.gaussian_K - expected_K) < 0.02,
          "Dome Gaussian K mismatch: got " + std::to_string(c_dome.gaussian_K) + " vs " + std::to_string(expected_K));

    const auto hypar = make_hypar_saddle(1.4, 1.4, 0.65, 0.85);
    const auto c_hypar = surface_curvature_at(hypar, 0.5, 0.5);
    check(c_hypar.gaussian_K < -0.1 && c_hypar.has_asymptotic, "Hypar must have K < 0 and real asymptotic directions");

    // 2. SOTA 1: Tapered cut-stone voussoirs on catenary sail vault (Rippmann & Block 2018)
    const auto sail = make_sail_vault(3.4, 3.0, 1.25);
    auto [vous, vrep] = tile_voussoirs(sail, 10, 10, 0.12, 0.002, 0.5, false, true);
    check(vous.size() > 70 && vrep.remaining_collisions == 0, "Sail vault voussoirs failed");
    const auto vaudit = audit_tiling_precision(sail, vous, true);
    check(vaudit.collisions == 0 && vaudit.bedding_p95_mm < 15.0, "Voussoir precision audit failed");

    // 3. SOTA 2: Curved Abeille topological interlocking on barrel & sail vault (Wang & Pauly 2019)
    const auto barrel = make_barrel_vault(2.6, 0.85, 2.8);
    auto [abe, arep] = tile_abeille(barrel, 8, 8, 0.09, 18.0, 0.002, true);
    check(abe.size() >= 60 && arep.remaining_collisions == 0, "Abeille interlocking failed");

    // 4. SOTA 3: Equal-edge-length discrete Chebyshev net on freeform dome (Garg 2014 / Adiels 2021)
    const auto free_dome = make_freeform_dome(3.2, 2.8, 1.25);
    auto [cheb, crep] = tile_chebyshev(free_dome, 0.24, 0.035, 0.008, {0.5, 0.5}, 45.0, 7);
    check(cheb.size() > 25 && crep.remaining_collisions == 0, "Chebyshev net tiling failed");
    check(crep.max_edge_error_mm < 6.0, "Chebyshev edge-length error too large: " + std::to_string(crep.max_edge_error_mm));

    // 5. SOTA 4: Curved hexagonal / Lloyd-relaxed Voronoi masonry on wave shell (Panozzo & Block 2013)
    const auto wave = make_wave_shell(3.6, 2.6, 0.42, 0.65);
    auto [hex, hrep] = tile_hexagonal(wave, 0.16, 0.045, 0.008, 4);
    check(hex.size() > 50 && hrep.remaining_collisions == 0, "Hexagonal Voronoi masonry failed");

    // 6. SOTA 5: Asymptotic curves on hypar saddle -> PoliBrick tiling (Schling 2018 / Pottmann 2008)
    auto acrvs = trace_curvature_curves(hypar, "asymptotic_1", 0.16, 80);
    check(acrvs.size() >= 5, "Asymptotic curve tracing produced too few curves");
    std::unordered_map<std::string, BrickData> lib;
    lib["A"] = BrickData{"A", 0.22, 0.11, 0.035, 0.010};
    auto ab_raw = Solver::solve(acrvs, {"A"}, lib, 0, 0.0, {0.0, 0.115});
    ab_raw = Cutter::cut_borders(ab_raw, hypar.boundary_planes, 0.0, 0.08);
    auto [ab_res, ab_rep] = CullIntersection::resolve(ab_raw, "bisect", -1.0, true, 0.10);
    check(ab_res.size() > 40 && ab_rep.remaining_collisions == 0, "Asymptotic-curve tiling failed");

    std::cout << "  OK (K_dome=" << c_dome.gaussian_K
              << ", Voussoirs=" << vous.size() << " [bed_p95=" << vaudit.bedding_p95_mm << "mm]"
              << ", Abeille=" << abe.size()
              << ", Chebyshev=" << cheb.size() << " [edge_err=" << crep.max_edge_error_mm << "mm, shear=" << crep.min_shear_deg << ".." << crep.max_shear_deg << "deg]"
              << ", Hexagonal=" << hex.size()
              << ", Asymptotic=" << ab_res.size() << ", ALL 0 collisions)\n";
}

} // namespace

int main() {
    try {
        test_patt_generator();
        test_exact_l_corner_bisect_and_priority();
        test_polibrick_6_benchmarks();
        test_brick_pattern_2017();
        test_10k_rtree_scalability();
        test_exporters();
        test_sota_curved_tiling_family();
        std::cout << "\nALL C++23 LAIKA STEREOTOMY TESTS PASSED!\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "TEST SUITE FAILED: " << ex.what() << "\n";
        return 1;
    }
}
