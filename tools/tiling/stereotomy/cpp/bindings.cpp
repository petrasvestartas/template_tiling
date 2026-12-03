#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/vector.h>

#include "brick_pattern.hpp"
#include "exporters.hpp"
#include "polibrick.hpp"
#include "polyhedron.hpp"
#include "sota_tiling.hpp"
#include "stereotomy_types.hpp"
#include "vault_factories.hpp"

#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace nb = nanobind;
using namespace nb::literals;

namespace {

using namespace stereotomy;

double dict_get_double(const nb::dict& d, const char* key, double fallback) {
    if (d.contains(key)) {
        return nb::cast<double>(d[key]);
    }
    return fallback;
}

int dict_get_int(const nb::dict& d, const char* key, int fallback) {
    if (d.contains(key)) {
        return nb::cast<int>(d[key]);
    }
    return fallback;
}

bool dict_get_bool(const nb::dict& d, const char* key, bool fallback) {
    if (d.contains(key)) {
        return nb::cast<bool>(d[key]);
    }
    return fallback;
}

std::string dict_get_str(const nb::dict& d, const char* key, const std::string& fallback) {
    if (d.contains(key)) {
        return nb::cast<std::string>(d[key]);
    }
    return fallback;
}

std::vector<BoundaryPlane> parse_boundary_planes(const nb::list& raw) {
    std::vector<BoundaryPlane> out;
    out.reserve(raw.size());
    for (auto item : raw) {
        BoundaryPlane bp;
        if (nb::isinstance<nb::dict>(item)) {
            nb::dict d = nb::cast<nb::dict>(item);
            auto o = nb::cast<std::array<double, 3>>(d["origin"]);
            auto n = nb::cast<std::array<double, 3>>(d["outward_normal"]);
            bp.origin = Point(o[0], o[1], o[2]);
            bp.outward_normal = vec_unit(Vector(n[0], n[1], n[2]));
        } else {
            auto pair = nb::cast<std::pair<std::array<double, 3>, std::array<double, 3>>>(item);
            bp.origin = Point(pair.first[0], pair.first[1], pair.first[2]);
            bp.outward_normal = vec_unit(Vector(pair.second[0], pair.second[1], pair.second[2]));
        }
        out.push_back(bp);
    }
    return out;
}

std::vector<Point> parse_points(const std::vector<std::array<double, 3>>& pts) {
    std::vector<Point> out;
    out.reserve(pts.size());
    for (const auto& p : pts) {
        out.emplace_back(p[0], p[1], p[2]);
    }
    return out;
}

nb::dict brick_to_dict(const BrickSolid& b) {
    nb::dict d;
    std::vector<std::array<double, 3>> verts;
    verts.reserve(b.vertices.size());
    for (const auto& p : b.vertices) {
        verts.push_back({p[0], p[1], p[2]});
    }
    const Point c = b.centroid();
    d["vertices"] = verts;
    d["faces"] = b.faces;
    d["surface_normal"] = std::array<double, 3>{b.surface_normal[0], b.surface_normal[1], b.surface_normal[2]};
    d["dims"] = b.dims;
    d["mortar"] = b.mortar;
    d["brick_type"] = b.brick_type;
    d["layer"] = b.layer;
    d["course_idx"] = b.course_idx;
    d["brick_idx"] = b.brick_idx;
    d["clipped"] = b.clipped;
    d["volume"] = b.volume();
    d["centroid"] = std::array<double, 3>{c[0], c[1], c[2]};
    return d;
}

BrickSolid dict_to_brick(const nb::dict& d) {
    BrickSolid b;
    auto verts = nb::cast<std::vector<std::array<double, 3>>>(d["vertices"]);
    b.vertices = parse_points(verts);
    b.faces = nb::cast<std::vector<std::vector<int>>>(d["faces"]);
    if (d.contains("surface_normal")) {
        auto sn = nb::cast<std::array<double, 3>>(d["surface_normal"]);
        b.surface_normal = vec_unit(Vector(sn[0], sn[1], sn[2]));
    }
    if (d.contains("dims")) {
        b.dims = nb::cast<std::array<double, 3>>(d["dims"]);
    }
    b.mortar = dict_get_double(d, "mortar", 0.010);
    b.brick_type = dict_get_str(d, "brick_type", "A");
    b.layer = dict_get_int(d, "layer", 0);
    b.course_idx = dict_get_int(d, "course_idx", 0);
    b.brick_idx = dict_get_int(d, "brick_idx", 0);
    b.clipped = dict_get_bool(d, "clipped", false);
    return b;
}

std::vector<BrickSolid> parse_bricks(const nb::list& raw) {
    std::vector<BrickSolid> out;
    out.reserve(raw.size());
    for (auto item : raw) {
        out.push_back(dict_to_brick(nb::cast<nb::dict>(item)));
    }
    return out;
}

nb::list serialize_bricks(const std::vector<BrickSolid>& bricks) {
    nb::list out;
    for (const auto& b : bricks) {
        out.append(brick_to_dict(b));
    }
    return out;
}

nb::list serialize_curves(const std::vector<SurfaceCurve>& curves) {
    nb::list out;
    for (const auto& crv : curves) {
        nb::dict cd;
        std::vector<std::array<double, 3>> pts;
        pts.reserve(crv.points.size());
        for (const auto& p : crv.points) {
            pts.push_back({p[0], p[1], p[2]});
        }
        cd["points"] = pts;
        cd["course_idx"] = crv.course_idx;
        cd["closed"] = crv.closed;
        cd["length"] = crv.total_length();
        out.append(cd);
    }
    return out;
}

std::unordered_map<std::string, BrickData> parse_brick_library(const nb::dict& raw_lib) {
    std::unordered_map<std::string, BrickData> lib;
    if (raw_lib.size() == 0) {
        BrickData def;
        lib["A"] = def;
        return lib;
    }
    for (auto [k_obj, v_obj] : raw_lib) {
        const std::string key = nb::cast<std::string>(k_obj);
        nb::dict d = nb::cast<nb::dict>(v_obj);
        BrickData bd;
        bd.name = dict_get_str(d, "name", key);
        bd.u = dict_get_double(d, "u", 0.25);
        bd.v = dict_get_double(d, "v", 0.12);
        bd.w = dict_get_double(d, "w", 0.055);
        bd.mortar = dict_get_double(d, "mortar", 0.010);
        bd.alpha = dict_get_double(d, "alpha", 0.0);
        bd.beta = dict_get_double(d, "beta", 0.0);
        bd.gamma = dict_get_double(d, "gamma", 0.0);
        bd.delta = dict_get_double(d, "delta", 0.0);
        bd.epsilon = dict_get_double(d, "epsilon", 0.0);
        bd.z_offset = dict_get_double(d, "z_offset", 0.0);
        bd.alpha_pattern = dict_get_str(d, "alpha_pattern", "T");
        bd.beta_pattern = dict_get_str(d, "beta_pattern", "T");
        bd.gamma_pattern = dict_get_str(d, "gamma_pattern", "T");
        bd.delta_pattern = dict_get_str(d, "delta_pattern", "T");
        bd.epsilon_pattern = dict_get_str(d, "epsilon_pattern", "T");
        bd.is_gap = dict_get_bool(d, "is_gap", false);
        bd.curve_step = dict_get_double(d, "curve_step", -1.0);
        lib[key] = bd;
    }
    return lib;
}

std::vector<SurfacePatch> build_preset_patches(const std::string& preset_name, const nb::dict& params) {
    if (preset_name == "barrel") {
        return {make_barrel_vault(
            dict_get_double(params, "span", 2.555),
            dict_get_double(params, "rise", 0.830),
            dict_get_double(params, "depth", 2.860),
            dict_get_double(params, "margin", 0.0)
        )};
    }
    if (preset_name == "cross_vault") {
        return make_cross_vault_webs(
            dict_get_double(params, "span", 3.6),
            dict_get_double(params, "rise", 1.4)
        );
    }
    if (preset_name == "dome") {
        return {make_hemispherical_dome(
            dict_get_double(params, "radius", 2.4),
            dict_get_double(params, "phi_min_deg", 12.0),
            dict_get_double(params, "phi_max_deg", 78.0)
        )};
    }
    if (preset_name == "skew_arch") {
        return {make_skew_arch(
            dict_get_double(params, "span", 3.2),
            dict_get_double(params, "rise", 1.15),
            dict_get_double(params, "depth", 2.6),
            dict_get_double(params, "skew_deg", 32.0)
        )};
    }
    if (preset_name == "freeform_dome") {
        return {make_freeform_dome(
            dict_get_double(params, "span_x", 3.2),
            dict_get_double(params, "span_y", 2.8),
            dict_get_double(params, "rise", 1.25),
            dict_get_double(params, "margin", 0.0)
        )};
    }
    if (preset_name == "hypar_saddle") {
        return {make_hypar_saddle(
            dict_get_double(params, "half_x", 1.4),
            dict_get_double(params, "half_y", 1.4),
            dict_get_double(params, "rise", 0.65),
            dict_get_double(params, "z_base", 0.85),
            dict_get_double(params, "margin", 0.0)
        )};
    }
    if (preset_name == "sail_vault") {
        return {make_sail_vault(
            dict_get_double(params, "span_x", 3.4),
            dict_get_double(params, "span_y", 3.0),
            dict_get_double(params, "rise", 1.25),
            dict_get_double(params, "margin", 0.0)
        )};
    }
    if (preset_name == "wave_shell") {
        return {make_wave_shell(
            dict_get_double(params, "span_x", 3.6),
            dict_get_double(params, "span_y", 2.6),
            dict_get_double(params, "amp", 0.45),
            dict_get_double(params, "rise", 0.65),
            dict_get_double(params, "margin", 0.0)
        )};
    }
    throw std::invalid_argument("Unknown vault preset: " + preset_name);
}

std::vector<SurfaceCurve> generate_curves_for_patch(
    const SurfacePatch& patch,
    const std::string& curve_mode,
    const nb::dict& cp
) {
    if (curve_mode == "parallel") {
        const std::string dir_s = dict_get_str(cp, "direction", "u");
        const char dir = dir_s.empty() ? 'u' : dir_s[0];
        return CrvOnSrf::parallel_courses(
            patch,
            dir,
            dict_get_double(cp, "spacing", 0.13),
            dict_get_bool(cp, "arclength_spacing", true),
            dict_get_double(cp, "start_margin", 0.5),
            dict_get_int(cp, "n_samples", 140),
            dict_get_bool(cp, "closed", false)
        );
    }
    if (curve_mode == "diagonal") {
        return CrvOnSrf::diagonal_courses(
            patch,
            dict_get_double(cp, "angle_deg", 45.0),
            dict_get_double(cp, "spacing", 0.13),
            dict_get_bool(cp, "rhombus", false),
            dict_get_int(cp, "n_samples", 160)
        );
    }
    if (curve_mode == "helicoidal") {
        return CrvOnSrf::helicoidal_twin_curves(
            patch,
            dict_get_double(cp, "spacing", 0.13),
            dict_get_double(cp, "skew_deg", 32.0),
            dict_get_int(cp, "n_samples", 120)
        );
    }
    if (curve_mode == "linear_uv") {
        return CrvOnSrf::linear_uv(
            patch,
            dict_get_double(cp, "slope", 0.0),
            dict_get_double(cp, "intercept", 0.5),
            dict_get_int(cp, "n_samples", 120),
            dict_get_int(cp, "course_idx", 0)
        );
    }
    if (curve_mode == "principal_1" || curve_mode == "principal_2" ||
        curve_mode == "asymptotic_1" || curve_mode == "asymptotic_2") {
        return trace_curvature_curves(
            patch,
            curve_mode,
            dict_get_double(cp, "spacing", 0.14),
            dict_get_int(cp, "n_samples", 120)
        );
    }
    throw std::invalid_argument("Unknown curve_mode: " + curve_mode);
}

nb::dict run_polibrick_on_patches(
    const std::vector<SurfacePatch>& patches,
    const std::string& curve_mode,
    const nb::dict& curve_params,
    const std::vector<std::string>& patterns,
    const nb::dict& brick_library_dict,
    const nb::list& layers_cfg,
    const std::string& cull_mode,
    double mortar_clearance,
    bool same_layer_only,
    double border_inset,
    double min_vol_ratio,
    bool z_centered
) {
    const auto lib = parse_brick_library(brick_library_dict);
    std::vector<BrickSolid> all_bricks;
    std::vector<SurfaceCurve> all_curves;

    struct LayerSpec {
        int layer = 0;
        double z_offset = 0.0;
        std::vector<std::string> patterns;
        std::vector<double> stagger_shifts;
        bool tile_to_curve_end = true;
    };

    std::vector<LayerSpec> layers;
    if (layers_cfg.size() == 0) {
        LayerSpec ls;
        ls.layer = 0;
        ls.z_offset = 0.0;
        ls.patterns = patterns.empty() ? std::vector<std::string>{"A"} : patterns;
        ls.stagger_shifts = {};
        ls.tile_to_curve_end = true;
        layers.push_back(std::move(ls));
    } else {
        for (size_t i = 0; i < layers_cfg.size(); ++i) {
            nb::dict ld = nb::cast<nb::dict>(layers_cfg[i]);
            LayerSpec ls;
            ls.layer = dict_get_int(ld, "layer", static_cast<int>(i));
            ls.z_offset = dict_get_double(ld, "z_offset", 0.0);
            if (ld.contains("patterns")) {
                ls.patterns = nb::cast<std::vector<std::string>>(ld["patterns"]);
            } else {
                ls.patterns = patterns.empty() ? std::vector<std::string>{"A"} : patterns;
            }
            if (ld.contains("stagger_shifts")) {
                ls.stagger_shifts = nb::cast<std::vector<double>>(ld["stagger_shifts"]);
            }
            ls.tile_to_curve_end = dict_get_bool(ld, "tile_to_curve_end", true);
            layers.push_back(std::move(ls));
        }
    }

    const bool is_curv_mode = (curve_mode == "principal_1" || curve_mode == "principal_2" ||
                               curve_mode == "asymptotic_1" || curve_mode == "asymptotic_2");
    const bool use_curv_strips = is_curv_mode && dict_get_bool(curve_params, "strip_stereotomy", true);

    for (const auto& patch : patches) {
        if (use_curv_strips) {
            const auto& b0 = (lib.count("A") > 0) ? lib.at("A") : lib.begin()->second;
            const double sp = dict_get_double(curve_params, "spacing", b0.v + b0.mortar);
            for (const auto& ls : layers) {
                auto [sb, scrvs, srep] = tile_curvature_strips(
                    patch, curve_mode, {b0.u, b0.v, b0.w}, b0.mortar, sp, ls.layer, ls.z_offset, z_centered, border_inset
                );
                (void)srep;
                all_bricks.insert(all_bricks.end(), sb.begin(), sb.end());
                if (ls.layer == layers.front().layer) {
                    all_curves.insert(all_curves.end(), scrvs.begin(), scrvs.end());
                }
            }
            continue;
        }
        auto curves = generate_curves_for_patch(patch, curve_mode, curve_params);
        std::vector<BrickSolid> patch_bricks;
        for (const auto& ls : layers) {
            auto lb = Solver::solve(
                curves,
                ls.patterns,
                lib,
                ls.layer,
                ls.z_offset,
                ls.stagger_shifts,
                ls.tile_to_curve_end,
                z_centered
            );
            if (!patch.boundary_planes.empty()) {
                lb = Cutter::cut_borders(lb, patch.boundary_planes, border_inset, std::min(min_vol_ratio, 0.08));
            }
            patch_bricks.insert(patch_bricks.end(), lb.begin(), lb.end());
        }
        all_bricks.insert(all_bricks.end(), patch_bricks.begin(), patch_bricks.end());
        all_curves.insert(all_curves.end(), curves.begin(), curves.end());
    }

    CullReport report;
    report.initial_count = static_cast<int>(all_bricks.size());
    report.final_count = report.initial_count;
    if (!use_curv_strips && cull_mode != "none" && !cull_mode.empty()) {
        auto [resolved, rep] = CullIntersection::resolve(
            all_bricks,
            cull_mode,
            mortar_clearance,
            same_layer_only,
            min_vol_ratio
        );
        all_bricks = std::move(resolved);
        report = rep;
    } else {
        report.remaining_collisions = count_collisions_rtree(all_bricks, same_layer_only);
    }

    if (dict_get_bool(curve_params, "border_frame", false) && !patches.empty()) {
        const auto& first_b = lib.begin()->second;
        auto frame = build_border_frame(patches[0], {first_b.u, first_b.v, first_b.w}, first_b.mortar, 0, 0.0, z_centered);
        auto [merged, mrep] = merge_with_border_frame(frame, all_bricks, patches[0], first_b.mortar, min_vol_ratio);
        all_bricks = std::move(merged);
        report = mrep;
    }

    nb::dict rep_dict;
    rep_dict["initial_count"] = report.initial_count;
    rep_dict["final_count"] = report.final_count;
    rep_dict["pairs_checked"] = report.pairs_checked;
    rep_dict["pairs_resolved"] = report.pairs_resolved;
    rep_dict["remaining_collisions"] = report.remaining_collisions;
    rep_dict["iterations"] = report.iterations;

    nb::dict out;
    out["bricks"] = serialize_bricks(all_bricks);
    out["curves"] = serialize_curves(all_curves);
    out["report"] = rep_dict;
    return out;
}

nb::dict run_brick_pattern_on_patch(
    const SurfacePatch& patch,
    const std::string& mode,
    const std::pair<double, double>& start_uv,
    double yaw_deg,
    const std::array<double, 3>& brick_dims,
    double mortar,
    int layer,
    double z_offset,
    bool z_centered,
    const nb::dict& counts,
    const std::vector<std::array<double, 3>>& guide_points,
    bool auto_cut,
    double border_inset,
    double min_vol_ratio
) {
    BrickPatternMarcher marcher(patch, brick_dims, mortar, layer, z_offset, z_centered);
    std::vector<BrickSolid> bricks;
    MarchingReport rep;

    if (mode == "stretcher") {
        auto res = marcher.stretcher_bond(
            start_uv,
            yaw_deg,
            dict_get_int(counts, "courses_pos", 6),
            dict_get_int(counts, "courses_neg", 5),
            dict_get_int(counts, "bricks_pos", 6),
            dict_get_int(counts, "bricks_neg", 5),
            auto_cut
        );
        bricks = std::move(res.first);
        rep = res.second;
    } else if (mode == "stack") {
        auto res = marcher.stack_bond(
            start_uv,
            yaw_deg,
            dict_get_int(counts, "courses_pos", 6),
            dict_get_int(counts, "courses_neg", 5),
            dict_get_int(counts, "bricks_pos", 6),
            dict_get_int(counts, "bricks_neg", 5),
            auto_cut
        );
        bricks = std::move(res.first);
        rep = res.second;
    } else if (mode == "flemish") {
        auto res = marcher.flemish_bond(
            start_uv,
            yaw_deg,
            dict_get_int(counts, "courses_pos", 6),
            dict_get_int(counts, "courses_neg", 5),
            dict_get_int(counts, "units_pos", dict_get_int(counts, "bricks_pos", 6)),
            dict_get_int(counts, "units_neg", dict_get_int(counts, "bricks_neg", 5)),
            auto_cut
        );
        bricks = std::move(res.first);
        rep = res.second;
    } else if (mode == "herringbone") {
        auto res = marcher.herringbone_bond(
            start_uv,
            yaw_deg,
            dict_get_int(counts, "n_rows", 8),
            dict_get_int(counts, "n_cols", 8),
            auto_cut
        );
        bricks = std::move(res.first);
        rep = res.second;
    } else if (mode == "line") {
        auto res = marcher.brick_line(
            start_uv,
            yaw_deg,
            dict_get_int(counts, "n_forward", 8),
            dict_get_int(counts, "n_backward", 0),
            dict_get_int(counts, "neighbor_id", 1),
            dict_get_int(counts, "course_idx", 0),
            auto_cut
        );
        bricks = std::move(res.first);
        rep = res.second;
    } else if (mode == "chain") {
        auto res = marcher.smart_chain(parse_points(guide_points), yaw_deg, auto_cut);
        bricks = std::move(res.first);
        rep = res.second;
    } else if (mode == "single") {
        bricks.push_back(marcher.single_brick(start_uv, yaw_deg, "A", 0, 0));
        rep.placed = 1;
        rep.remaining_collisions = 0;
    } else {
        throw std::invalid_argument("Unknown Brick Pattern mode: " + mode);
    }

    if (!patch.boundary_planes.empty()) {
        bricks = Cutter::cut_borders(bricks, patch.boundary_planes, border_inset, std::min(min_vol_ratio, 0.09));
        rep.placed = static_cast<int>(bricks.size());
        rep.remaining_collisions = count_collisions_rtree(bricks, true);
    }

    if (dict_get_bool(counts, "border_frame", false)) {
        auto frame = build_border_frame(patch, brick_dims, mortar, layer, z_offset, z_centered);
        auto [merged, mrep] = merge_with_border_frame(frame, bricks, patch, mortar, min_vol_ratio);
        bricks = std::move(merged);
        rep.placed = static_cast<int>(bricks.size());
        rep.remaining_collisions = mrep.remaining_collisions;
    }

    nb::dict rep_dict;
    rep_dict["placed"] = rep.placed;
    rep_dict["special_cuts"] = rep.special_cuts;
    rep_dict["culled_overlaps"] = rep.culled_overlaps;
    rep_dict["remaining_collisions"] = rep.remaining_collisions;

    nb::dict out;
    out["bricks"] = serialize_bricks(bricks);
    out["report"] = rep_dict;
    return out;
}

} // namespace

NB_MODULE(_stereotomy_cpp, m) {
    m.doc() = "C++23 masonry stereotomy engine (PoliBrick 2025 + Brick Pattern 2017) built on the Laika C++ geometry kernel";

    // 1. Pattern shorthand grammar & Brick Pattern Table 1 helpers
    m.def("expand_pattern", &PattGenerator::expand,
          "expr"_a, "repeat"_a = 1, "plus"_a = "",
          "Expand PoliBrick PattGenerator shorthand grammar (e.g. '((A*2+B)*5+AA)*2').");

    m.def("neighbor_offset_table", [](double a, double b, double d) {
        const auto tbl = neighbor_offset_table(a, b, d);
        nb::list out;
        for (const auto& entry : tbl) {
            nb::dict row;
            row["id"] = entry.id;
            row["dx"] = entry.dx;
            row["dy"] = entry.dy;
            row["rel_yaw_deg"] = entry.rel_yaw_deg;
            out.append(row);
        }
        return out;
    }, "a"_a, "b"_a, "d"_a,
       "Return all 16 neighbor offsets from Rajabzadeh & Sassone (2017) Table 1.");

    m.def("project_direction_to_tangent_plane", [](const std::array<double, 3>& dir_in,
                                                   const std::array<double, 3>& n_out) {
        const Vector r = project_direction_to_tangent_plane(
            Vector(dir_in[0], dir_in[1], dir_in[2]),
            Vector(n_out[0], n_out[1], n_out[2])
        );
        return std::array<double, 3>{r[0], r[1], r[2]};
    }, "dir_in"_a, "n_out"_a,
       "Rajabzadeh & Sassone (2017) Fig. 9 orthogonal projection onto output tangent plane.");

    m.def("transport_direction_plane_intersection", [](const std::array<double, 3>& prev_ex,
                                                       const std::array<double, 3>& prev_normal,
                                                       const std::array<double, 3>& new_normal) {
        const Vector r = transport_direction_plane_intersection(
            Vector(prev_ex[0], prev_ex[1], prev_ex[2]),
            Vector(prev_normal[0], prev_normal[1], prev_normal[2]),
            Vector(new_normal[0], new_normal[1], new_normal[2])
        );
        return std::array<double, 3>{r[0], r[1], r[2]};
    }, "prev_ex"_a, "prev_normal"_a, "new_normal"_a,
       "Decompiled Brick Pattern.rhp plane-plane intersection parallel transport (zero lateral drift).");

    // 2. PoliBrick entry functions (arbitrary NURBS or built-in Laika vault presets)
    m.def("polibrick_tile_nurbs", [](
        const std::vector<std::array<double, 3>>& cvs,
        int nu,
        int nv,
        int deg_u,
        int deg_v,
        const std::vector<double>& weights,
        const std::vector<double>& knots_u,
        const std::vector<double>& knots_v,
        const std::vector<int>& mults_u,
        const std::vector<int>& mults_v,
        bool flip_normal,
        const nb::list& boundary_planes,
        const std::string& curve_mode,
        const nb::dict& curve_params,
        const std::vector<std::string>& patterns,
        const nb::dict& brick_library,
        const nb::list& layers_cfg,
        const std::string& cull_mode,
        double mortar_clearance,
        bool same_layer_only,
        double border_inset,
        double min_vol_ratio,
        bool z_centered
    ) {
        SurfacePatch patch = make_nurbs_patch_from_grid(
            parse_points(cvs), nu, nv, deg_u, deg_v,
            weights, knots_u, knots_v, mults_u, mults_v,
            flip_normal, parse_boundary_planes(boundary_planes)
        );
        return run_polibrick_on_patches(
            {patch}, curve_mode, curve_params, patterns, brick_library, layers_cfg,
            cull_mode, mortar_clearance, same_layer_only, border_inset, min_vol_ratio, z_centered
        );
    },
    "cvs"_a, "nu"_a, "nv"_a,
    "deg_u"_a = 3, "deg_v"_a = 3,
    "weights"_a = std::vector<double>{},
    "knots_u"_a = std::vector<double>{},
    "knots_v"_a = std::vector<double>{},
    "mults_u"_a = std::vector<int>{},
    "mults_v"_a = std::vector<int>{},
    "flip_normal"_a = false,
    "boundary_planes"_a = nb::list(),
    "curve_mode"_a = "parallel",
    "curve_params"_a = nb::dict(),
    "patterns"_a = std::vector<std::string>{"A"},
    "brick_library"_a = nb::dict(),
    "layers_cfg"_a = nb::list(),
    "cull_mode"_a = "bisect",
    "mortar_clearance"_a = -1.0,
    "same_layer_only"_a = true,
    "border_inset"_a = 0.0,
    "min_vol_ratio"_a = 0.10,
    "z_centered"_a = false,
    "Run the complete PoliBrick (2025) 6-component pipeline on a NURBS surface via Laika C++.");

    m.def("polibrick_tile_preset", [](
        const std::string& preset_name,
        const nb::dict& preset_params,
        const std::string& curve_mode,
        const nb::dict& curve_params,
        const std::vector<std::string>& patterns,
        const nb::dict& brick_library,
        const nb::list& layers_cfg,
        const std::string& cull_mode,
        double mortar_clearance,
        bool same_layer_only,
        double border_inset,
        double min_vol_ratio,
        bool z_centered
    ) {
        auto patches = build_preset_patches(preset_name, preset_params);
        return run_polibrick_on_patches(
            patches, curve_mode, curve_params, patterns, brick_library, layers_cfg,
            cull_mode, mortar_clearance, same_layer_only, border_inset, min_vol_ratio, z_centered
        );
    },
    "preset_name"_a,
    "preset_params"_a = nb::dict(),
    "curve_mode"_a = "parallel",
    "curve_params"_a = nb::dict(),
    "patterns"_a = std::vector<std::string>{"A"},
    "brick_library"_a = nb::dict(),
    "layers_cfg"_a = nb::list(),
    "cull_mode"_a = "bisect",
    "mortar_clearance"_a = -1.0,
    "same_layer_only"_a = true,
    "border_inset"_a = 0.0,
    "min_vol_ratio"_a = 0.10,
    "z_centered"_a = false,
    "Run PoliBrick (2025) on a built-in Laika NURBS vault preset (barrel, cross_vault, dome, skew_arch, freeform_dome, hypar_saddle).");

    // 3. Brick Pattern (2016/2017) geodesic marching entry functions
    m.def("brick_pattern_tile_nurbs", [](
        const std::vector<std::array<double, 3>>& cvs,
        int nu,
        int nv,
        int deg_u,
        int deg_v,
        const std::vector<double>& weights,
        const std::vector<double>& knots_u,
        const std::vector<double>& knots_v,
        const std::vector<int>& mults_u,
        const std::vector<int>& mults_v,
        bool flip_normal,
        const nb::list& boundary_planes,
        const std::string& mode,
        const std::pair<double, double>& start_uv,
        double yaw_deg,
        const std::array<double, 3>& brick_dims,
        double mortar,
        int layer,
        double z_offset,
        bool z_centered,
        const nb::dict& counts,
        const std::vector<std::array<double, 3>>& guide_points,
        bool auto_cut,
        double border_inset,
        double min_vol_ratio
    ) {
        SurfacePatch patch = make_nurbs_patch_from_grid(
            parse_points(cvs), nu, nv, deg_u, deg_v,
            weights, knots_u, knots_v, mults_u, mults_v,
            flip_normal, parse_boundary_planes(boundary_planes)
        );
        return run_brick_pattern_on_patch(
            patch, mode, start_uv, yaw_deg, brick_dims, mortar, layer, z_offset, z_centered,
            counts, guide_points, auto_cut, border_inset, min_vol_ratio
        );
    },
    "cvs"_a, "nu"_a, "nv"_a,
    "deg_u"_a = 3, "deg_v"_a = 3,
    "weights"_a = std::vector<double>{},
    "knots_u"_a = std::vector<double>{},
    "knots_v"_a = std::vector<double>{},
    "mults_u"_a = std::vector<int>{},
    "mults_v"_a = std::vector<int>{},
    "flip_normal"_a = false,
    "boundary_planes"_a = nb::list(),
    "mode"_a = "stretcher",
    "start_uv"_a = std::make_pair(0.5, 0.5),
    "yaw_deg"_a = 0.0,
    "brick_dims"_a = std::array<double, 3>{0.24, 0.115, 0.025},
    "mortar"_a = 0.010,
    "layer"_a = 0,
    "z_offset"_a = 0.0,
    "z_centered"_a = true,
    "counts"_a = nb::dict(),
    "guide_points"_a = std::vector<std::array<double, 3>>{},
    "auto_cut"_a = true,
    "border_inset"_a = 0.0,
    "min_vol_ratio"_a = 0.08,
    "Run Brick Pattern (stretcher/stack/flemish/herringbone/line/chain/single) on a NURBS surface via Laika C++.");

    m.def("brick_pattern_tile_preset", [](
        const std::string& preset_name,
        const nb::dict& preset_params,
        const std::string& mode,
        const std::pair<double, double>& start_uv,
        double yaw_deg,
        const std::array<double, 3>& brick_dims,
        double mortar,
        int layer,
        double z_offset,
        bool z_centered,
        const nb::dict& counts,
        const std::vector<std::array<double, 3>>& guide_points,
        bool auto_cut,
        double border_inset,
        double min_vol_ratio
    ) {
        auto patches = build_preset_patches(preset_name, preset_params);
        if (patches.empty()) {
            throw std::runtime_error("Preset produced no surface patches.");
        }
        return run_brick_pattern_on_patch(
            patches[0], mode, start_uv, yaw_deg, brick_dims, mortar, layer, z_offset, z_centered,
            counts, guide_points, auto_cut, border_inset, min_vol_ratio
        );
    },
    "preset_name"_a,
    "preset_params"_a = nb::dict(),
    "mode"_a = "stretcher",
    "start_uv"_a = std::make_pair(0.5, 0.5),
    "yaw_deg"_a = 0.0,
    "brick_dims"_a = std::array<double, 3>{0.24, 0.115, 0.025},
    "mortar"_a = 0.010,
    "layer"_a = 0,
    "z_offset"_a = 0.0,
    "z_centered"_a = true,
    "counts"_a = nb::dict(),
    "guide_points"_a = std::vector<std::array<double, 3>>{},
    "auto_cut"_a = true,
    "border_inset"_a = 0.0,
    "min_vol_ratio"_a = 0.08,
    "Run Brick Pattern (stretcher/stack/flemish/herringbone/line/chain/single) on a built-in Laika NURBS vault preset.");

    // 4. Standalone collision, cutting, and R-tree operations
    m.def("cull_intersections", [](
        const nb::list& bricks_in,
        const std::string& mode,
        double mortar_clearance,
        bool same_layer_only,
        double min_volume_ratio,
        int max_iters
    ) {
        auto bricks = parse_bricks(bricks_in);
        auto [resolved, rep] = CullIntersection::resolve(
            bricks, mode, mortar_clearance, same_layer_only, min_volume_ratio, max_iters
        );
        nb::dict rep_dict;
        rep_dict["initial_count"] = rep.initial_count;
        rep_dict["final_count"] = rep.final_count;
        rep_dict["pairs_checked"] = rep.pairs_checked;
        rep_dict["pairs_resolved"] = rep.pairs_resolved;
        rep_dict["remaining_collisions"] = rep.remaining_collisions;
        rep_dict["iterations"] = rep.iterations;

        nb::dict out;
        out["bricks"] = serialize_bricks(resolved);
        out["report"] = rep_dict;
        return out;
    },
    "bricks"_a, "mode"_a = "bisect", "mortar_clearance"_a = -1.0,
    "same_layer_only"_a = true, "min_volume_ratio"_a = 0.10, "max_iters"_a = 4,
    "Resolve 3D brick overlaps using Laika SpatialRTree + exact PoliBrick bisect/priority cutting.");

    m.def("cut_borders", [](
        const nb::list& bricks_in,
        const nb::list& boundary_planes,
        double border_inset,
        double min_volume_ratio
    ) {
        auto bricks = parse_bricks(bricks_in);
        auto planes = parse_boundary_planes(boundary_planes);
        auto clipped = Cutter::cut_borders(bricks, planes, border_inset, min_volume_ratio);
        return serialize_bricks(clipped);
    },
    "bricks"_a, "boundary_planes"_a, "border_inset"_a = 0.0, "min_volume_ratio"_a = 0.08,
    "Clip bricks against boundary half-space planes (PoliBrick Cutter).");

    m.def("count_collisions", [](
        const nb::list& bricks_in,
        bool same_layer_only,
        double tol
    ) {
        auto bricks = parse_bricks(bricks_in);
        return count_collisions_rtree(bricks, same_layer_only, tol);
    },
    "bricks"_a, "same_layer_only"_a = true, "tol"_a = 1e-4,
    "Count colliding brick pairs in O(n log n) via Laika SpatialRTree + 3D SAT.");

    // 5. PoliBrick Table 5 numerical analysis exporters
    m.def("export_limit_analysis", [](const nb::list& bricks_in, const std::string& path, double interface_tol) {
        return export_limit_analysis_txt(parse_bricks(bricks_in), path, interface_tol);
    }, "bricks"_a, "path"_a, "interface_tol"_a = 0.020,
       "Export PoliBrick Table 5 Limit Analysis (LA) file with R-tree contact interfaces.");

    m.def("export_fem_obj", [](const nb::list& bricks_in, const std::string& path) {
        return export_fem_obj(parse_bricks(bricks_in), path);
    }, "bricks"_a, "path"_a,
       "Export PoliBrick Table 5 FEM triangulated Wavefront OBJ mesh.");

    m.def("export_dem", [](const nb::list& bricks_in, const std::string& path) {
        return export_dem_txt(parse_bricks(bricks_in), path);
    }, "bricks"_a, "path"_a,
       "Export PoliBrick Table 5 DEM (3DEC) rigid-block vertices file.");

    // 6. Laika NURBS surface sampling & evaluation helpers (for COMPAS bridge)
    m.def("sample_preset_surface", [](
        const std::string& preset_name,
        const nb::dict& preset_params,
        int nu,
        int nv
    ) {
        auto patches = build_preset_patches(preset_name, preset_params);
        nb::list out;
        for (const auto& patch : patches) {
            auto [u0, u1] = patch.domain_u();
            auto [v0, v1] = patch.domain_v();
            std::vector<std::array<double, 3>> verts;
            std::vector<std::vector<int>> faces;
            verts.reserve(static_cast<size_t>(nu * nv));
            std::vector<bool> inside(static_cast<size_t>(nu * nv), true);
            for (int iu = 0; iu < nu; ++iu) {
                const double u = u0 + (u1 - u0) * static_cast<double>(iu) / std::max(nu - 1, 1);
                for (int iv = 0; iv < nv; ++iv) {
                    const double v = v0 + (v1 - v0) * static_cast<double>(iv) / std::max(nv - 1, 1);
                    const Point p = patch.eval(u, v);
                    verts.push_back({p[0], p[1], p[2]});
                    inside[static_cast<size_t>(iu * nv + iv)] = patch.is_inside(u, v, 1e-4);
                }
            }
            for (int iu = 0; iu + 1 < nu; ++iu) {
                for (int iv = 0; iv + 1 < nv; ++iv) {
                    const int i00 = iu * nv + iv;
                    const int i10 = (iu + 1) * nv + iv;
                    const int i11 = (iu + 1) * nv + (iv + 1);
                    const int i01 = iu * nv + (iv + 1);
                    if (inside[static_cast<size_t>(i00)] || inside[static_cast<size_t>(i10)] ||
                        inside[static_cast<size_t>(i11)] || inside[static_cast<size_t>(i01)]) {
                        faces.push_back({i00, i10, i11, i01});
                    }
                }
            }
            nb::list bps;
            for (const auto& bp : patch.boundary_planes) {
                nb::dict bpd;
                bpd["origin"] = std::array<double, 3>{bp.origin[0], bp.origin[1], bp.origin[2]};
                bpd["outward_normal"] = std::array<double, 3>{
                    bp.outward_normal[0], bp.outward_normal[1], bp.outward_normal[2]
                };
                bps.append(bpd);
            }
            nb::dict pd;
            pd["vertices"] = verts;
            pd["faces"] = faces;
            pd["boundary_planes"] = bps;
            out.append(pd);
        }
        return out;
    }, "preset_name"_a, "preset_params"_a = nb::dict(), "nu"_a = 25, "nv"_a = 25,
       "Sample a built-in Laika NURBS preset into quad mesh(es) + boundary planes for COMPAS.");

    m.def("evaluate_nurbs_surface", [](
        const std::vector<std::array<double, 3>>& cvs,
        int nu,
        int nv,
        int deg_u,
        int deg_v,
        const std::vector<double>& weights,
        const std::vector<double>& knots_u,
        const std::vector<double>& knots_v,
        const std::vector<int>& mults_u,
        const std::vector<int>& mults_v,
        const std::vector<std::pair<double, double>>& uv_list,
        bool flip_normal
    ) {
        SurfacePatch patch = make_nurbs_patch_from_grid(
            parse_points(cvs), nu, nv, deg_u, deg_v,
            weights, knots_u, knots_v, mults_u, mults_v, flip_normal
        );
        std::vector<std::array<double, 3>> pts;
        std::vector<std::array<double, 3>> norms;
        pts.reserve(uv_list.size());
        norms.reserve(uv_list.size());
        for (const auto& [u, v] : uv_list) {
            const Point p = patch.eval(u, v);
            const Vector n = patch.normal(u, v);
            pts.push_back({p[0], p[1], p[2]});
            norms.push_back({n[0], n[1], n[2]});
        }
        nb::dict out;
        out["points"] = pts;
        out["normals"] = norms;
        return out;
    },
    "cvs"_a, "nu"_a, "nv"_a,
    "deg_u"_a = 3, "deg_v"_a = 3,
    "weights"_a = std::vector<double>{},
    "knots_u"_a = std::vector<double>{},
    "knots_v"_a = std::vector<double>{},
    "mults_u"_a = std::vector<int>{},
    "mults_v"_a = std::vector<int>{},
    "uv_list"_a = std::vector<std::pair<double, double>>{},
    "flip_normal"_a = false,
    "Evaluate points and unit normals on a NURBS surface using Laika C++.");

    // 7. SOTA Stereotomy Family (Voussoirs, Abeille Interlocking, Chebyshev Net, Hexagonal Voronoi, Precision Audit)
    auto run_sota = [](const SurfacePatch& patch, const std::string& method, const nb::dict& opts) -> nb::dict {
        nb::dict rep;
        std::vector<BrickSolid> bricks;
        if (method == "voussoirs") {
            auto [b, cr] = tile_voussoirs(
                patch,
                dict_get_int(opts, "nu", 12),
                dict_get_int(opts, "nv", 14),
                dict_get_double(opts, "thickness", 0.12),
                dict_get_double(opts, "mortar", 0.002),
                dict_get_double(opts, "stagger", 0.5),
                dict_get_bool(opts, "closed_u", false),
                dict_get_bool(opts, "z_centered", true)
            );
            bricks = std::move(b);
            rep["initial_count"] = cr.initial_count;
            rep["final_count"] = cr.final_count;
            rep["remaining_collisions"] = cr.remaining_collisions;
        } else if (method == "abeille") {
            auto [b, cr] = tile_abeille(
                patch,
                dict_get_int(opts, "nu", 10),
                dict_get_int(opts, "nv", 10),
                dict_get_double(opts, "thickness", 0.09),
                dict_get_double(opts, "tilt_deg", 18.0),
                dict_get_double(opts, "mortar", 0.002),
                dict_get_bool(opts, "z_centered", true)
            );
            bricks = std::move(b);
            rep["initial_count"] = cr.initial_count;
            rep["final_count"] = cr.final_count;
            rep["remaining_collisions"] = cr.remaining_collisions;
        } else if (method == "chebyshev") {
            std::pair<double, double> suv{0.5, 0.5};
            if (opts.contains("start_uv")) suv = nb::cast<std::pair<double, double>>(opts["start_uv"]);
            auto [b, chr] = tile_chebyshev(
                patch,
                dict_get_double(opts, "edge_length", 0.22),
                dict_get_double(opts, "thickness", 0.035),
                dict_get_double(opts, "mortar", 0.008),
                suv,
                dict_get_double(opts, "yaw_deg", 45.0),
                dict_get_int(opts, "max_steps", 12)
            );
            bricks = std::move(b);
            rep["cells"] = chr.cells;
            rep["remaining_collisions"] = chr.remaining_collisions;
            rep["max_edge_error_mm"] = chr.max_edge_error_mm;
            rep["min_shear_deg"] = chr.min_shear_deg;
            rep["max_shear_deg"] = chr.max_shear_deg;
        } else if (method == "hexagonal") {
            auto [b, cr] = tile_hexagonal(
                patch,
                dict_get_double(opts, "cell_radius", 0.14),
                dict_get_double(opts, "thickness", 0.045),
                dict_get_double(opts, "mortar", 0.008),
                dict_get_int(opts, "lloyd_iters", 4)
            );
            bricks = std::move(b);
            rep["initial_count"] = cr.initial_count;
            rep["final_count"] = cr.final_count;
            rep["remaining_collisions"] = cr.remaining_collisions;
        } else {
            throw std::invalid_argument("Unknown SOTA tiling method: " + method);
        }
        if (dict_get_bool(opts, "border_frame", false)) {
            const double thk = dict_get_double(opts, "thickness", 0.045);
            const double mtr = dict_get_double(opts, "mortar", 0.008);
            const double el = dict_get_double(opts, "edge_length", 0.24);
            auto frame = build_border_frame(patch, {el, std::min(0.12, 0.55 * el), thk}, mtr, 0, 0.0, true);
            auto [merged, mrep] = merge_with_border_frame(frame, bricks, patch, mtr, 0.08);
            bricks = std::move(merged);
            rep["remaining_collisions"] = mrep.remaining_collisions;
            rep["final_count"] = mrep.final_count;
        }
        nb::dict out;
        out["bricks"] = serialize_bricks(bricks);
        out["curves"] = nb::list();
        out["report"] = rep;
        return out;
    };

    auto serialize_audit = [](const PrecisionAudit& a) -> nb::dict {
        nb::dict d;
        d["total_bricks"] = a.total_bricks;
        d["cut_bricks"] = a.cut_bricks;
        d["cut_fraction"] = a.cut_fraction;
        d["collisions"] = a.collisions;
        d["unique_k_types"] = a.unique_k_types;
        d["bedding_p50_mm"] = a.bedding_p50_mm;
        d["bedding_p95_mm"] = a.bedding_p95_mm;
        d["bedding_max_mm"] = a.bedding_max_mm;
        d["total_volume_m3"] = a.total_volume_m3;
        return d;
    };

    m.def("sota_tile_preset", [run_sota](
        const std::string& preset_name,
        const nb::dict& preset_params,
        const std::string& method,
        const nb::dict& opts
    ) {
        auto patches = build_preset_patches(preset_name, preset_params);
        if (patches.empty()) throw std::runtime_error("Preset produced no patches");
        return run_sota(patches[0], method, opts);
    }, "preset_name"_a, "preset_params"_a = nb::dict(), "method"_a = "voussoirs", "opts"_a = nb::dict(),
       "Run SOTA tiling (voussoirs, abeille, chebyshev, hexagonal) on a Laika NURBS vault preset.");

    m.def("sota_tile_nurbs", [run_sota](
        const std::vector<std::array<double, 3>>& cvs,
        int nu, int nv, int deg_u, int deg_v,
        const std::vector<double>& weights,
        const std::vector<double>& knots_u, const std::vector<double>& knots_v,
        const std::vector<int>& mults_u, const std::vector<int>& mults_v,
        bool flip_normal, const nb::list& boundary_planes,
        const std::string& method, const nb::dict& opts
    ) {
        SurfacePatch patch = make_nurbs_patch_from_grid(
            parse_points(cvs), nu, nv, deg_u, deg_v,
            weights, knots_u, knots_v, mults_u, mults_v,
            flip_normal, parse_boundary_planes(boundary_planes)
        );
        return run_sota(patch, method, opts);
    }, "cvs"_a, "nu"_a, "nv"_a, "deg_u"_a = 3, "deg_v"_a = 3,
       "weights"_a = std::vector<double>{}, "knots_u"_a = std::vector<double>{}, "knots_v"_a = std::vector<double>{},
       "mults_u"_a = std::vector<int>{}, "mults_v"_a = std::vector<int>{},
       "flip_normal"_a = false, "boundary_planes"_a = nb::list(),
       "method"_a = "voussoirs", "opts"_a = nb::dict(),
       "Run SOTA tiling (voussoirs, abeille, chebyshev, hexagonal) on an arbitrary NURBS surface.");

    m.def("audit_tiling_preset", [serialize_audit](
        const std::string& preset_name,
        const nb::dict& preset_params,
        const nb::list& bricks_in,
        bool z_centered,
        double k_set_tol_m
    ) {
        auto patches = build_preset_patches(preset_name, preset_params);
        return serialize_audit(audit_tiling_precision(patches[0], parse_bricks(bricks_in), z_centered, k_set_tol_m));
    }, "preset_name"_a, "preset_params"_a = nb::dict(), "bricks"_a = nb::list(),
       "z_centered"_a = true, "k_set_tol_m"_a = 0.002,
       "Audit bedding error, cut fraction, K-set unique types, and R-tree collisions against a Laika NURBS preset.");

    m.def("audit_tiling_nurbs", [serialize_audit](
        const std::vector<std::array<double, 3>>& cvs,
        int nu, int nv, int deg_u, int deg_v,
        const std::vector<double>& weights,
        const std::vector<double>& knots_u, const std::vector<double>& knots_v,
        const std::vector<int>& mults_u, const std::vector<int>& mults_v,
        bool flip_normal, const nb::list& bricks_in,
        bool z_centered, double k_set_tol_m
    ) {
        SurfacePatch patch = make_nurbs_patch_from_grid(
            parse_points(cvs), nu, nv, deg_u, deg_v,
            weights, knots_u, knots_v, mults_u, mults_v, flip_normal
        );
        return serialize_audit(audit_tiling_precision(patch, parse_bricks(bricks_in), z_centered, k_set_tol_m));
    }, "cvs"_a, "nu"_a, "nv"_a, "deg_u"_a = 3, "deg_v"_a = 3,
       "weights"_a = std::vector<double>{}, "knots_u"_a = std::vector<double>{}, "knots_v"_a = std::vector<double>{},
       "mults_u"_a = std::vector<int>{}, "mults_v"_a = std::vector<int>{},
       "flip_normal"_a = false, "bricks"_a = nb::list(),
       "z_centered"_a = true, "k_set_tol_m"_a = 0.002,
       "Audit bedding error, cut fraction, K-set unique types, and R-tree collisions against a NURBS surface.");

    m.def("surface_curvature_preset", [](
        const std::string& preset_name,
        const nb::dict& preset_params,
        double u, double v
    ) {
        auto patches = build_preset_patches(preset_name, preset_params);
        const auto c = surface_curvature_at(patches[0], u, v);
        nb::dict d;
        d["k1"] = c.k1;
        d["k2"] = c.k2;
        d["gaussian_K"] = c.gaussian_K;
        d["mean_H"] = c.mean_H;
        d["d1"] = std::array<double, 3>{c.d1[0], c.d1[1], c.d1[2]};
        d["d2"] = std::array<double, 3>{c.d2[0], c.d2[1], c.d2[2]};
        d["has_asymptotic"] = c.has_asymptotic;
        d["asym1"] = std::array<double, 3>{c.asym1[0], c.asym1[1], c.asym1[2]};
        d["asym2"] = std::array<double, 3>{c.asym2[0], c.asym2[1], c.asym2[2]};
        return d;
    }, "preset_name"_a, "preset_params"_a = nb::dict(), "u"_a = 0.5, "v"_a = 0.5,
       "Evaluate exact 1st/2nd fundamental form curvatures and principal/asymptotic directions.");
}
