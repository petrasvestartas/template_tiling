#include "pch.h"
#include "sail_vault.h"

namespace wood_tiling {

// ═══════════════════════════════════════════════════════════════════════════
// SailVault
// ═══════════════════════════════════════════════════════════════════════════

SailVault::SailVault(const SailGuide& guide, const std::string& name)
    : WoodSession(name),
      guide(guide) {

    // surface: the cross vault blended with the sail vault, catenary edge arches and catenary sections, on its corners
    add_surface();

    // lips: every edge arch extruded outward, its tiles laid along the arch on the extrusion, in layers
    add_lips();

    // web: layer by layer, each in rings offset from the edge arches, the second layer's tiles turned square to the first's, its
    // courses interlocking at the diagonals
    add_web();
}

const SailMetrics& SailVault::metrics() const {
    return _metrics;
}

double SailVault::catenary(double u) const {

    const double a = std::max(guide.catenary, 1e-6);

    return (std::cosh(a) - std::cosh(a * std::clamp(u, -1.0, 1.0))) / (std::cosh(a) - 1.0);
}

double SailVault::catenary_slope(double u) const {

    const double a = std::max(guide.catenary, 1e-6);

    return -a * std::sinh(a * std::clamp(u, -1.0, 1.0)) / (std::cosh(a) - 1.0);
}

double SailVault::height(double x, double y) const {

    const double u = 2.0 * x / guide.length;
    const double v = 2.0 * y / guide.width;
    const double blend = guide.crown - 2.0 * guide.edge_rise;

    return guide.edge_rise * catenary(u) + guide.edge_rise * catenary(v) + blend * catenary(u) * catenary(v);
}

Vector SailVault::normal(double x, double y) const {

    const double u = 2.0 * x / guide.length;
    const double v = 2.0 * y / guide.width;
    const double blend = guide.crown - 2.0 * guide.edge_rise;
    const double along_x = 2.0 / guide.length * catenary_slope(u) * (guide.edge_rise + blend * catenary(v));
    const double along_y = 2.0 / guide.width * catenary_slope(v) * (guide.edge_rise + blend * catenary(u));

    return Vector(-along_x, -along_y, 1.0).normalized();
}

void SailVault::add_surface() {

    const int columns = 60;
    const int rows = 48;
    std::vector<Point> points;
    std::vector<std::vector<size_t>> faces;
    for (int i = 0; i <= columns; i++) {
        for (int j = 0; j <= rows; j++) {
            const double x = guide.length * (static_cast<double>(i) / columns - 0.5);
            const double y = guide.width * (static_cast<double>(j) / rows - 0.5);
            points.push_back(Point(x, y, height(x, y)));
        }
    }
    for (size_t i = 0; i < static_cast<size_t>(columns); i++)
        for (size_t j = 0; j < static_cast<size_t>(rows); j++)
            faces.push_back({i * (rows + 1) + j, (i + 1) * (rows + 1) + j, (i + 1) * (rows + 1) + j + 1, i * (rows + 1) + j + 1});
    const std::shared_ptr<TreeNode> surface = add_mesh(Mesh::from_vertices_and_faces(points, faces), add_group("surface"));
    surface->color = Color::lightgrey();
}

void SailVault::add_lips() {

    const std::shared_ptr<TreeNode> lips = add_group("lips");
    const double module = guide.tile_width + guide.joint;

    // every side: along its edge, outward, the edge's distance from the middle, the arch's span and the lip's layers
    struct Side {
        std::string name;
        Vector along;
        Vector outward;
        double edge;
        double span;
        int layers;
    };
    const std::array<Side, 4> sides = {{
        {"north", Vector(1.0, 0.0, 0.0), Vector(0.0, 1.0, 0.0), 0.5 * guide.width, guide.length, guide.long_lip_layers},
        {"south", Vector(1.0, 0.0, 0.0), Vector(0.0, -1.0, 0.0), 0.5 * guide.width, guide.length, guide.long_lip_layers},
        {"east", Vector(0.0, 1.0, 0.0), Vector(1.0, 0.0, 0.0), 0.5 * guide.length, guide.width, guide.short_lip_layers},
        {"west", Vector(0.0, 1.0, 0.0), Vector(-1.0, 0.0, 0.0), 0.5 * guide.length, guide.width, guide.short_lip_layers},
    }};

    for (const Side& side : sides) {

        // the edge arch, as arc length along it
        const int steps = 800;
        std::vector<double> arc = {0.0};
        for (int k = 1; k <= steps; k++) {
            const double t0 = side.span * (static_cast<double>(k - 1) / steps - 0.5);
            const double t1 = side.span * (static_cast<double>(k) / steps - 0.5);
            const double z0 = guide.edge_rise * catenary(2.0 * t0 / side.span);
            const double z1 = guide.edge_rise * catenary(2.0 * t1 / side.span);
            arc.push_back(arc.back() + std::hypot(t1 - t0, z1 - z0));
        }

        // its extrusion outward, course by course and layer by layer, each laid from the arch's crown in running bond
        for (int course = 0; course < guide.lip_courses; course++) {
            const double offset = guide.joint + course * module + 0.5 * guide.tile_width;
            for (int layer = 0; layer < side.layers; layer++) {
                const std::vector<std::array<double, 2>> tiles = compute_course(arc.back(), (course + layer) % 2 == 0, guide.tile_length);
                for (size_t n = 0; n < tiles.size(); n++) {
                    const size_t k = std::clamp(static_cast<size_t>(std::upper_bound(arc.begin(), arc.end(), tiles[n][0]) - arc.begin()), size_t(1), arc.size() - 1);
                    const double share = (tiles[n][0] - arc[k - 1]) / (arc[k] - arc[k - 1]);
                    const double t = side.span * ((static_cast<double>(k - 1) + share) / steps - 0.5);
                    const double rise = guide.edge_rise * catenary(2.0 * t / side.span);
                    const double slope = guide.edge_rise * catenary_slope(2.0 * t / side.span) * 2.0 / side.span;
                    const Point at = Point(0.0, 0.0, rise) + side.along * t + side.outward * (side.edge + offset);
                    const Vector along = (side.along + Vector(0.0, 0.0, slope)).normalized();
                    const Vector up = (Vector(0.0, 0.0, 1.0) - side.along * slope).normalized();
                    add_tile(at, along, up, tiles[n][1], guide.tile_width, layer * (guide.tile_thickness + guide.bed), fmt::format("lip_{}_{}_{}_{}", side.name, course, layer, n), lips);
                    _metrics.lip_tiles++;
                }
            }
        }
    }
}

std::vector<Ring> SailVault::compute_rings(double band) {

    // the middle sections from the edges in, as arc length to the distance from the middle: y on x 0, x on y 0
    const int steps = 4000;
    std::vector<double> long_arc = {0.0};
    std::vector<double> short_arc = {0.0};
    for (int k = 1; k <= steps; k++) {
        const double y0 = 0.5 * guide.width * (1.0 - static_cast<double>(k - 1) / steps);
        const double y1 = 0.5 * guide.width * (1.0 - static_cast<double>(k) / steps);
        long_arc.push_back(long_arc.back() + std::hypot(y0 - y1, height(0.0, y0) - height(0.0, y1)));
        const double x0 = 0.5 * guide.length * (1.0 - static_cast<double>(k - 1) / steps);
        const double x1 = 0.5 * guide.length * (1.0 - static_cast<double>(k) / steps);
        short_arc.push_back(short_arc.back() + std::hypot(x0 - x1, height(x0, 0.0) - height(x1, 0.0)));
    }
    const auto inward = [&](const std::vector<double>& arc, double half, double length) {
        if (length >= arc.back())
            return 0.0;
        const size_t k = static_cast<size_t>(std::upper_bound(arc.begin(), arc.end(), length) - arc.begin());
        const double share = (length - arc[k - 1]) / (arc[k] - arc[k - 1]);
        return half * (1.0 - (static_cast<double>(k - 1) + share) / steps);
    };

    std::vector<Ring> rings;
    const double module = band + guide.joint;
    for (size_t k = 0;; k++) {
        Ring ring;
        ring.long_out = inward(long_arc, 0.5 * guide.width, guide.joint + k * module);
        ring.long_in = inward(long_arc, 0.5 * guide.width, guide.joint + k * module + band);
        ring.short_out = inward(short_arc, 0.5 * guide.length, guide.joint + k * module);
        ring.short_in = inward(short_arc, 0.5 * guide.length, guide.joint + k * module + band);

        // the long sides meet: one course along the middle closes the vault when there is room for it
        if (ring.long_in < 0.5 * guide.joint) {
            if (ring.long_out >= 0.5 * band) {
                ring.closing = true;
                rings.push_back(ring);
            }
            break;
        }
        rings.push_back(ring);
    }
    return rings;
}

void SailVault::add_web() {

    std::vector<std::shared_ptr<TreeNode>> webs;
    for (int layer = 0; layer < guide.web_layers; layer++)
        webs.push_back(add_group(fmt::format("web_{}", layer)));

    // one course along a line of the plan, its tiles flat on the vault at their middles, `along` long on it and `across` wide
    const auto course = [&](const Point& from, const Point& to, double lift, bool centred, double along_size, double across_size, const std::string& name, const std::shared_ptr<TreeNode>& group) {
        const int steps = 400;
        std::vector<Point> line;
        std::vector<double> arc = {0.0};
        for (int k = 0; k <= steps; k++) {
            const double share = static_cast<double>(k) / steps;
            const double x = from[0] + share * (to[0] - from[0]);
            const double y = from[1] + share * (to[1] - from[1]);
            line.push_back(Point(x, y, height(x, y)));
            if (k > 0)
                arc.push_back(arc.back() + line[k].distance(line[k - 1]));
        }
        const std::vector<std::array<double, 2>> tiles = compute_course(arc.back(), centred, along_size);
        for (size_t n = 0; n < tiles.size(); n++) {
            const size_t k = std::clamp(static_cast<size_t>(std::upper_bound(arc.begin(), arc.end(), tiles[n][0]) - arc.begin()), size_t(1), arc.size() - 1);
            const double share = (tiles[n][0] - arc[k - 1]) / (arc[k] - arc[k - 1]);
            const Point on = line[k - 1] + (line[k] - line[k - 1]) * share;
            const Vector up = normal(on[0], on[1]);
            Vector along = line[k] - line[k - 1];
            along = (along - up * along.dot(up)).normalized();
            add_tile(on, along, up, tiles[n][1], across_size, lift, fmt::format("{}_{}", name, n), group);
            _metrics.web_tiles++;
        }
    };

    for (int layer = 0; layer < guide.web_layers; layer++) {
        const std::shared_ptr<TreeNode>& group = webs[static_cast<size_t>(layer)];
        const double lift = layer * (guide.tile_thickness + guide.bed);

        // the first layer's tiles along the rings, the next one's turned square to them: its rings a tile long wide
        const bool turned = layer % 2 == 1;
        const double band = turned ? guide.tile_length : guide.tile_width;
        const double along_size = turned ? guide.tile_width : guide.tile_length;
        const std::vector<Ring> rings = compute_rings(band);
        if (layer == 0)
            _metrics.rings = rings.size();

        for (size_t r = 0; r < rings.size(); r++) {
            const Ring& ring = rings[r];
            const bool centred = r % 2 == 0;

            // the closing course along the middle, between the short sides' last courses
            if (ring.closing) {
                course(Point(-ring.short_out, 0.0, 0.0), Point(ring.short_out, 0.0, 0.0), lift, centred, along_size, band, fmt::format("web_{}_middle_{}", r, layer), group);
                continue;
            }

            // the long sides and the short sides run through the corners in turn, ring by ring and layer by layer
            const bool long_through = (r + static_cast<size_t>(layer)) % 2 == 0;

            // the long sides' courses along x, to a joint short of the short sides' outer edge, or of their inner one
            const double long_reach = (long_through ? ring.short_out : ring.short_in) - guide.joint;
            const double long_middle = 0.5 * (ring.long_out + ring.long_in);
            course(Point(-long_reach, long_middle, 0.0), Point(long_reach, long_middle, 0.0), lift, centred, along_size, band, fmt::format("web_{}_north_{}", r, layer), group);
            course(Point(long_reach, -long_middle, 0.0), Point(-long_reach, -long_middle, 0.0), lift, centred, along_size, band, fmt::format("web_{}_south_{}", r, layer), group);

            // the short sides' courses along y, the same way
            const double short_reach = (long_through ? ring.long_in : ring.long_out) - guide.joint;
            const double short_middle = 0.5 * (ring.short_out + ring.short_in);
            course(Point(short_middle, -short_reach, 0.0), Point(short_middle, short_reach, 0.0), lift, centred, along_size, band, fmt::format("web_{}_east_{}", r, layer), group);
            course(Point(-short_middle, short_reach, 0.0), Point(-short_middle, -short_reach, 0.0), lift, centred, along_size, band, fmt::format("web_{}_west_{}", r, layer), group);
        }
    }
}

std::vector<std::array<double, 2>> SailVault::compute_course(double total, bool centred, double whole) {

    const double shortest = 0.5 * whole; // A cut tile shorter than this is not laid: its joints take the rest.
    const double reach = 0.5 * total;

    // a course too short for a whole tile is one tile cut to it
    if (total < whole + 2.0 * guide.joint) {
        if (total - 2.0 * guide.joint < shortest) {
            _metrics.widest_gap = std::max(_metrics.widest_gap, total);
            return {};
        }
        _metrics.cut_tiles++;
        return {{reach, total - 2.0 * guide.joint}};
    }

    // a tile on the middle, else a joint; whole tiles out to each end
    std::vector<double> lengths;
    double edge = centred ? 0.5 * whole : -0.5 * guide.joint;
    while (edge + guide.joint + whole <= reach - guide.joint) {
        edge += guide.joint + whole;
        lengths.push_back(whole);
    }

    // each end closed by a tile cut to what is left when that stays a tile, three quarters of one at least; less is spread over
    // the half's joints, a joint more at most, so no square piece is laid; a short course too far for that takes the cut tile
    const double rest = reach - edge - 2.0 * guide.joint;
    double spread = 0.0;
    if (rest >= 0.75 * whole || (rest >= shortest && rest > guide.joint * lengths.size())) {
        lengths.push_back(rest);
        _metrics.cut_tiles += 2;
    } else if (!lengths.empty()) {
        spread = std::min((rest + guide.joint) / static_cast<double>(lengths.size()), guide.joint);
        _metrics.widest_gap = std::max(_metrics.widest_gap, rest + guide.joint - spread * lengths.size());
    }

    std::vector<std::array<double, 2>> tiles;
    if (centred)
        tiles.push_back({reach, whole});
    double at = centred ? 0.5 * whole : -0.5 * guide.joint;
    for (const double length : lengths) {
        at += guide.joint + spread;
        tiles.push_back({reach + at + 0.5 * length, length});
        tiles.push_back({reach - at - 0.5 * length, length});
        at += length;
    }

    return tiles;
}

void SailVault::add_tile(const Point& at, const Vector& along, const Vector& up, double length, double width, double lift, const std::string& name, const std::shared_ptr<TreeNode>& group) {

    const Vector across = up.cross(along);
    const Point middle = at + up * lift;
    const Vector half_length = along * (0.5 * length);
    const Vector half_width = across * (0.5 * width);
    const Vector thickness = up * guide.tile_thickness;
    const std::vector<Point> points = {
        middle - half_length - half_width,
        middle + half_length - half_width,
        middle + half_length + half_width,
        middle - half_length + half_width,
        middle - half_length - half_width + thickness,
        middle + half_length - half_width + thickness,
        middle + half_length + half_width + thickness,
        middle - half_length + half_width + thickness,
    };
    const Mesh tile = Mesh::from_vertices_and_faces(points, {{3, 2, 1, 0}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}});
    add(std::make_shared<NodeBlockElement>(tile, name), group);
}

} // namespace wood_tiling
