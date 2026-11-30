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

    // rings: the lips' courses and the web's rings, a tile and a joint apart from the perimeter in, measured along the vault
    const std::vector<Ring> rings = compute_rings();

    // tiles: the lips in their layers, then the web ring by ring, every course of whole tiles interlocking at the diagonals
    add_tiles(rings);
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
    add_mesh(Mesh::from_vertices_and_faces(points, faces), add_group("surface"));
}

std::vector<Ring> SailVault::compute_rings() {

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
    const double module = guide.tile_width + guide.joint;
    for (size_t k = 0;; k++) {
        Ring ring;
        ring.long_out = inward(long_arc, 0.5 * guide.width, k * module);
        ring.long_in = inward(long_arc, 0.5 * guide.width, k * module + guide.tile_width);
        ring.short_out = inward(short_arc, 0.5 * guide.length, k * module);
        ring.short_in = inward(short_arc, 0.5 * guide.length, k * module + guide.tile_width);

        // the long sides meet: one course along the middle closes the vault when there is room for it
        if (ring.long_in < 0.5 * guide.joint) {
            if (ring.long_out >= 0.5 * guide.tile_width) {
                ring.closing = true;
                rings.push_back(ring);
            }
            break;
        }
        rings.push_back(ring);
    }
    _metrics.rings = rings.size();

    return rings;
}

void SailVault::add_tiles(const std::vector<Ring>& rings) {

    const std::shared_ptr<TreeNode> lips = add_group("lips");
    std::vector<std::shared_ptr<TreeNode>> webs;
    for (int layer = 0; layer < guide.web_layers; layer++)
        webs.push_back(add_group(fmt::format("web_{}", layer)));

    for (size_t r = 0; r < rings.size(); r++) {
        const Ring& ring = rings[r];
        const bool lip = static_cast<int>(r) < guide.lip_courses;
        const int long_layers = lip ? guide.long_lip_layers : guide.web_layers;
        const int short_layers = lip ? guide.short_lip_layers : guide.web_layers;
        const std::string kind = lip ? "lip" : "web";

        for (int layer = 0; layer < std::max(long_layers, short_layers); layer++) {
            const std::shared_ptr<TreeNode>& group = lip ? lips : webs[static_cast<size_t>(layer)];
            const double lift = layer * (guide.tile_thickness + guide.bed);
            const bool centred = (r + static_cast<size_t>(layer)) % 2 == 0;

            // the closing course along the middle, between the short sides' last courses
            if (ring.closing) {
                add_course(Point(-ring.short_out, 0.0, 0.0), Point(ring.short_out, 0.0, 0.0), lift, centred, fmt::format("{}_{}_middle_{}", kind, r, layer), group, lip);
                continue;
            }

            // which sides run through the corners: the long ones and the short ones in turn, ring by ring and layer by layer,
            // or the only sides that have this layer
            const bool has_long = layer < long_layers;
            const bool has_short = layer < short_layers;
            const bool long_through = has_long && (!has_short || (r + static_cast<size_t>(layer)) % 2 == 0);

            // the long sides' courses along x, through the corners to the short sides' outer edge or a joint short of their inner
            if (has_long) {
                const double reach = long_through ? ring.short_out : ring.short_in - guide.joint;
                const double middle = 0.5 * (ring.long_out + ring.long_in);
                add_course(Point(-reach, middle, 0.0), Point(reach, middle, 0.0), lift, centred, fmt::format("{}_{}_north_{}", kind, r, layer), group, lip);
                add_course(Point(reach, -middle, 0.0), Point(-reach, -middle, 0.0), lift, centred, fmt::format("{}_{}_south_{}", kind, r, layer), group, lip);
            }

            // the short sides' courses along y, the same way
            if (has_short) {
                const double reach = long_through ? ring.long_in - guide.joint : ring.long_out;
                const double middle = 0.5 * (ring.short_out + ring.short_in);
                add_course(Point(middle, -reach, 0.0), Point(middle, reach, 0.0), lift, centred, fmt::format("{}_{}_east_{}", kind, r, layer), group, lip);
                add_course(Point(-middle, reach, 0.0), Point(-middle, -reach, 0.0), lift, centred, fmt::format("{}_{}_west_{}", kind, r, layer), group, lip);
            }
        }
    }
}

void SailVault::add_course(const Point& from, const Point& to, double lift, bool centred, const std::string& name, const std::shared_ptr<TreeNode>& group, bool lip) {

    // the course's line on the vault, as arc length along it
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
    const double total = arc.back();

    // laid from the middle out, a tile and a joint at a time, a tile on the middle or a joint on it by the ring's bond, so the
    // courses break joints ring to ring; each end closed with a whole tile or a half, the rest spread over that half's joints:
    // no tile is cut
    const double whole = guide.tile_length;
    const double half = 0.5 * (guide.tile_length - guide.joint);
    const double reach = 0.5 * total;
    if (total < whole) {
        if (total >= half) {
            add_course_tile(line, arc, reach, half, lift, fmt::format("{}_0_half", name), group, lip);
        }
        return;
    }
    double edge = centred ? 0.5 * whole : 0.5 * guide.joint;
    std::vector<double> side;
    while (edge + guide.joint + whole <= reach) {
        side.push_back(whole);
        edge += guide.joint + whole;
    }
    if (edge + guide.joint + half <= reach) {
        side.push_back(half);
        edge += guide.joint + half;
    }
    const double spread = side.empty() ? 0.0 : (reach - edge) / static_cast<double>(side.size());
    _metrics.widest_joint = std::max(_metrics.widest_joint, guide.joint + spread);

    // the tiles as (centre along the course, length), both halves of the course
    std::vector<std::pair<double, double>> tiles;
    if (centred)
        tiles.push_back({reach, whole});
    double at = centred ? 0.5 * whole : 0.5 * guide.joint - guide.joint;
    for (const double length : side) {
        at += guide.joint + spread;
        tiles.push_back({reach + at + 0.5 * length, length});
        tiles.push_back({reach - at - 0.5 * length, length});
        at += length;
    }
    if (tiles.empty())
        return;

    for (size_t t = 0; t < tiles.size(); t++)
        add_course_tile(line, arc, tiles[t].first, tiles[t].second, lift, fmt::format("{}_{}{}", name, t, tiles[t].second < whole ? "_half" : ""), group, lip);
}

void SailVault::add_course_tile(const std::vector<Point>& line, const std::vector<double>& arc, double centre, double length, double lift, const std::string& name, const std::shared_ptr<TreeNode>& group, bool lip) {

    // flat on the vault at its middle along the course, lifted to its layer
    const size_t k = std::clamp(static_cast<size_t>(std::upper_bound(arc.begin(), arc.end(), centre) - arc.begin()), size_t(1), arc.size() - 1);
    const double share = (centre - arc[k - 1]) / (arc[k] - arc[k - 1]);
    const Point on = line[k - 1] + (line[k] - line[k - 1]) * share;
    const Vector up = normal(on[0], on[1]);
    Vector along = line[k] - line[k - 1];
    along = (along - up * along.dot(up)).normalized();
    const Vector across = up.cross(along);
    const Point at = on + up * lift;
    const Vector half_length = along * (0.5 * length);
    const Vector half_width = across * (0.5 * guide.tile_width);
    const Vector thickness = up * guide.tile_thickness;
    const std::vector<Point> points = {
        at - half_length - half_width,
        at + half_length - half_width,
        at + half_length + half_width,
        at - half_length + half_width,
        at - half_length - half_width + thickness,
        at + half_length - half_width + thickness,
        at + half_length + half_width + thickness,
        at - half_length + half_width + thickness,
    };
    const Mesh tile = Mesh::from_vertices_and_faces(points, {{3, 2, 1, 0}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}});
    const bool is_half = length < guide.tile_length;
    add(std::make_shared<NodeBlockElement>(tile, name), group);
    _metrics.lip_tiles += lip;
    _metrics.web_tiles += !lip;
    _metrics.half_tiles += is_half;
}

} // namespace wood_tiling
