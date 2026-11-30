#include "pch.h"
#include "sail_vault.h"
#include "wood_element_geometry.h"

namespace wood_tiling {

// ═══════════════════════════════════════════════════════════════════════════
// SailVault
// ═══════════════════════════════════════════════════════════════════════════

SailVault::SailVault(const SailGuide& guide, const std::string& name)
    : WoodSession(name),
      guide(guide),
      radius(compute_radius(guide)),
      centre(0.0, 0.0, compute_centre_z(guide)) {

    _metrics.radius = radius;
    _metrics.crown = centre[2] + radius;

    // surface: the dome through the four edge arches, cut by the room's sides, standing on its corners
    add_surface();

    // rings: the lips along the edge arches first, then a course offset from the perimeter by a tile and a joint each, up to
    // the crown
    const std::vector<double> rings = compute_rings();

    // tiles: every ring laid along its four sides in running bond, every tile flat on the dome and cut to its ring and side
    add_tiles(rings);
}

const SailMetrics& SailVault::metrics() const {
    return _metrics;
}

double SailVault::compute_radius(const SailGuide& guide) {

    const double half = 0.5 * guide.side;
    const double arch = (half * half + guide.edge_rise * guide.edge_rise) / (2.0 * guide.edge_rise);

    return std::sqrt(arch * arch + half * half);
}

double SailVault::compute_centre_z(const SailGuide& guide) {

    const double half = 0.5 * guide.side;
    const double arch = (half * half + guide.edge_rise * guide.edge_rise) / (2.0 * guide.edge_rise);

    return guide.edge_rise - arch;
}

void SailVault::add_surface() {

    const int count = 40;
    std::vector<Point> points;
    std::vector<std::vector<size_t>> faces;
    for (int i = 0; i <= count; i++) {
        for (int j = 0; j <= count; j++) {
            const double x = guide.side * (static_cast<double>(i) / count - 0.5);
            const double y = guide.side * (static_cast<double>(j) / count - 0.5);
            points.push_back(Point(x, y, centre[2] + std::sqrt(radius * radius - x * x - y * y)));
        }
    }
    for (size_t i = 0; i < static_cast<size_t>(count); i++)
        for (size_t j = 0; j < static_cast<size_t>(count); j++)
            faces.push_back({i * (count + 1) + j, (i + 1) * (count + 1) + j, (i + 1) * (count + 1) + j + 1, i * (count + 1) + j + 1});
    add_mesh(Mesh::from_vertices_and_faces(points, faces), add_group("surface"));
}

std::vector<double> SailVault::compute_rings() {

    // y on the dome's section through the crown, an arc length in from the north edge arch
    const double edge = std::asin(0.5 * guide.side / radius);
    const double module = guide.tile_width + guide.joint;
    std::vector<double> rings;
    for (size_t k = 0;; k++) {
        const double outer = radius * std::sin(edge - k * module / radius);
        if (outer < guide.min_piece)
            break;
        rings.push_back(outer);
        if (outer <= guide.tile_width)
            break;
    }
    _metrics.rings = rings.size();

    return rings;
}

void SailVault::add_tiles(const std::vector<double>& rings) {

    const double edge = std::asin(0.5 * guide.side / radius);
    const double module = guide.tile_width + guide.joint;
    const double whole = guide.tile_length * guide.tile_width * guide.tile_thickness;
    const double diagonal = 1.0 / std::sqrt(2.0);
    const std::array<std::pair<std::string, double>, 4> sides = {{{"north", 0.0}, {"east", -90.0}, {"south", 180.0}, {"west", 90.0}}};

    const std::shared_ptr<TreeNode> lips = add_group("lips");
    for (size_t k = 0; k < rings.size(); k++) {
        const bool last = k + 1 == rings.size();
        const std::shared_ptr<TreeNode> ring = k == 0 ? lips : add_group(fmt::format("ring_{}", k));

        // the ring on the north side, a tile and a joint wide: under its outer plane, in the middle of the joint before it or
        // on the edge arch, over its inner one, between the diagonals a half joint off them, over the ground
        std::vector<Plane> keep = {
            Plane::from_point_normal(Point(0.0, rings[k], 0.0), Vector(0.0, -1.0, 0.0)),
            Plane::from_point_normal(Point(-0.5 * guide.joint * diagonal, 0.5 * guide.joint * diagonal, 0.0), Vector(-diagonal, diagonal, 0.0)),
            Plane::from_point_normal(Point(0.5 * guide.joint * diagonal, 0.5 * guide.joint * diagonal, 0.0), Vector(diagonal, diagonal, 0.0)),
            Plane::from_point_normal(Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, 1.0)),
        };
        if (!last)
            keep.push_back(Plane::from_point_normal(Point(0.0, radius * std::sin(edge - (k + 1) * module / radius), 0.0), Vector(0.0, 1.0, 0.0)));

        // its row of tiles: along the dome's circle at the ring's middle, in running bond with the ring before it
        const double middle = radius * std::sin(edge - (k + 0.5) * module / radius);
        const double circle = std::sqrt(radius * radius - middle * middle);
        const double reach = circle * std::asin(std::min(1.0, (rings[k] + guide.tile_length) / circle));
        const double shift = k % 2 == 1 ? 0.5 : 0.0;
        const int count = static_cast<int>(std::ceil(reach / (guide.tile_length + guide.joint)));

        for (const std::pair<std::string, double>& side : sides) {
            const Xform turn = Xform::rotation_z(side.second, true);
            size_t number = 0;
            for (int i = -count - 1; i <= count; i++) {
                const double angle = (i + shift) * (guide.tile_length + guide.joint) / circle;
                if (std::abs(angle * circle) > reach)
                    continue;

                // the tile flat on the dome at its middle: along the ring, across it, up
                const Point at(circle * std::sin(angle), middle, centre[2] + circle * std::cos(angle));
                const Vector up = (at - centre) * (1.0 / radius);
                const Vector along(std::cos(angle), 0.0, -std::sin(angle));
                const Vector across = up.cross(along);
                const Vector half_length = along * (0.5 * guide.tile_length);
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
                Mesh tile = Mesh::from_vertices_and_faces(points, {{3, 2, 1, 0}, {4, 5, 6, 7}, {0, 1, 5, 4}, {1, 2, 6, 5}, {2, 3, 7, 6}, {3, 0, 4, 7}});

                // cut to the ring and the vault, then turned to its side
                for (const Plane& plane : keep)
                    tile = tile.cut_by_plane(plane);
                const double volume = tile.number_of_faces() ? compute_volume(tile) : 0.0;
                if (volume < guide.min_piece * guide.tile_width * guide.tile_thickness) {
                    _metrics.left_out += volume > 0.0;
                    continue;
                }
                tile.transform(turn);
                const bool cut = volume < 0.99 * whole;
                const std::string kind = k == 0 ? "lip" : fmt::format("ring_{}", k);
                add(std::make_shared<NodeBlockElement>(tile, fmt::format("{}_{}_{}{}", kind, side.first, number++, cut ? "_cut" : "")), ring);
                _metrics.tiles += !cut;
                _metrics.cut_tiles += cut;
                _metrics.lip_tiles += k == 0;
            }
        }
    }
}

} // namespace wood_tiling
