#include "pch.h"
#include "guastavino_vault.h"

namespace wood_tiling {

// ═══════════════════════════════════════════════════════════════════════════
// GuastavinoVault
// ═══════════════════════════════════════════════════════════════════════════

GuastavinoVault::GuastavinoVault(const GuastavinoGuide& guide, const std::string& name)
    : WoodSession(name),
      guide(guide),
      radius(compute_radius(guide)),
      half_angle(std::asin(0.5 * guide.span / radius)),
      centre(0.0, 0.0, guide.rise - radius) {

    _metrics.radius = radius;
    _metrics.springing_degrees = half_angle * 180.0 / Tolerance::PI;

    // intrados: the circular barrel through both springings and the crown, the surface the first layer is laid on
    add_intrados();

    // courses: per layer, one tile wide and parallel to the springing, every other layer laid from the crown
    const std::vector<std::vector<Course>> courses = compute_courses();

    // tiles: every course's tiles in running bond, flat on their layer, each layer breaking the joints of the one under it
    add_tiles(courses);
}

const GuastavinoMetrics& GuastavinoVault::metrics() const {
    return _metrics;
}

double GuastavinoVault::compute_radius(const GuastavinoGuide& guide) {
    return (0.25 * guide.span * guide.span + guide.rise * guide.rise) / (2.0 * guide.rise);
}

Point GuastavinoVault::on_barrel(double angle, double distance, double y) const {
    return Point(centre[0] + distance * std::sin(angle), y, centre[2] + distance * std::cos(angle));
}

void GuastavinoVault::add_intrados() {

    const int segments = 48;
    std::vector<Point> points;
    std::vector<std::vector<size_t>> faces;
    for (int k = 0; k <= segments; k++) {
        const double angle = -half_angle + 2.0 * half_angle * k / segments;
        points.push_back(on_barrel(angle, radius, -0.5 * guide.depth));
        points.push_back(on_barrel(angle, radius, 0.5 * guide.depth));
    }
    for (size_t k = 0; k < static_cast<size_t>(segments); k++)
        faces.push_back({2 * k, 2 * k + 2, 2 * k + 3, 2 * k + 1});
    const std::shared_ptr<TreeNode> intrados = add_mesh(Mesh::from_vertices_and_faces(points, faces), add_group("intrados"));
    intrados->color = Color::lightgrey();
}

std::vector<std::vector<Course>> GuastavinoVault::compute_courses() {

    std::vector<std::vector<Course>> layers;
    const double width = guide.tile_width;
    const double module = guide.tile_width + guide.joint;
    for (int layer = 0; layer < guide.layers; layer++) {
        const double arc = 2.0 * half_angle * (radius + layer * (guide.tile_thickness + guide.bed));
        std::vector<Course> left;
        std::vector<Course> middle;
        std::vector<Course> right;

        // a layer laid from the springings: a pair of whole courses at a time from both sides, while more than two are left
        // to close; the key at the crown takes the rest, one course when a tile covers it, else two halves of it
        if (layer % 2 == 0) {
            double low = 0.0;
            double high = arc;
            while (high - low > 2.0 * width + guide.joint) {
                const bool shifted = left.size() % 2 == 1;
                left.push_back({low, low + width, shifted});
                right.push_back({high - width, high, shifted});
                low += module;
                high -= module;
            }
            const bool shifted = left.size() % 2 == 1;
            const double key = high - low;
            if (key > width) {
                middle.push_back({low, low + 0.5 * (key - guide.joint), shifted});
                middle.push_back({high - 0.5 * (key - guide.joint), high, !shifted});
            } else if (key >= guide.min_cut) {
                middle.push_back({low, high, shifted});
            }
        }

        // a layer laid from the crown, so its joints fall between the joints of the layer under it: a whole course on the
        // crown, whole courses outward in pairs, and the courses at the springings cut to the rest
        else {
            middle.push_back({0.5 * (arc - width), 0.5 * (arc + width), true});
            double low = 0.5 * (arc - width) - guide.joint;
            double high = 0.5 * (arc + width) + guide.joint;
            while (low >= width) {
                const bool shifted = left.size() % 2 == 1;
                left.push_back({low - width, low, shifted});
                right.push_back({high, high + width, shifted});
                low -= module;
                high += module;
            }
            if (low >= guide.min_cut) {
                const bool shifted = left.size() % 2 == 1;
                left.push_back({0.0, low, shifted});
                right.push_back({high, arc, shifted});
            }
            std::reverse(left.begin(), left.end());
            std::reverse(right.begin(), right.end());
        }

        std::vector<Course> courses = left;
        courses.insert(courses.end(), middle.begin(), middle.end());
        courses.insert(courses.end(), right.rbegin(), right.rend());
        // every course in running bond against both its neighbours, so no joint along the barrel lines up with the next course's
        for (size_t k = 0; k < courses.size(); k++)
            courses[k].shifted = (k + static_cast<size_t>(layer)) % 2 == 1;
        _metrics.courses += courses.size();
        layers.push_back(courses);
    }

    return layers;
}

void GuastavinoVault::add_tiles(const std::vector<std::vector<Course>>& courses) {

    const double whole = guide.tile_length;
    const double half = 0.5 * (guide.tile_length - guide.joint);
    std::vector<double> lowest(courses.size(), std::numeric_limits<double>::infinity());
    std::vector<double> highest(courses.size(), 0.0);
    for (size_t layer = 0; layer < courses.size(); layer++) {
        const std::shared_ptr<TreeNode> group = add_group(fmt::format("layer_{}", layer));
        const double bottom = radius + layer * (guide.tile_thickness + guide.bed);
        for (size_t c = 0; c < courses[layer].size(); c++) {
            const Course& course = courses[layer][c];
            const bool cut = course.to - course.from < guide.tile_width - 1e-6;

            // the course's frame: on the layer at its middle, across along the arch, up away from the axis
            const double angle = -half_angle + 0.5 * (course.from + course.to) / bottom;
            const Vector across(std::cos(angle), 0.0, -std::sin(angle));
            const Vector up(std::sin(angle), 0.0, std::cos(angle));
            const double width = course.to - course.from;

            // along the barrel in running bond: whole tiles, or a half tile at both ends of a shifted course
            std::vector<double> lengths;
            double filled = 0.0;
            if (course.shifted) {
                lengths.push_back(half);
                filled += half + guide.joint;
            }
            while (filled + whole <= guide.depth + 1e-6) {
                lengths.push_back(whole);
                filled += whole + guide.joint;
            }
            if (course.shifted)
                lengths.push_back(half);

            double y = -0.5 * guide.depth;
            for (size_t t = 0; t < lengths.size(); t++) {
                const Point middle = on_barrel(angle, bottom, y + 0.5 * lengths[t]);
                const Point corner = middle - across * (0.5 * width) - Vector(0.0, 0.5 * lengths[t], 0.0);
                const Polyline under = Polyline::rectangle(corner, across, Vector(0.0, 1.0, 0.0), width, lengths[t]);
                const Polyline over = under.translated(up * guide.tile_thickness);
                const std::string kind = cut ? "cut_tile" : (lengths[t] == whole ? "tile" : "half_tile");
                add(std::make_shared<NodeBlockElement>(std::vector<Polyline>{under, over}, fmt::format("{}_{}_{}_{}", kind, layer, c, t)), group);
                _metrics.cut_tiles += cut;
                _metrics.tiles += !cut && lengths[t] == whole;
                _metrics.half_tiles += !cut && lengths[t] != whole;
                y += lengths[t] + guide.joint;

                // how far its corners reach from the axis, for the beds between the layers
                for (const Point& point : under.get_points())
                    lowest[layer] = std::min(lowest[layer], std::hypot(point[0] - centre[0], point[2] - centre[2]));
                for (const Point& point : over.get_points())
                    highest[layer] = std::max(highest[layer], std::hypot(point[0] - centre[0], point[2] - centre[2]));
            }
        }
    }

    _metrics.thinnest_bed = courses.size() > 1 ? std::numeric_limits<double>::infinity() : 0.0;
    for (size_t layer = 1; layer < courses.size(); layer++)
        _metrics.thinnest_bed = std::min(_metrics.thinnest_bed, lowest[layer] - highest[layer - 1]);
}

} // namespace wood_tiling
