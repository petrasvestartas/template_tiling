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
      centre(0.0, 0.0, compute_springing_z(guide) + guide.rise - radius),
      springing_z(compute_springing_z(guide)) {

    _metrics.radius = radius;
    _metrics.springing_degrees = half_angle * 180.0 / Tolerance::PI;

    // intrados: the circular barrel through both springings and the crown, the surface the first layer is laid on
    add_intrados();

    // piers: four of brick at the corners, two bricks a course, turned every course
    add_piers();

    // skewbacks: a brick on every pier cut to the springing, its face toward the vault square to the arch
    add_skewbacks();

    // courses: per layer, one tile wide and parallel to the springing, every other layer laid from the crown
    const std::vector<std::vector<Course>> courses = compute_courses();

    // tiles: every course's tiles in running bond, flat on their layer, each layer breaking the joints of the one under it
    add_tiles(courses);

    // tie rods: across the span through the top course of the piers, held by an anchor plate on each outer face
    add_tie_rods();
}

const GuastavinoMetrics& GuastavinoVault::metrics() const {
    return _metrics;
}

double GuastavinoVault::compute_radius(const GuastavinoGuide& guide) {
    return (0.25 * guide.span * guide.span + guide.rise * guide.rise) / (2.0 * guide.rise);
}

double GuastavinoVault::compute_springing_z(const GuastavinoGuide& guide) {
    return guide.pier_courses * (guide.brick_height + guide.joint) + guide.skewback_height;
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
    add_mesh(Mesh::from_vertices_and_faces(points, faces), add_group("intrados"));
}

void GuastavinoVault::add_piers() {

    const std::shared_ptr<TreeNode> piers = add_group("piers");
    const double size = guide.brick_length;
    for (const double side : {-1.0, 1.0}) {
        for (const double end : {-1.0, 1.0}) {
            const std::string place = fmt::format("{}_{}", end < 0.0 ? "front" : "back", side < 0.0 ? "left" : "right");
            const std::shared_ptr<TreeNode> pier = add_group(fmt::format("pier_{}", place), piers);
            const double x0 = side < 0.0 ? -0.5 * guide.span - size : 0.5 * guide.span;
            const double y0 = end < 0.0 ? -0.5 * guide.depth : 0.5 * guide.depth - size;
            for (int course = 0; course < guide.pier_courses; course++) {
                const double z = course * (guide.brick_height + guide.joint);
                const double offset = guide.brick_width + guide.joint;
                for (int k = 0; k < 2; k++) {
                    const std::string brick_name = fmt::format("pier_{}_brick_{}_{}", place, course, k);
                    const std::shared_ptr<NodeBlockElement> brick = course % 2 == 0
                        ? NodeBlockElement::box(Point(x0, y0 + k * offset, z), size, guide.brick_width, guide.brick_height, brick_name)
                        : NodeBlockElement::box(Point(x0 + k * offset, y0, z), guide.brick_width, size, guide.brick_height, brick_name);
                    add(brick, pier);
                    _metrics.bricks++;
                }
            }
        }
    }
}

void GuastavinoVault::add_skewbacks() {

    const std::shared_ptr<TreeNode> skewbacks = add_group("skewbacks");
    const double thickness = guide.layers * guide.tile_thickness + (guide.layers - 1) * guide.bed;
    const double bed_z = guide.pier_courses * (guide.brick_height + guide.joint);
    for (const double side : {-1.0, 1.0}) {
        for (const double end : {-1.0, 1.0}) {
            const std::string place = fmt::format("{}_{}", end < 0.0 ? "front" : "back", side < 0.0 ? "left" : "right");
            const double inner = side * 0.5 * guide.span;
            const double outer = inner + side * guide.brick_width;
            const double y0 = end < 0.0 ? -0.5 * guide.depth : 0.5 * guide.depth - guide.brick_length;
            const Point top = on_barrel(side * half_angle, radius + thickness, y0);

            // the section across the springing: the bed, the outer face, the top, the face square to the arch, the inner face
            const Polyline section({
                Point(inner, y0, bed_z),
                Point(outer, y0, bed_z),
                Point(outer, y0, top[2]),
                top,
                Point(inner, y0, springing_z),
            });
            const Polyline near = section.closed();
            const Polyline far = near.translated(Vector(0.0, guide.brick_length, 0.0));
            add(std::make_shared<NodeBlockElement>(std::vector<Polyline>{near, far}, fmt::format("skewback_{}", place)), skewbacks);
        }
    }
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

void GuastavinoVault::add_tie_rods() {

    const std::shared_ptr<TreeNode> group = add_group("tie_rods");
    const double outer = 0.5 * guide.span + guide.brick_length;
    const int course = guide.pier_courses - 1;
    const double z = course * (guide.brick_height + guide.joint) + 0.5 * guide.brick_height;
    for (const double end : {-1.0, 1.0}) {
        const std::string place = end < 0.0 ? "front" : "back";
        const double y = end * (0.5 * guide.depth - 0.5 * guide.brick_length);
        const double reach = outer + guide.plate_thickness + guide.rod_end;
        const Line axis = Line::from_points(Point(-reach, y, z), Point(reach, y, z));

        // the anchor plates, on the outer face of both piers
        std::vector<std::shared_ptr<Element>> bored;
        for (const double side : {-1.0, 1.0}) {
            const double x0 = side < 0.0 ? -outer - guide.plate_thickness : outer;
            const std::shared_ptr<NodeBlockElement> plate = NodeBlockElement::box(
                Point(x0, y - 0.5 * guide.plate_size, z - 0.5 * guide.plate_size),
                guide.plate_thickness,
                guide.plate_size,
                guide.plate_size,
                fmt::format("tie_plate_{}_{}", place, side < 0.0 ? "left" : "right")
            );
            add(plate, group);
            bored.push_back(plate);
            for (int k = 0; k < 2; k++)
                bored.push_back(get_element_by_name<NodeBlockElement>(fmt::format("pier_{}_{}_brick_{}_{}", place, side < 0.0 ? "left" : "right", course, k)));
        }

        // the rod, boring both plates and the top course of both piers
        const std::shared_ptr<JointPinElement> rod = std::make_shared<JointPinElement>(axis, 0.5 * guide.rod_diameter, 0.2);
        rod->name = fmt::format("tie_rod_{}", place);
        for (const std::shared_ptr<Element>& member : bored)
            rod->targets.push_back(member->guid());
        add(rod, group);
        for (const std::shared_ptr<Element>& member : bored)
            add_interaction(rod, member, std::make_shared<InteractionFeatureSolid>(std::vector<Line>{axis}, 0.5 * guide.rod_diameter));
    }
}

} // namespace wood_tiling
