#pragma once
#include "src/templates/tiling/sail_guide.h"

using namespace laika_cpp;
using namespace wood_session;

namespace wood_tiling {

/// One ring of courses, a tile wide, offset from the perimeter: on the long sides (north and south) the band of y between
/// long_in and long_out, on the short sides (east and west) the band of x between short_in and short_out, all positive. The
/// last ring may close the vault with one course along x on y 0 alone.
struct Ring {
    double long_out = 0.0;
    double long_in = 0.0;
    double short_out = 0.0;
    double short_in = 0.0;
    bool closing = false; // One course along x on the vault's middle line, no courses on the short sides.
};

/// How a tile vault came out: its rings, its tiles by kind, and the widest joint a course is laid with.
struct SailMetrics {
    size_t rings = 0; // The lips' courses and the web's rings.
    size_t lip_tiles = 0;
    size_t web_tiles = 0;
    size_t half_tiles = 0; // Halves at the ends of a course, broken, never cut.
    double widest_joint = 0.0; // mm, the widest joint a course is spread to so its tiles fill it whole.
};

/// A thin tile vault after IW Lab: a cross vault blended with a sail vault over a rectangular room, its sections catenaries,
/// standing on its four corners. The lips go first, thick bands of tiles along the four edge arches; the web follows in rings
/// of courses offset from the perimeter, each ring on the one before it. Every tile is whole: at the diagonals the courses of
/// two sides interlock, one side's course running through the corner and the other's stopping a joint short of it, the sides
/// changing every ring and every layer, as a brick corner is bonded; a course is laid from its middle and ends in a whole tile or a half
/// Each ring and each layer breaks the joints of the one before it along the courses.
class SailVault : public WoodSession {
public:
    const SailGuide guide; // The room, the arches, the tile and the layers.

    /// The vault of guide as the session named name.
    explicit SailVault(const SailGuide& guide = SailGuide(), const std::string& name = "sail_vault");

    /// Not copied, as a session is not.
    SailVault(const SailVault&) = delete;

    /// Not assigned, as it is not copied.
    SailVault& operator=(const SailVault&) = delete;

    /// The tiles' counts and joints.
    const SailMetrics& metrics() const;

    /// The vault's height over (x, y).
    double height(double x, double y) const;

    /// The vault's unit normal at (x, y), up.
    Vector normal(double x, double y) const;

private:
    SailMetrics _metrics;

    /// The catenary of the half span: 1 at u 0, 0 at u -1 and 1.
    double catenary(double u) const;

    /// Its slope in u.
    double catenary_slope(double u) const;

    /// Adds the vault as a mesh, in the group surface.
    void add_surface();

    /// Every ring, from the perimeter in: its bands measured along the vault's middle sections, a tile and a joint apart, until
    /// the long sides meet, where a last course along the middle closes the vault when there is room for it.
    std::vector<Ring> compute_rings();

    /// Adds every ring's courses, layer by layer: the first lip_courses rings are the lips, in their side's lip layers, the
    /// others the web; every course of whole tiles, interlocking at the diagonals; in the groups lips and web_<layer>.
    void add_tiles(const std::vector<Ring>& rings);

    /// Adds one course along the line from `from` to `to` on the vault, lifted by lift along the normal: laid from its middle
    /// out, a tile on the middle when centred, else a joint, each end closed with a whole tile or a half and the rest spread over
    /// that half's joints.
    void add_course(const Point& from, const Point& to, double lift, bool centred, const std::string& name, const std::shared_ptr<TreeNode>& group, bool lip);

    /// Adds one tile of a course: length long, its middle centre along the course's line on the vault (line, its points; arc,
    /// their arc lengths), flat on the vault there and lifted by lift along the normal.
    void add_course_tile(const std::vector<Point>& line, const std::vector<double>& arc, double centre, double length, double lift, const std::string& name, const std::shared_ptr<TreeNode>& group, bool lip);
};

} // namespace wood_tiling
