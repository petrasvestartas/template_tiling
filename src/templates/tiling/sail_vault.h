#pragma once
#include "src/templates/tiling/sail_guide.h"

using namespace laika_cpp;
using namespace wood_session;

namespace wood_tiling {

/// One ring of the web, a tile wide, offset from the perimeter: on the long sides (north and south) the band of y between
/// long_in and long_out, on the short sides (east and west) the band of x between short_in and short_out, all positive. The
/// last ring may close the vault with one course along x on y 0 alone.
struct Ring {
    double long_out = 0.0;
    double long_in = 0.0;
    double short_out = 0.0;
    double short_in = 0.0;
    bool closing = false; // One course along x on the vault's middle line, no courses on the short sides.
};

/// How a tile vault came out: its rings, its tiles, and how the courses close.
struct SailMetrics {
    size_t rings = 0; // The web's rings.
    size_t lip_tiles = 0;
    size_t web_tiles = 0;
    size_t cut_tiles = 0; // Tiles cut to length to close a course at its ends.
    double widest_gap = 0.0; // mm, what the joints could not take at the widest end of a course.
};

/// A thin tile vault after IW Lab: a cross vault blended with a sail vault over a rectangular room, its sections catenaries,
/// standing on its four corners. The lips go first: every edge arch extruded outward, level and square to its side, and tiles
/// laid along the arch on that extrusion, in layers. The web follows on the vault from the edge arches in, in rings of courses
/// offset from the perimeter, each ring on the one before it, the second layer's tiles turned square to the first's. At the
/// diagonals the courses of two sides
/// interlock, one side's course running through the corner and the other's stopping a joint short of it, the sides changing
/// every ring and every layer, as a brick corner is bonded; a course is laid from its middle, each ring and each layer
/// breaking the joints of the one before it, and each end closed by a tile cut to length.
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

    /// Adds the vault as a grey mesh, in the group surface.
    void add_surface();

    /// Adds the lips: every edge arch extruded outward by lip_courses courses, its tiles laid along the arch on the extrusion,
    /// in the side's lip layers, in the group lips.
    void add_lips();

    /// Every ring of a layer of the web, band wide, from a joint inside the edge arches in: its bands measured along the vault's
    /// middle sections, band and a joint apart, until the long sides meet, where a last course along the middle closes the vault
    /// when there is room for it.
    std::vector<Ring> compute_rings(double band);

    /// Adds the web layer by layer, in the groups web_<layer>: the first layer's tiles along its rings, the next one's turned
    /// square to them in rings a tile long wide, and so on in turn; every ring's courses interlocking at the diagonals.
    void add_web();

    /// The tiles of a course total long, whole long along it, laid from its middle, as (middle along the course, length): a whole tile on the middle
    /// when centred, else a joint, whole tiles out to each end, and each end closed by a tile cut to what is left when that is
    /// three quarters of a tile at least, else the rest spread over the half's joints, so no square piece is laid.
    std::vector<std::array<double, 2>> compute_course(double total, bool centred, double whole);

    /// Adds one tile length long and width wide: its middle at, along and up its frame (up the normal of the surface it is laid
    /// on), lifted by lift.
    void add_tile(const Point& at, const Vector& along, const Vector& up, double length, double width, double lift, const std::string& name, const std::shared_ptr<TreeNode>& group);
};

} // namespace wood_tiling
