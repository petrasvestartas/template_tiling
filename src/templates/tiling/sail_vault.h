#pragma once
#include "src/templates/tiling/sail_guide.h"

using namespace laika_cpp;
using namespace wood_session;

namespace wood_tiling {

/// How a sail vault came out: the dome, its rings, its tiles whole and cut, and the pieces left out.
struct SailMetrics {
    double radius = 0.0; // mm, of the dome.
    double crown = 0.0; // mm, the crown's height over the corners.
    size_t rings = 0; // Courses offset from the perimeter, the lips the first.
    size_t lip_tiles = 0; // Tiles of the four edge arches.
    size_t tiles = 0; // Whole tiles, lips and rings.
    size_t cut_tiles = 0; // Cut at a diagonal, an edge, the ground or the crown: less than 99 % of a tile left.
    size_t left_out = 0; // Pieces too small to lay.
};

/// A sail vault of thin tiles in one layer: the dome through the four edge arches of a square room, standing on its corners.
/// The lips go first, a band of tiles along every edge arch; the rings follow, every course offset from the perimeter by a tile
/// and a joint, laid along the four sides and mitred at the diagonals, in running bond from ring to ring, up to the crown. Every
/// tile is flat, tangent to the dome at its middle, and cut to its ring, its side, the vault's edges and the ground.
class SailVault : public WoodSession {
public:
    const SailGuide guide; // The square, the edge arches and the tile.

    /// The vault of guide as the session named name.
    explicit SailVault(const SailGuide& guide = SailGuide(), const std::string& name = "sail_vault");

    /// Not copied, as a session is not.
    SailVault(const SailVault&) = delete;

    /// Not assigned, as it is not copied.
    SailVault& operator=(const SailVault&) = delete;

    /// The tiles' counts and the dome's sizes.
    const SailMetrics& metrics() const;

private:
    const double radius; // Of the dome.
    const Point centre; // Of the dome, under the crown.
    SailMetrics _metrics;

    /// The radius of the sphere through the edge arches: each the circle of the side with the edge rise at its middle.
    static double compute_radius(const SailGuide& guide);

    /// The height of the dome's centre: the centre of every edge arch, under the corners.
    static double compute_centre_z(const SailGuide& guide);

    /// Adds the dome over the square as a mesh, in the group surface.
    void add_surface();

    /// Every ring's outer edge on the north side, y of the plane that bounds it, measured from the edge arch along the dome:
    /// the edge, then a tile and a joint further in per ring, the last one reaching the crown.
    std::vector<double> compute_rings();

    /// Adds every ring's tiles on its four sides, the first in the group lips, the others in ring_<k>.
    void add_tiles(const std::vector<double>& rings);
};

} // namespace wood_tiling
