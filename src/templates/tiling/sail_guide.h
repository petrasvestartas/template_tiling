#pragma once
#include "wood_session.h"

using namespace laika_cpp;
using namespace wood_session;

namespace wood_tiling {

/// The inputs of a tiled sail vault after the thin tile vaults of IW Lab (Al Asali, Vaults from Buildings, 2021): a square
/// room roofed by part of a dome, the sphere through the four edge arches on the room's sides, standing on its four corners.
/// The edge arches are laid first, a band of tiles along each, the lips; the vault is then filled from them inward in courses
/// offset from the perimeter, one ring after the other up to the crown. x and y run along the sides, z up from the corners; the
/// vault is centred on the origin. Every length is in mm.
struct SailGuide {
    double side = 2400.0; // Of the square plan.
    double edge_rise = 240.0; // Of the edge arches over the sides, a tenth of the side.

    double tile_length = 280.0; // Along a course.
    double tile_width = 140.0; // A course is one tile wide.
    double tile_thickness = 15.0;
    double joint = 10.0; // Between two tiles, along a course and between courses.
    double min_piece = 20.0; // A cut piece with less area than a strip this wide across a tile is left out.
};

} // namespace wood_tiling
