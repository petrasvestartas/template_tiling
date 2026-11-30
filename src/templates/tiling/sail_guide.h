#pragma once
#include "wood_session.h"

using namespace laika_cpp;
using namespace wood_session;

namespace wood_tiling {

/// The inputs of a thin tile vault after IW Lab (Al Asali, Vaults from Buildings, 2021): a rectangular room roofed by a cross
/// vault blended with a sail vault, its sections catenaries, standing on its four corners. The edge arches are built first
/// as thick bands of tiles, the lips; the web follows in rings of courses offset from the perimeter, each ring resting on the
/// lips or on the ring before it, the courses of two sides interlocking at the diagonals so every tile is whole. x runs along
/// the long side, y along the short one, z up from the corners; the vault is centred on the origin. Every length is in mm.
struct SailGuide {
    double length = 4200.0; // The long side, along x.
    double width = 3300.0; // The short side, along y.
    double edge_rise = 420.0; // Of the four edge arches, a tenth of the long side.
    double crown = 630.0; // Of the vault's centre over the corners, 0.15 of the long side.
    double catenary = 1.0; // The catenary's shape a of cosh(a u) on the half span; near 0 a parabola.

    double tile_length = 280.0; // Along a course.
    double tile_width = 140.0; // A course is one tile wide.
    double tile_thickness = 15.0;
    double joint = 10.0; // Between two tiles of a course, and between two courses.
    double bed = 10.0; // Of mortar between two layers.

    int lip_courses = 2; // How wide the lips are, in courses: about a tenth of the short side.
    int long_lip_layers = 2; // Of the lips over the long sides.
    int short_lip_layers = 2; // Of the lips over the short sides.
    int web_layers = 2; // Of the web, each breaking the joints of the one under it.
};

} // namespace wood_tiling
