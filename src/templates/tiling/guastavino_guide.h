#pragma once
#include "wood_session.h"

using namespace laika_cpp;
using namespace wood_session;

namespace wood_tiling {

/// The inputs of a simple Guastavino vault: a shallow barrel of thin tiles in layers, its courses parallel to the springing,
/// on four brick piers held by two tie rods. x runs across the span, y along the barrel, z up from the ground; the vault is
/// centred on the origin. Every length is in mm.
struct GuastavinoGuide {
    double span = 900.0; // Between the two springing lines, the piers' inner faces.
    double rise = 300.0; // Of the intrados, from the springing to the crown.
    double depth = 860.0; // Along the barrel: a course of three tiles, or two and two halves.

    double tile_length = 280.0; // Along the barrel.
    double tile_width = 140.0; // Along the arch: a course is one tile wide.
    double tile_thickness = 15.0;
    double joint = 10.0; // Between two tiles of a layer.
    double bed = 10.0; // Of mortar between two layers.
    int layers = 1; // More break the joints of the one under them.
    double min_cut = 20.0; // A cut course narrower than this is left to the mortar.

    double brick_length = 240.0; // The piers' bricks.
    double brick_width = 115.0;
    double brick_height = 65.0;
    int pier_courses = 4; // Two bricks a course, turned every course.
    double skewback_height = 25.0; // Of the skewback's inner face, from its bed to the springing.

    double rod_diameter = 12.0; // The tie rods, through the top course of the piers.
    double plate_size = 100.0; // The square anchor plates on the piers' outer faces.
    double plate_thickness = 10.0;
    double rod_end = 25.0; // How far a rod passes its plate, for the nut.
};

} // namespace wood_tiling
