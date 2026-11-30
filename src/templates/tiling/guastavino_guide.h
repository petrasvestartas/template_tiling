#pragma once
#include "wood_session.h"

using namespace laika_cpp;
using namespace wood_session;

namespace wood_tiling {

/// The inputs of a simple Guastavino vault: a shallow barrel of thin tiles in layers, its courses parallel to the springing,
/// springing from the ground. x runs across the span, y along the barrel, z up from the springing; the vault is centred on the
/// origin. Every length is in mm.
struct GuastavinoGuide {
    double span = 900.0; // Between the two springing lines.
    double rise = 300.0; // Of the intrados, from the springing to the crown.
    double depth = 860.0; // Along the barrel: a course of three tiles, or two and two halves.

    double tile_length = 280.0; // Along the barrel.
    double tile_width = 140.0; // Along the arch: a course is one tile wide.
    double tile_thickness = 15.0;
    double joint = 10.0; // Between two tiles of a layer.
    double bed = 10.0; // Of mortar between two layers.
    int layers = 1; // More break the joints of the one under them.
    double min_cut = 20.0; // A cut course narrower than this is left to the mortar.
};

} // namespace wood_tiling
