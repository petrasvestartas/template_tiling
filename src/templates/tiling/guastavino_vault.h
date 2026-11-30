#pragma once
#include "src/templates/tiling/guastavino_guide.h"

using namespace laika_cpp;
using namespace wood_session;

namespace wood_tiling {

/// One course of a layer: a row of tiles along the barrel between two arc lengths of the layer, measured from its left
/// springing, and whether its running bond starts with a half tile.
struct Course {
    double from = 0.0;
    double to = 0.0;
    bool shifted = false;
};

/// How a Guastavino vault came out: its tiles by kind, the pieces of the piers, and the thinnest bed between two layers.
struct GuastavinoMetrics {
    size_t tiles = 0; // Whole tiles.
    size_t half_tiles = 0; // At the ends of a shifted course.
    size_t cut_tiles = 0; // Cut along the arch: the key at the crown, or at the springings of a layer laid from the crown.
    size_t courses = 0; // Over all layers.
    size_t bricks = 0; // Of the piers, without the skewbacks.
    double radius = 0.0; // mm, of the intrados.
    double springing_degrees = 0.0; // The intrados' slope at the springing.
    double thinnest_bed = 0.0; // mm, between the highest corner of a tile and the lowest of the layer over it; 0 for one layer.
};

/// A simple Guastavino vault: a shallow barrel of thin tiles laid flat in layers, each course one tile wide and parallel to
/// the springing, the joints staggered along the barrel and broken between layers;
/// it springs from a cut brick skewback on each of four brick piers, and two tie rods through the piers take its thrust.
class GuastavinoVault : public WoodSession {
public:
    const GuastavinoGuide guide; // The sizes of the vault, its tiles, piers and rods.

    /// The vault of guide as the session named name.
    explicit GuastavinoVault(const GuastavinoGuide& guide = GuastavinoGuide(), const std::string& name = "guastavino_vault");

    /// Not copied, as a session is not.
    GuastavinoVault(const GuastavinoVault&) = delete;

    /// Not assigned, as it is not copied.
    GuastavinoVault& operator=(const GuastavinoVault&) = delete;

    /// The tiles' counts and the beds between layers.
    const GuastavinoMetrics& metrics() const;

private:
    const double radius; // Of the intrados.
    const double half_angle; // From the crown to the springing, about the barrel's axis.
    const Point centre; // Of the intrados, at y 0.
    const double springing_z; // The height of the springing lines.
    GuastavinoMetrics _metrics;

    /// The radius of the intrados through both springings and the crown.
    static double compute_radius(const GuastavinoGuide& guide);

    /// The height of the springing: the piers, their top bed and the skewback's inner face.
    static double compute_springing_z(const GuastavinoGuide& guide);

    /// The point of the barrel at angle from the crown (negative to the left), distance from its axis, and y along it.
    Point on_barrel(double angle, double distance, double y) const;

    /// Adds the intrados as a mesh, in the group intrados.
    void add_intrados();

    /// Adds every pier's bricks, course by course, in the group piers.
    void add_piers();

    /// Adds a brick cut to the springing on every pier, its face toward the vault square to the arch, in the group skewbacks.
    void add_skewbacks();

    /// Every layer's courses, one tile wide and parallel to the springing: every other layer from both springings toward a key
    /// at the crown, the ones between from a course on the crown toward cut courses at the springings.
    std::vector<std::vector<Course>> compute_courses();

    /// Adds every course's tiles, flat on the layer, each tangent to it at its middle, in the groups layer_k.
    void add_tiles(const std::vector<std::vector<Course>>& courses);

    /// Adds the two tie rods with their anchor plates, each rod boring the top course of its two piers and both plates.
    void add_tie_rods();
};

} // namespace wood_tiling
