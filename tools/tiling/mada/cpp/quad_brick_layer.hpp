#pragma once

#include "tiler_gjk.hpp"

#include <Eigen/Dense>
#include <string>
#include <vector>

namespace mada {

/// The sizes and limits of the tiles laid on a quad mesh paired into bricks (quad_bricks.py's module constants).
struct QuadBrickSizes {
    double tile_l = 0.140;          // the tile
    double tile_w = 0.065;
    double tile_t = 0.020;
    double half_l = 0.067;          // a half bat: half a tile less half a 6 mm head joint
    double cell = 0.073;            // half a brick cell: (140 + 6) / 2
    double rock = 0.012;            // a brick whose flat tile leaves the surface by more is laid as two halves
    double fit_cut = 0.04;          // a tile at a singular point standing out of its cell by more is cut to it
    double closer_width = 0.030;    // the narrowest closer cut; it is also at least a ninth of a tile
    double edge_width = 0.015;      // at the outline, where small pieces are kept: half that, a thirtieth
    double lie_tilt = 10.0;         // a tile turned more (degrees) or lifted more (m) to rest is left out
    double lie_lift = 0.012;
};

/// One family of cells: its kind ("brick": two quads, six vertices, the shared edge first; "half": a quad; "closer":
/// a triangle or a pentagon), a row of vertex indices per cell and the template the cell is matched to.
struct QuadBrickCells {
    std::string kind;       // "brick", "half" or "closer"
    Eigen::MatrixXi cells;  // (m, k) the vertex indices of every cell, rows of X
    Eigen::MatrixXd tmpl;   // (k, 2) the cell's ideal shape in the plane, joints included (m)
};

/// Flat tiles laid on the cells of a quad mesh paired into bricks, on the layer surface `surf` above the tiles of
/// the layer below: one tile per cell touching the region, a brick that would rock on its bed or that bends round a
/// singular vertex laid as two halves, the tiles at a singular point fitted to their cells and held, the others
/// settled into even joints of `gap` with the tiles beside them turned parallel (those whose middle is in `held`
/// kept where they are), closers cut to their cell less every neighbour and a joint, every tile cut exactly at the
/// outline, rested on its bed, seated 5.5 mm above the layer below, left out where it cannot lie, cut back in 3D where
/// still tight, the pockets left closed piece by piece (each piece at most a tile, a half where a whole one would not
/// lie flat, down to a 2 cm slip inside, none lying over a tile), and loose closers left out.
class QuadBrickLayer {
public:
    QuadBrickLayer(const Eigen::MatrixXd& X, const std::vector<QuadBrickCells>& groups,
                   const std::vector<PolyWithHoles2D>& region, const SmoothOffsetGridCpp& surf,
                   const std::vector<TileCpp>& lower, double gap = 0.005, int iters = 400,
                   const std::vector<PolyWithHoles2D>& held = {}, const QuadBrickSizes& sizes = QuadBrickSizes());

    /// The tiles laid, in the order they were made.
    const std::vector<TileCpp>& tiles() const { return _tiles; }

    /// The kind of every tile: "brick", "half", "fitted" (cut to its cell at a singular point) or "closer".
    const std::vector<std::string>& kinds() const { return _kinds; }

    // the steps' inputs, kept as they were given
    const Eigen::MatrixXd X;                    // (n, 3) the vertices of the cells, on the layer surface
    const std::vector<QuadBrickCells> groups;   // the cells, one family per kind
    const std::vector<PolyWithHoles2D> region;  // the plan region tiled: every tile is cut exactly at its outline
    const SmoothOffsetGridCpp surf;             // the layer surface the tiles lie on
    const std::vector<TileCpp> lower;           // the tiles of the layer below, seated on
    const double gap;                           // the joint the tiles are settled into (m)
    const int iters;                            // the settling iterations
    const std::vector<PolyWithHoles2D> held;    // a plan region whose tiles are kept where they are laid
    const QuadBrickSizes sizes;                 // the tile and its limits

private:
    /// A tile's frame and outline in it (u along ex, v along ey), as laid on its cell before it is made.
    struct Laid {
        std::string kind;
        Eigen::Vector3d c, ex, ez;
        std::vector<Eigen::Vector2d> shape;     // empty: no piece
        bool edge = false;                      // not wholly inside the region (cut at the outline)
        bool fixed = false;                     // held where it is (in `held`, or fitted at a singular point)
    };

    /// What a tile is cut from, to be cut again where it is moved: plan polygons and a blank (length, width, smallest
    /// piece kept), or an outline in the tile's own frame cut square to its face.
    struct Blank {
        bool outline = false;
        std::vector<PolyWithHoles2D> plan;
        double length = 0.0, width = 0.0, min_frac = 0.0;
        std::vector<Eigen::Vector2d> ring;
    };

    std::vector<bool> compute_singular() const;
    std::vector<QuadBrickCells> compute_split(const std::vector<bool>& singular) const;
    std::vector<Laid> compute_laid(const std::vector<QuadBrickCells>& cells, const std::vector<bool>& singular) const;
    void compute_settled(std::vector<Laid>& laid) const;
    void compute_closers(std::vector<Laid>& laid) const;
    void compute_made(const std::vector<Laid>& laid, std::vector<TileCpp>& tiles, std::vector<std::string>& kinds,
                      std::vector<Blank>& blanks) const;
    void compute_bedded(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds, std::vector<Blank>& blanks) const;
    void compute_bevelled(std::vector<TileCpp>& tiles) const;
    void compute_fitted(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds) const;
    void compute_unclashed(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds) const;
    void compute_pockets(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds) const;
    void compute_loose(std::vector<TileCpp>& tiles, std::vector<std::string>& kinds) const;

    std::vector<TileCpp> remake(const Blank& blank, const Eigen::Vector3d& c, const Eigen::Vector3d& ex,
                                const Eigen::Vector3d& ey, const Eigen::Vector3d& ez) const;
    TileCpp rest_on_bed(const TileCpp& tile, const Blank& blank) const;
    bool seat(TileCpp& tile, const Blank& blank) const;
    double lower_distance(const TileCpp& tile) const;

    std::vector<TileCpp> _tiles;
    std::vector<std::string> _kinds;
};

}  // namespace mada
