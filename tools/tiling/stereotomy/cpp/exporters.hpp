#pragma once

#include "stereotomy_types.hpp"

#include <string>
#include <vector>

namespace stereotomy {

/// PoliBrick Table 5 (LA): Export node coordinates, element typologies (Hexa8/Wedge6/PolyN),
/// and R-tree detected contact interfaces for computerized Limit Analysis.
std::string export_limit_analysis_txt(
    const std::vector<BrickSolid>& bricks,
    const std::string& path,
    double interface_tol = 0.020
);

/// PoliBrick Table 5 (FEM): Export watertight triangulated Wavefront OBJ mesh.
std::string export_fem_obj(
    const std::vector<BrickSolid>& bricks,
    const std::string& path
);

/// PoliBrick Table 5 (DEM): Export 3DEC-ready brick vertex blocks with metadata.
std::string export_dem_txt(
    const std::vector<BrickSolid>& bricks,
    const std::string& path
);

} // namespace stereotomy
