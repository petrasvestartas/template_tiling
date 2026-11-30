#include "wood_session.h"
#include "src/templates/tiling/sail_vault.h"

using namespace laika_cpp;
using namespace wood_session;

/// A sail vault of thin tiles: lips along the four edge arches, then rings offset from the perimeter up to the crown.
int main() {

    wood_tiling::SailVault vault;
    const wood_tiling::SailMetrics& metrics = vault.metrics();
    std::cout << fmt::format(
                     "radius {:.0f} mm, crown {:.0f} mm; {} rings, {} lip tiles; {} whole and {} cut tiles, {} pieces left out",
                     metrics.radius,
                     metrics.crown,
                     metrics.rings,
                     metrics.lip_tiles,
                     metrics.tiles,
                     metrics.cut_tiles,
                     metrics.left_out
                 )
              << std::endl;
    vault.pb_dump(pb_path("live"));

    return 0;
}

/*
|||||||| DESCRIPTION ||||||||
A sail vault of thin tiles after the vaults of IW Lab (Al Asali, Vaults from Buildings, 2021): a square room of 2400 mm roofed by part of a dome, the sphere through four edge arches with a rise of a tenth of the side, standing on its four corners, its crown a fifth of the side over them. The edge arches are laid first, the lips: a band of tiles 280 x 140 x 15 along each arch. The vault is filled from them inward in rings, every course offset from the perimeter by a tile and a 10 mm joint, laid along the four sides and mitred at the diagonals, in running bond from ring to ring, up to the crown. Every tile is flat, tangent to the dome at its middle, and cut to its ring, its side and the ground.

|||||||| DIRECTORY ||||||||
cd wood_research/wood

|||||||| CMAKE CONFIGURE ||||||||
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

|||||||| CMAKE BUILD && RUN && CLOUDFLARE ||||||||
cmake --build build --target templates_tiling_1_sail_vault --parallel 6 && ./build/templates_tiling_1_sail_vault && ../bash/publish-scene.sh --target templates_tiling_1_sail_vault

|||||||| VIEW ||||||||
https://petrasvestartas.github.io/laika/
*/
