#include "wood_session.h"
#include "src/templates/tiling/sail_vault.h"

using namespace laika_cpp;
using namespace wood_session;

/// A thin tile vault after IW Lab: two-layer lips on the four edge arches' extrusions, then a two-layer web in rings.
int main() {

    wood_tiling::SailVault vault;
    const wood_tiling::SailMetrics& metrics = vault.metrics();
    std::cout << fmt::format(
                     "{} rings, {} lip tiles, {} web tiles, {} cut to length; widest end left to the joints {:.1f} mm",
                     metrics.rings,
                     metrics.lip_tiles,
                     metrics.web_tiles,
                     metrics.cut_tiles,
                     metrics.widest_gap
                 )
              << std::endl;
    vault.pb_dump(pb_path("live"));

    return 0;
}

/*
|||||||| DESCRIPTION ||||||||
A thin tile vault after IW Lab (Al Asali, Vaults from Buildings, 2021): a room of 4200 x 3300 mm roofed by a cross vault blended with a sail vault, its sections catenaries, standing on its four corners; the four edge arches rise 420 mm, a tenth of the long side, the centre 630 mm, 0.15 of it. The lips go first: every edge arch is extruded outward, level and square to its side, two courses wide, and tiles 280 x 140 x 15 are laid along the arch on that extrusion in two layers. The web follows on the vault from the edge arches in, in two layers, in rings of courses offset from the perimeter, each ring on the one before it: the first layer's tiles along its rings, a tile wide, the second's turned square to them in rings a tile long wide, so its joints cross the first's; until the long sides meet and one course along the middle closes the vault. At the diagonals the courses of two sides interlock, one running through the corner and the other stopping a joint short of it, the sides changing every ring and every layer as a brick corner is bonded. Every course is laid from its middle in running bond with the ring before it, whole tiles out to each end, and each end closed by a tile cut to length, so the corners are filled.

|||||||| DIRECTORY ||||||||
cd wood_research/wood

|||||||| CMAKE CONFIGURE ||||||||
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

|||||||| CMAKE BUILD && RUN && CLOUDFLARE ||||||||
cmake --build build --target templates_tiling_1_sail_vault --parallel 6 && ./build/templates_tiling_1_sail_vault && ../bash/publish-scene.sh --target templates_tiling_1_sail_vault

|||||||| VIEW ||||||||
https://petrasvestartas.github.io/laika/
*/
