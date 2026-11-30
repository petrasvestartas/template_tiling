#include "wood_session.h"
#include "src/templates/tiling/guastavino_vault.h"

using namespace laika_cpp;
using namespace wood_session;

/// A simple Guastavino vault: a shallow barrel of thin tiles springing from the ground, tiles alone.
int main() {

    wood_tiling::GuastavinoVault vault;
    const wood_tiling::GuastavinoMetrics& metrics = vault.metrics();
    std::cout << fmt::format(
                     "radius {:.1f} mm, springing at {:.1f} degrees; {} courses, {} tiles, {} half tiles, {} cut tiles",
                     metrics.radius,
                     metrics.springing_degrees,
                     metrics.courses,
                     metrics.tiles,
                     metrics.half_tiles,
                     metrics.cut_tiles
                 )
              << std::endl;
    vault.pb_dump(pb_path("live"));

    return 0;
}

/*
|||||||| DESCRIPTION ||||||||
A simple Guastavino vault, the way a tile barrel is built without centering: a shallow circular barrel, 900 mm between the springings with a 300 mm rise, 860 mm deep, of thin tiles 280 x 140 x 15 laid flat in two layers with 10 mm joints and a 10 mm bed, springing from the ground, tiles alone. Each course is one tile wide and parallel to the springing, laid from both springings at once toward the crown and closed there by a key cut to what is left; along the barrel every course alternates its bond with the next, three whole tiles beside two whole and two halves. The second layer is laid the other way, from a course on the crown to cut courses at the springings, so its joints fall between the first layer's.

|||||||| DIRECTORY ||||||||
cd wood_research/wood

|||||||| CMAKE CONFIGURE ||||||||
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

|||||||| CMAKE BUILD && RUN && CLOUDFLARE ||||||||
cmake --build build --target templates_tiling_2_guastavino_vault --parallel 6 && ./build/templates_tiling_2_guastavino_vault && ../bash/publish-scene.sh --target templates_tiling_2_guastavino_vault

|||||||| VIEW ||||||||
https://petrasvestartas.github.io/laika/
*/
