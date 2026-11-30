#include "wood_session.h"
#include "src/templates/tiling/guastavino_vault.h"

using namespace laika_cpp;
using namespace wood_session;

/// A simple Guastavino vault: a shallow barrel of two layers of thin tiles on four brick piers, held by two tie rods.
int main() {

    wood_tiling::GuastavinoVault vault;
    const wood_tiling::GuastavinoMetrics& metrics = vault.metrics();
    std::cout << fmt::format(
                     "radius {:.1f} mm, springing at {:.1f} degrees; {} courses, {} tiles, {} half tiles, {} cut tiles; {} bricks; thinnest bed {:.1f} mm",
                     metrics.radius,
                     metrics.springing_degrees,
                     metrics.courses,
                     metrics.tiles,
                     metrics.half_tiles,
                     metrics.cut_tiles,
                     metrics.bricks,
                     metrics.thinnest_bed
                 )
              << std::endl;
    vault.pb_dump(pb_path("live"));

    return 0;
}

/*
|||||||| DESCRIPTION ||||||||
A simple Guastavino vault, the way a tile barrel is built on a bench: a shallow circular barrel, 900 mm between the springings with a 300 mm rise, 860 mm deep, of two layers of thin tiles 280 x 140 x 15 laid flat with 10 mm joints and a 10 mm bed between the layers. Each course is one tile wide and parallel to the springing. The first layer is laid from both springings at once toward the crown and closed there by a key cut to what is left; the second is laid from a whole course on the crown outward, its courses at the springings cut, so its joints fall between the first layer's. Along the barrel the courses are in running bond, a course of three whole tiles beside one of two whole and two halves. The vault springs from a brick on each of four piers cut so its face is square to the arch; the piers are of 240 x 115 x 65 bricks, two a course and turned every course, and two tie rods through their top course, with an anchor plate on each outer face, take the thrust.

|||||||| DIRECTORY ||||||||
cd wood_research/wood

|||||||| CMAKE CONFIGURE ||||||||
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release

|||||||| CMAKE BUILD && RUN && CLOUDFLARE ||||||||
cmake --build build --target templates_tiling_2_guastavino_vault --parallel 6 && ./build/templates_tiling_2_guastavino_vault && ../bash/publish-scene.sh --target templates_tiling_2_guastavino_vault

|||||||| VIEW ||||||||
https://petrasvestartas.github.io/laika/
*/
