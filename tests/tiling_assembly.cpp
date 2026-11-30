#include "tests/template_checks.h"
#include "src/templates/tiling/sail_vault.h"
#include "src/templates/tiling/guastavino_vault.h"

/// No two solids of the session's groups share more than a cubic millimetre.
static void check_clear(const WoodSession& session, const std::vector<std::string>& groups) {

    std::vector<std::shared_ptr<NodeBlockElement>> blocks;
    for (const std::string& group : groups) {
        const std::vector<std::shared_ptr<NodeBlockElement>> under = session.get_elements_under<NodeBlockElement>(group);
        blocks.insert(blocks.end(), under.begin(), under.end());
    }
    check(!blocks.empty(), fmt::format("{}: no solids under {}", session.name, groups.front()));
    std::vector<Mesh> meshes;
    std::vector<AABB> boxes;
    for (const std::shared_ptr<NodeBlockElement>& block : blocks) {
        meshes.push_back(block->model_geometry_mesh());
        boxes.push_back(AABB::from_mesh(meshes.back()));
    }
    size_t pairs = 0;
    for (size_t a = 0; a < blocks.size(); a++) {
        for (size_t b = a + 1; b < blocks.size(); b++) {
            if (!boxes[a].intersects(boxes[b]))
                continue;
            pairs++;
            const Mesh common = solid_boolean(meshes[a], meshes[b], SolidOperation::intersect);
            const double volume = common.number_of_faces() ? compute_volume(common) : 0.0;
            check(volume < 1.0, fmt::format("{}: {} and {} share {:.0f} mm3", session.name, blocks[a]->name, blocks[b]->name, volume));
        }
    }
    std::cout << fmt::format("{}: {} solids, {} pairs close enough to check, none clash", session.name, blocks.size(), pairs) << std::endl;
}

/// The tiled vaults: their tiles counted, no two solids clash.
int main() {

    // The sail vault: lips along the four edge arches, rings offset from them up to the crown, no two tiles clash
    const wood_tiling::SailVault sail;
    const wood_tiling::SailMetrics& dome = sail.metrics();
    check(
        dome.rings > 5 && dome.lip_tiles > 20 && dome.tiles > 100 && std::abs(dome.crown - 0.2 * sail.guide.side) < 0.02 * sail.guide.side,
        fmt::format(
            "sail vault: radius {:.0f} mm, crown {:.0f} mm, {} rings, {} lip tiles, {} whole and {} cut tiles, {} left out",
            dome.radius,
            dome.crown,
            dome.rings,
            dome.lip_tiles,
            dome.tiles,
            dome.cut_tiles,
            dome.left_out
        )
    );
    std::vector<std::string> rings = {"lips"};
    for (size_t k = 1; k < dome.rings; k++)
        rings.push_back(fmt::format("ring_{}", k));
    check_clear(sail, rings);

    // The Guastavino barrel: whole, half and cut tiles in running bond, no two solids clash
    const wood_tiling::GuastavinoVault guastavino;
    const wood_tiling::GuastavinoMetrics& barrel = guastavino.metrics();
    check(
        barrel.tiles >= 15 && barrel.half_tiles >= 4 && barrel.bricks == 32,
        fmt::format(
            "guastavino vault: {} courses, {} tiles, {} half tiles, {} cut tiles, {} bricks",
            barrel.courses,
            barrel.tiles,
            barrel.half_tiles,
            barrel.cut_tiles,
            barrel.bricks
        )
    );
    check_clear(guastavino, {"piers", "skewbacks", "layer_0", "tie_rods"});

    std::cout << "tiling_assembly: passed" << std::endl;
    return 0;
}
