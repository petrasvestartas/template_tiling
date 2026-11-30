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

    // The tile vault after IW Lab: two-layer lips on the edge arches' extrusions, a two-layer web closed by cut tiles, no clash
    const wood_tiling::SailVault sail;
    const wood_tiling::SailMetrics& vault = sail.metrics();
    check(
        vault.rings > 8 && vault.lip_tiles > 100 && vault.web_tiles > 300 && vault.widest_gap < sail.guide.tile_width + 2.0 * sail.guide.joint,
        fmt::format(
            "tile vault: {} rings, {} lip and {} web tiles, {} cut to length, widest end left to the joints {:.1f} mm",
            vault.rings,
            vault.lip_tiles,
            vault.web_tiles,
            vault.cut_tiles,
            vault.widest_gap
        )
    );
    check_clear(sail, {"lips", "web_0", "web_1"});

    // The Guastavino barrel: whole, half and cut tiles in running bond, no two solids clash
    const wood_tiling::GuastavinoVault guastavino;
    const wood_tiling::GuastavinoMetrics& barrel = guastavino.metrics();
    check(
        barrel.tiles >= 15 && barrel.half_tiles >= 4,
        fmt::format(
            "guastavino vault: {} courses, {} tiles, {} half tiles, {} cut tiles",
            barrel.courses,
            barrel.tiles,
            barrel.half_tiles,
            barrel.cut_tiles
        )
    );
    check_clear(guastavino, {"layer_0", "layer_1"});

    std::cout << "tiling_assembly: passed" << std::endl;
    return 0;
}
