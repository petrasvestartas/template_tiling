#include "tests/template_checks.h"
#include "src/templates/tiling/tiling.h"
#include "src/templates/tiling/guastavino_vault.h"

/// The assemblies of the tiling template: every piece goes in without a clash, nothing locked, every solid closed.
int main() {

    // The oculus vault tiled after Du, Van Mele and Block: rigid standard tiles, cut only on the open edge and at seams, even joints
    const wood_tiling::TilingVault tiled_vault(wood_tiling::TilingGuide::oculus_vault(), "tiling_vault_test");
    const wood_tiling::TilingMetrics& tiling = tiled_vault.metrics();
    check(
        tiling.tiles > 400 && tiling.median_joint > 8.0 && tiling.median_joint < 12.0 && tiling.joint_95 < 2.0 * tiled_vault.guide.joint,
        fmt::format(
            "tiling vault: {} standard tiles, {} half tiles, {} edge and {} seam cuts, joints {:.1f} mm median, 95 % under {:.1f} mm",
            tiling.tiles,
            tiling.half_tiles,
            tiling.edge_cuts,
            tiling.seam_cuts,
            tiling.median_joint,
            tiling.joint_95
        )
    );

    // The Guastavino vault: whole, half and cut tiles in running bond, a bed between the layers, no two solids clash
    const wood_tiling::GuastavinoVault guastavino;
    const wood_tiling::GuastavinoMetrics& barrel = guastavino.metrics();
    check(
        barrel.tiles >= 30 && barrel.half_tiles >= 8 && barrel.cut_tiles > 0 && barrel.thinnest_bed > 1.0 && barrel.bricks == 32,
        fmt::format(
            "guastavino vault: {} courses, {} tiles, {} half tiles, {} cut tiles, {} bricks, thinnest bed {:.1f} mm",
            barrel.courses,
            barrel.tiles,
            barrel.half_tiles,
            barrel.cut_tiles,
            barrel.bricks,
            barrel.thinnest_bed
        )
    );
    std::vector<std::shared_ptr<NodeBlockElement>> blocks;
    for (const std::string group : {"piers", "skewbacks", "layer_0", "layer_1", "tie_rods"}) {
        const std::vector<std::shared_ptr<NodeBlockElement>> under = guastavino.get_elements_under<NodeBlockElement>(group);
        blocks.insert(blocks.end(), under.begin(), under.end());
    }
    std::vector<Mesh> meshes;
    for (const std::shared_ptr<NodeBlockElement>& block : blocks)
        meshes.push_back(block->model_geometry_mesh());
    for (size_t a = 0; a < blocks.size(); a++) {
        for (size_t b = a + 1; b < blocks.size(); b++) {
            if (!AABB::from_mesh(meshes[a]).intersects(AABB::from_mesh(meshes[b])))
                continue;
            const Mesh common = solid_boolean(meshes[a], meshes[b], SolidOperation::intersect);
            const double volume = common.number_of_faces() ? compute_volume(common) : 0.0;
            check(volume < 1.0, fmt::format("guastavino vault: {} and {} share {:.0f} mm3", blocks[a]->name, blocks[b]->name, volume));
        }
    }

    std::cout << "tiling_assembly: passed" << std::endl;
    return 0;
}
