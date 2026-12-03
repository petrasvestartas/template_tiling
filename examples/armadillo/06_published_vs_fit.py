"""Step 6 of the Armadillo vault: the published diagrams against best fits of growing freedom, side by side.

Step 3 fits the force densities q into the stones with a pull of every q to the published one (Fig. 5) times a single
scale. How strong that pull is decides how far the forces leave the published force diagram, and how well the network
fits the stones. Step 6 runs step 3 four times, from left to right:

1. the published force densities times the best single scale: no fit at all;
2. a strong pull (REG 0.3): the forces stay within about 15 % of the published ones;
3. step 3 as it is (REG 0.1);
4. a weak pull (REG 0.01): the forces go where the stones want them.

Every column shows the stones with the thrust network above and its force diagram below, all force diagrams at one
scale in kN. Form and force edges are grey where the force is the published one, red where the fit made it larger,
blue where smaller, up to twice or half. None of these four is a single stiffer group of edges: the arches, the fans
at the supports and the interior all keep a factor near 1 on average, the changes are local, mostly next to the
openings and the supports. Each run prints its fit, its plan move, its change of force and its reactions.

    pip install compas compas_dem compas_tna compas_viewer scipy
    python 06_published_vs_fit.py
"""
import os
import runpy

import numpy as np
from compas.colors import Color

HERE = os.path.dirname(os.path.abspath(__file__))
SOLUTIONS = [{"ITERATIONS": 0}, {"REG": 0.3}, {"REG": 0.1}, {"REG": 0.01}]

SHOW = globals().get("SHOW", True)

runs = []
for number, settings in enumerate(SOLUTIONS, 1):
    print(f"6.{number} {settings}")
    runs.append(runpy.run_path(os.path.join(HERE, "03_best_fit_tna.py"), init_globals={"SHOW": False, **settings}))

if SHOW:
    from compas.geometry import Line
    from compas.geometry import Scale
    from compas.geometry import Translation
    from compas_viewer import Viewer

    def ramp(value):
        """log2 of the ratio, -1 (halved, blue) to +1 (doubled, red), grey near 1."""
        i = 0.5 + 0.5 * np.clip(np.log2(value), -1, 1)
        return Color.from_i(i) if abs(i - 0.5) > 0.05 else Color.grey()

    box = runs[0]["form"].aabb()
    size = 0.9 * box.xsize / max(run["force"].aabb().xsize for run in runs)     # one kN scale for all force diagrams
    step = box.xsize + 2.0
    viewer = Viewer()
    for column, run in enumerate(runs):
        form, force, edges = run["form"], run["force"], run["edges"]
        colors = [ramp(value) for value in run["q"] / np.exp(run["u0"])]
        shift = Translation.from_vector([column * step, 0.0, 0.0])
        group = viewer.scene.add_group(name=f"6.{column + 1} stones")
        for stone in run["stones"]:
            group.add(stone.transformed(shift), facecolor=Color.grey().lightened(50), linecolor=Color.grey(), opacity=0.4)
        network = viewer.scene.add_group(name=f"6.{column + 1} thrust network")
        for (u, v), color in zip(edges, colors):
            network.add(Line(*form.edge_coordinates((u, v))).transformed(shift), linecolor=color, linewidth=2)
        force_box = force.aabb()
        place = Translation.from_vector([box.xmin + column * step - size * force_box.xmin, box.ymin - 1.5 - size * force_box.ymax, 0.0])
        dual = force.transformed(place * Scale.from_factors([size, size, size]))
        diagram = viewer.scene.add_group(name=f"6.{column + 1} force diagram")
        for (a, b), color in zip(dual.ordered_edges(form), colors):
            diagram.add(Line(*dual.edge_coordinates((a, b))), linecolor=color)
    width = 3 * step + box.xsize
    middle = [box.xmin + width / 2, box.ymin, 0.5]
    viewer.renderer.camera.target = middle
    viewer.renderer.camera.position = [middle[0], middle[1] - 0.75 * width, 0.6 * width]
    viewer.show()
