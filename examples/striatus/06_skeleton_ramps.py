"""Step 6 of the Striatus bridge: ramps, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z: TNA keeps those supports where they are and finds the compression-only network between
them for a given crown height. Here the ramps climb into a building of three floors at 3.5, 7 and 10.5 m: one foot
on the ground in front, every other foot on the face of the building at a floor, the crown just above the top floor.
The walkways are 3.5 m wide, and the deck is one smooth surface between the feet, the lower the foot the longer its
arm, cut into the blocks of step 5 with straight joints. Every floor is a flat slab, flush with the deck where the
ramp lands, and takes its thrust; the balustrades stop at the feet, with no steel shoes.

- Y: a trunk from the ground forking to the second and the top floor.
- X: four arms around one branch, to the ground and to each floor.
- H: two branches, one foot on the ground and one on each floor.
- branching stair: a trunk from the ground with a Y at every floor, an arm out to it, up to the top floor.
- branching tree: the trunk splits in two, each branch forking to a lower floor and to the top floor.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 06_skeleton_ramps.py
"""
import os

import numpy as np

from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame
from compas.geometry import Line

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_RAMPS = globals().get("SHOW", True)
SHOW = False
source = open(os.path.join(HERE, "04_skeleton_topologies.py")).read()
exec(source[: source.index("results = ")])  # the functions of step 4: split, ring, thrust_network
source = open(os.path.join(HERE, "05_skeleton_bridges.py")).read()
exec(source[source.index("DEPTH = ") : source.index("bridges = ")])  # the functions of step 5: materialise, show


def floors(lines, scale, depth=7.0, margin=4.0, thickness=0.3):
    """The floors of the building the ramp climbs into: one flat slab per floor, from the face of the building at
    y = FACE back by `depth`, as wide as the feet on all floors and `margin` more on either side, its top flush with the
    deck, in the coordinates of the bridge scaled by `scale`."""
    feet = [np.array(line.end) for line in lines if line.end[2] > 0]
    left, right = min(foot[0] for foot in feet) - margin, max(foot[0] for foot in feet) + margin
    slabs = []
    for height in sorted({foot[2] for foot in feet}):
        top = scale * height + 0.5 * DEPTH
        frame = Frame([scale * (left + right) / 2, scale * FACE + depth / 2, top - thickness / 2], [1, 0, 0], [0, 1, 0])
        slabs.append(Mesh.from_shape(Box(scale * (right - left), depth, thickness, frame=frame)))
    return slabs


# 1. the ramp graphs: (lines with the height of every foot as the z of its leaf, height of the crown), in metres
FLOORS = (3.5, 7.0, 10.5)  # three floors above the ground
FACE = 6.0  # the face of the building, at y = 6 m: every foot on a floor lands on it
WIDTH = 1.75  # a walkway 3.5 m wide for these longer ramps
LEG = 3.6  # and so wider feet before the ramp is scaled down
ramps = {  # one foot on the ground in front of the building, the others on its floors, the crown just above the top floor
    "Y": ([Line([0, -12, 0], [0, -2, 0]), Line([0, -2, 0], [-5, FACE, FLOORS[1]]), Line([0, -2, 0], [6, FACE, FLOORS[2]])], 11.3),
    "X": ([Line([0, -1, 0], p) for p in ([-4, -13, 0], [-10, FACE, FLOORS[0]], [-1, FACE, FLOORS[1]], [8, FACE, FLOORS[2]])], 11.3),
    "H": ([Line([-5, -1, 0], [5, -1, 0]), Line([-5, -1, 0], [-11, -12, 0]), Line([-5, -1, 0], [-11, FACE, FLOORS[0]]), Line([5, -1, 0], [1, FACE, FLOORS[1]]), Line([5, -1, 0], [11, FACE, FLOORS[2]])], 11.3),
    "branching stair": ([Line([-13, -10, 0], [-6, -2, 0]), Line([-6, -2, 0], [2, -1, 0]), Line([-6, -2, 0], [-10, FACE, FLOORS[0]]), Line([2, -1, 0], [-1, FACE, FLOORS[1]]), Line([2, -1, 0], [9, FACE, FLOORS[2]])], 11.3),
    "branching tree": ([Line([-2, -13, 0], [-2, -5, 0]), Line([-2, -5, 0], [-8, -1, 0]), Line([-2, -5, 0], [4, -1, 0]), Line([-8, -1, 0], [-12, FACE, FLOORS[0]]), Line([-8, -1, 0], [-5, FACE, FLOORS[2]]), Line([4, -1, 0], [1, FACE, FLOORS[1]]), Line([4, -1, 0], [9, FACE, FLOORS[2]])], 11.3),
}

# 2. thrust networks with the feet at their heights, then the blocks of step 5
results = {name: thrust_network(lines, zmax) for name, (lines, zmax) in ramps.items()}
built = {name: materialise(skeleton, form, ramps[name][0]) for name, (skeleton, form, force, scale) in results.items()}
for parts in built.values():
    parts["ties"] = []  # the terraces take the thrust of the lifted feet, so no ties on the ground
    parts["shoes"] = []  # and the balustrades stop at the feet, no steel shoes
for name, parts in built.items():
    lines = ramps[name][0]
    scale = np.linalg.norm(np.subtract(parts["spine"][0].end[:2], parts["spine"][0].start[:2])) / np.linalg.norm(np.subtract(lines[0].end[:2], lines[0].start[:2]))
    parts["floors"] = floors(lines, scale)
for name, (skeleton, form, force, scale) in results.items():
    edges = list(form.edges_where(_is_edge=True))
    parts = built[name]
    print(f"6. {name}: largest angle {max(form.edges_attribute('_a', keys=edges)):.2f} deg, {len(parts['deck'])} deck blocks, {len(parts['balustrades'])} balustrade blocks")

# viewer: the five ramps on a grid, each with its floors, as the bridges of step 5
if SHOW_RAMPS:
    show(built, spacing=40.0)
