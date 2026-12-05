"""Step 6 of the Striatus bridge: ramps, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z: TNA keeps those supports where they are and finds the compression-only network between
them for a given crown height. The feet rise gradually around each graph, every one higher than the last, up to
5.4 m over arms about 6 m long, and the deck is one smooth surface winding up between them, cut into the blocks of
step 5 with straight joints; every balustrade ends in a steel shoe on its level, and the terraces take the thrust
of the lifted feet.

- Y spiral: three arms at 0, 2.7 and 5.4 m.
- X spiral: four arms at 0, 1.8, 3.6 and 5.4 m.
- star spiral: six arms rising by 1.08 m each, from 0 to 5.4 m.
- H rising: four feet at 0, 1.8, 3.6 and 5.4 m, around the H.
- ring 3 spiral: three legs at 0, 2.7 and 5.4 m around an opening.
- ring 4 spiral: four legs at 0, 1.8, 3.6 and 5.4 m around an opening.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 06_skeleton_ramps.py
"""
import math
import os

from compas.datastructures import Mesh  # noqa: F401 (used by the functions of step 5)
from compas.geometry import Line

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_RAMPS = globals().get("SHOW", True)
SHOW = False
source = open(os.path.join(HERE, "04_skeleton_topologies.py")).read()
exec(source[: source.index("results = ")])  # the functions of step 4: split, ring, thrust_network
source = open(os.path.join(HERE, "05_skeleton_bridges.py")).read()
exec(source[source.index("DEPTH = ") : source.index("bridges = ")])  # the functions of step 5: materialise, show


def leg(angle, length, height, start=(0, 0)):
    """A line in plan from `start` out at `angle`, its leaf at `height`."""
    end = [start[0] + length * math.cos(math.radians(angle)), start[1] + length * math.sin(math.radians(angle)), height]
    return Line([start[0], start[1], 0], end)


# 1. the ramp graphs: (lines with the height of every foot as the z of its leaf, height of the crown), in metres
corners = [polar(3.5, a) for a in (90, 210, 330)]
square = [[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]]
ramps = {  # every foot higher than the last, up to 5.4 m, over arms about 6 m long
    "Y spiral": ([leg(90 + 120 * k, 6, 2.7 * k) for k in range(3)], 6.2),
    "X spiral": ([leg(45 + 90 * k, 6, 1.8 * k) for k in range(4)], 6.2),
    "star spiral": ([leg(60 * k, 6, 1.08 * k) for k in range(6)], 6.2),
    "H rising": ([Line([-3, 0, 0], [3, 0, 0])] + [Line([3 * s, 0, 0], [6 * s, 4 * t, h]) for (s, t), h in zip(((-1, -1), (-1, 1), (1, 1), (1, -1)), (0, 1.8, 3.6, 5.4))], 6.2),
    "ring 3 spiral": (ring(corners, 2.2)[:3] + [Line(p, [2.2 * p[0], 2.2 * p[1], 2.7 * k]) for k, p in enumerate(corners)], 6.2),
    "ring 4 spiral": (ring(square, 2)[:4] + [Line(p, [2 * p[0], 2 * p[1], 1.8 * k]) for k, p in enumerate(square)], 6.2),
}

# 2. thrust networks with the feet at their heights, then the blocks of step 5
results = {name: thrust_network(lines, zmax) for name, (lines, zmax) in ramps.items()}
built = {name: materialise(skeleton, form, ramps[name][0]) for name, (skeleton, form, force, scale) in results.items()}
for parts in built.values():
    parts["ties"] = []  # the terraces take the thrust of the lifted feet, so no ties on the ground
for name, (skeleton, form, force, scale) in results.items():
    edges = list(form.edges_where(_is_edge=True))
    parts = built[name]
    print(f"6. {name}: largest angle {max(form.edges_attribute('_a', keys=edges)):.2f} deg, {len(parts['deck'])} deck blocks, {len(parts['balustrades'])} balustrade blocks")

# viewer: the six ramps on a grid, as the bridges of step 5
if SHOW_RAMPS:
    show(built, view=([22, -11, 1], [22, -72, 34]))  # low, to see the rise of the ramps
