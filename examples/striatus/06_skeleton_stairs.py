"""Step 6 of the Striatus bridge: stairs, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z: TNA keeps those supports where they are and finds the compression-only network between
them for a given crown height. The deck then climbs from one level to another, and the blocks of step 5 get level
treads on every row of faces that rises more than 4 cm, so the slope becomes steps. A lifted foot stands on a plinth
down to the ground, its landing.

- flight: a flight turning through a quarter circle, from the ground to a terrace 1.8 m up.
- Y landing: two arms on the ground, one arm to a terrace 1.8 m up.
- X spiral: four arms at 0, 0.6, 1.2 and 1.8 m.
- H split: two feet on the ground, two on a terrace 1.5 m up.
- ring 3 terraces: three legs at 0, 0.9 and 1.8 m around an opening.
- star spiral: six arms climbing by 0.4 m, from 0 to 2.0 m.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 06_skeleton_stairs.py
"""
import math
import os

from compas.datastructures import Mesh  # noqa: F401 (used by the functions of step 5)
from compas.geometry import Line

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_STAIRS = globals().get("SHOW", True)
SHOW = False
source = open(os.path.join(HERE, "04_skeleton_topologies.py")).read()
exec(source[: source.index("results = ")])  # the functions of step 4: split, ring, thrust_network
source = open(os.path.join(HERE, "05_skeleton_bridges.py")).read()
exec(source[source.index("DEPTH = ") : source.index("bridges = ")])  # the functions of step 5: materialise, show


def leg(angle, length, height, start=(0, 0)):
    """A line in plan from `start` out at `angle`, its leaf at `height`."""
    end = [start[0] + length * math.cos(math.radians(angle)), start[1] + length * math.sin(math.radians(angle)), height]
    return Line([start[0], start[1], 0], end)


# 1. the stair graphs: (lines with the height of every foot as the z of its leaf, height of the crown), in metres
corners = [polar(3.5, a) for a in (90, 210, 330)]
arc = [polar(6, a) for a in range(-90, 1, 30)]  # a turning flight in plan, its upper end on the terrace
arc[-1][2] = 1.8
stairs = {
    "flight": ([Line(a, b) for a, b in zip(arc[:-1], arc[1:])], 2.1),
    "Y landing": ([leg(90, 6, 1.8), leg(210, 6, 0), leg(330, 6, 0)], 2.4),
    "X spiral": ([leg(45 + 90 * k, 6, 0.6 * k) for k in range(4)], 2.5),
    "H split": ([Line([-3, 0, 0], [3, 0, 0])] + [Line([3 * s, 0, 0], [6 * s, 4 * t, 0.75 * (1 + s)]) for s in (-1, 1) for t in (-1, 1)], 2.3),
    "ring 3 terraces": (ring(corners, 2.2)[:3] + [Line(p, [2.2 * p[0], 2.2 * p[1], 0.9 * k]) for k, p in enumerate(corners)], 2.5),
    "star spiral": ([leg(60 * k, 6, 0.4 * k) for k in range(6)], 2.7),
}

# 2. thrust networks with the feet at their heights, then the blocks of step 5 with treads
results = {name: thrust_network(lines, zmax) for name, (lines, zmax) in stairs.items()}
built = {name: materialise(skeleton, form, stairs[name][0], steps=True) for name, (skeleton, form, force, scale) in results.items()}
for name, (skeleton, form, force, scale) in results.items():
    edges = list(form.edges_where(_is_edge=True))
    parts = built[name]
    print(f"6. {name}: largest angle {max(form.edges_attribute('_a', keys=edges)):.2f} deg, {len(parts['deck'])} deck blocks, {len(parts['treads'])} treads, {len(parts['balustrades'])} balustrade blocks, {len(parts['footings'])} footings")

# viewer: the six stairs on a grid, as the bridges of step 5
if SHOW_STAIRS:
    show(built)
