"""Step 6 of the Striatus bridge: ramps, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z: TNA keeps those supports where they are and finds the compression-only network between
them for a given crown height. The deck becomes a smooth ramp from one level to another, cut into the blocks of step 5,
a key block at every branch and blocks of about 1.25 m everywhere else; a lifted foot simply rests on its terrace, which
takes its thrust.

- curved ramp: a ramp turning through a quarter circle, from the ground to a terrace 2.4 m up.
- Y ramp: two arms on the ground, one arm to a terrace 2.4 m up.
- X spiral: four arms at 0, 0.8, 1.6 and 2.4 m.
- H split level: two feet on the ground, two on a terrace 2 m up.
- ring 3 terraces: three legs at 0, 1.2 and 2.4 m around an opening.
- star spiral: six arms climbing by 0.5 m, from 0 to 2.5 m.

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
arc = [polar(6, a) for a in range(-90, 1, 30)]  # a turning flight in plan, its upper end on the terrace
arc[-1][2] = 2.4
ramps = {
    "curved ramp": ([Line(a, b) for a, b in zip(arc[:-1], arc[1:])], 2.8),
    "Y ramp": ([leg(90, 6, 2.4), leg(210, 6, 0), leg(330, 6, 0)], 3.0),
    "X spiral": ([leg(45 + 90 * k, 6, 0.8 * k) for k in range(4)], 3.1),
    "H split level": ([Line([-3, 0, 0], [3, 0, 0])] + [Line([3 * s, 0, 0], [6 * s, 4 * t, 1.0 * (1 + s)]) for s in (-1, 1) for t in (-1, 1)], 2.8),
    "ring 3 terraces": (ring(corners, 2.2)[:3] + [Line(p, [2.2 * p[0], 2.2 * p[1], 1.2 * k]) for k, p in enumerate(corners)], 3.1),
    "star spiral": ([leg(60 * k, 6, 0.5 * k) for k in range(6)], 3.2),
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
