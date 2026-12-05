"""Step 6 of the Striatus bridge: ramps, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z: TNA keeps those supports where they are and finds the compression-only network between
them for a given crown height. The feet rise gradually around each graph, every one higher than the last, up to
5.4 m over arms about 6 m long, and the deck is one smooth surface winding up between them, cut into the blocks of
step 5 with straight joints; the balustrades stop at the feet, with no steel shoes, and the terraces take the thrust
of the lifted feet.

- Y spiral: three arms at 0, 2.7 and 5.4 m.
- X spiral: four arms at 0, 1.8, 3.6 and 5.4 m.
- H rising: four feet at 0, 1.8, 3.6 and 5.4 m, around the H.
- ring 3 spiral: three legs at 0, 2.7 and 5.4 m around an opening.
- U stair: a flight, a landing and a flight back, from the ground to 5.4 m, a Y at both corners of the landing with an
  arm out to a floor.
- double U stair: two U turns in a row, four landing corners, each a Y with an arm out to a floor.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 06_skeleton_ramps.py
"""
import math
import os

import numpy as np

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


def switchback(turns, flight=7.0, landing=6.0, arm=3.5, top=5.4):
    """A stair of U turns in plan: a flight up, a landing across, a flight back, and so on, `turns` corners of landings.
    Every corner is a Y: the two lines of the stair and an arm out at 45 degrees to a floor at its height, and the feet rise evenly
    from the ground at the start to `top` at the end."""
    nodes = [[landing * (k // 2 - turns / 4), flight * (((k + 1) // 2) % 2 - 0.5), 0.0] for k in range(1, turns + 1)]  # centred
    rise = top / (turns + 1)
    end = [nodes[-1][0], -nodes[-1][1], top]
    lines = [Line([nodes[0][0], -nodes[0][1], 0.0], nodes[0])] + [Line(p, q) for p, q in zip(nodes, nodes[1:])] + [Line(nodes[-1], end)]
    for k, (x, y, _) in enumerate(nodes):
        out = np.array([-1.0 if k % 2 == 0 else 1.0, 1.0 if y > 0 else -1.0]) * arm / 2**0.5  # away from the landing
        lines.append(Line([x, y, 0.0], [x + out[0], y + out[1], rise * (k + 1)]))
    return lines


# 1. the ramp graphs: (lines with the height of every foot as the z of its leaf, height of the crown), in metres
corners = [[0.5, 4.5, 0], [-4.5, -2.5, 0], [3.5, -2, 0]]
ramps = {  # every foot higher than the last, up to 5.4 m, over arms about 6 m long
    "Y spiral": ([leg(a, r, h) for a, r, h in ((95, 7.5, 0), (200, 6.0, 2.7), (320, 8.0, 5.4))], 6.2),
    "X spiral": ([leg(a, r, h) for a, r, h in ((35, 7.0, 0), (120, 6.0, 1.8), (200, 8.0, 3.6), (300, 6.5, 5.4))], 6.2),
    "H rising": ([Line([-3.5, -0.5, 0], [3, 0.5, 0])] + [Line(a, b) for a, b in (([-3.5, -0.5, 0], [-6.5, -6, 0]), ([-3.5, -0.5, 0], [-8, 3.5, 1.8]), ([3, 0.5, 0], [6, 6, 3.6]), ([3, 0.5, 0], [8.5, -3.5, 5.4]))], 6.2),
    "ring 3 spiral": (ring(corners, 2.0)[:3] + [Line(p, [2.0 * p[0], 2.0 * p[1], 2.7 * k]) for k, p in enumerate(corners)], 6.2),
    "U stair": (switchback(2), 6.2),
    "double U stair": (switchback(4), 6.2),
}

# 2. thrust networks with the feet at their heights, then the blocks of step 5
results = {name: thrust_network(lines, zmax) for name, (lines, zmax) in ramps.items()}
built = {name: materialise(skeleton, form, ramps[name][0]) for name, (skeleton, form, force, scale) in results.items()}
for parts in built.values():
    parts["ties"] = []  # the terraces take the thrust of the lifted feet, so no ties on the ground
    parts["shoes"] = []  # and the balustrades stop at the feet, no steel shoes
for name, (skeleton, form, force, scale) in results.items():
    edges = list(form.edges_where(_is_edge=True))
    parts = built[name]
    print(f"6. {name}: largest angle {max(form.edges_attribute('_a', keys=edges)):.2f} deg, {len(parts['deck'])} deck blocks, {len(parts['balustrades'])} balustrade blocks")

# viewer: the six ramps on a grid, as the bridges of step 5
if SHOW_RAMPS:
    show(built, view=([22, -9, 2], [22, -36, 22]))  # a little lower than the bridges, to see the rise
