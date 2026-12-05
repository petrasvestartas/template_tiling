"""Step 6 of the Striatus bridge: stairs between floors, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z: TNA keeps those supports where they are and finds the compression-only network between
them for a given crown height. Here a stair climbs between two buildings facing each other across a 14 m gap, one
floor (3.5 m) per flight: a flight starts on a floor of one building, meets a landing in the middle of the gap, the
middle station, and goes on to the next floor of the other building; the next flight turns half round and jumps back.
Every floor of both buildings is a flat slab. The free edges are softer than on the bridges, so the thrust spreads
across the walkway and its cross-section stays level, as on a ramp (within about 0.4 m across 2.8 m); only the deck
blocks are shown, no balustrades yet.

- Y: one way up, two ways out.
- lambda: two ways up, one way out.
- X: two ways up, two ways out.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 06_skeleton_ramps.py
"""
import math
import os

import numpy as np

from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame
from compas.geometry import Line
from compas.geometry import Rotation
from compas.geometry import Translation

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_RAMPS = globals().get("SHOW", True)
SHOW = False
source = open(os.path.join(HERE, "04_skeleton_topologies.py")).read()
exec(source[: source.index("results = ")])  # the functions of step 4: split, ring, thrust_network
source = open(os.path.join(HERE, "05_skeleton_bridges.py")).read()
exec(source[source.index("DEPTH = ") : source.index("bridges = ")])  # the functions of step 5: materialise, show


def floors(span, levels, depth=4.0, thickness=0.3):
    """The floors on both sides of the gap: one flat slab per level and side, from the face at y = -GAP / 2 or
    y = GAP / 2 back by `depth`, along the face from span[0] to span[1], its top flush with the deck."""
    slabs = []
    for height in levels:
        top = height + 0.5 * DEPTH
        for side in (-1, 1):
            frame = Frame([(span[0] + span[1]) / 2, side * (GAP / 2 + depth / 2), top - thickness / 2], [1, 0, 0], [0, 1, 0])
            slabs.append(Mesh.from_shape(Box(span[1] - span[0], depth, thickness, frame=frame)))
    return slabs


# 1. one flight between two floors across the gap between two buildings: (lines with the height of every foot as the z
# of its leaf), in metres. The lower feet land on a floor on one side (y = -GAP / 2), the higher on the next floor on
# the other side (y = GAP / 2); the node in the middle of the gap is the landing half way, the middle station, and the
# crown is just above the upper floor
HOP = 3.5  # the height of a floor
FLOORS = 3  # flights, one floor each
GAP = 14.0  # between the faces of the two buildings
PITCH = 16.0  # each flight further along the gap than the last
WIDTH = 1.4  # walkways 2.8 m wide
DENSITY = 1  # a coarse form diagram: a few seconds a flight
STIFF = 5.0  # softer free edges than on the bridges: the thrust spreads across the walkway, which stays level like a ramp
a, b = -GAP / 2, GAP / 2
flights = {
    "Y": [Line([0, 0, 0], [-3, a, 0]), Line([0, 0, 0], [-6, b, HOP]), Line([0, 0, 0], [5, b, HOP])],  # one way up, two ways out
    "lambda": [Line([0, 0, 0], [-6, a, 0]), Line([0, 0, 0], [5, a, 0]), Line([0, 0, 0], [2, b, HOP])],  # two ways up, one way out
    "X": [Line([0, 0, 0], [-6, a, 0]), Line([0, 0, 0], [4, a, 0]), Line([0, 0, 0], [-4, b, HOP]), Line([0, 0, 0], [6, b, HOP])],  # two up, two out
}

# 2. one thrust network per flight, then its deck blocks (no balustrades on the stairs for now). The flight is repeated
# from floor to floor: one floor higher, PITCH further along and turned half round each time, so that the stair jumps
# from one side of the gap to the other
results = {name: thrust_network(lines, HOP + 0.8) for name, lines in flights.items()}
climb = [Translation.from_vector([PITCH * k, 0, HOP * k]) * Rotation.from_axis_and_angle([0, 0, 1], math.pi * k) for k in range(FLOORS)]
built = {}
for name, (skeleton, form, force, scale) in results.items():
    parts = materialise(skeleton, form, flights[name])
    built[name] = {"deck": [block.transformed(move) for move in climb for block in parts["deck"]], "ties": []}
    built[name]["floors"] = floors((-10.0, PITCH * (FLOORS - 1) + 10.0), [HOP * k for k in range(FLOORS + 1)])
    edges = list(form.edges_where(_is_edge=True))
    print(f"6. {name}: largest angle {max(form.edges_attribute('_a', keys=edges)):.2f} deg, {len(parts['deck'])} deck blocks a flight, {FLOORS} flights")

# viewer: the three stairs side by side, each between its floors, as the bridges of step 5
if SHOW_RAMPS:
    show(built, spacing=40.0, columns=1, view=([PITCH, -40, 5], [PITCH - 62, -51, 26]))  # along the gap: the three side by side
