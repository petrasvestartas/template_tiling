"""Step 6 of the Striatus bridge: stairs between floors, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z, and the compression-only network keeps those supports where they are. A single stair
climbs between two buildings facing each other across a 14 m gap, one floor (3.5 m) per flight: each flight is one
walkway from a floor of one building diagonally across the gap to the next floor of the other, and the next flight
starts where it lands and crosses back, so the stair zigzags up without a break, as in an atrium. Every floor of both
buildings is a flat slab, and every walkway ends flush on the edge of its slab.

Each flight is found with compas_tna alone: a coarse form diagram from the skeleton, its free edges relaxed as very
stiff cables so the walkway stays wide, the force diagram made parallel to it, and the heights for a crown 0.8 m
above the upper floor. The shell is 0.4 m thick. Only the deck blocks are shown, no balustrades yet.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 06_skeleton_ramps.py
"""
import math
import os

from compas.datastructures import Mesh
from compas.geometry import Box
from compas.geometry import Frame
from compas.geometry import Line
from compas.geometry import Scale
from compas.geometry import Translation
from compas_tna.equilibrium import vertical_from_q

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_RAMPS = globals().get("SHOW", True)
SHOW = False
source = open(os.path.join(HERE, "04_skeleton_topologies.py")).read()
exec(source[: source.index("results = ")])  # the functions of step 4: split, form_diagram, thrust_network
source = open(os.path.join(HERE, "05_skeleton_bridges.py")).read()
exec(source[source.index("DEPTH = ") : source.index("bridges = ")])  # the functions of step 5: materialise, show


def floors(span, levels, depth=2.5, thickness=0.3):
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
# the other side (y = GAP / 2); the branch point is near the lower floor
HOP = 3.5  # the height of a floor
DEPTH = 0.4  # the shell thickness of the stair, thicker than the 0.16 m deck of the bridges
FLOORS = 3  # flights, one floor each
GAP = 14.0  # between the faces of the two buildings
WIDTH = 1.6  # walkways 3.2 m wide at the floors, about 2.4 m in the middle where the free edges sag
SEGMENT = 1.5  # the flights cut into short segments
DENSITY = 1  # a coarse form diagram: a few seconds a flight
STIFF = 2000.0  # the free edges relaxed as very stiff cables, so the walkway keeps its width
CROWN = 0.8  # the crown this much above the upper floor
a, b = -GAP / 2, GAP / 2
flights = {  # (lines, pitch): each flight one walkway from floor to floor, the next starting where it lands
    "stair": ([Line([-4, a, 0], [4, b, HOP])], 8.0),
}


def landed(skeleton, form):
    """The end of every walkway on the edge of its slab: the supports moved across onto the face of the building, so
    the corners cut by the skeleton are squared off and the end lies flush along the slab."""
    for vertex in form.vertices_where(is_support=True):
        form.vertex_attribute(vertex, "y", math.copysign(GAP / 2, form.vertex_attribute(vertex, "y")))
    return skeleton, form


def stair(lines):
    """TNA for one flight, with compas_tna: the skeleton pattern with its ends on the slabs as the form diagram, its
    free edges relaxed as very stiff cables, the force diagram made parallel to the form (until every edge is within a
    degree of its force), then the heights for the crown height. Returns the skeleton, the form diagram and the largest
    angle between form and force, in degrees."""
    plan = [Line([*line.start[:2], 0], [*line.end[:2], 0]) for line in lines]
    skeleton, form = landed(*form_diagram(lines))
    relax(form, plan, 0.0, STIFF)  # the free edges as stiff cables: they sag only a little, the walkway stays wide
    force = ForceDiagram.from_formdiagram(form)
    edges = list(form.edges_where(_is_edge=True))
    for _ in range(60):
        horizontal_nodal(form, force, alpha=100, kmax=300)  # the relaxed form held, the force diagram made parallel
        if max(form.edges_attribute("_a", keys=edges)) < 1.0:
            break  # parallel enough
    crown(form, HOP + CROWN)
    return skeleton, form, max(form.edges_attribute("_a", keys=edges))


def crown(form, zmax):
    """The heights for the crown height `zmax`, with compas_tna's vertical_from_q: the scale of the horizontal forces
    found by bisection. vertical_from_zmax assumes the heights fall with the scale from supports at 0, which the feet
    one floor apart are not; a scale too low lets the self-weight run away, which counts as too high."""
    low, high, best = 1.0, 1e3, None  # the higher the scale, the flatter the network
    for _ in range(20):
        scale = (low * high) ** 0.5
        trial = form.copy()
        try:
            vertical_from_q(trial, scale, density=15.0, kmax=300)
            z = max(trial.vertices_attribute("z"))
        except ValueError:
            z = float("inf")
        if z > zmax or z != z:
            low = scale
        else:
            high, best = scale, trial
    for vertex in form.vertices():
        form.vertex_attribute(vertex, "z", best.vertex_attribute(vertex, "z"))
    return high


# 2. one thrust network per flight with compas_tna, then its deck blocks (no balustrades on
# the stairs for now). The flight is repeated from floor to floor: one floor higher, `pitch` further along and mirrored
# across the gap each time, so that it starts where the last flight landed and zigzags from side to side
results = {name: stair(lines) for name, (lines, pitch) in flights.items()}
built = {}
for name, (skeleton, form, angle) in results.items():
    lines, pitch = flights[name]
    mesh, owner, supports, _ = surface(skeleton, form, lines)
    deck = deck_blocks(mesh, owner)
    built[name] = {"deck": [], "ties": []}
    for k in range(FLOORS):  # one floor up and `pitch` along each time, mirrored across the gap: a zigzag
        move = Translation.from_vector([pitch * k, 0, HOP * k]) * Scale.from_factors([1, (-1) ** k, 1])
        for block in deck:
            block = block.transformed(move)
            if k % 2:
                block.flip_cycles()  # the mirror turns the faces inside out
            built[name]["deck"].append(block)
    built[name]["floors"] = floors((-10.0, pitch * (FLOORS - 1) + 10.0), [HOP * k for k in range(FLOORS + 1)])
    print(f"6. {name}: largest angle {results[name][2]:.2f} deg, {len(deck)} deck blocks a flight, {FLOORS} flights")

# viewer: the stair between its floors, as the bridges of step 5
if SHOW_RAMPS:
    show(built, spacing=40.0, columns=1, view=([8, 0, 5], [-12, -13, 17]))  # from above, along the gap
