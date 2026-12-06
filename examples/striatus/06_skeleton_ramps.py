"""Step 6 of the Striatus bridge: stairs between floors, from the same skeleton pipeline with feet at different heights.

In vertical equilibrium the supports of the thrust network need not lie on one level. Here every leaf of the graph
carries its height as its z, and the compression-only network keeps those supports where they are. Here a stair climbs between two buildings facing each other across a 14 m gap, one
floor (3.5 m) per flight: a flight starts on a floor of one building, branches soon after it, 4 m out, and its
branches climb across the gap to the next floor of the other building; the next flight starts
where one branch lands and jumps back, mirrored, so the stair zigzags up as one walkway.
Every floor of both buildings is a flat slab.

Each flight is found with compas_tna alone, as the bridges of step 4: a coarse form diagram from the skeleton,
its free edges relaxed as stiff cables pulled in at the node, the force diagram, horizontal equilibrium and the heights
from the crown height, a few seconds a flight. Only the deck blocks are shown, no balustrades yet. Every walkway ends
flush on the edge of its slab.

- Y: one way up, branching into two.
- lambda: two ways up, joining into one.
- X: two ways up, two ways out.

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

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_RAMPS = globals().get("SHOW", True)
SHOW = False
source = open(os.path.join(HERE, "04_skeleton_topologies.py")).read()
exec(source[: source.index("results = ")])  # the functions of step 4: split, ring, thrust_network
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
FLOORS = 3  # flights, one floor each
GAP = 14.0  # between the faces of the two buildings
WIDTH = 1.4  # walkways 2.8 m wide
DENSITY = 1  # a coarse form diagram: a few seconds a flight
STIFF = 80.0  # the free edges relaxed as stiff cables, as on the bridges, so the walkways keep their width
CROWN = 0.8  # the crown this much above the upper floor
a, b = -GAP / 2, GAP / 2
n = [0, a + 4.0, 0]  # the branch point, 4 m out from the lower floor: a short stem, then the long branches
flights = {  # (lines, pitch): the next flight starts where one leg of this one lands, `pitch` further along the gap
    "Y": ([Line([-1, a, 0], n), Line(n, [-6, b, HOP]), Line(n, [8, b, HOP])], 9.0),  # one way up, branching into two
    "lambda": ([Line([-5, a, 0], n), Line([4, a, 0], n), Line(n, [3, b, HOP])], 8.0),  # two ways up, joining into one
    "X": ([Line([-5, a, 0], n), Line([4, a, 0], n), Line(n, [-5, b, HOP]), Line(n, [7, b, HOP])], 12.0),  # two up, two out
}


def landed(skeleton, form):
    """The end of every walkway on the edge of its slab: the supports moved across onto the face of the building, so
    the corners cut by the skeleton are squared off and the end lies flush along the slab."""
    for vertex in form.vertices_where(is_support=True):
        form.vertex_attribute(vertex, "y", math.copysign(GAP / 2, form.vertex_attribute(vertex, "y")))
    return skeleton, form


def stair(lines):
    """TNA for one flight, with compas_tna as for the bridges of step 4: the skeleton pattern with its ends on the slabs
    as the form diagram, its free edges relaxed as stiff cables pulled in at the node, the force diagram, horizontal
    equilibrium (until every edge is within a degree of its force), then the heights from the crown height. Returns
    the skeleton, the form diagram and the largest angle between form and force, in degrees."""
    plan = [Line([*line.start[:2], 0], [*line.end[:2], 0]) for line in lines]
    skeleton, form = landed(*form_diagram(lines))
    relax(form, plan, PULL, STIFF)
    for edge in form.edges():
        form.edge_attribute(edge, "q", 1.0)
    force = ForceDiagram.from_formdiagram(form)
    edges = list(form.edges_where(_is_edge=True))
    for edge in edges:
        form.edge_attribute(edge, "lmin", 0.3 * form.edge_length(edge))
    for _ in range(40):
        horizontal_nodal(form, force, alpha=95, kmax=200)
        if max(form.edges_attribute("_a", keys=edges)) < 1.0:
            break  # parallel enough
    form, scale = vertical_from_zmax(form, HOP + CROWN, density=15.0, kmax=300)
    return skeleton, form, max(form.edges_attribute("_a", keys=edges))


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

# viewer: the three stairs side by side, each between its floors, as the bridges of step 5
if SHOW_RAMPS:
    show(built, spacing=40.0, columns=1, view=([10, -40, 5], [-35, -90, 50]))  # from above, along the gap: the three side by side
