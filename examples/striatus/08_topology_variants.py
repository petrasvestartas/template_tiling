"""Step 8 of the Striatus bridge: every topology of the last slide of the Striatus deck rebuilt with the rules of step 7.

The slide "Skeleton topologies as bridges" (BRG-teaching/Teaching, Striatus case study) shows eight spine graphs built
as bridges: Y, X, star, H, a ring of four lines around an opening, and three open trees (forked tree, comb, chain).
Their layout rules are the slide's own (step 4): every graph scaled up for room between its walkways, walkways 2.6 m
wide at the nodes, lines cut into segments about one walkway long, the free edges relaxed as stiff cables with the faces
pulling harder at the nodes (softened in steps until horizontal equilibrium holds), a 3.5 m crown (lowered to 2.8, 2.2
or 1.8 m where a joint would bow more than 5 cm in plan or a balustrade fold by more than 25 deg between sections), the
whole bridge then scaled down evenly until its widest foot is 3 m across. Everything after the thrust network is step 7's, unchanged:
one deck block per segment (a pentagon at every node, three in a Y; four at a node of four lines, and so on), every
joint one plane, the guide mesh made fair, every block a closed NURBS solid (laika_py), deck depth from 0.25 m at the feet to 0.115 m at the crown, the balustrade
section as built swept along every free edge, cut at the middle of every deck block (staggered by half a block).

What changes from graph to graph: the number of nodes and their valence (the number of blocks meeting at a node and
of joint spokes radiating from it), the number of free edges (one balustrade arch each, from foot to foot, and a closed
ring of balustrade around an opening, cut all round), and the number of blocks.

    pip install compas compas_tna compas_skeleton scipy git+https://github.com/petrasvestartas/laika_py
    python 08_topology_variants.py          # opens all eight in laika-viewer (github.com/petrasvestartas/laika)
    ONLY=Y python 08_topology_variants.py   # one graph only
"""
import math
import os

from compas.geometry import Line

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_VARIANTS = globals().get("SHOW", True)
SHOW = False
RUN_STRIATUS = False
exec(open(os.path.join(HERE, "07_reconstruction.py")).read())  # leaves bridge(), report() and the rules of step 7

ONLY = os.environ.get("ONLY", globals().get("ONLY"))  # ONLY="Y" python 08_topology_variants.py builds one graph


def polar(radius, angle):
    return [radius * math.cos(math.radians(angle)), radius * math.sin(math.radians(angle)), 0]


def ring(corners, legs):
    """A closed loop of lines through the corners, and a leg from every corner outward, `legs` times as far out."""
    loop = [Line(corners[i], corners[(i + 1) % len(corners)]) for i in range(len(corners))]
    return loop + [Line(p, [legs * p[0], legs * p[1], 0]) for p in corners]


def tree():
    """An uneven forked Y: a long trunk, a short arm that forks at once and a long arm that forks late and wide."""
    lines = [Line(centre, polar(5.5, 100))]
    for angle, arm, legs, spread in ((200, 2.2, (3.0, 4.0), (-30, 45)), (320, 4.0, (2.5, 3.5), (-50, 25))):
        node = polar(arm, angle)
        lines.append(Line(centre, node))
        for length, turn in zip(legs, spread):
            a = math.radians(angle + turn)
            lines.append(Line(node, [node[0] + length * math.cos(a), node[1] + length * math.sin(a), 0]))
    return lines


def long_legs(lines, minimum):
    """Every leg (a line ending in a leaf) lengthened along itself to at least `minimum`, so that it can ramp down
    gently to its foot (petras 2026-12-10: never such short legs)."""
    ends = [tuple(np.round(p[:2], 6)) for line in lines for p in (line.start, line.end)]
    result = []
    for line in lines:
        a, b = np.array(line.start, dtype=float), np.array(line.end, dtype=float)
        if ends.count(tuple(np.round(b[:2], 6))) == 1:
            pass
        elif ends.count(tuple(np.round(a[:2], 6))) == 1:
            a, b = b, a
        else:
            result.append(line)
            continue
        length = np.linalg.norm(b - a)
        if length < minimum:
            b = a + (b - a) * minimum / length
        result.append(Line(a.tolist(), b.tolist()))
    return result


def grow(lines, factor):
    return [Line([factor * x for x in line.start], [factor * x for x in line.end]) for line in lines]


# 1. the eight spine graphs of the slide, in metres (template_tiling 04_skeleton_topologies.py before f6bbef7, with the
# ring of three removed as on the slide)
centre = [0, 0, 0]
graphs = {
    "Y": [Line(centre, polar(r, a)) for r, a in ((7.5, 95), (6.0, 200), (8.0, 320))],
    "X": [Line(centre, polar(r, a)) for r, a in ((7.0, 35), (6.0, 120), (8.0, 200), (6.5, 300))],
    "star": [Line(centre, polar(r, a)) for r, a in ((7.5, 0), (6.0, 50), (7.0, 115), (8.0, 170), (6.5, 235), (7.5, 290))],
    "H": [Line([-3.5, -0.5, 0], [3, 0.5, 0]), Line([-3.5, -0.5, 0], [-8, 3.5, 0]), Line([-3.5, -0.5, 0], [-6.5, -6, 0]), Line([3, 0.5, 0], [6, 6, 0]), Line([3, 0.5, 0], [8.5, -3.5, 0])],
    "ring 4": ring([[-4, -3.5, 0], [4.5, -2.5, 0], [3, 4, 0], [-3, 3, 0]], 1.9),
    "tree": grow(tree(), 1.4),
    "comb": grow([Line([-6, 1, 0], [-2.5, 0, 0]), Line([-2.5, 0, 0], [2, 0, 0]), Line([2, 0, 0], [5.5, 2.5, 0]), Line([-2.5, 0, 0], [-4, -4.5, 0]), Line([2, 0, 0], [3.5, -5.5, 0])], 1.4),
    "chain": grow([Line([-5, 1, 0], [0, -0.5, 0]), Line([0, -0.5, 0], [4.5, 1.5, 0]), Line([-5, 1, 0], [-8, 4, 0]), Line([-5, 1, 0], [-7, -3.5, 0]), Line([0, -0.5, 0], [1, -5.5, 0]), Line([4.5, 1.5, 0], [7.5, 4, 0]), Line([4.5, 1.5, 0], [6.5, -2.5, 0])], 1.3),
}

graphs = {name: long_legs(graph, 6.0) for name, graph in graphs.items()}  # every leg at least 6 m long

# 2. the layout rules of the slide (step 4)
WALKWAY = 1.3  # half the walkway at the nodes, before scaling
LENGTH = 2.6  # segments about one walkway long: one deck block each
CROWNS = (3.5, 2.8, 2.2, 1.8)  # the rise of the deck, before scaling: the slide's 3.5 m, lowered step by step where
# the blocks break (petras 2026-12-10: "if vertical equilibrium is too big make it low height")
BOW = 0.05  # a joint half may bow this far in plan (m) from its straight chord (a steep, dished leg bends it)
TURN = 25.0  # a balustrade may turn this far (deg) from one section to the next; more and its blocks fold
WIDEST = 3.0  # the widest foot after scaling, in metres
LADDER = ((25.0, 80.0), (12.5, 80.0), (6.25, 80.0), (3.125, 40.0), (0.0, 20.0))  # (pull at the nodes, stiff edges)

variants = {}
for name, graph in graphs.items():
    if ONLY and name != ONLY:
        continue
    for crown in CROWNS:  # the highest crown whose blocks hold
        parts = bridge(graph, half=WALKWAY, length=LENGTH, rise=crown, ladder=LADDER, widest=WIDEST, foot=None, walk=None)
        turn = max((max(arch["turns"]) for arch in parts["arches"] if arch["turns"]), default=0.0)
        if parts["checks"]["bow"] <= BOW and turn <= TURN:
            break
    variants[name] = parts
    report(f"8. {name} (crown {crown} m, scaled {parts['factor']:.2f})", parts)
    parts["solids"] = breps(parts)
    print(f"   {len(parts['solids'])} NURBS solids, {sum(solid.is_valid() and solid.is_solid() for solid in parts['solids'])} valid and closed")

# viewer: the bridges on a grid in the laika viewer
if SHOW_VARIANTS:
    from laika_py import Xform

    spacing, columns = 24.0, 4
    solids = []
    for k, parts in enumerate(variants.values()):
        move = Xform.translation(MM * spacing * (k % columns), -MM * spacing * (k // columns), 0.0)
        solids += [solid.transformed(move) for solid in parts["solids"]]
    show(solids, "Striatus topologies")
