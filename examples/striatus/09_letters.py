"""Step 9 of the Striatus bridge: six bridges that read C, L, A, U, D, E in plan, built with the rules of step 7.

A letter is a spine graph like any other, but a letter alone cannot stand: an unreinforced bridge works in compression
only, so at every node the lines must pull in all directions (a foot on every side), and the strokes of a letter do not
(the three arms of an E all point right, the two strokes of an L both leave their corner into one quarter). Two rules
make every letter a bridge of the same family as Striatus, a tree of nodes of three lines with a foot on every leaf:

    every corner of a letter gets one leg, 3 m long, pointing away from the letter;
    a closed stroke is left open by a gap between two feet (the crossbar of the A, the bowl of the D).

The strokes are the walkways, their free ends are feet, and the corner legs are the feet that balance them; in plan the
legs read as the serifs of the letter. Every node is a node of three lines, three pentagonal blocks around it, as in
Striatus (Bhooshan et al. 2022, Fig. 7a).

- C: a back and two arms, a leg at both corners (two nodes, four feet: the H of step 8).
- L: a stem and an arm, a leg at the corner (one node, three feet: the Y).
- A: two legs that meet at the apex, a leg above it, and a crossbar of two halves that turn down into two long feet
  inside the letter (three nodes, five feet).
- U: a base and two arms, a leg at both corners (two nodes, four feet).
- D: a stem, and a bowl of two arms that turn at a corner leg and come down to two feet face to face (four nodes,
  six feet).
- E: a back bent in at the waist, so that the middle arm is balanced without a leg, a short middle arm between
  two long arms, so that the two openings cut deep and the back stays slim, a leg at both corners (three nodes, five feet).

All six stand between the same two lines, 9.6 m apart (the baseline and the cap height of the corners), so that a
letter with its legs is about as large as Striatus (16 m by 12 m) and the balustrade as tall against it. They are
built with Striatus's own numbers (step 7): a walkway 1.8 m wide at the nodes, its free edges relaxed as cables, of
Striatus's force density at the nodes and stiffer along the legs so that no stroke necks, blocks 1.7 m long, its depth and
balustrade, feet 1.2 m wide, and one crown for all six (1.8 m, lowered to 1.6 m if a joint of any letter bows more
than 5 cm in plan or a balustrade folds by more than 25 deg between sections).
Everything after the thrust network (compas_tna) is step 7's, unchanged.

    pip install compas compas_tna compas_skeleton scipy git+https://github.com/petrasvestartas/laika_py
    python 09_letters.py            # opens the word in laika-viewer (github.com/petrasvestartas/laika)
    ONLY=A python 09_letters.py     # one letter only
"""
import os

from compas.geometry import Line

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW_LETTERS = globals().get("SHOW", True)
SHOW = False
RUN_STRIATUS = False
exec(open(os.path.join(HERE, "07_reconstruction.py")).read())  # leaves bridge(), report() and the rules of step 7

ONLY = os.environ.get("ONLY", globals().get("ONLY"))  # ONLY="A" python 09_letters.py builds one letter


def letter(points, strokes):
    """The spine graph of a letter: named points on the letter grid and the pairs joined by a line, in metres."""
    return [Line([GRID * x for x in (*points[a], 0)], [GRID * x for x in (*points[b], 0)]) for a, b in strokes]


# 1. the six letters on one grid: corners on the baseline (y = -6) and the cap height (y = 6), arms 8.5 wide, every
# corner leg 2.8 out and 2.8 up or down (capital letters name the nodes, small letters the feet)
GRID = 0.8  # metres per unit of the letter grid: 9.6 m from baseline to cap height (Striatus is 16 m by 12 m over its feet)
LEG = 2.8  # a corner leg runs this far out and this far up or down, in grid units (3.2 m long)
letters = {
    "C": letter({"T": (0, 6), "B": (0, -6), "a": (8.5, 5.5), "b": (8.5, -5.5), "s": (-LEG, 6 + LEG), "t": (-LEG, -6 - LEG)}, ["TB", "Ta", "Bb", "Ts", "Bt"]),
    "L": letter({"B": (0, -6), "a": (0, 6 + LEG), "b": (8, -6), "t": (-LEG, -6 - LEG)}, ["Ba", "Bb", "Bt"]),
    "A": letter({"T": (0, 6), "P": (-6.2, -3.8), "Q": (6.2, -3.8), "a": (-8.6, -6 - LEG), "b": (8.6, -6 - LEG), "s": (0, 7 + LEG), "c": (-2.6, -7.0), "d": (2.6, -7.0)}, ["TP", "TQ", "Ts", "Pa", "Qb", "Pc", "Qd"]),
    "U": letter({"P": (-4, -6), "Q": (4, -6), "a": (-4.3, 6 + LEG), "b": (4.3, 6 + LEG), "s": (-4 - 3.6, -6 - 2.0), "t": (4 + 3.6, -6 - 2.0)}, ["PQ", "Pa", "Qb", "Ps", "Qt"]),
    "D": letter({"T": (0, 6), "B": (0, -6), "P": (8, 4.8), "Q": (8, -4.8), "s": (-LEG, 6 + LEG), "t": (-LEG, -6 - LEG), "u": (8 + LEG, 4.8 + LEG), "v": (8 + LEG, -4.8 - LEG), "c": (8.4, 0.7), "d": (8.4, -0.7)}, ["TB", "TP", "QB", "Ts", "Bt", "Pu", "Qv", "Pc", "Qd"]),
    "E": letter({"T": (0, 6), "M": (2, 0), "B": (0, -6), "a": (10.5, 7.4), "m": (7.5, 0), "b": (10.5, -7.4), "s": (-LEG, 6 + LEG), "t": (-LEG, -6 - LEG)}, ["TM", "MB", "Ta", "Mm", "Bb", "Ts", "Bt"]),
}

# 2. the layout rules: Striatus's own (step 7), with feet a little wider
WALKWAY = HALF  # half the walkway at the nodes
NARROW = 0.6  # half the width of a foot
BLOCK = SEGMENT  # the length of a deck block: Striatus's 1.7 m
EDGES = 22.0  # force density of the free edges along the legs against 1 inside: stiff, so that a leg stays wide
CORNER = STIFF  # ... and at the nodes: Striatus's 7 (fitted to its plan as built), so that a corner does not fill out
REACH = 2.5  # metres from a node over which the free edges stiffen from CORNER to EDGES (a Gaussian)


def relax(form, nodes, pull, stiff):
    """Step 7's relaxation of the plan with the force densities of the free edges set by region: CORNER near a
    node, `stiff` (EDGES) along the legs, a smooth blend between. The form diagram's free edges are cables, so a
    stiffer cable sags less and keeps its stroke wide; a softer one lets the corner between two strokes stay open."""
    for edge in form.edges():
        form.edge_attribute(edge, "q", 1.0)
    for edge in form.edges_where(_is_edge=True):
        if sum(1 for f in form.edge_faces(edge) if f is not None and form.face_attribute(f, "_is_loaded")) == 1:
            middle = np.array(form.edge_midpoint(edge)[:2])
            near = min([np.linalg.norm(middle - node) for node in nodes] or [np.inf])
            w = np.exp(-((near / REACH) ** 2))
            form.edge_attribute(edge, "q", CORNER * w + stiff * (1 - w))
    relax_boundary_openings(form, list(form.vertices_where(is_support=True)))

CROWNS = (1.8, 1.6)  # the rise of the deck: as built, lowered where the blocks break
BOW = 0.05  # a joint half may bow this far in plan (m) from its straight chord
TURN = 25.0  # a balustrade may turn this far (deg) from one section to the next

# 3. the bridges: one crown for the whole word, the highest at which the blocks of every letter hold
for crown in CROWNS:
    word, holds = {}, True
    for name, graph in letters.items():
        if ONLY and name != ONLY:
            continue
        parts = bridge(graph, half=WALKWAY, length=BLOCK, rise=crown, ladder=((0.0, EDGES),), foot=NARROW, walk=None)
        turn = max((max(arch["turns"]) for arch in parts["arches"] if arch["turns"]), default=0.0)
        word[name] = parts
        if parts["checks"]["bow"] > BOW or turn > TURN:
            print(f"9. {name} breaks at a crown of {crown} m (joints bow {100 * parts['checks']['bow']:.0f} cm, rail turns {turn:.0f} deg): lower")
            holds = False
            break
    if holds:
        break

for name, parts in word.items():
    report(f"9. {name} (crown {crown} m, scaled {parts['factor']:.2f})", parts)
    parts["solids"] = breps(parts)
    print(f"   {len(parts['solids'])} NURBS solids, {sum(solid.is_valid() and solid.is_solid() for solid in parts['solids'])} valid and closed")

# viewer: the letters side by side in the laika viewer, the same gap between every two; every edge of a balustrade
# block (one BRep face per side of its section) is added as a curve too, because the viewer hides an edge between two
# faces that meet at a shallow angle: every corner of the section shows as a line along the rail
GAP = 3.0  # metres between the outlines of two letters
solids, x = [], 0.0
for name, parts in word.items():
    xs = [parts["mesh"].vertex_coordinates(v)[0] for v in parts["mesh"].vertices()]
    parts["move"] = x - min(xs)
    x += max(xs) - min(xs) + GAP
    if SHOW_LETTERS:
        from laika_py import Xform

        solids += [solid.transformed(Xform.translation(MM * parts["move"], 0.0, 0.0)) for solid in parts["solids"]]
if SHOW_LETTERS:
    import shutil
    import subprocess
    import tempfile

    from laika_py import Session

    session = Session("CLAUDE")
    for solid in solids:
        session.add_brep(solid)
        if solid.name.startswith("rail"):
            for edge in solid.m_edges:
                session.add_nurbscurve(solid.m_curves_3d[edge.curve_3d_index])
    path = os.path.join(tempfile.gettempdir(), "CLAUDE.pb")
    session.pb_dump(path)
    viewer = os.environ.get("LAIKA_VIEWER") or shutil.which("laika-viewer")
    if viewer:
        subprocess.Popen([viewer, path])
    else:
        print(f"   saved {path}: open it in the laika viewer (github.com/petrasvestartas/laika)")
