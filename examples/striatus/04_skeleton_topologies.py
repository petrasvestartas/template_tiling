"""Step 4 of the Striatus bridge: other topologies from the same skeleton pipeline as step 3.

Step 3 turned the spine graph of Striatus into a form diagram with compas_skeleton and found its thrust network with
TNA. The same few lines of code take any graph of lines in plan: every leaf of the graph becomes a foot on the ground,
every node with three or more lines a branch, and every closed loop of lines an opening. Nine graphs here, the last three open and uneven, each line
cut into segments of about 1.5 m so the quads are even, the walkway 2.6 m wide, two creased subdivisions, supports on
the end edges, the free edges relaxed as cables, stiff, the faces pulling harder near the nodes, so the edges run
straight along the walkways and turn tightly at a node (no wide fans), horizontal equilibrium
with the dual force diagram and vertical equilibrium for a 2.2 m rise. Self-weight only. A leaf may carry a height
as its z: its foot is then a support at that height (step 6).

- Y: three arms, one branch.
- X: four arms, one branch.
- star: six arms, one branch.
- H: two branches, four arms.
- ring 3: a triangle of lines around an opening, three legs.
- ring 4: a square of lines around an opening, four legs.
- tree: an uneven Y whose two arms fork again, one soon and one late, three branches and five feet.
- comb: a crooked walkway with two slanted legs off it at uneven places, two branches and four feet.
- chain: three uneven branches in a crooked row, legs on alternate sides, five feet.

    pip install compas compas_tna compas_skeleton compas_viewer
    python 04_skeleton_topologies.py
"""
import math

import numpy as np
from compas.colors import Color
from compas.geometry import Line
from compas.geometry import Translation
from compas_skeleton.datastructures import Skeleton
from compas_tna.diagrams import ForceDiagram
from compas_tna.diagrams import FormDiagram
from compas_tna.equilibrium import horizontal_nodal
from compas_tna.equilibrium import relax_boundary_openings
from compas_tna.equilibrium import vertical_from_zmax

SHOW = globals().get("SHOW", True)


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


def grow(lines, factor):
    """The graph scaled about the origin, so that its walkways have room between them."""
    return [Line([factor * x for x in line.start], [factor * x for x in line.end]) for line in lines]


# 1. the spine graphs, in metres
centre = [0, 0, 0]
graphs = {
    "Y": [Line(centre, polar(r, a)) for r, a in ((7.5, 95), (6.0, 200), (8.0, 320))],
    "X": [Line(centre, polar(r, a)) for r, a in ((7.0, 35), (6.0, 120), (8.0, 200), (6.5, 300))],
    "star": [Line(centre, polar(r, a)) for r, a in ((7.5, 0), (6.0, 50), (7.0, 115), (8.0, 170), (6.5, 235), (7.5, 290))],
    "H": [Line([-3.5, -0.5, 0], [3, 0.5, 0]), Line([-3.5, -0.5, 0], [-8, 3.5, 0]), Line([-3.5, -0.5, 0], [-6.5, -6, 0]), Line([3, 0.5, 0], [6, 6, 0]), Line([3, 0.5, 0], [8.5, -3.5, 0])],
    "ring 3": ring([[0.5, 4.5, 0], [-4.5, -2.5, 0], [3.5, -2, 0]], 2.0),
    "ring 4": ring([[-4, -3.5, 0], [4.5, -2.5, 0], [3, 4, 0], [-3, 3, 0]], 1.9),
    "tree": grow(tree(), 1.4),
    "comb": grow([Line([-6, 1, 0], [-2.5, 0, 0]), Line([-2.5, 0, 0], [2, 0, 0]), Line([2, 0, 0], [5.5, 2.5, 0]), Line([-2.5, 0, 0], [-4, -4.5, 0]), Line([2, 0, 0], [3.5, -5.5, 0])], 1.4),
    "chain": grow([Line([-5, 1, 0], [0, -0.5, 0]), Line([0, -0.5, 0], [4.5, 1.5, 0]), Line([-5, 1, 0], [-8, 4, 0]), Line([-5, 1, 0], [-7, -3.5, 0]), Line([0, -0.5, 0], [1, -5.5, 0]), Line([4.5, 1.5, 0], [7.5, 4, 0]), Line([4.5, 1.5, 0], [6.5, -2.5, 0])], 1.3),
}


def split(lines, length=1.5):
    """Every line cut into segments of about `length`, so that the pattern has rows of even size along the walkway."""
    segments = []
    for line in lines:
        count = max(1, round(line.length / length))
        points = [line.point_at(i / count) for i in range(count + 1)]
        segments += [Line(a, b) for a, b in zip(points, points[1:])]
    return segments


WIDTH = 1.3  # half the width of the walkway, in metres, before the bridge is scaled: wide, as on Striatus
PULL = 25.0  # how much harder the faces pull at a node of three or more lines than along a walkway
STIFF = 80.0  # the force density of the free edges, against 1 inside
DENSITY = 2  # subdivisions of the skeleton's quads: the resolution of the form diagram


WALK = 1.6  # the narrowest a walkway may be, before the bridge is scaled, in metres


def narrowest(form, plan):
    """How near the free edges come to the spine graph in plan, away from the feet and the nodes: half the narrowest
    walkway."""
    spans = [(np.array(line.start[:2]), np.array(line.end[:2])) for line in plan]
    ends = [tuple(np.round(p[:2], 6)) for line in plan for p in (line.start, line.end)]
    feet = [np.array(form.vertex_coordinates(v)[:2]) for v in form.vertices_where(is_support=True)]
    feet += [np.array(p) for p in set(ends) if ends.count(p) >= 3]  # and away from the nodes, where the edge turns
    near = []
    for edge in form.edges_where(_is_edge=True):
        if sum(1 for f in form.edge_faces(edge) if f is not None and form.face_attribute(f, "_is_loaded")) == 1:
            for v in edge:
                p = np.array(form.vertex_coordinates(v)[:2])
                if min(np.linalg.norm(p - foot) for foot in feet) > 1.5:
                    near.append(min(np.linalg.norm(p - a - np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1) * (b - a)) for a, b in spans))
    return min(near) if near else np.inf


def relax(form, plan, pull, stiff):
    """The free edges relaxed as stiff cables so they run straight along the walkways and turn tightly at a node.

    A free edge, from foot to foot or around an opening, is a cable pulled in by the faces inside it. With the same
    force density everywhere it bows to one wide arc from foot to foot and the deck fills the whole gap between two
    legs. Here the faces pull `pull` times harder near a node of three or more lines, fading over 1.5 m, while the
    cables stiff: so they stay straight where nothing pulls, along the walkways, and turn sharply only around the
    node, which keeps the deck narrow there. `stiff` is the force density of the cables."""
    ends = [tuple(np.round(p[:2], 6)) for line in plan for p in (line.start, line.end)]
    nodes = [np.array(p) for p in set(ends) if ends.count(p) >= 3]
    for edge in form.edges():
        middle = np.array(form.edge_midpoint(edge)[:2])
        near = min([np.linalg.norm(middle - node) for node in nodes] or [np.inf])
        form.edge_attribute(edge, "q", 1.0 + pull * np.exp(-near / 1.5))
    for edge in form.edges_where(_is_edge=True):
        if sum(1 for f in form.edge_faces(edge) if f is not None and form.face_attribute(f, "_is_loaded")) == 1:
            form.edge_attribute(edge, "q", stiff)
    relax_boundary_openings(form, list(form.vertices_where(is_support=True)))


def form_diagram(lines):
    """The compas_skeleton pattern of the graph as a form diagram, its plan as designed: walkways WIDTH to each side of
    the lines. The height of every foot is the z of its leaf of the graph (0 on the ground). Returns the skeleton and
    the form diagram."""
    plan = [Line([*line.start[:2], 0], [*line.end[:2], 0]) for line in lines]
    skeleton = Skeleton(split(plan))
    skeleton.node_width = WIDTH
    skeleton.leaf_angle = 0
    skeleton.density = DENSITY
    ends = [p for line in lines for p in (line.start, line.end)]
    feet = [np.array(p) for p in ends if sum(np.allclose(p[:2], q[:2]) for q in ends) == 1]  # the leaves of the graph
    form = FormDiagram.from_mesh(skeleton.pattern)
    for vertex in form.vertices():
        form.vertex_attribute(vertex, "t", 0.16)
    for vertex in form.vertices_on_boundary():
        xy = np.array(form.vertex_coordinates(vertex)[:2])
        distance, foot = min((np.linalg.norm(foot[:2] - xy), k) for k, foot in enumerate(feet))
        if distance < WIDTH + 0.15:  # the end edge of the walkway
            form.vertex_attributes(vertex, ["is_support", "z"], [True, feet[foot][2]])
    form.update_boundaries()
    return skeleton, form


def thrust_network(lines, zmax=2.2):
    """compas_skeleton pattern of the graph, then TNA as in step 3. Returns the skeleton, form, force and scale. The
    height of every foot is the z of its leaf of the graph (0 on the ground), and `zmax` the height of the crown. Where
    the pull at the nodes is too strong, for horizontal equilibrium (more than 5 degrees off) or for a walkway at least
    WALK wide (or 60 % as wide as without the pull, around an opening), pull and cables are softened."""
    plan = [Line([*line.start[:2], 0], [*line.end[:2], 0]) for line in lines]
    skeleton, pattern = form_diagram(lines)
    plain = pattern.copy()  # the free edges relaxed as before, without the pull: how narrow the walkways are anyway
    relax(plain, plan, 0.0, STIFF / 4)
    walk = min(WALK / 2, 0.6 * narrowest(plain, plan))
    for pull, stiff in ((PULL, STIFF), (PULL / 2, STIFF), (PULL / 4, STIFF), (PULL / 8, STIFF / 2), (0.0, STIFF / 4)):
        form = pattern.copy()
        relax(form, plan, pull, stiff)
        for edge in form.edges():
            form.edge_attribute(edge, "q", 1.0)
        force = ForceDiagram.from_formdiagram(form)
        for edge in form.edges_where(_is_edge=True):
            form.edge_attribute(edge, "lmin", 0.3 * form.edge_length(edge))
        try:
            for _ in range(40):
                horizontal_nodal(form, force, alpha=95, kmax=200)
                if max(form.edges_attribute("_a", keys=list(form.edges_where(_is_edge=True)))) < 1.0:
                    break  # parallel enough
        except IndexError:  # a pull that folds the form diagram has no force diagram: soften it
            continue
        if max(form.edges_attribute("_a", keys=list(form.edges_where(_is_edge=True)))) < 5 and narrowest(form, plan) > walk:
            break
    form, scale = vertical_from_zmax(form, zmax, density=15.0, kmax=300)
    return skeleton, form, force, scale


results = {name: thrust_network(lines) for name, lines in graphs.items()}
for name, (skeleton, form, force, scale) in results.items():
    edges = list(form.edges_where(_is_edge=True))
    print(f"4. {name}: {len(graphs[name])} lines, {skeleton.pattern.number_of_faces()} quads, {len(list(form.vertices_where(is_support=True)))} supports, largest angle {max(form.edges_attribute('_a', keys=edges)):.2f} deg, force scale {scale:.2f}")

# viewer: the nine thrust networks on a grid, each above its spine graph, every edge coloured by its horizontal force
# on one ramp for all nine
if SHOW:
    from compas_viewer import Viewer

    def ramp(i):
        i = min(1.0, i)
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    forces = {}
    for name, (skeleton, form, force, scale) in results.items():
        forces[name] = [scale * force.edge_length(edge) for edge in force.ordered_edges(form)]
    low = min(min(h) for h in forces.values())
    high = np.percentile(np.hstack(list(forces.values())), 99)
    print(f"horizontal forces from {low:.2f} kN (blue) to {high:.2f} kN (red, 99th percentile)")

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.view = "ortho"  # orthographic: the camera distance is half the width in view
    spacing, floor = 22.0, -1.0
    for k, (name, (skeleton, form, force, scale)) in enumerate(results.items()):
        move = Translation.from_vector([spacing * (k % 3), -spacing * (k // 3), 0])
        group = viewer.scene.add_group(name=name)
        for line in graphs[name]:
            group.add(Line([*line.start[:2], floor], [*line.end[:2], floor]).transformed(move), linecolor=Color.black(), linewidth=3)
        for edge, h in zip(form.edges_where(_is_edge=True), forces[name]):
            group.add(Line(*form.edge_coordinates(edge)).transformed(move), linecolor=ramp((h - low) / (high - low)), linewidth=2)
    rows = (len(results) + 2) // 3
    middle, half = [spacing, -spacing * (rows - 1) / 2 + 0.1 * spacing, 0], 1.56 * spacing
    viewer.renderer.camera.target = middle
    viewer.renderer.camera.position = [middle[0], middle[1] - 0.8 * half, 0.6 * half]
    viewer.show()
