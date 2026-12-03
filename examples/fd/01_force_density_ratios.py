"""Force density method, step 1: one cable net, four ratios of edge to interior force density (Linkwitz 2014, Fig. 6.6).

A diagonal cable net over a 10 x 10 m square hangs between four corners, two high and two low, with a boundary cable on
every side. The boundary cables get the force density q_edge and the net q_interior; fd_numpy solves the linear
equilibrium once per ratio, 5:1, 2:1, 1:1 and 1:2. The stronger the edges, the flatter their arcs and the wider the
saddle; the weaker, the more the net is pulled to the diagonal between the high corners. Every edge is coloured by its
force on the scale of its own net (blue low, red high), supports blue.

    pip install compas compas_fd compas_viewer
    python 01_force_density_ratios.py
"""
from compas.colors import Color
from compas.geometry import Line
from compas.geometry import Point
from compas_fd.solvers import fd_numpy

SHOW = globals().get("SHOW", True)

n = 16                                                   # lattice steps per side, even
size = 10.0
height = 5.0
ratios = [5.0, 2.0, 1.0, 0.5]                            # q_edge : q_interior, Fig. 6.6 a to d

# net: the nodes of a square lattice with i + j even, joined along the diagonals, a boundary cable on every side
nodes = [(i, j) for i in range(n + 1) for j in range(n + 1) if (i + j) % 2 == 0]
index = {node: k for k, node in enumerate(nodes)}
corners = [(0, 0), (n, 0), (n, n), (0, n)]
vertices = [[i * size / n, j * size / n, height if (i, j) in [(0, 0), (n, n)] else 0.0] for i, j in nodes]
fixed = [index[corner] for corner in corners]
edges, on_boundary = [], []
for i, j in nodes:
    for di, dj in [(1, 1), (1, -1)]:
        if (i + di, j + dj) in index:
            edges.append((index[(i, j)], index[(i + di, j + dj)]))
            on_boundary.append(False)
    for di, dj in [(2, 0), (0, 2)]:
        if (i + di, j + dj) in index and (j in (0, n) if dj == 0 else i in (0, n)):
            edges.append((index[(i, j)], index[(i + di, j + dj)]))
            on_boundary.append(True)

# equilibrium: one linear solve per ratio
results = []
for ratio in ratios:
    q = [ratio if boundary else 1.0 for boundary in on_boundary]
    result = fd_numpy(vertices=vertices, fixed=fixed, edges=edges, forcedensities=q)
    results.append(result)
    forces = result.forces.ravel()
    print(f"q_edge : q_interior = {ratio:g} : 1   forces {forces.min():.2f} to {forces.max():.2f}")

# viewer: the four nets side by side, each edge coloured by its force on the scale of its net
if SHOW:
    from compas_viewer import Viewer

    def ramp(i):
        """compas Color.from_i, blue low to red high, its bright yellow darkened a little so it reads on white."""
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    gap = 1.35 * size
    viewer = Viewer()
    viewer.renderer.camera.fov = 14
    viewer.renderer.camera.target = [1.5 * gap + size / 2, size / 2, height / 3]
    viewer.renderer.camera.position = [1.5 * gap + size / 2 + 1.1 * size, -10.5 * size, 6.8 * size]
    for k, result in enumerate(results):
        group = viewer.scene.add_group(name=f"q_edge : q_interior = {ratios[k]:g} : 1")
        xyz = [[x + k * gap, y, z] for x, y, z in result.vertices.tolist()]
        forces = result.forces.ravel()
        for (u, v), force in zip(edges, forces):
            color = ramp((force - forces.min()) / (forces.max() - forces.min()))
            group.add(Line(xyz[u], xyz[v]), linecolor=color, linewidth=2)
        for u in fixed:
            group.add(Point(*xyz[u]), pointcolor=Color.from_hex("#2a6fdb"), pointsize=14)
        box = [[k * gap, 0, 0], [k * gap + size, 0, 0], [k * gap + size, size, 0], [k * gap, size, 0]]
        for a, b in zip(box, box[1:] + box[:1]):
            group.add(Line(a, b), linecolor=Color.grey().lightened(50), linewidth=1)
        for a in box:
            group.add(Line(a, [a[0], a[1], height]), linecolor=Color.grey().lightened(50), linewidth=1)
    viewer.show()
