"""Force density method, step 3: a few values steer the whole net, as in the HiLo roof (Veenendaal et al. 2017, Fig. 8).

A quad net over a 17 x 8 m plan is held at ten anchors on its boundary, low and high in turn, like a roof that springs
from five supports between raised edges. The edges between the anchors are boundary cables with a higher force density.
In the HiLo roof the force densities of the whole net were interpolated from eleven values; here five values, at the
four corners and the centre, are spread over the interior cables by inverse distance weighting. Left the net with one
uniform force density, right with the interpolated ones: the same anchors, a different roof. Edges coloured by force on
the scale of their own net (blue low, red high), anchors blue.

    pip install compas compas_fd compas_viewer
    python 03_interpolated_force_densities.py
"""
import numpy as np
from compas.colors import Color
from compas.geometry import Line
from compas.geometry import Point
from compas_fd.solvers import fd_numpy

SHOW = globals().get("SHOW", True)

length, width = 17.0, 8.0
nx, ny = 34, 16
q_boundary = 12.0
controls = np.array([[0.0, 0.0], [length, 0.0], [length, width], [0.0, width], [length / 2, width / 2]])
values = np.array([0.5, 8.0, 0.5, 8.0, 0.3])               # q at the four corners and the centre

# net: a quad grid over the plan, boundary nodes in order around it
nodes = [(i, j) for j in range(ny + 1) for i in range(nx + 1)]
index = {node: k for k, node in enumerate(nodes)}
vertices = [[i * length / nx, j * width / ny, 0.0] for i, j in nodes]
edges = [(index[(i, j)], index[(i + 1, j)]) for j in range(ny + 1) for i in range(nx)]
edges += [(index[(i, j)], index[(i, j + 1)]) for j in range(ny) for i in range(nx + 1)]
ring = [(i, 0) for i in range(nx)] + [(nx, j) for j in range(ny)] + [(i, ny) for i in range(nx, 0, -1)] + [(0, j) for j in range(ny, 0, -1)]
on_boundary = [nodes[u] in ring and nodes[v] in ring and (nodes[u][1] == nodes[v][1] in (0, ny) or nodes[u][0] == nodes[v][0] in (0, nx)) for u, v in edges]

# anchors: ten points around the boundary, low supports and high points in turn
anchors = [ring[int(k * len(ring) / 10)] for k in range(10)]
fixed = [index[node] for node in anchors]
for k, node in enumerate(anchors):
    vertices[index[node]][2] = 0.0 if k % 2 == 0 else 4.5

# force densities: uniform, and interpolated from the five control values by inverse distance
midpoints = np.array([[(vertices[u][0] + vertices[v][0]) / 2, (vertices[u][1] + vertices[v][1]) / 2] for u, v in edges])
distance = np.linalg.norm(midpoints[:, None, :] - controls[None, :, :], axis=2) + 1e-9
interpolated = (values[None, :] / distance**2).sum(axis=1) / (1.0 / distance**2).sum(axis=1)
variants = {
    "uniform q = 1": [q_boundary if boundary else 1.0 for boundary in on_boundary],
    "q interpolated from five values": [q_boundary if boundary else q for boundary, q in zip(on_boundary, interpolated)],
}

# equilibrium: one linear solve per variant
results = []
for name, q in variants.items():
    result = fd_numpy(vertices=vertices, fixed=fixed, edges=edges, forcedensities=q)
    results.append(result)
    z = result.vertices[:, 2]
    print(f"{name}: z {z.min():.2f} to {z.max():.2f}, forces {result.forces.min():.2f} to {result.forces.max():.2f}")

# viewer: the two nets side by side, edges coloured by force on the scale of their own net
if SHOW:
    from compas_viewer import Viewer

    def ramp(i):
        """compas Color.from_i, blue low to red high, its bright yellow darkened a little so it reads on white."""
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    gap = 1.25 * length
    viewer = Viewer()
    viewer.renderer.camera.fov = 14
    viewer.renderer.camera.target = [gap / 2 + length / 2, width / 2, 1.5]
    viewer.renderer.camera.position = [gap / 2 + length / 2 + 0.2 * length, -3.9 * length, 2.6 * length]
    for k, (name, result) in enumerate(zip(variants, results)):
        group = viewer.scene.add_group(name=name)
        xyz = [[x + k * gap, y, z] for x, y, z in result.vertices.tolist()]
        forces = result.forces.ravel()
        for (u, v), force in zip(edges, forces):
            group.add(Line(xyz[u], xyz[v]), linecolor=ramp((force - forces.min()) / (forces.max() - forces.min())), linewidth=3)
        for u in fixed:
            group.add(Point(*xyz[u]), pointcolor=Color.from_hex("#2a6fdb"), pointsize=18)
        box = [[k * gap, 0, 0], [k * gap + length, 0, 0], [k * gap + length, width, 0], [k * gap, width, 0]]
        for a, b in zip(box, box[1:] + box[:1]):
            group.add(Line(a, b), linecolor=Color.grey().lightened(50), linewidth=1)
    viewer.show()
