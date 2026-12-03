"""Force density method, step 2: loads turn the saddle into a dome (Linkwitz 2014, Fig. 6.7).

The net of step 1 with q_edge : q_interior = 5 : 1 gets the same vertical load p_z on every free node: 0, 0.1, 0.2 and
0.5. Under no load the net is a saddle (anticlastic); as the load grows the net bulges into a dome (synclastic). The
load points up: read upside down, the hanging net becomes a compression shell. One linear solve per load, edges
coloured by force on the scale of their own net (blue low, red high), supports blue.

    pip install compas compas_fd compas_viewer
    python 02_loads.py
"""
import os
import runpy

from compas.colors import Color
from compas.geometry import Line
from compas.geometry import Point
from compas_fd.solvers import fd_numpy

HERE = os.path.dirname(os.path.abspath(__file__))
SHOW = globals().get("SHOW", True)

step = runpy.run_path(os.path.join(HERE, "01_force_density_ratios.py"), init_globals={"SHOW": False})
vertices, edges, fixed, on_boundary = step["vertices"], step["edges"], step["fixed"], step["on_boundary"]
size, height = step["size"], step["height"]
loads_z = [0.0, 0.1, 0.2, 0.5]

# equilibrium: one linear solve per load, the force densities of the 5 : 1 net
q = [5.0 if boundary else 1.0 for boundary in on_boundary]
results = []
for p_z in loads_z:
    loads = [[0.0, 0.0, 0.0 if u in fixed else p_z] for u in range(len(vertices))]
    result = fd_numpy(vertices=vertices, fixed=fixed, edges=edges, forcedensities=q, loads=loads)
    results.append(result)
    z = result.vertices[:, 2]
    print(f"p_z = {p_z:g}   z {z.min():.2f} to {z.max():.2f}   forces {result.forces.min():.2f} to {result.forces.max():.2f}")

# viewer: the four nets side by side, each edge coloured by its force on the scale of its net
if SHOW:
    from compas_viewer import Viewer

    def ramp(i):
        """compas Color.from_i, blue low to red high, its bright yellow darkened a little so it reads on white."""
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    gap = 1.35 * size
    viewer = Viewer()
    viewer.renderer.camera.fov = 14
    viewer.renderer.camera.target = [1.5 * gap + size / 2, size / 2, height / 2]
    viewer.renderer.camera.position = [1.5 * gap + size / 2 + 1.1 * size, -10.5 * size, 6.8 * size]
    for k, result in enumerate(results):
        group = viewer.scene.add_group(name=f"p_z = {loads_z[k]:g}")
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
    viewer.show()
