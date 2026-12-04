"""Force density method, step 2: loads turn the Hypar into a dome (Linkwitz 2014, Fig. 6.7).

The Hypar of step 1 (the COMPAS FormFinder manual's Hypar) with the edge cables q x 5 of the manual gets the same upward
load p_z on every free node: 0, 0.1, 0.2 and 0.5. Under no load the net is a saddle (anticlastic); as the load grows it
bulges into a dome (synclastic). Read upside down, the hanging net becomes a compression shell. One linear solve per
load, edges coloured by force on the scale of their own net (blue low, red high). The same net is the BRG MCP example
`mcp_brg_fd_compas_hypar_loads`.

    pip install compas compas_fd compas_viewer
    python 02_loads.py
"""
import os
import runpy

from compas.colors import Color
from compas.geometry import Translation
from compas_fd.solvers import fd_numpy

SHOW = globals().get("SHOW", True)  # False when a later step runs this script for its result

HERE = os.path.dirname(os.path.abspath(__file__))
step = runpy.run_path(os.path.join(HERE, "01_force_density_ratios.py"), init_globals={"SHOW": False})
mesh, index, edges, anchors = step["mesh"], step["index"], step["edges"], step["anchors"]
centre = next(vertex for vertex in mesh.vertices() if mesh.vertex_attributes(vertex, "xy") == [5.0, 5.0])
loads_z = [0.0, 0.1, 0.2, 0.5]  # the same upward load on every free node

# 5. scale force densities: the boundary edges become edge cables, q x 5
q = [5.0 if mesh.is_edge_on_boundary(edge) else 1.0 for edge in edges]

# 6. force density method, one load at a time: from the hypar (no load) to a dome
results = []
for p_z in loads_z:
    result = fd_numpy(
        vertices=mesh.vertices_attributes("xyz"),
        fixed=[index[vertex] for vertex in anchors],
        edges=[(index[u], index[v]) for u, v in edges],
        forcedensities=q,
        loads=[[0.0, 0.0, 0.0 if vertex in anchors else p_z] for vertex in mesh.vertices()],
    )
    results.append(result)
    print(f"p_z = {p_z:g}   centre z = {result.vertices[index[centre], 2]:.2f}   forces {result.forces.min():.2f} to {result.forces.max():.2f}")

if SHOW:
    from compas_viewer import Viewer

    def ramp(i):
        """compas Color.from_i, blue low to red high, its bright yellow darkened a little so it reads on white."""
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    # viewer: the four nets side by side, opaque faces, each edge coloured by its force on the scale of its own net
    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.camera.fov = 14
    viewer.renderer.camera.target = [1.5 * 13.5 + 5.0, 5.0, 3.0]
    viewer.renderer.camera.position = [1.5 * 13.5 + 16.0, -105.0, 68.0]
    for k, result in enumerate(results):
        net = mesh.copy()
        for vertex in net.vertices():
            net.vertex_attributes(vertex, "xyz", result.vertices[index[vertex]].tolist())
        net.transform(Translation.from_vector([13.5 * k, 0, 0]))
        forces = result.forces.ravel()
        edgecolor = {edge: ramp((force - forces.min()) / (forces.max() - forces.min())) for edge, force in zip(edges, forces)}
        viewer.scene.add(net, name=f"p_z = {loads_z[k]:g}", facecolor=Color.grey().lightened(80), edgecolor=edgecolor, linewidth=3, show_points=False)
    viewer.show()
