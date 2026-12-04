"""Force density method, step 3: the Wave of the COMPAS FormFinder manual, three sets of force densities.

The net is the Wave of the manual (https://blockresearchgroup.gitbook.io/compas-fofin, Examples, Wave): a 20 x 20 mesh
grid over 10 x 10 m, five anchors with equal spacing on the sides x = 0 and x = 10, every second one raised 2.644 m. The
same anchors with three sets of force densities: uniform (step 4 of the manual, no clear ridges and valleys), the five
edge loops between opposite anchors q x 10 (step 5, the ridge and valley wave), and q interpolated from five values,
as the force densities of the HiLo roof were interpolated from a few values (Veenendaal et al. 2017, Fig. 8). The same
net is the BRG MCP example `mcp_brg_fd_compas_wave_interpolated`.

    pip install compas compas_fd compas_viewer numpy
    python 03_interpolated_force_densities.py
"""
import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Translation
from compas_fd.solvers import fd_numpy

SHOW = globals().get("SHOW", True)  # False when a later step runs this script for its result

# 1. create a mesh grid: 20 x 20 faces over 10 x 10, as in step 1 of the FormFinder Wave
mesh = Mesh.from_meshgrid(dx=10, nx=20)
index = mesh.vertex_index()
edges = list(mesh.edges())

# 2. identify anchors: five nodes with equal spacing on the two sides x = 0 and x = 10
anchors = [
    vertex
    for vertex in mesh.vertices()
    if mesh.is_vertex_on_boundary(vertex) and mesh.vertex_attribute(vertex, "x") in (0, 10) and mesh.vertex_attribute(vertex, "y") in (0, 2.5, 5, 7.5, 10)
]

# 3. move nodes: every second anchor up in Z, the height of the FormFinder session file
for vertex in anchors:
    if mesh.vertex_attribute(vertex, "y") in (2.5, 7.5):
        mesh.vertex_attribute(vertex, "z", 2.644)

# force densities, three ways:
# - uniform: q = 1 everywhere (step 4 of the Wave);
# - edge loops: the five edge loops between opposite anchors q x 10 (step 5 of the Wave);
# - interpolated: five values, at the four corners and the centre, spread over all edges by inverse distance weighting,
#   as the force densities of the HiLo net were interpolated from a few values (Veenendaal et al. 2017, Fig. 8)
controls = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0], [5.0, 5.0]])
values = np.array([10.0, 1.0, 10.0, 1.0, 0.3])
midpoints = np.array([mesh.edge_midpoint(edge)[:2] for edge in edges])
distance = np.linalg.norm(midpoints[:, None, :] - controls[None, :, :], axis=2) + 1e-9
interpolated = (values / distance**2).sum(axis=1) / (1.0 / distance**2).sum(axis=1)
on_loop = [mesh.vertex_attribute(u, "y") == mesh.vertex_attribute(v, "y") and mesh.vertex_attribute(u, "y") in (0, 2.5, 5, 7.5, 10) for u, v in edges]
variants = {
    "uniform q": [1.0] * len(edges),
    "edge loops q x 10": [10.0 if loop else 1.0 for loop in on_loop],
    "interpolated q": interpolated.tolist(),
}

# 4. to 6. force density method, once per variant
results = []
for name, q in variants.items():
    result = fd_numpy(
        vertices=mesh.vertices_attributes("xyz"),
        fixed=[index[vertex] for vertex in anchors],
        edges=[(index[u], index[v]) for u, v in edges],
        forcedensities=q,
    )
    results.append(result)
    z = result.vertices[:, 2]
    print(f"{name}: z {z.min():.2f} to {z.max():.2f}, forces {result.forces.min():.2f} to {result.forces.max():.2f}")

if SHOW:
    from compas_viewer import Viewer

    def ramp(i):
        """compas Color.from_i, blue low to red high, its bright yellow darkened a little so it reads on white."""
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    # viewer: the three nets side by side, opaque faces, each edge coloured by its force on the scale of its own net
    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.camera.fov = 14
    viewer.renderer.camera.target = [13.5 + 5.0, 5.0, 1.0]
    viewer.renderer.camera.position = [13.5 + 9.0, -78.0, 52.0]
    for k, (name, result) in enumerate(zip(variants, results)):
        net = mesh.copy()
        for vertex in net.vertices():
            net.vertex_attributes(vertex, "xyz", result.vertices[index[vertex]].tolist())
        net.transform(Translation.from_vector([13.5 * k, 0, 0]))
        forces = result.forces.ravel()
        edgecolor = {edge: ramp((force - forces.min()) / (forces.max() - forces.min())) for edge, force in zip(edges, forces)}
        viewer.scene.add(net, name=name, facecolor=Color.grey().lightened(80), edgecolor=edgecolor, linewidth=3, show_points=False)
    viewer.show()
