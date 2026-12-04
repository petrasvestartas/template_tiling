"""Force density method, step 1: the Hypar of the COMPAS FormFinder manual, four ratios of edge to net force density.

The net is the Hypar of the manual (https://blockresearchgroup.gitbook.io/compas-fofin, Examples, Hypar): a 10 x 10 mesh
grid over 10 x 10 m, the four corners anchored and two opposite corners raised 5 m. The manual turns the boundary edges
into edge cables by scaling their force density q by "e.g. 5"; here by 5, 2, 1 and 0.5, as Linkwitz shows on a net
with edge cables (Linkwitz 2014, Fig. 6.6). The stronger the edge cables, the less they are pulled in and the wider the
saddle. Every edge is coloured by its force on the scale of its own net (blue low, red high). The same net is the BRG
MCP example `mcp_brg_fd_compas_hypar_ratios`.

    pip install compas compas_fd compas_viewer
    python 01_force_density_ratios.py
"""
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Translation
from compas_fd.solvers import fd_numpy

SHOW = globals().get("SHOW", True)  # False when a later step runs this script for its result

ratios = [5.0, 2.0, 1.0, 0.5]  # q of the boundary edges : q of the net

# 1. create a mesh grid: 10 x 10 faces over 10 x 10, as in step 1 of the FormFinder Hypar
mesh = Mesh.from_meshgrid(dx=10, nx=10)
index = mesh.vertex_index()
edges = list(mesh.edges())

# 2. identify anchors: the corners
anchors = list(mesh.vertices_where(vertex_degree=2))

# 3. move nodes: two opposite corners up in Z
for vertex in anchors:
    if mesh.vertex_attribute(vertex, "x") == mesh.vertex_attribute(vertex, "y"):
        mesh.vertex_attribute(vertex, "z", 5.0)
middle = next(vertex for vertex in mesh.vertices() if mesh.vertex_attributes(vertex, "xy") == [5.0, 0.0])  # middle of a free edge

# 5. and 6. scale the force densities of the boundary edges, one ratio at a time, and find the equilibrium
results = []
for ratio in ratios:
    q = [ratio if mesh.is_edge_on_boundary(edge) else 1.0 for edge in edges]
    result = fd_numpy(
        vertices=mesh.vertices_attributes("xyz"),
        fixed=[index[vertex] for vertex in anchors],
        edges=[(index[u], index[v]) for u, v in edges],
        forcedensities=q,
    )
    results.append(result)
    forces = result.forces.ravel()
    print(f"boundary q : net q = {ratio:g} : 1   free edge pulled in by {result.vertices[index[middle], 1]:.2f}   forces {forces.min():.2f} to {forces.max():.2f}")

if SHOW:
    from compas_viewer import Viewer

    def ramp(i):
        """compas Color.from_i, blue low to red high, its bright yellow darkened a little so it reads on white."""
        return Color.from_i(i).darkened(30 * max(0.0, 1.0 - abs(i - 0.75) / 0.2))

    # viewer: the four nets side by side, opaque faces, each edge coloured by its force on the scale of its own net
    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    viewer.renderer.camera.fov = 14
    viewer.renderer.camera.target = [1.5 * 13.5 + 5.0, 5.0, 2.0]
    viewer.renderer.camera.position = [1.5 * 13.5 + 16.0, -105.0, 68.0]
    for k, result in enumerate(results):
        net = mesh.copy()
        for vertex in net.vertices():
            net.vertex_attributes(vertex, "xyz", result.vertices[index[vertex]].tolist())
        net.transform(Translation.from_vector([13.5 * k, 0, 0]))
        forces = result.forces.ravel()
        edgecolor = {edge: ramp((force - forces.min()) / (forces.max() - forces.min())) for edge, force in zip(edges, forces)}
        viewer.scene.add(net, name=f"{ratios[k]:g} : 1", facecolor=Color.grey().lightened(80), edgecolor=edgecolor, linewidth=3, show_points=False)
    viewer.show()
