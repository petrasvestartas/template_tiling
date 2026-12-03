"""Step 2 of the Armadillo vault: the published thrust network of step 1 placed on the 399 as-built stones.

The stones are compas_dem/data/armadillo.obj (Block Research Group, compas_dem on GitHub), read from GitHub, or from a
local copy given in ARMADILLO_STONES, into a compas_dem BlockModel as in the compas_dem example
https://blockresearchgroup.github.io/compas_dem/latest/examples/dem_armadillo.html. Three things put the published diagram on them:

- plan: the drawing of Fig. 5 is turned 180 degrees and is 5 % too small against the stones; a similarity fit of its
  46 support nodes onto the bearing edges of the stones gives the turn, the scale and the shift, and the two openings
  then fall on the openings of the stones;
- springing: the stones bear at z 0.38 - 0.42 m on the steel footings (330 - 430 mm high, Block et al., The Structural
  Engineer 2018), where the TNA of the papers has its supports at ground level; every support goes to the bearing
  level of the stones under it;
- loads: the self-weight of the stones, their vertical thickness at each node (a vertical ray through the stones)
  times the plan area of the node times 22.76 kN/m3 (2320 kg/m3, Van Mele et al., IASS 2016).

With the published force densities and the crown on the as-built middle surface, the network still hangs 0.24 m on
average below the middle surface of the stones: the published force diagram is not the as-built shape. Step 3 fits it.
The script leaves `form`, `force`, `stones` and the stone sampling (`zb`, `zt`, `has`) for step 3.

    pip install compas compas_dem compas_tna compas_viewer scipy
    python 02_as_built_stones.py
"""
import os
import runpy

import numpy as np
from compas.colors import Color
from compas.datastructures import Mesh
from compas.files import OBJ
from compas.geometry import Transformation
from compas_dem.elements import Block
from compas_dem.models import BlockModel
from compas_tna.equilibrium import vertical_from_zmax
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
STONES = os.environ.get("ARMADILLO_STONES", "https://raw.githubusercontent.com/BlockResearchGroup/compas_dem/main/data/armadillo.obj")
GAMMA = 22.76                                         # kN/m3, limestone 2320 kg/m3

SHOW = globals().get("SHOW", True)

# step 1: the published form and force diagrams
step1 = runpy.run_path(os.path.join(HERE, "01_tna_form_finding.py"), init_globals={"SHOW": False})
form, force = step1["form"], step1["force"]

# 1. the 399 stones, read as in the compas_dem example dem_armadillo.py: one Block of a BlockModel per stone
obj = OBJ(STONES)
obj.read()
model = BlockModel()
for name, (vertices, faces) in obj.objects.items():
    mesh = Mesh.from_vertices_and_faces(vertices, faces)
    mesh.name = name
    model.add_element(Block.from_mesh(mesh))
stones = [block.modelgeometry for block in model.elements()]
V = np.array(obj.vertices)
triangles = np.array([[f[0], f[i], f[i + 1]] for f in obj.faces for i in range(1, len(f) - 1)])
T = V[triangles]
volume = abs(np.einsum("ij,ij->i", T[:, 0], np.cross(T[:, 1], T[:, 2])).sum()) / 6
print(f"2. stones: {len(stones)}, {volume:.2f} m3, {volume * GAMMA / 9.81:.1f} t, z {V[:, 2].min():.3f} - {V[:, 2].max():.3f} m")

# 2. plan: similarity fit (turn, scale, shift) of the support nodes onto the bearing edges of the stones
supports = list(form.vertices_where(is_support=True))
S = np.array(form.vertices_attributes("xy", keys=supports))
bearing = V[V[:, 2] < V[:, 2].min() + 0.1]
tree = cKDTree(bearing[:, :2])
R, c, t = np.array([[-1.0, 0.0], [0.0, -1.0]]), 1.0, bearing[:, :2].mean(0) + S.mean(0)
for _ in range(100):
    _, nearest = tree.query((c * S @ R.T) + t)
    P, Q = S - S.mean(0), bearing[nearest, :2] - bearing[nearest, :2].mean(0)
    U, s, Wt = np.linalg.svd(P.T @ Q)
    R = (U @ Wt).T
    c = s.sum() / (P**2).sum()
    t = bearing[nearest, :2].mean(0) - c * R @ S.mean(0)
distance, _ = tree.query((c * S @ R.T) + t)
M = np.eye(4)
M[:2, :2], M[:2, 3] = c * R, t
form.transform(Transformation.from_matrix(M.tolist()))
print(f"   plan: turn {np.degrees(np.arctan2(R[1, 0], R[0, 0])):.1f} deg, scale {c:.3f}, supports to stones {np.sqrt((distance**2).mean()):.2f} m rms")

# 3. springing: every support on the bearing level of the three stone corners next to it
for v in supports:
    _, nearest = tree.query(form.vertex_attributes(v, "xy"), k=3)
    form.vertex_attribute(v, "z", float(bearing[nearest, 2].mean()))
for v in form.vertices_where(is_support=False):
    form.vertex_attribute(v, "z", 0.0)


# 4. the stones at every node: lowest and highest hit of a vertical ray (intrados, extrados), nan where it misses
def ray(xy):
    a, b, c_ = T[:, 0], T[:, 1], T[:, 2]
    e1, e2 = (b - a)[:, :2], (c_ - a)[:, :2]
    det = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    det = np.where(np.abs(det) < 1e-12, np.nan, det)
    d = xy[:, None, :] - a[None, :, :2]
    u = (d[..., 0] * e2[:, 1] - d[..., 1] * e2[:, 0]) / det
    w = (e1[:, 0] * d[..., 1] - e1[:, 1] * d[..., 0]) / det
    inside = (u >= 0) & (w >= 0) & (u + w <= 1)
    z = a[:, 2] + u * (b - a)[:, 2] + w * (c_ - a)[:, 2]
    with np.errstate(invalid="ignore"):
        low, high = np.where(inside, z, np.inf).min(1), np.where(inside, z, -np.inf).max(1)
    return np.where(np.isfinite(low), low, np.nan), np.where(np.isfinite(high), high, np.nan)


vertices = list(form.vertices())
XY = np.array(form.vertices_attributes("xy"))
zb, zt = ray(XY)
is_free = np.array([not form.vertex_attribute(v, "is_support") for v in vertices])
has = is_free & np.isfinite(zb) & (zt - zb > 0.02) & (zt - zb < 0.4)  # one stone layer, not an edge or a steep leg wall
zmid = (zb + zt) / 2

# 5. loads: vertical stone thickness (nearest sampled node where the ray misses) x plan area x unit weight
thickness = np.where(has, zt - zb, np.nan)
_, nearest = cKDTree(XY[has]).query(XY)
thickness = thickness[has][nearest]
k_i = form.vertex_index()
area = np.zeros(len(vertices))
for face in form.faces_where(_is_loaded=True):
    loop = form.face_vertices(face)
    x, y = XY[[k_i[v] for v in loop]].T
    for v in loop:
        area[k_i[v]] += 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) / len(loop)
load = GAMMA * thickness * area
for v in vertices:
    form.vertex_attributes(v, ["px", "py", "pz", "t"], [0.0, 0.0, float(load[k_i[v]]), 0.0])
print(f"   loads: thickness {thickness.min():.2f} - {thickness.max():.2f} m, plan {area.sum():.1f} m2, self-weight {load.sum():.1f} kN")

# 6. published force densities, crown on the as-built middle surface
crown = float(np.nanmax(zmid[has]))
form, scale = vertical_from_zmax(form, crown, kmax=300, xtol=1e-4, rtol=1e-6, density=0.0)
z = np.array(form.vertices_attribute("z"))
deviation = (z - zmid)[has]
inside = ((z >= zb) & (z <= zt))[has].mean()
print(f"   published q: crown {crown:.2f} m, network - stone middle {deviation.mean():+.2f} m mean, {np.abs(deviation).max():.2f} m max, {100 * inside:.0f} % of the nodes inside the stones")

# viewer: the stones in grey, the published network coloured by its height off the middle surface of the stones
if SHOW:
    from compas.geometry import Line
    from compas_viewer import Viewer
    from compas_viewer.scene import Tag

    def ramp(i):
        """blue below the stone middle surface, red above, grey on it."""
        return Color.from_i(min(1.0, max(0.0, 0.5 + i / 0.8)))

    viewer = Viewer()
    box = form.aabb()
    viewer.renderer.camera.target = [box.xmin + box.xsize / 2, box.ymin + box.ysize / 2, 1.5]
    viewer.renderer.camera.position = [box.xmin + box.xsize / 2, box.ymin - 1.05 * box.ysize, 0.8 * box.ysize]
    group = viewer.scene.add_group(name="stones")
    for stone in stones:
        group.add(stone, facecolor=Color.grey().lightened(50), linecolor=Color.grey(), opacity=0.5)
    network = viewer.scene.add_group(name="published thrust network, height off the stones")
    for u, v in form.edges_where(_is_edge=True):
        i, j = k_i[u], k_i[v]
        e = np.nanmean([z[i] - zmid[i] if has[i] else np.nan, z[j] - zmid[j] if has[j] else np.nan])
        network.add(Line(*form.edge_coordinates((u, v))), linecolor=ramp(0.0 if np.isnan(e) else e), linewidth=2)
    legend = viewer.scene.add_group(name="legend -0.4 - +0.4 m")
    x0, y0, width = box.xmin, box.ymin - 1.0, 0.5 * box.xsize
    for i in range(20):
        legend.add(Line([x0 + width * i / 20, y0, 0.0], [x0 + width * (i + 1) / 20, y0, 0.0]), linecolor=ramp(-0.4 + 0.8 * i / 19), linewidth=8)
    legend.add(Tag("-0.4 m", [x0 - 1.2, y0, 0.0]))
    legend.add(Tag("+0.4 m", [x0 + width + 0.1, y0, 0.0]))
    viewer.show()
