"""Step 5 of the Armadillo vault: best-fit TNA as Block Research Group ran it, with the published form diagram fixed.

Rippmann et al. (AAG 2016, 3.1) and Van Mele et al. (IASS 2016, 2.2 - 2.4) describe the procedure: a form diagram laid
out from the target (patches, quads along the imagined force directions, triangulated "to provide additional degrees
of freedom to the force flow"), self-weight from a 5 - 12 cm thickness field, and the best-fit algorithm of Van Mele et
al. (Shell Structures for Architecture, ch. 13) that keeps the form diagram fixed and searches the force densities whose
network is closest to the target. Only the distribution of horizontal forces changes; the target itself "was updated
several times ... to increase local double curvature where needed, and distribute the reaction forces more evenly".

Here the same search runs on the published form diagram as placed on the stones in step 2, with the stones' middle
surface as the target and their weight as the load. The force densities stay reciprocal throughout: q = s q0 + N a,
with N the null space of the horizontal equilibrium of the fixed plan (every free node, and the touchdown D as a
whole, whose force polygon closes). The optimal scale s comes first (ch. 13.4.3), then a damped Gauss-Newton loop on
s and a (ch. 13.5, with exact reciprocity instead of the alternating projection). The viewer shows how the forces
were redistributed: every edge coloured by its fitted force over the scaled published one.

    pip install compas compas_dem compas_tna compas_viewer scipy
    python 05_best_fit_fixed_form.py
"""
import os
import runpy

import numpy as np
from compas.colors import Color
from compas.geometry import Rotation
from compas.matrices import connectivity_matrix
from compas_tna.equilibrium import vertical_from_q
from scipy.linalg import null_space
from scipy.sparse import diags
from scipy.sparse.linalg import splu

HERE = os.path.dirname(os.path.abspath(__file__))
ITERATIONS = 200

SHOW = globals().get("SHOW", True)

# step 2: the published network on the stones, with their self-weight
step2 = runpy.run_path(os.path.join(HERE, "02_as_built_stones.py"), init_globals={"SHOW": False})
form, force, stones = step2["form"], step2["force"], step2["stones"]
zb, zt, zmid, has, load = step2["zb"], step2["zt"], step2["zmid"], step2["has"], step2["load"]
R = step2["R"]
force.transform(Rotation.from_axis_and_angle([0, 0, 1], np.arctan2(R[1, 0], R[0, 0])))  # turned with the form

# 1. the fixed plan: connectivity, horizontal equilibrium of the free nodes and of the touchdown as a whole
k_i = form.vertex_index()
edges = list(form.edges_where(_is_edge=True))
C = connectivity_matrix([(k_i[u], k_i[v]) for u, v in edges], "csr")
fixed = [k_i[v] for v in form.vertices_where(is_support=True)]
free = [i for i in range(form.number_of_vertices()) if i not in set(fixed)]
Ci, Cf = C[:, free], C[:, fixed]
xyz = np.array(form.vertices_attributes("xyz"))
box = form.aabb()
center = np.array([box.xmin + box.xsize / 2, box.ymin + box.ysize / 2])
touchdown = np.zeros(len(xyz))
touchdown[[i for i in fixed if np.linalg.norm(xyz[i, :2] - center) < 3.0]] = 1.0
TD = touchdown @ C.T
dx, dy = C @ xyz[:, 0], C @ xyz[:, 1]
H = np.vstack([(Ci.T @ diags(dx)).toarray(), (Ci.T @ diags(dy)).toarray(), TD * dx, TD * dy])
N = null_space(H)
q0 = np.array(form.edges_attribute("q", keys=edges))
q0 = N @ (N.T @ q0)                                   # the published q, exactly reciprocal
qmin = 1e-3 * np.median(q0)
zfix, p = xyz[fixed, 2], load[free]

# 2. target: the stone middle surface; where a vertical ray misses the stones, a smooth (harmonic) fill
target = np.where(has, zmid, np.nan)
target[fixed] = zfix
unknown = np.flatnonzero(np.isnan(target))
target[unknown] = np.nanmean(zmid[has])
neighbors = [[k_i[n] for n in form.vertex_neighbors(v)] for v in form.vertices()]
for _ in range(500):
    target[unknown] = [target[neighbors[i]].mean() for i in unknown]
target, weight = target[free], np.where(has[free], 1.0, 0.2)


def heights(q):
    lu = splu((Ci.T @ diags(q) @ Ci).tocsc())
    return lu.solve(p - Ci.T @ (q * (Cf @ zfix))), lu


def residual(a):
    q = a[0] * q0 + N @ a[1:]
    z, _ = heights(np.maximum(q, qmin))
    return np.concatenate([weight * (z - target), 50 * np.minimum(q - qmin, 0), 1e-3 * a[1:]])


def jacobian(a):
    q = a[0] * q0 + N @ a[1:]
    z, lu = heights(np.maximum(q, qmin))
    zz = np.zeros(len(xyz))
    zz[free], zz[fixed] = z, zfix
    basis = np.hstack([q0[:, None], N])
    dz = -lu.solve((Ci.T @ diags(C @ zz)) @ basis)
    return np.vstack([weight[:, None] * dz, 50 * (q < qmin)[:, None] * basis, np.hstack([np.zeros((N.shape[1], 1)), 1e-3 * np.eye(N.shape[1])])])


def report(name, q):
    z, _ = heights(q)
    e = (z - target)[has[free]]
    inside = ((z >= zb[free]) & (z <= zt[free]))[has[free]]
    print(f"   {name}: {100 * np.sqrt(np.mean(e**2)):.1f} cm rms off the stone middle surface, {inside.sum()} of {inside.size} nodes inside the stones")


# 3. scale optimisation (ch. 13.4.3): z(s) = a / s + b is linear in 1 / s
lu = splu((Ci.T @ diags(q0) @ Ci).tocsc())
za, zb_ = lu.solve(p), -lu.solve(Ci.T @ (q0 * (Cf @ zfix)))
scale = 1.0 / (np.sum(weight**2 * za * (target - zb_)) / np.sum(weight**2 * za**2))
print(f"5. best fit with the form diagram fixed, {N.shape[1]} independent force densities")
report("published force diagram", q0)
report(f"published force diagram x {scale:.2f}", scale * q0)

# 4. force densities (ch. 13.5), damped Gauss-Newton on s and a
a = np.zeros(1 + N.shape[1])
a[0] = scale
r = residual(a)
damping = 1e-2
for _ in range(ITERATIONS):
    J = jacobian(a)
    JtJ, g = J.T @ J, J.T @ r
    while damping < 1e8:
        step = np.linalg.solve(JtJ + damping * np.diag(np.diag(JtJ) + 1e-12), -g)
        r_new = residual(a + step)
        if r_new @ r_new < r @ r:
            a, r, damping = a + step, r_new, max(damping / 3, 1e-7)
            break
        damping *= 4
q = np.maximum(a[0] * q0 + N @ a[1:], qmin)
report("best-fit force diagram", q)

# 5. the redistribution: fitted over scaled published horizontal force, per edge and summed per support region
ratio = q / (scale * q0)
xy = xyz[:, :2]
midpoints = np.array([(xy[k_i[u]] + xy[k_i[v]]) / 2 for u, v in edges])
supports = xyz[fixed, :2]
S = supports - center
inner = np.linalg.norm(S, axis=1) < 3.0
leg = ~inner & (S[:, 1] > 0)
region = {"A": leg, "B": ~inner & ~leg & (S[:, 0] > 0), "C": ~inner & ~leg & (S[:, 0] < 0), "D": inner}
nearest = np.argmin(np.linalg.norm(midpoints[:, None] - supports[None], axis=2), axis=1)
distance = np.min(np.linalg.norm(midpoints[:, None] - supports[None], axis=2), axis=1)
for name, mask in region.items():
    near = mask[nearest] & (distance < 2.0)
    print(f"   edges within 2 m of {name}: force x {np.median(ratio[near]):.2f} (median), x {np.percentile(ratio[near], 10):.2f} - {np.percentile(ratio[near], 90):.2f}")
far = distance > 4.0
print(f"   edges more than 4 m from a support (the crown and the arches): force x {np.median(ratio[far]):.2f} (median)")

# 6. compas_tna vertical equilibrium and reactions from the fitted q
for edge, q_ in zip(edges, q):
    form.edge_attribute(edge, "q", float(q_))
vertical_from_q(form, scale=1.0, density=0.0, kmax=100, tol=1e-6)
reaction = -np.array(form.vertices_attributes(["_rx", "_ry", "_rz"], keys=list(form.vertices_where(is_support=True))))
published = {"A": 40.2, "B": 45.5, "C": 50.9, "D": 53.7}
for name, mask in region.items():
    rx, ry, rz = reaction[mask].sum(0)
    print(f"   {name}: vertical {rz:5.1f} kN (paper {published[name]}), horizontal {np.hypot(rx, ry):5.1f} kN")

# viewer: the stones and the fitted network, the scaled published and the best-fit force diagrams side by side,
# every edge coloured by fitted / published force: blue where the fit took force out, red where it added force
if SHOW:
    from compas.geometry import Line
    from compas.geometry import Scale
    from compas.geometry import Translation
    from compas_viewer import Viewer
    from compas_viewer.scene import Tag

    def ramp(value):
        """log2 of the ratio, -1 (halved, blue) to +1 (doubled, red), grey at 1."""
        i = 0.5 + 0.5 * np.clip(np.log2(value), -1, 1)
        return Color.from_i(i) if abs(i - 0.5) > 0.05 else Color.grey()

    colors = [ramp(value) for value in ratio]

    def place(q_, x0):
        """the force diagram for q_ (as in step 1), scaled to the plan width and moved to x0."""
        f_k_i = force.vertex_index()
        pairs = [[f_k_i[a_], f_k_i[b_]] for a_, b_ in force.ordered_edges(form)]
        A = np.zeros((2 * len(edges) + 2, 2 * len(f_k_i)))
        b = np.zeros(2 * len(edges) + 2)
        for row, ((i, j), (u, v), qq) in enumerate(zip(pairs, edges, q_)):
            du, dv = (xy[k_i[v]] - xy[k_i[u]]) * qq
            A[2 * row, 2 * j], A[2 * row, 2 * i], b[2 * row] = 1, -1, du
            A[2 * row + 1, 2 * j + 1], A[2 * row + 1, 2 * i + 1], b[2 * row + 1] = 1, -1, dv
        A[-2, 0] = A[-1, 1] = 1
        solution = np.linalg.lstsq(A, b, rcond=None)[0].reshape(-1, 2)
        dual = force.copy()
        for key, i in f_k_i.items():
            dual.vertex_attributes(key, "xy", [solution[i, 1], -solution[i, 0]])
        return dual

    published_dual, fitted_dual = place(scale * q0, 0), place(q, 0)
    size = 0.8 * box.ysize / max(published_dual.aabb().ysize, fitted_dual.aabb().ysize)
    viewer = Viewer()
    group = viewer.scene.add_group(name="stones")
    for stone in stones:
        group.add(stone, facecolor=Color.grey().lightened(50), linecolor=Color.grey(), opacity=0.4)
    network = viewer.scene.add_group(name="best-fit thrust network")
    for (u, v), color in zip(edges, colors):
        network.add(Line(*form.edge_coordinates((u, v))), linecolor=color, linewidth=2)
    x0 = box.xmax + 1.5
    for name, dual in ((f"published x {scale:.2f}", published_dual), ("best fit", fitted_dual)):
        dual_box = dual.aabb()
        move = Translation.from_vector([x0 - size * dual_box.xmin, box.ymin - size * dual_box.ymin, 0.0])
        dual = dual.transformed(move * Scale.from_factors([size, size, size]))
        group = viewer.scene.add_group(name=name)
        for (a_, b_), color in zip(dual.ordered_edges(form), colors):
            group.add(Line(*dual.edge_coordinates((a_, b_))), linecolor=color)
        group.add(Tag(name, [x0 + 0.3 * size * dual_box.xsize, box.ymin + size * dual_box.ysize + 0.6, 0.0]))
        x0 += size * dual_box.xsize + 1.5
    legend = viewer.scene.add_group(name="legend: fitted / published force, 0.5 - 2")
    lx, ly, width = box.xmax + 1.5, box.ymin - 1.0, 0.5 * box.xsize
    for i in range(20):
        legend.add(Line([lx + width * i / 20, ly, 0.0], [lx + width * (i + 1) / 20, ly, 0.0]), linecolor=ramp(2 ** (-1 + 2 * i / 19)), linewidth=8)
    legend.add(Tag("x 0.5", [lx - 1.3, ly, 0.0]))
    legend.add(Tag("x 2", [lx + width + 0.2, ly, 0.0]))
    middle = [(box.xmin + x0) / 2, box.ymin + box.ysize / 2, 1.0]
    viewer.renderer.camera.target = middle
    viewer.renderer.camera.position = [middle[0], middle[1] - 0.8 * (x0 - box.xmin), 0.65 * (x0 - box.xmin)]
    viewer.show()
