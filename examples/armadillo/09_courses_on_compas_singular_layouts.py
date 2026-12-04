"""Step 9: the discretization on new vault topologies, the global subdivision made by compas_singular.

Step 8 draws the strips of every vault by hand. Here they come from compas_singular (Oval, Topology Finding of Patterns
for Structural Design, 2019; fork github.com/petrasvestartas/compas_singular): the plan outline, its holes and its
columns are cut by their skeleton into a coarse quad layout, a few patches meeting at singular points, and every
patch is filled with quads (target QUAD). That quad mesh is the form diagram: compas_tna form finds it (supports on
the support stretches of the outline and on the column rings, the free edges relaxed to a sag of 10 % of their span).

The thrust network then gives the courses directly:

1. flow: in every quad the pair of opposite edges that carries more horizontal force per metre of width is the flow
   pair; the courses cross it, so the bed joints are the other two edges;
2. courses: a course is a row of quads from flow pair to flow pair (a strip of the quad mesh); it ends where the next
   quad's flow turns the other way;
3. voussoirs: every course is cut into runs of two quads; each course picks the offset whose head joints meet the
   fewest head joints of the courses already cut (courses taken from the supports outwards), so the bond staggers;
4. the network is made smooth (Catmull-Clark, two levels, boundaries interpolated) and every voussoir is its quads
   offset by half of THICK to both sides.

Five vaults: four drawn as outlines (a square vault on four corners and a column, a hall on two walls with two
oculi, a pentagon on five corners with an oculus, a three-legged vault with an oculus) and the Calgary 2025 workshop
vault of the RhinoVAULT manual (Materialization: its session file, form found in RhinoVAULT; its 10 x 10 pattern is
split once so the quads are about 45 cm). Shown: the patch lines of the layout (red) and the bed joints on the
network (top), the voussoirs (bottom).

What compas_singular gives: the singular points and the quad mesh in one go, rings round every hole and column,
patches between the singular points. What it does not: it knows nothing of supports or force, so in a patch where
the force runs diagonally (the corners of the column vault, the hall's corners) the flow pair flips from quad to
quad and the courses step; there the layout needs a singular point placed by hand (a point feature, or an edit of
the coarse mesh), as the Armadillo's patches were drawn.

    pip install compas compas_tna compas_viewer scipy
    pip install "compas_singular @ git+https://github.com/petrasvestartas/compas_singular.git"
    python 09_courses_on_compas_singular_layouts.py
"""
import json
import math
from collections import deque
from urllib.request import urlopen

import numpy as np
from compas.datastructures import Mesh
from compas.geometry import Line
from compas.itertools import pairwise
from compas_singular.algorithms import SkeletonDecomposition
from compas_tna.diagrams import ForceDiagram
from compas_tna.diagrams import FormDiagram
from compas_tna.equilibrium import horizontal_nodal
from compas_tna.equilibrium import relax_boundary_openings
from compas_tna.equilibrium import vertical_from_zmax

QUAD = 0.4                                            # m, quad size of the layout's quad mesh (course height)
THICK = 0.14                                          # m, voussoir thickness
CALGARY = "https://raw.githubusercontent.com/BlockResearchGroup/compas-RV/main/gitbook/.gitbook/assets/rhinovault_session.json"
SHOW = globals().get("SHOW", True)


# 1. the outlines, their supports, and the layout + form finding
def circle(c, r, n=48): return [[c[0]+r*math.cos(2*math.pi*i/n), c[1]+r*math.sin(2*math.pi*i/n), 0] for i in range(n)]


def trilobe():
    pts = []
    for k in range(3):
        a = math.radians(90 + 120 * k)
        c = np.array([math.cos(a), math.sin(a)]) * 7.0
        t = np.array([-math.sin(a), math.cos(a)])
        p0, p1 = c - 1.6 * t, c + 1.6 * t
        b = math.radians(90 + 120 * (k + 1))
        q0 = np.array([math.cos(b), math.sin(b)]) * 7.0 - 1.6 * np.array([-math.sin(b), math.cos(b)])
        pts += [p0, p1]
        mid = (p1 + q0) / 2 * 0.62  # concave free edge
        for s in np.linspace(0, 1, 14)[1:-1]:
            pts.append((1 - s) ** 2 * p1 + 2 * s * (1 - s) * mid + s ** 2 * q0)
    return [[x, y, 0] for x, y in pts]


CASES = {
    "column": dict(columns=True, outer=[[0,0,0],[12,0,0],[12,12,0],[0,12,0]], holes=[circle((6, 6), 0.4, 16)], points=[],
                   support=lambda p: min(np.hypot(p[0]-cx, p[1]-cy) for cx in (0,12) for cy in (0,12)) < 2.6 or np.hypot(p[0]-6, p[1]-6) < 0.45),
    "hall": dict(outer=[[0,0,0],[20,0,0],[20,9,0],[0,9,0]], holes=[circle((6.0, 4.5), 1.1, 32), circle((14.0, 4.5), 1.1, 32)], points=[],
                 support=lambda p: p[1] < 1e-6 or p[1] > 9 - 1e-6),
    "pentagon": dict(outer=[[7 * math.cos(math.radians(90 + 72 * k)), 7 * math.sin(math.radians(90 + 72 * k)), 0] for k in range(5)], holes=[circle((0, 0), 1.4, 32)], points=[],
                     support=lambda p: min(np.hypot(p[0] - 7 * math.cos(math.radians(90 + 72 * k)), p[1] - 7 * math.sin(math.radians(90 + 72 * k))) for k in range(5)) < 2.2),
    "trilobe": dict(outer=trilobe(), holes=[circle((0.0, -0.3), 1.2)], points=[],
                    support=lambda p: np.hypot(p[0], p[1]) > 6.95),
}


def layout(c, target=QUAD):
    d = SkeletonDecomposition.from_boundary(c["outer"], inner_boundaries=c["holes"], point_features=c["points"], target_length=0.4, alpha=None)
    coarse = d.coarse_mesh()
    coarse.collect_strips()
    coarse.set_strips_density_target(target)
    dense = coarse.densify()
    return d, coarse, dense


def tna(dense, c, sag_target=0.1, zmax=None):
    V, faces = dense.to_vertices_and_faces(keep_keys=False)
    # pseudo quads at the poles: drop repeated vertices
    clean = []
    for f in faces:
        g = [v for i, v in enumerate(f) if v != f[i - 1]]
        if len(g) >= 3:
            clean.append(g)
    mesh = Mesh.from_vertices_and_faces(V, clean)
    mesh.remove_unused_vertices()
    mesh.unify_cycles()
    if sum(mesh.face_normal(f)[2] for f in mesh.faces()) < 0:
        mesh.flip_cycles()
    form = FormDiagram.from_mesh(mesh)
    poles = [v for v in form.vertices() if any(np.hypot(form.vertex_coordinates(v)[0]-p[0], form.vertex_coordinates(v)[1]-p[1]) < 1e-6 for p in c["points"])]
    bnd = {v for loop in form.vertices_on_boundaries() for v in loop}
    loops = sorted(form.vertices_on_boundaries(), key=len)
    inner = {v for loop in loops[:-1] for v in loop} if c.get("columns") else set()
    supports = [v for v in bnd if c["support"](form.vertex_coordinates(v)) or v in inner] + poles
    form.vertices_attribute("is_support", True, keys=supports)
    # openings: free boundary runs between supports, sag about 10 % of their span
    outer_supports = [v for v in supports if v in bnd]
    openings = []
    for loop in form.vertices_on_boundaries():
        sup = [i for i, v in enumerate(loop[:-1] if loop[0] == loop[-1] else loop) if v in outer_supports]
        ring = loop[:-1] if loop[0] == loop[-1] else loop
        if not sup:
            continue
        for a, b in zip(sup, sup[1:] + [sup[0] + len(ring)]):
            run = [ring[k % len(ring)] for k in range(a, b + 1)]
            if len(run) > 2:
                openings.append(run)

    def sag(run):
        span = Line(form.vertex_point(run[0]), form.vertex_point(run[-1]))
        return max(form.vertex_point(v).distance_to_line(span) for v in run[1:-1]) / span.length

    relax_boundary_openings(form, outer_supports)
    for _ in range(15):
        sags = [sag(r) for r in openings]
        if all(abs(x - sag_target) < 0.01 for x in sags):
            break
        for x, run in zip(sags, openings):
            for e in pairwise(run):
                form.edge_attribute(e, "q", form.edge_attribute(e, "q") * x / sag_target)
        relax_boundary_openings(form, outer_supports)
    form.update_boundaries()
    force = ForceDiagram.from_formdiagram(form)
    horizontal_nodal(form, force, kmax=3000)
    span = np.ptp(np.array(form.vertices_attributes("xy")), axis=0).max()
    form, scale = vertical_from_zmax(form, zmax=zmax or 0.22 * span)
    if c.get("column_height"):
        form.vertices_attribute("z", c["column_height"], keys=list(inner))
        form, scale = vertical_from_zmax(form, zmax=(zmax or 0.22 * span) + 0.5 * c["column_height"])
    return form, supports


def catmull_clark_step(V, faces, corner_angle):
    nv = len(V)
    edge_faces, nxt = {}, {}
    for fi, f in enumerate(faces):
        for a, b in zip(f, f[1:] + f[:1]):
            edge_faces.setdefault((min(a, b), max(a, b)), []).append(fi)
            nxt[(a, b)] = True
    fp = np.array([V[f].mean(0) for f in faces])
    boundary = {e for e, fs in edge_faces.items() if len(fs) == 1}
    # boundary chains, oriented
    bnext = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            if (min(a, b), max(a, b)) in boundary:
                bnext[a] = b
    bprev = {b: a for a, b in bnext.items()}
    corner = set()
    for v, b in bnext.items():
        a = bprev[v]
        d1, d2 = V[v] - V[a], V[b] - V[v]
        c = np.dot(d1, d2) / (np.linalg.norm(d1) * np.linalg.norm(d2))
        if np.degrees(np.arccos(np.clip(c, -1, 1))) > corner_angle:
            corner.add(v)
    eindex, new = {}, list(V) + list(fp)
    base_f = nv
    for e, fs in edge_faces.items():
        a, b = e
        if e in boundary:
            if a in bprev and bprev.get(b) == a:
                p1, p2 = a, b
            else:
                p1, p2 = b, a
            p0 = bprev[p1] if p1 not in corner else None
            p3 = bnext[p2] if p2 not in corner else None
            P1, P2 = V[p1], V[p2]
            P0 = V[p0] if p0 is not None else 2 * P1 - P2
            P3 = V[p3] if p3 is not None else 2 * P2 - P1
            pt = 9 / 16 * (P1 + P2) - 1 / 16 * (P0 + P3)
        else:
            pt = (V[a] + V[b] + fp[fs[0]] + fp[fs[1]]) / 4
        eindex[e] = len(new)
        new.append(pt)
    new = np.array(new)
    # interior vertices
    vf, ve = {}, {}
    for fi, f in enumerate(faces):
        for v in f:
            vf.setdefault(v, []).append(fi)
    for a, b in edge_faces:
        ve.setdefault(a, []).append(b)
        ve.setdefault(b, []).append(a)
    for v in range(nv):
        if v in bnext or v not in vf:
            continue
        n = len(ve[v])
        Q = fp[vf[v]].mean(0)
        R = np.mean([(V[v] + V[w]) / 2 for w in ve[v]], axis=0)
        new[v] = (Q + 2 * R + (n - 3) * V[v]) / n
    out = []
    for fi, f in enumerate(faces):
        k = len(f)
        for i in range(k):
            a, b, p = f[i], f[(i + 1) % k], f[i - 1]
            out.append([a, eindex[(min(a, b), max(a, b))], base_f + fi, eindex[(min(p, a), max(p, a))]])
    return new, out


def network(form):
    """The loaded faces of the form diagram as index lists, coordinates and force per edge."""
    keys = list(form.vertices())
    idx = {v: i for i, v in enumerate(keys)}
    X = np.array([form.vertex_coordinates(v) for v in keys])
    faces = [[idx[v] for v in form.face_vertices(f)] for f in form.faces_where(_is_loaded=True)]
    force = {}
    for u, v in form.edges():
        f = form.edge_attribute((u, v), "_f") or 0.0
        force[(idx[u], idx[v])] = force[(idx[v], idx[u])] = abs(f)
    supports = [idx[v] for v in form.vertices_where(is_support=True)]
    return X, faces, force, supports


def strips_and_courses(X, faces, force, flow=None):
    """Each quad: its flow pair of edges (larger force flux); strips through the flow pairs are the courses."""
    edge_faces = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            e = (min(f[k], f[(k + 1) % len(f)]), max(f[k], f[(k + 1) % len(f)]))
            edge_faces.setdefault(e, []).append(fi)
    given = flow is not None
    flow = {} if flow is None else dict(flow)  # face -> index k of its flow pair
    for fi, f in enumerate(faces):
        if given or len(f) != 4:
            continue
        L = [np.linalg.norm(X[f[(k + 1) % 4], :2] - X[f[k], :2]) for k in range(4)]
        F = [force[(f[k], f[(k + 1) % 4])] for k in range(4)]
        flux0 = (F[0] + F[2]) / max(L[1] + L[3], 1e-9)   # force along edges 0,2 per width
        flux1 = (F[1] + F[3]) / max(L[0] + L[2], 1e-9)
        # the course runs across the flow: its crossed edges are the flow edges
        flow[fi] = 0 if flux0 >= flux1 else 1
    # walk strips: crossing edge pairs
    def opposite(fi, e):
        f = faces[fi]
        for k in range(4):
            if {f[k], f[(k + 1) % 4]} == set(e):
                return (f[(k + 2) % 4], f[(k + 3) % 4]), k % 2
        return None, None
    seen, strips = set(), []
    for fi in flow:
        k = flow[fi]
        if fi in seen:
            continue
        f = faces[fi]
        e0 = (f[k], f[k + 1])
        seq = [fi]
        seen.add(fi)
        for start_edge, direction in ((e0, -1), (opposite(fi, e0)[0], 1)):
            e, cur, chain = start_edge, fi, []
            while True:
                nb = [g for g in edge_faces[(min(e), max(e))] if g != cur]
                if not nb or nb[0] in seen or nb[0] not in flow:
                    break
                g = nb[0]
                e2, par = opposite(g, e)
                if par != flow[g]:  # the neighbour's course runs the other way: the course ends here
                    break
                seen.add(g)
                chain.append((g, e))
                cur, e = g, e2
            seq = [c[0] for c in chain[::-1]] + seq if direction < 0 else seq + [c[0] for c in chain]
        strips.append(seq)
    return flow, strips, edge_faces


def voussoirs(X, faces, flow, strips, supports, every=2):
    """Group the faces of every course strip in runs of `every`, staggered against the neighbouring courses."""
    sup = set(supports)
    # order strips by distance to the supports (graph distance)
    adj = {}
    for f in faces:
        for k in range(len(f)):
            adj.setdefault(f[k], set()).update([f[k - 1], f[(k + 1) % len(f)]])
    dist = {v: 0 for v in sup}
    q = deque(sup)
    while q:
        v = q.popleft()
        for w in adj[v]:
            if w not in dist:
                dist[w] = dist[v] + 1
                q.append(w)
    order = sorted(range(len(strips)), key=lambda s: min(dist.get(v, 1e9) for fi in strips[s] for v in faces[fi]))
    cutverts = set()
    block_of = {}
    nb = 0
    for s in order:
        seq = strips[s]
        # boundary edges between consecutive faces
        shared = []
        for a, b in zip(seq, seq[1:]):
            shared.append(tuple(sorted(set(faces[a]) & set(faces[b]))))
        best = None
        for off in range(every):
            cuts = [i for i in range(len(shared)) if (i + off) % every == every - 1]
            cost = sum(1 for i in cuts for v in shared[i] if v in cutverts)
            if best is None or cost < best[0]:
                best = (cost, off, cuts)
        _, off, cuts = best
        cuts = set(cuts)
        for i in cuts:
            cutverts.update(shared[i])
        for i, fi in enumerate(seq):
            block_of[fi] = nb
            if i in cuts or i == len(seq) - 1:
                nb += 1
    # faces not in a course strip (triangles): join the neighbour block with the longest shared edge
    for fi, f in enumerate(faces):
        if fi in block_of:
            continue
        best = None
        for k in range(len(f)):
            e = {f[k], f[(k + 1) % len(f)]}
            for g, h in enumerate(faces):
                if g in block_of and e <= set(h):
                    L = np.linalg.norm(X[f[k]] - X[f[(k + 1) % len(f)]])
                    if best is None or L > best[0]:
                        best = (L, block_of[g])
        block_of[fi] = best[1] if best else (nb := nb + 1)
    return block_of, order


def smooth(X, faces, levels=2):
    """Catmull-Clark (interpolating boundary) of the network, with the parent face of every child face."""
    V, F = X, [list(f) for f in faces]
    parent = list(range(len(F)))
    for _ in range(levels):
        newp = []
        for fi, f in enumerate(F):
            newp += [parent[fi]] * len(f)
        V, F = catmull_clark_step(np.asarray(V, float), F, 35.0)
        parent = newp
    return np.asarray(V), F, parent


def blocks_from(V, F, parent, block_of, thick):
    """Every block: its child faces, offset along the vertex normals to both sides, with side walls."""
    N = np.zeros_like(V)
    for f in F:
        n = np.cross(V[f[1]] - V[f[0]], V[f[2]] - V[f[0]])
        N[f] += n
    N /= np.linalg.norm(N, axis=1)[:, None]
    N[N[:, 2] < 0] *= -1
    groups = {}
    for ci, p in enumerate(parent):
        groups.setdefault(block_of[p], []).append(ci)
    out = []
    for b, cs in groups.items():
        fs = [F[c] for c in cs]
        vs = sorted({v for f in fs for v in f})
        loc = {v: i for i, v in enumerate(vs)}
        P = V[vs]
        n = len(vs)
        top, bot = P + N[vs] * thick / 2, P - N[vs] * thick / 2
        faces = [[loc[v] for v in f] for f in fs] + [[loc[v] + n for v in f[::-1]] for f in fs]
        count = {}
        for f in fs:
            for k in range(len(f)):
                e = (f[k], f[(k + 1) % len(f)])
                count[e] = count.get(e, 0) + 1
        bnd = [e for e in count if (e[1], e[0]) not in count]
        for a, c in bnd:
            faces.append([loc[a], loc[c], loc[c] + n, loc[a] + n])
        nxt = {a: c for a, c in bnd}
        loops, seen = [], set()
        for a in nxt:
            if a in seen:
                continue
            loop, v = [], a
            while v not in seen and v in nxt:
                seen.add(v)
                loop.append(v)
                v = nxt[v]
            loops.append(top[[loc[v] for v in loop]])
        out.append((b, Mesh.from_vertices_and_faces(np.vstack([top, bot]).tolist(), faces), loops))
    return out, N


def patch_lines(X, faces):
    """The lines of the compas_singular layout in the dense mesh: polyedges from irregular vertices."""
    adj, edge_count = {}, {}
    for f in faces:
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
            edge_count[(min(a, b), max(a, b))] = edge_count.get((min(a, b), max(a, b)), 0) + 1
    bnd = {v for e, c in edge_count.items() if c == 1 for v in e}
    face_of = {}
    for fi, f in enumerate(faces):
        for v in f:
            face_of.setdefault(v, []).append(fi)

    def straight(prev, v):
        # the neighbour of v across from prev (v regular interior: valence 4, opposite edge; boundary: valence 3)
        nbs = adj[v] - {prev}
        share = set()
        for fi in face_of[v]:
            if prev in faces[fi]:
                share |= set(faces[fi])
        cand = [w for w in nbs if w not in share]
        return cand[0] if len(cand) == 1 else None

    irregular = [v for v in adj if (v not in bnd and len(adj[v]) != 4) or (v in bnd and len(adj[v]) not in (2, 3))]
    lines = []
    for s in irregular:
        for w in adj[s]:
            if s in bnd and w in bnd:
                continue
            line, prev, v = [s, w], s, w
            while v not in bnd and len(adj[v]) == 4 and v not in irregular:
                n = straight(prev, v)
                if n is None:
                    break
                prev, v = v, n
                line.append(v)
            lines.append(X[line])
    return lines


# 2. the Calgary vault: the thrust diagram of the RhinoVAULT session (cm), its force per edge
def calgary():
    T = json.load(urlopen(CALGARY))["scene"]["data"]["items"][2]["data"]
    keys = list(T["vertex"].keys())
    idx = {int(k): i for i, k in enumerate(keys)}
    X = np.array([[T["vertex"][k][a] for a in "xyz"] for k in keys]) / 100.0
    faces = [[idx[v] for v in vs] for f, vs in T["face"].items() if T["facedata"].get(f, {}).get("_is_loaded", True)]
    supports = [idx[int(k)] for k in keys if T["vertex"][k].get("is_support")]
    force = {}
    for key, d in T["edgedata"].items():
        u, v = (int(x) for x in key.strip("()").split(","))
        if u in idx and v in idx:
            force[(idx[u], idx[v])] = force[(idx[v], idx[u])] = abs(d.get("_f", 0.0))
    flow, _, _ = strips_and_courses(X, faces, force)
    # one Catmull-Clark level: child k of a quad runs its first edge along the parent's edge k, so it keeps the flow
    X1, faces1 = catmull_clark_step(X, [list(f) for f in faces], 35.0)
    flow1, child = {}, 0
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            if fi in flow:
                flow1[child] = 0 if k % 2 == flow[fi] else 1
            child += 1
    lines = [X[[a, b]] for f in faces for a, b in zip(f, f[1:] + f[:1])]
    return np.asarray(X1), faces1, flow1, supports, lines


# 3. every vault: courses, staggered voussoirs, the smooth solids
results = {}
for name in list(CASES) + ["calgary"]:
    if name == "calgary":
        X, faces, flow, supports, lines = calgary()
        flow, strips, edge_faces = strips_and_courses(X, faces, {}, flow=flow)
    else:
        decomposition, coarse, dense = layout(CASES[name])
        form, _ = tna(dense, CASES[name])
        X, faces, force, supports = network(form)
        flow, strips, edge_faces = strips_and_courses(X, faces, force)
        lines = patch_lines(X, faces)
    block_of, _ = voussoirs(X, faces, flow, strips, supports)
    V, F, parent = smooth(X, faces, 2)
    blocks, _ = blocks_from(V, F, parent, block_of, THICK)
    strip_of = {fi: s for s, seq in enumerate(strips) for fi in seq}
    beds = [X[list(e)] for e, fs in edge_faces.items() if len(fs) == 2 and strip_of.get(fs[0]) != strip_of.get(fs[1])]
    results[name] = V, F, lines, beds, blocks
    print(f"{name}: {len(faces)} quads, {len(strips)} courses, {len(blocks)} voussoirs")

# viewer: one column per vault, the layout and bed joints above, the voussoirs below
if SHOW:
    from compas.colors import Color
    from compas.geometry import Polyline
    from compas.geometry import Translation
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    red, black, grey = Color.from_rgb255(200, 30, 30), Color.black(), Color.grey().lightened(70)
    x = 0.0
    for name, (V, F, lines, beds, blocks) in results.items():
        middle = (V.min(0) + V.max(0)) / 2
        top = Translation.from_vector([x - V.min(0)[0], 12.0 - middle[1], 0.0])
        below = Translation.from_vector([x - V.min(0)[0], -12.0 - middle[1], 0.0])
        x += np.ptp(V[:, 0]) + 4.0
        group = viewer.scene.add_group(name=f"{name}: layout and bed joints")
        triangles = [[f[0], f[i], f[i + 1]] for f in F for i in range(1, len(f) - 1)]
        group.add(Mesh.from_vertices_and_faces(V.tolist(), triangles).transformed(top), facecolor=grey, show_lines=False)
        for P in beds:
            group.add(Polyline((P + [0, 0, 0.03]).tolist()).transformed(top), linecolor=black, linewidth=1.2)
        for P in lines:
            group.add(Polyline((P + [0, 0, 0.05]).tolist()).transformed(top), linecolor=red, linewidth=3.0)
        group = viewer.scene.add_group(name=f"{name}: voussoirs")
        for _, mesh, loops in blocks:
            group.add(mesh.transformed(below), facecolor=grey, show_lines=False)
            for L in loops:
                group.add(Polyline(np.vstack([L, L[:1]]).tolist()).transformed(below), linecolor=black, linewidth=1.0)
    viewer.show()
