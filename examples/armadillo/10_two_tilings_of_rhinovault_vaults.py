"""Step 10: two tilings of RhinoVAULT vaults, staggered courses and the dual blocks of the Materialization chapter.

The vaults are BRG's own RhinoVAULT example sessions (creases, drop-downs, lips; RhinoVAULT manual, examples) and the
Calgary 2025 workshop vault (RhinoVAULT manual, Materialization), read from their session files: the thrust diagram,
its supports and the horizontal force in every edge.

Tiling 1, courses and staggered voussoirs (the Armadillo logic):

1. flow per strip: every strip of the coarse quad pattern either runs across the force (a course) or along it; the
   strip whose crossed edges carry more force per metre of width than its sides wins its quads, decided for the
   whole strip so the courses do not step from quad to quad;
2. one Catmull-Clark split (about 0.5 m quads); children of triangles take the course direction of their neighbours;
3. courses: rows of quads through their flow pairs; every course is cut into runs of two quads, each course offset so
   its head joints miss those of the courses beside it (a staggered bond);
4. the network made smooth (two more levels) and every voussoir offset by half of THICK to both sides.

Tiling 2, the dual blocks of RhinoVAULT's Materialization chapter:

1. the thrust surface (one Catmull-Clark level) split into triangles and remeshed to TARGET, the new vertices pulled
   back onto the smooth surface, all boundary loops fixed;
2. its dual with the boundary, the corners moved onto the supports, the 2-valent straight boundary vertices removed;
3. every face a block: offset along the vertex normals by half of THICK to both sides, the top made flat.

    pip install compas compas_viewer scipy
    python 10_two_tilings_of_rhinovault_vaults.py
"""

import json
from collections import deque
from urllib.request import urlopen

import numpy as np
from compas.datastructures import Mesh
from compas.datastructures.mesh.remesh import trimesh_remesh
from scipy.spatial import cKDTree

THICK = 0.14                                          # m, block thickness
TARGET = 0.55                                         # m, edge length of the remeshed triangles (dual blocks)
ASSETS = "https://raw.githubusercontent.com/BlockResearchGroup/compas-RV/main/gitbook/.gitbook/assets/"
VAULTS = {
    "creases": ASSETS + "examples_creases_8.json",
    "drop-downs": ASSETS + "examples_dropdowns_5.json",
    "lips": ASSETS + "examples_lips_7.json",
    "calgary": ASSETS + "rhinovault_session.json",
}
SHOW = globals().get("SHOW", True)


# 1. a RhinoVAULT session: the thrust diagram, its loaded faces, supports and |force| per edge (cm turned into m)
def load_thrust(url):
    items = json.load(urlopen(url))["scene"]["data"]["items"]
    T = next(i["data"] for i in items if i.get("dtype", "").endswith("ThrustDiagram"))
    keys = list(T["vertex"].keys())
    idx = {int(k): i for i, k in enumerate(keys)}
    X = np.array([[T["vertex"][k].get(a, 0.0) for a in "xyz"] for k in keys], float)
    faces = [[idx[v] for v in vs] for f, vs in T["face"].items() if T["facedata"].get(f, {}).get("_is_loaded", True)]
    supports = [idx[int(k)] for k in keys if T["vertex"][k].get("is_support")]
    force = {}
    for key, d in T["edgedata"].items():
        u, v = (int(x) for x in key.strip("()").split(","))
        if u in idx and v in idx:
            force[(idx[u], idx[v])] = force[(idx[v], idx[u])] = abs(d.get("_f", 0.0))
    used = sorted({v for f in faces for v in f})
    remap = {v: i for i, v in enumerate(used)}
    X = X[used]
    faces = [[remap[v] for v in f] for f in faces]
    supports = [remap[v] for v in supports if v in remap]
    force = {(remap[a], remap[b]): f for (a, b), f in force.items() if a in remap and b in remap}
    scale = 0.01 if np.ptp(X[:, :2], axis=0).max() > 100 else 1.0
    return X * scale, faces, supports, force


# 2. smooth surfaces and voussoir solids (as in step 9)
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




# 3. the two tilings
def face_flux(X, faces, force):
    r = {}
    for fi, f in enumerate(faces):
        if len(f) != 4:
            continue
        L = [np.linalg.norm(X[f[(k + 1) % 4], :2] - X[f[k], :2]) for k in range(4)]
        F = [force.get((f[k], f[(k + 1) % 4]), 0.0) for k in range(4)]
        a = (F[0] + F[2]) / max(L[1] + L[3], 1e-9)
        b = (F[1] + F[3]) / max(L[0] + L[2], 1e-9)
        r[fi] = np.log((a + 1e-9) / (b + 1e-9))  # > 0: flow along edges 0, 2
    return r


def quad_strips(faces):
    """All strips of a quad mesh: (faces in order, parity of the crossed pair in each face)."""
    ef = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            ef.setdefault(frozenset((f[k], f[(k + 1) % len(f)])), []).append(fi)
    seen, strips = set(), []
    for fi, f in enumerate(faces):
        if len(f) != 4:
            continue
        for p in (0, 1):
            if (fi, p) in seen:
                continue
            seq = [(fi, p)]
            seen.add((fi, p))
            for start in (p, p + 2):
                e, cur, chain = frozenset((f[start], f[(start + 1) % 4])), fi, []
                while True:
                    nb = [g for g in ef[e] if g != cur]
                    if not nb or len(faces[nb[0]]) != 4:
                        break
                    g = nb[0]
                    h = faces[g]
                    k = next(k for k in range(4) if frozenset((h[k], h[(k + 1) % 4])) == e)
                    if (g, k % 2) in seen:
                        break
                    seen.add((g, k % 2))
                    chain.append((g, k % 2))
                    cur, e = g, frozenset((h[(k + 2) % 4], h[(k + 3) % 4]))
                seq = chain[::-1] + seq if start == p else seq + chain
            strips.append(seq)
    return strips


def strip_flow(X, faces, force):
    """Flow per quad decided per whole strip of the pattern: a strip whose crossed edges carry the force is a course."""
    r = face_flux(X, faces, force)
    strips = quad_strips(faces)
    score = []
    for seq in strips:
        # crossed pair p of face fi carries the force when r > 0 for p = 0 (edges 0, 2), r < 0 for p = 1
        score.append(np.mean([(r[fi] if p == 0 else -r[fi]) for fi, p in seq]))
    best = {}
    for s, seq in enumerate(strips):
        for fi, p in seq:
            if fi not in best or score[s] > best[fi][0]:
                best[fi] = (score[s], p)
    return {fi: p for fi, (sc, p) in best.items()}


def refine_flow(X, faces, flow, levels=1):
    for _ in range(levels):
        X2, F2 = catmull_clark_step(np.asarray(X, float), [list(f) for f in faces], 35.0)
        fl, c = {}, 0
        for fi, f in enumerate(faces):
            for k in range(len(f)):
                if fi in flow:
                    fl[c] = 0 if k % 2 == flow[fi] else 1
                c += 1
        X, faces, flow = np.asarray(X2), F2, fl
    return X, faces, flow


def course_dir(X, f, p):
    a = (X[f[p]] + X[f[(p + 1) % 4]]) / 2
    b = (X[f[(p + 2) % 4]] + X[f[(p + 3) % 4]]) / 2
    d = b - a
    return d / (np.linalg.norm(d) + 1e-12)


def fill_flow(X, faces, flow):
    """Quads without a flow (children of triangles) take the pair that follows the courses of their neighbours."""
    ef = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            ef.setdefault(frozenset((f[k], f[(k + 1) % len(f)])), []).append(fi)
    todo = [fi for fi, f in enumerate(faces) if len(f) == 4 and fi not in flow]
    while todo:
        rest = []
        for fi in todo:
            f = faces[fi]
            nbs = [g for k in range(4) for g in ef[frozenset((f[k], f[(k + 1) % 4]))] if g != fi and g in flow]
            if not nbs:
                rest.append(fi)
                continue
            D = [course_dir(X, faces[g], flow[g]) for g in nbs]
            sc = [sum(abs(np.dot(course_dir(X, f, p), d)) for d in D) for p in (0, 1)]
            flow[fi] = int(np.argmax(sc))
        if len(rest) == len(todo):
            break
        todo = rest
    return flow


def course_strips(faces, flow):
    """Rows of quads through their flow pairs (the walker of step 9)."""
    ef = {}
    for fi, f in enumerate(faces):
        for k in range(len(f)):
            ef.setdefault(frozenset((f[k], f[(k + 1) % len(f)])), []).append(fi)
    seen, strips = set(), []
    for fi in flow:
        if fi in seen:
            continue
        f = faces[fi]
        p = flow[fi]
        seq = [fi]
        seen.add(fi)
        for start in (p, p + 2):
            e, cur, chain = frozenset((f[start], f[(start + 1) % 4])), fi, []
            while True:
                nb = [g for g in ef[e] if g != cur]
                if not nb or nb[0] in seen or nb[0] not in flow:
                    break
                g = nb[0]
                h = faces[g]
                k = next(k for k in range(4) if frozenset((h[k], h[(k + 1) % 4])) == e)
                if k % 2 != flow[g]:
                    break
                seen.add(g)
                chain.append(g)
                cur, e = g, frozenset((h[(k + 2) % 4], h[(k + 3) % 4]))
            seq = chain[::-1] + seq if start == p else seq + chain
        strips.append(seq)
    return strips, ef


def courses_type(X, faces, supports, force, thick, levels=1):
    flow = strip_flow(X, faces, force)
    X1, F1, fl1 = refine_flow(X, faces, flow, levels)
    fl1 = fill_flow(X1, F1, fl1)
    strips, ef = course_strips(F1, fl1)
    block_of, order = voussoirs(X1, F1, fl1, strips, supports)
    V, F, parent = smooth(X1, F1, 2)
    blocks, N = blocks_from(V, F, parent, block_of, thick)
    strip_of = {fi: s for s, seq in enumerate(strips) for fi in seq}
    beds = [X1[list(e)] for e, fs in ef.items() if len(fs) == 2 and strip_of.get(fs[0]) != strip_of.get(fs[1])]
    return V, F, blocks, beds, len(strips)


def dual_type(X, faces, supports, thick, target=None):
    """RhinoVAULT Materialization: triangles, remeshed, dual with boundary, corners on the supports, blocks."""
    # a smooth surface to remesh on: 2 Catmull-Clark levels of the thrust diagram
    V, F, _ = smooth(X, faces, 2)
    tris = [[f[0], f[i], f[i + 1]] for f in F for i in range(1, len(f) - 1)]
    V1, F1, _ = smooth(X, faces, 1)
    trimesh = Mesh.from_vertices_and_faces(V1.tolist(), [[f[0], f[i], f[i + 1]] for f in F1 for i in range(1, len(f) - 1)])
    bnd = set(v for loop in trimesh.vertices_on_boundaries() for v in loop)
    length = target or np.mean([trimesh.edge_length(e) for e in trimesh.edges()])
    tree = cKDTree(V)
    tri_of = {}
    for t, f in enumerate(tris):
        for v in f:
            tri_of.setdefault(v, []).append(t)
    TV = V[np.array(tris)]

    def project(mesh, k, args):
        for v in mesh.vertices():
            if v in bnd or mesh.is_vertex_on_boundary(v):
                continue
            p = np.array(mesh.vertex_coordinates(v))
            _, i = tree.query(p)
            best = None
            for t in tri_of[i]:
                a, b, c = TV[t]
                n = np.cross(b - a, c - a); n /= np.linalg.norm(n)
                q = p - np.dot(p - a, n) * n
                d = np.linalg.norm(q - p)
                if best is None or d < best[0]:
                    best = (d, q)
            mesh.vertex_attributes(v, "xyz", best[1].tolist())

    # boundary: the smooth boundary of the refined surface, sampled at the target length
    trimesh_remesh(trimesh, length, kmax=300, tol=0.1, allow_boundary_split=False, fixed=list(bnd), callback=project)
    dual = trimesh.dual(include_boundary=True)
    # corners onto the supports
    keys = list(dual.vertices())
    P = np.array([dual.vertex_coordinates(v) for v in keys])
    dtree = cKDTree(P)
    corners = set()
    for s in supports:
        _, i = dtree.query(X[s])
        dual.vertex_attributes(keys[i], "xyz", X[s].tolist())
        corners.add(keys[i])
    # simplification: 2-valent straight boundary vertices go
    for v in list(dual.vertices_on_boundary()):
        if v in corners or not dual.has_vertex(v) or dual.vertex_degree(v) != 2:
            continue
        a, b = dual.vertex_neighbors(v)
        e0 = np.subtract(dual.vertex_coordinates(a), dual.vertex_coordinates(v))
        e1 = np.subtract(dual.vertex_coordinates(b), dual.vertex_coordinates(v))
        ang = np.degrees(np.arccos(np.clip(np.dot(e0, e1) / np.linalg.norm(e0) / np.linalg.norm(e1), -1, 1)))
        if abs(ang - 180) > 30 or np.linalg.norm(e0) + np.linalg.norm(e1) > 1.3 * length:
            continue
        try:
            nb = a if dual.has_edge((v, a)) else b
            dual.collapse_edge((v, nb), t=1, allow_boundary=True)
        except Exception:
            pass
    # blocks: each face offset along vertex normals, flat top (best-fit plane), as in 010_blocks
    blocks = []
    normals = {}
    for v in dual.vertices():
        n = np.array(dual.vertex_normal(v))
        normals[v] = n if n[2] >= 0 else -n
    for f in dual.faces():
        vs = dual.face_vertices(f)
        mid = np.array([dual.vertex_coordinates(v) for v in vs])
        N = np.array([normals[v] for v in vs])
        bot, top = mid - N * thick / 2, mid + N * thick / 2
        c = top.mean(0)
        _, _, vt = np.linalg.svd(top - c)
        n = vt[2]
        flat = np.array([b + np.dot(c - b, n) / np.dot(t - b, n) * (t - b) for b, t in zip(bot, top)])
        k = len(vs)
        faces_ = [list(range(k))[::-1], list(range(k, 2 * k))] + [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
        m = Mesh.from_vertices_and_faces(np.vstack([bot, flat]).tolist(), faces_)
        blocks.append((f, m, [flat]))
    return dual, blocks


# 4. every vault: both tilings
results = {}
for name, url in VAULTS.items():
    X, faces, supports, force = load_thrust(url)
    V, F, blocks, beds, courses = courses_type(X, faces, supports, force, THICK)
    dual, dual_blocks = dual_type(X, faces, supports, THICK, TARGET)
    results[name] = V, blocks, dual_blocks
    print(f"{name}: {courses} courses, {len(blocks)} voussoirs | {len(dual_blocks)} dual blocks")

# viewer: one column per vault, the staggered voussoirs above, the dual blocks below
if SHOW:
    from compas.colors import Color
    from compas.geometry import Polyline
    from compas.geometry import Translation
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    black, grey = Color.black(), Color.grey().lightened(70)
    x = 0.0
    for name, (V, blocks, dual_blocks) in results.items():
        middle = (V.min(0) + V.max(0)) / 2
        for title, solids, y in (("staggered voussoirs", blocks, 12.0), ("dual blocks", dual_blocks, -12.0)):
            T = Translation.from_vector([x - V.min(0)[0], y - middle[1], 0.0])
            group = viewer.scene.add_group(name=f"{name}: {title}")
            for _, mesh, loops in solids:
                group.add(mesh.transformed(T), facecolor=grey, show_lines=False)
                for L in loops:
                    group.add(Polyline(np.vstack([L, L[:1]]).tolist()).transformed(T), linecolor=black, linewidth=1.0)
        x += np.ptp(V[:, 0]) + 4.0
    viewer.show()
