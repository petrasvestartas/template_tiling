"""Step 8: the Armadillo discretization method on other form-found vaults, the RhinoVAULT examples.

The courses of the Armadillo vault were made from a rough global subdivision (step 4, FIELD = "patches"; Van Mele et
al., IASS 2016, Fig. 3a; Rippmann et al., AAG 2016, section 3.2; Rippmann and Block, Nexus Network Journal 2018):

1. patches: the vault is divided into a few strips, each between two end curves: a support, a free edge or opening, a
   line where two strips meet, or a point (a corner support, a keystone);
2. course lines: inside a strip a course line is where the distance on the surface to the first end is a given share
   of the sum of the distances to both ends, d1 / (d1 + d2), so it is an offset of the first end next to it and of the
   second next to that; each strip gives only its number of courses and one grading factor (course height growing or
   shrinking from the first end to the second); the course lines cross the force flow;
3. voussoirs: every course is divided along its middle line into voussoirs about W long, head joints square to the
   course lines, staggered: closed courses shift by half a voussoir, open courses start alternately with a whole and
   a half voussoir at the edge; the voussoirs are the surface offset by half of THICK to both sides.

Here the method runs on five form-found vaults of the RhinoVAULT manual
(https://blockresearchgroup.gitbook.io/rhinovault), form found with compas_tna as in the BRG MCP examples:

- cross vault: four webs between the two diagonal ribs; the force runs across each web to the ribs, so the courses
  run from the edge arch to the crown (distance share between the two diagonals), closed by a keystone;
- fan vault: four conoids, each courses round its corner support (distance to the corner) up to where the conoids
  meet at the middle of the free edges; the spandrel in between in rings to a keystone at the centre;
- pillow vault: rings from the supported boundary to a keystone at the crown;
- holes: rings from the supported outer boundary to the open ring, courses lower towards the top;
- funnel shell: rings between the inner and the outer supported ring.

The thrust network of each is made smooth (Catmull-Clark, three levels, boundaries interpolated) before it is cut.
Shown: the strip ends (red) and course lines on the surface (top), the staggered voussoirs (bottom).

    pip install compas compas_tna compas_viewer scipy potpourri3d
    python 08_courses_on_rhinovault_examples.py
"""
from math import cos
from math import radians
from math import sin

import numpy as np
import potpourri3d as pp3d
from compas.colors import Color
from compas.datastructures import Mesh
from compas.geometry import Line
from compas.itertools import pairwise
from compas_tna.diagrams import ForceDiagram
from compas_tna.diagrams import FormDiagram
from compas_tna.equilibrium import horizontal_nodal
from compas_tna.equilibrium import relax_boundary_openings
from compas_tna.equilibrium import vertical_from_zmax
from scipy.spatial import cKDTree

W = 0.5                                               # m, voussoir length along a course
THICK = 0.14                                          # m, voussoir thickness
EPS = 0.004                                           # share at which the end curves are taken (0 and 1 are the ends)
KEYSTONE = 0.8                                        # m, radius of the keystone of the cross vault
SHOW = globals().get("SHOW", True)


# 1. form finding: the RhinoVAULT examples with compas_tna (BRG MCP: tna/06_compas)
def thrust(form):
    m = form.copy(cls=Mesh)
    for f in list(form.faces_where(_is_loaded=False)):
        m.delete_face(f)
    m.remove_unused_vertices()
    return m


def cross():
    form = FormDiagram.create_cross(x_span=(0, 10), y_span=(0, 10), n=10, supports="corners")
    form.update_boundaries()
    for edge in form.edges_where(_is_edge=True):
        (x0, y0, _), (x1, y1, _) = form.edge_coordinates(edge)
        x, y = (x0 + x1) / 2 - 5, (y0 + y1) / 2 - 5
        if x0 != x1 and y0 != y1:
            if max(abs(x), abs(y)) > 1:
                continue
            f = 1
        elif max(abs(x), abs(y)) == 5:
            f = 1
        elif (y0 == y1) == (abs(y) > abs(x)):
            f = 2
        else:
            f = 1e-5
        form.edge_attributes(edge, ["hmin", "hmax"], [f, f])
    force = ForceDiagram.from_formdiagram(form)
    horizontal_nodal(form, force, kmax=3000)
    form, _ = vertical_from_zmax(form, zmax=0.25 * 200**0.5)
    return form


def fan():
    form = FormDiagram.create_fan(x_span=(0, 10), y_span=(0, 10), n_fans=10, n_hoops=10, supports="corners")
    supports = list(form.supports())
    targets = [0.1] * 4
    boundary = form.vertices_on_boundary()
    start = boundary.index(supports[0])
    boundary = boundary[start:-1] + boundary[: start + 1]
    ends = [i for i, v in enumerate(boundary) if v in supports]
    openings = [boundary[i : j + 1] for i, j in pairwise(ends) if j - i > 1]

    def sag(o):
        span = Line(form.vertex_point(o[0]), form.vertex_point(o[-1]))
        return max(form.vertex_point(v).distance_to_line(span) for v in o[1:-1]) / span.length

    relax_boundary_openings(form, supports)
    for _ in range(10):
        sags = [sag(o) for o in openings]
        if all(abs(a - t) < 0.01 for a, t in zip(sags, targets)):
            break
        for a, t, o in zip(sags, targets, openings):
            for e in pairwise(o):
                form.edge_attribute(e, "q", form.edge_attribute(e, "q") * a / t)
        relax_boundary_openings(form, supports)
    form.vertices_attribute("z", 0)
    form.update_boundaries()
    force = ForceDiagram.from_formdiagram(form)
    horizontal_nodal(form, force, kmax=1000)
    form, _ = vertical_from_zmax(form, zmax=0.25 * 200**0.5)
    return form


def ring(inner_support):  # holes (outer ring supported) and funnel shell (both rings)
    n, rings = 22, 5
    V = []
    for j in range(rings + 1):
        r = 1.32 + j * (4.735 - 1.32) / rings
        for i in range(n):
            a = radians(-90 + i * 360 / n)
            V.append([r * cos(a), r * sin(a), 0])
    F = [[j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n] for j in range(rings) for i in range(n)]
    form = FormDiagram.from_mesh(Mesh.from_vertices_and_faces(V, F))
    inner, outer = list(range(n)), list(range(rings * n, (rings + 1) * n))
    form.vertices_attribute("is_support", True, keys=outer + (inner if inner_support else []))
    form.update_boundaries()
    force = ForceDiagram.from_formdiagram(form)
    horizontal_nodal(form, force, kmax=1000)
    form, _ = vertical_from_zmax(form, zmax=1.5)
    if inner_support:
        form.vertices_attribute("z", 3, keys=outer)
        form, _ = vertical_from_zmax(form, zmax=3.5)
    return form


def pillow():
    mesh = Mesh.from_meshgrid(dx=6, nx=6)
    loop = mesh.vertices_on_boundary()[:-1]
    for r in (4, 5):
        ring_ = [mesh.add_vertex(x=3 + r * cos(radians(225 - 15 * i)), y=3 + r * sin(radians(225 - 15 * i)), z=0) for i in range(24)]
        for i in range(24):
            mesh.add_face([loop[i - 1], loop[i], ring_[i], ring_[i - 1]])
        loop = ring_
    form = FormDiagram.from_mesh(mesh)
    form.vertices_attribute("is_support", True, keys=loop)
    relax_boundary_openings(form, loop)
    form.update_boundaries()
    force = ForceDiagram.from_formdiagram(form)
    horizontal_nodal(form, force, kmax=100)
    form, _ = vertical_from_zmax(form, zmax=2)
    return form


# 2. the smooth middle surface
def catmull_clark(V, faces, levels=3, corner_angle=35.0):
    """Catmull-Clark with an interpolating boundary: boundary vertices stay, boundary edges get the 4-point rule
    (Dyn, Levin, Gregory), split at corners (turn > corner_angle)."""
    V = np.asarray(V, float)
    for _ in range(levels):
        V, faces = _step(V, faces, corner_angle)
    return V, faces


def _step(V, faces, corner_angle):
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


def surface(thrust, levels=3):
    """The smooth middle surface: Catmull-Clark subdivision of the thrust network (boundaries interpolated), in triangles."""
    keys = list(thrust.vertices())
    index = {v: i for i, v in enumerate(keys)}
    V0 = [thrust.vertex_coordinates(v) for v in keys]
    faces = [[index[v] for v in thrust.face_vertices(f)] for f in thrust.faces()]
    V, faces = catmull_clark(V0, faces, levels)
    F = [[vs[0], vs[i], vs[i + 1]] for vs in faces for i in range(1, len(vs) - 1)]
    return np.array(V), np.array(F)


# 3. course lines and voussoirs
def boundary_loops(F):
    edges = {}
    for a, b, c in F:
        for i, j in ((a, b), (b, c), (c, a)):
            edges[(i, j)] = edges.get((i, j), 0) + 1
    nxt = {i: j for (i, j) in edges if (j, i) not in edges}
    loops, seen = [], set()
    for s in nxt:
        if s in seen:
            continue
        loop, v = [], s
        while v not in seen:
            seen.add(v)
            loop.append(v)
            v = nxt[v]
        loops.append(loop)
    return loops


def isolines(V, F, u, level, mask, aux=None):
    """Marching triangles of the field u at level, on the triangles where mask is true, chained into polylines."""
    aux = np.zeros(len(V)) if aux is None else aux
    pts, links = {}, {}
    for t in np.nonzero(mask)[0]:
        tri = F[t]
        s = u[tri] - level
        cut = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            i, j = tri[a], tri[b]
            if (s[a] < 0) != (s[b] < 0):
                key = (min(i, j), max(i, j))
                if key not in pts:
                    w = (level - u[i]) / (u[j] - u[i])
                    pts[key] = (V[i] + w * (V[j] - V[i]), aux[i] + w * (aux[j] - aux[i]))
                cut.append(key)
        if len(cut) == 2:
            links.setdefault(cut[0], []).append(cut[1])
            links.setdefault(cut[1], []).append(cut[0])
    lines, seen = [], set()
    starts = [k for k, n in links.items() if len(n) == 1] + list(links)
    for s in starts:
        if s in seen:
            continue
        chain, prev, cur = [s], None, s
        seen.add(s)
        while True:
            nxt = [n for n in links[cur] if n != prev and n not in seen]
            if not nxt:
                break
            prev, cur = cur, nxt[0]
            seen.add(cur)
            chain.append(cur)
        closed = len(chain) > 2 and s in links[cur] and len(links[s]) == 2
        P = np.array([pts[c][0] for c in chain])
        A = np.array([pts[c][1] for c in chain])
        if len(P) > 1:
            lines.append((P, A, closed))
    return lines


def clip(lines, radius):
    """Remove the parts of the lines with aux below radius (the keystone)."""
    out = []
    for P, A, closed in lines:
        if radius <= 0 or A.min() >= radius:
            out.append((P, closed))
            continue
        if closed:  # open the loop where it is inside
            r = int(np.argmin(A))
            P, A = np.roll(P, -r, 0), np.roll(A, -r)
            P, A = np.vstack([P, P[:1]]), np.append(A, A[0])
        keep = A >= radius
        i = 0
        while i < len(P):
            if not keep[i]:
                i += 1
                continue
            j = i
            while j < len(P) and keep[j]:
                j += 1
            seg = [P[k] for k in range(i, j)]
            if i > 0:  # exact cut on the circle
                w = (radius - A[i - 1]) / (A[i] - A[i - 1])
                seg.insert(0, P[i - 1] + w * (P[i] - P[i - 1]))
            if j < len(P):
                w = (radius - A[j - 1]) / (A[j] - A[j - 1])
                seg.append(P[j - 1] + w * (P[j] - P[j - 1]))
            if len(seg) > 1:
                out.append((np.array(seg), False))
            i = j
    return out


def arclength(P, closed):
    Q = np.vstack([P, P[:1]]) if closed else P
    return np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))])


def at(P, closed, s):
    Q = np.vstack([P, P[:1]]) if closed else P
    c = arclength(P, closed)
    s = np.clip(s, 0, c[-1])
    i = np.clip(np.searchsorted(c, s) - 1, 0, len(Q) - 2)
    w = (s - c[i]) / np.maximum(c[i + 1] - c[i], 1e-12)
    return Q[i] + w[:, None] * (Q[i + 1] - Q[i])


def project(P, closed, X):
    """Arc-length parameter of the closest point on the polyline for each point of X."""
    Q = np.vstack([P, P[:1]]) if closed else P
    c = arclength(P, closed)
    A, B = Q[:-1], Q[1:]
    D = B - A
    L2 = np.maximum((D * D).sum(1), 1e-12)
    out, dist = [], []
    for x in np.atleast_2d(X):
        w = np.clip(((x - A) * D).sum(1) / L2, 0, 1)
        C = A + w[:, None] * D
        d = np.linalg.norm(C - x, axis=1)
        i = int(np.argmin(d))
        out.append(c[i] + w[i] * (c[i + 1] - c[i]))
        dist.append(d[i])
    return np.array(out), np.array(dist)


def piece(P, closed, s0, s1):
    """The polyline between arc-length s0 and s1 (closed curves: forwards from s0, wrapping; open: s1 < s0 runs backwards)."""
    c = arclength(P, closed)
    total = c[-1]
    if closed:
        s0 = s0 % total
        s1 = s1 % total
        if s1 <= s0:
            s1 += total
        knots = np.concatenate([c[:-1], c[:-1] + total])
        s = np.concatenate([[s0], knots[(knots > s0) & (knots < s1)], [s1]])
        return at(P, closed, np.where(s > total, s - total, s))
    lo, hi = min(s0, s1), max(s0, s1)
    s = np.array([lo] + [x for x in c if lo < x < hi] + [hi])
    pts = at(P, closed, s)
    return pts if s1 >= s0 else pts[::-1]


def courses(n, grading):
    u = np.arange(n + 1) / n
    return u if abs(grading - 1) < 1e-9 else (grading**u - 1) / (grading - 1)


def voussoirs(V, F, u, region, n, grading, point_lo=None, point_hi=None, aux=None, radius=0.0):
    """Courses between the level sets of u, every course divided into staggered voussoirs of about W.
    Returns a list of (course, lower polyline, upper polyline) and the bed joint lines."""
    levels = courses(n, grading)
    rng = np.random.default_rng(0)
    u = u + 1e-9 * rng.standard_normal(len(u))
    mask = region

    def curves(level):
        return clip(isolines(V, F, u, level, mask, aux), radius)

    bands, beds = [], []
    for k in range(n):
        lo, hi = levels[k], levels[k + 1]
        mid = curves((lo + hi) / 2)
        L0 = None if (k == 0 and point_lo is not None) else curves(max(lo, EPS))
        L1 = None if (k == n - 1 and point_hi is not None) else curves(min(hi, 1 - EPS))
        if 0 < k:
            beds += [P for P, c in (L0 or [])]
        for M, closed in mid:
            if L0 is None or L1 is None:  # a springer or a keystone: one block
                other = L1 if L0 is None else L0
                P = point_lo if L0 is None else point_hi
                if not other:
                    continue
                Q, qc = min(other, key=lambda x: project(x[0], x[1], M[::max(1, len(M) // 5)])[1].mean())
                bands.append((k, np.array([P]), Q, qc))
                continue
            sample = M[np.linspace(0, len(M) - 1, 7).astype(int)]
            A, ac = min(L0, key=lambda x: project(x[0], x[1], sample)[1].mean())
            B, bc = min(L1, key=lambda x: project(x[0], x[1], sample)[1].mean())
            length = arclength(M, closed)[-1]
            m = max(1, int(round(length / W)))
            if closed:
                s = (np.arange(m) + 0.5 * (k % 2)) * length / m
            elif k % 2 == 0 or m == 1:
                s = np.arange(1, m) * length / m
            else:
                s = (np.arange(1, m + 1) - 0.5) * length / m
            cuts = at(M, closed, s)
            ta, _ = project(A, ac, cuts)
            tb, _ = project(B, bc, cuts)
            if not closed:  # the ends of the band: the ends of its bed curves on the side of the middle curve's ends
                ea = project(A, ac, M[[0, -1]])[0]
                eb = project(B, bc, M[[0, -1]])[0]
                ca, cb = arclength(A, ac)[-1], arclength(B, bc)[-1]
                ea = [0.0 if ea[0] < ea[1] else ca, ca if ea[0] < ea[1] else 0.0]
                eb = [0.0 if eb[0] < eb[1] else cb, cb if eb[0] < eb[1] else 0.0]
                ta = np.concatenate([[ea[0]], ta, [ea[1]]])
                tb = np.concatenate([[eb[0]], tb, [eb[1]]])
                for i in range(len(ta) - 1):
                    bands.append((k, piece(A, ac, ta[i], ta[i + 1]), piece(B, bc, tb[i], tb[i + 1]), False))
            else:
                # orientation of the bed curves along the middle curve
                ca, cb = arclength(A, ac)[-1], arclength(B, bc)[-1]
                fa = 1 if len(ta) < 2 or ((ta[1] - ta[0]) % ca) < ca / 2 else -1
                fb = 1 if len(tb) < 2 or ((tb[1] - tb[0]) % cb) < cb / 2 else -1
                if fa < 0:
                    A, ta = A[::-1], project(A[::-1], ac, cuts)[0]
                if fb < 0:
                    B, tb = B[::-1], project(B[::-1], bc, cuts)[0]
                for i in range(len(ta)):
                    j = (i + 1) % len(ta)
                    if len(ta) == 1:
                        bands.append((k, piece(A, ac, ta[0], ta[0] + ca - 1e-6), piece(B, bc, tb[0], tb[0] + cb - 1e-6), False))
                    else:
                        bands.append((k, piece(A, ac, ta[i], ta[j]), piece(B, bc, tb[i], tb[j]), False))
    return bands, beds


def block(V, F, normals, lo, hi, closed_other, thick=THICK):
    """A voussoir between two polylines (or a point and a curve) as a closed mesh: top, bottom, sides."""
    tree = cKDTree(V)

    def nrm(P):
        return normals[tree.query(P)[1]]

    if len(lo) == 1:  # springer or keystone
        outline = np.vstack([lo, hi]) if not closed_other else hi
        if closed_other:
            centre = lo[0]
            tris = [(len(hi), i, (i + 1) % len(hi)) for i in range(len(hi))]
            pts = np.vstack([hi, [centre]])
        else:
            pts = outline
            tris = [(0, i, i + 1) for i in range(1, len(outline) - 1)]
        loop = list(range(len(hi))) if closed_other else list(range(len(outline)))
    else:
        pts = np.vstack([lo, hi[::-1]])
        a, b = len(lo), len(hi)
        # zipper triangulation between the two polylines
        i, j, tris = 0, 0, []
        A = list(range(a))
        B = list(range(a + b - 1, a - 1, -1))
        while i < a - 1 or j < b - 1:
            if j >= b - 1 or (i < a - 1 and np.linalg.norm(pts[A[i + 1]] - pts[B[j]]) < np.linalg.norm(pts[A[i]] - pts[B[j + 1]])):
                tris.append((A[i], A[i + 1], B[j]))
                i += 1
            else:
                tris.append((A[i], B[j + 1], B[j]))
                j += 1
        loop = list(range(len(pts)))
    N = nrm(pts)
    top, bot = pts + N * thick / 2, pts - N * thick / 2
    n = len(pts)
    verts = np.vstack([top, bot])
    faces = [list(t) for t in tris] + [[c + n, b + n, a + n] for a, b, c in tris]
    for i in range(len(loop)):
        p, q = loop[i], loop[(i + 1) % len(loop)]
        faces.append([p, p + n, q + n, q])
    return Mesh.from_vertices_and_faces(verts.tolist(), faces), top[loop]


def vertex_normals(V, F):
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for c in range(3):
        np.add.at(n, F[:, c], fn)
    n /= np.linalg.norm(n, axis=1)[:, None]
    n[n[:, 2] < 0] *= -1
    return n


def share(V, F, A, B):
    solver = pp3d.MeshHeatMethodDistanceSolver(V, F)
    dA = solver.compute_distance_multisource(list(A))
    dB = solver.compute_distance_multisource(list(B))
    return dA / np.maximum(dA + dB, 1e-12), dA, dB, solver


# 4. every example: its strips (field, region, number of courses, grading), course lines and voussoirs
results = {}
for name, make in [("cross vault", cross), ("fan vault", fan), ("pillow vault", pillow), ("holes", lambda: ring(False)), ("funnel shell", lambda: ring(True))]:
    form = make()
    V, F = surface(thrust(form))
    N = vertex_normals(V, F)
    loops = sorted(boundary_loops(F), key=lambda loop: V[loop, 2].mean())  # the supported loop (on the ground) first
    everywhere = np.ones(len(F), bool)
    solver = pp3d.MeshHeatMethodDistanceSolver(V, F)
    bands, beds, ends, points = [], [], [], []
    if name == "cross vault":
        # the webs between the diagonal ribs: share of the (plan) distances to the two diagonals, 11 courses per web
        rib1 = np.nonzero(np.abs(V[:, 0] - V[:, 1]) < 1e-5)[0]
        rib2 = np.nonzero(np.abs(V[:, 0] + V[:, 1] - 10) < 1e-5)[0]
        d1, d2 = np.abs(V[:, 1] - V[:, 0]), np.abs(V[:, 0] + V[:, 1] - 10)
        centre = int(np.argmin(np.linalg.norm(V[:, :2] - 5, axis=1)))
        to_centre = solver.compute_distance(centre)
        bands, beds = voussoirs(V, F, d1 / np.maximum(d1 + d2, 1e-12), everywhere, 11, 1.0, aux=to_centre, radius=KEYSTONE)
        key = clip(isolines(V, F, to_centre, KEYSTONE, everywhere), 0)[0][0]
        bands.append((0, V[[centre]], key, True))
        ends = [V[rib1[np.argsort(V[rib1, 0])]], V[rib2[np.argsort(V[rib2, 0])]], np.vstack([key, key[:1]])]
    elif name == "fan vault":
        # four conoids: rings round each corner up to where they meet at the middle of the free edges, 9 courses;
        # the spandrel between them in 4 rings to a keystone at the centre
        corners = [int(np.argmin(np.linalg.norm(V[:, :2] - p, axis=1))) for p in [(0, 0), (10, 0), (10, 10), (0, 10)]]
        D = np.array([solver.compute_distance(c) for c in corners])
        nearest, near = D.min(0), np.argmin(D, 0)
        R = nearest[loops[0]].max()
        centre = int(np.argmin(np.linalg.norm(V[:, :2] - 5, axis=1)))
        to_centre = solver.compute_distance(centre)
        for i, c in enumerate(corners):
            conoid = np.all(near[F] == i, axis=1) & np.all(nearest[F] < 1.05 * R, axis=1)
            b, e = voussoirs(V, F, D[i] / R, conoid, 9, 0.75, point_lo=V[c])
            bands += b
            beds += e
        spandrel = np.any(nearest[F] > 0.95 * R, axis=1)
        b, e = voussoirs(V, F, (nearest - R) / np.maximum(nearest - R + to_centre, 1e-9), spandrel, 4, 1.0, point_hi=V[centre])
        bands += b
        beds += e
        ends = [P for P, closed in clip(isolines(V, F, nearest, R, everywhere), 0)]
        points = [V[c] for c in corners] + [V[centre]]
    elif name == "pillow vault":
        # rings from the supported circle to a keystone at the crown, 8 courses, lower towards the top
        crown = int(np.argmax(V[:, 2]))
        u = solver.compute_distance_multisource(loops[0])
        u = u / (u + solver.compute_distance(crown))
        bands, beds = voussoirs(V, F, u, everywhere, 8, 0.6, point_hi=V[crown])
        ends, points = [V[loops[0] + loops[0][:1]]], [V[crown]]
    else:
        # rings between the outer support and the open (holes) or supported (funnel shell) inner ring
        d1, d2 = solver.compute_distance_multisource(loops[0]), solver.compute_distance_multisource(loops[-1])
        n, grading = (8, 0.6) if name == "holes" else (9, 1.0)
        bands, beds = voussoirs(V, F, d1 / (d1 + d2), everywhere, n, grading)
        ends = [V[loop + loop[:1]] for loop in loops]
    blocks = [(k,) + block(V, F, N, lo, hi, closed) for k, lo, hi, closed in bands]
    results[name] = V, F, beds, ends, points, blocks
    print(f"{name}: {len(blocks)} voussoirs, {max(k for k, *_ in blocks) + 1} courses per strip at most")

# viewer: one column per example, the strips and course lines above, the voussoirs below
if SHOW:
    from compas.geometry import Point
    from compas.geometry import Polyline
    from compas.geometry import Sphere
    from compas.geometry import Translation
    from compas_viewer import Viewer

    viewer = Viewer()
    viewer.config.renderer.show_grid = False
    red, black = Color.from_rgb255(200, 30, 30), Color.black()
    light, dark = Color.grey().lightened(72), Color.grey().lightened(45)
    for i, (name, (V, F, beds, ends, points, blocks)) in enumerate(results.items()):
        middle = (V.min(0) + V.max(0)) / 2
        top = Translation.from_vector([14.0 * i - middle[0], 7.0 - middle[1], 0.0])
        below = Translation.from_vector([14.0 * i - middle[0], -7.0 - middle[1], 0.0])
        group = viewer.scene.add_group(name=f"{name}: strips and course lines")
        group.add(Mesh.from_vertices_and_faces(V.tolist(), F.tolist()).transformed(top), facecolor=Color.grey().lightened(78), show_lines=False)
        for P in beds:
            group.add(Polyline((P + [0, 0, 0.02]).tolist()).transformed(top), linecolor=black, linewidth=1.5)
        for P in ends:
            group.add(Polyline((P + [0, 0, 0.03]).tolist()).transformed(top), linecolor=red, linewidth=4.0)
        for p in points:
            group.add(Sphere(radius=0.12, point=Point(*p)).transformed(top), facecolor=red, show_lines=False)
        group = viewer.scene.add_group(name=f"{name}: voussoirs")
        for k, mesh, outline in blocks:
            group.add(mesh.transformed(below), facecolor=light if k % 2 == 0 else dark, show_lines=False)
            group.add(Polyline(np.vstack([outline, outline[:1]]).tolist()).transformed(below), linecolor=black, linewidth=1.0)
    viewer.show()
