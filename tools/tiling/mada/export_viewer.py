"""The MADA vault for the laika web viewer (petrasvestartas.github.io/laika): one scene, mada_vault.pb, with a group per
layer, and its manifest, mada_vault.yaml.

    tna        form_diagram (the plan, z = 0), thrust_network (the same edges at their heights), force_diagram (beside the
               plan, scaled to its depth)
    falsework  profiles (the masonite boards), studs
    tiling     layer_1, layer_2, layer_3, each split by kind (ribs, knots, fills, top): one mesh per tile,
               named as in mada_tiles.obj

Millimetres, z up, as every laika scene. It reads only what the pipeline has written (the TNA JSONs, the fabrication OBJ,
mada_tiles.obj), so export_tiling.export_all calls it at the end of every tiling run and the scene never lags the tiles.
When ~/.aws/credentials has the [r2] profile and a laika checkout is found (LAIKA, or ../laika beside this repository),
the scene is published as the viewer's live scene (laika/bash/view_live.sh), so the page that is open reloads it;
MADA_VIEWER_PUBLISH=0 keeps it local; MADA_VIEWER_PUBLISHER=<script> publishes with that script instead (same arguments).

    python export_viewer.py [tiling_out]        # the scene alone, from the files of the last runs
"""
import json
import os
import subprocess
import sys

from laika_py.color import Color
from laika_py.mesh import Mesh
from laika_py.point import Point
from laika_py.polyline import Polyline
from laika_py.session import Session

import develop_geometry as dg

MM = 1000.0                                   # the pipeline is in metres, the viewer in millimetres
FORCE_GAP = 3.0                               # metres between the plan and the force diagram beside it
SCENE = 'mada_vault'
WELD = 0.003                                  # metres: tile corners closer than this are one corner in the viewer

TNA_COLOUR = {'form_diagram': Color(0.20, 0.20, 0.20), 'thrust_network': Color(0.10, 0.35, 0.75),
              'force_diagram': Color(0.75, 0.15, 0.15)}
FALSEWORK_COLOUR = {'profile': Color(0.86, 0.78, 0.62), 'stud': Color(0.62, 0.45, 0.28)}
KIND_GROUP = {'R': 'ribs', 'K': 'knots', 'F': 'fills', 't': 'top'}  # by the tile name: L1_R..., L2_F..., L3_top...
LAYER_GROUP = {'L1': 'layer_1', 'L2': 'layer_2', 'L3': 'layer_3'}
TILE_COLOUR = {'L1': Color(0.80, 0.45, 0.33), 'L2': Color(0.88, 0.66, 0.46), 'L3': Color(0.93, 0.80, 0.62),
               'L1_F': Color(0.91, 0.63, 0.48), 'L1_K': Color(0.55, 0.27, 0.20), 'L2_K': Color(0.66, 0.42, 0.27)}


# ---------------------------------------------------------------------------------------------- reading
def read_obj(path):
    """Every object of an OBJ by its name (o or g): its vertices and faces, indices local to the object."""
    objects = {}
    vertices = []
    name, faces, used = None, [], []

    def close():
        if name is not None and faces:
            index = {v: i for i, v in enumerate(sorted(used))}
            objects[name] = ([vertices[v] for v in sorted(used)], [[index[v] for v in f] for f in faces])

    with open(path) as f:
        for line in f:
            kind, _, rest = line.partition(' ')
            if kind in ('o', 'g'):
                close()
                name, faces, used = rest.strip(), [], set()
            elif kind == 'v':
                vertices.append([float(x) for x in rest.split()[:3]])
            elif kind == 'f':
                face = [int(token.split('/')[0]) - 1 for token in rest.split()]
                faces.append(face)
                used.update(face)
    close()
    return objects


def diagram_edges(path):
    """The vertices and edges of a compas mesh diagram (FormDiagram, ForceDiagram) from its faces, without the
    edges compas_tna marks as not an edge (the closing lines between supports)."""
    data = json.load(open(path))['data']
    xyz = {int(k): (v['x'], v['y'], v['z']) for k, v in data['vertex'].items()}
    skip = set()
    for key, attributes in data.get('edgedata', {}).items():
        if attributes.get('_is_edge', True) is False:
            u, v = (int(x) for x in key.strip('()').split(','))
            skip.add(frozenset((u, v)))
    edges = set()
    for loop in data['face'].values():
        for u, v in zip(loop, loop[1:] + loop[:1]):
            if frozenset((u, v)) not in skip:
                edges.add(tuple(sorted((u, v))))
    return xyz, sorted(edges)


# ---------------------------------------------------------------------------------------------- scene
def welded(vertices, faces, tolerance=WELD):
    """The mesh with vertices closer than tolerance merged: a cut outline with a sliver edge (two corners a millimetre
    apart) otherwise draws as a short sharp edge in the viewer. Faces left with fewer than three corners are dropped."""
    kept, index = [], []
    for v in vertices:
        match = next((i for i, k in enumerate(kept) if sum((a - b) ** 2 for a, b in zip(v, k)) < tolerance ** 2), None)
        if match is None:
            kept.append(v)
            match = len(kept) - 1
        index.append(match)
    out = []
    for face in faces:
        loop = []
        for v in face:
            if not loop or index[v] != loop[-1]:
                loop.append(index[v])
        if len(loop) > 1 and loop[0] == loop[-1]:
            loop.pop()
        if len(set(loop)) >= 3:
            out.append(loop)
    return kept, out


def add_mesh(session, group, name, vertices, faces, colour):
    mesh = Mesh.from_vertices_and_faces([Point(*(MM * c for c in v)) for v in vertices], faces)
    mesh.name = name
    mesh.set_objectcolor(colour)
    session.add_mesh(mesh, group)


def add_edges(session, group, xyz, edges, colour, place=lambda p: p):
    for u, v in edges:
        line = Polyline([Point(*(MM * c for c in place(xyz[u]))), Point(*(MM * c for c in place(xyz[v])))])
        line.name = f'{group.name}_{u}_{v}'
        line.linecolor = colour
        session.add_polyline(line, group)


def add_tna(session, data):
    tna = session.add_group('tna')
    xyz, edges = diagram_edges(os.path.join(data, 'mada_thrust_network.json'))
    add_edges(session, session.add_group('form_diagram', tna), xyz, edges, TNA_COLOUR['form_diagram'],
              lambda p: (p[0], p[1], 0.0))
    add_edges(session, session.add_group('thrust_network', tna), xyz, edges, TNA_COLOUR['thrust_network'])

    # the force diagram beside the plan, scaled to the plan's depth, its lowest corner level with the plan's
    force, force_edges = diagram_edges(os.path.join(data, 'mada_force_diagram.json'))
    plan_x = [p[0] for p in xyz.values()]
    plan_y = [p[1] for p in xyz.values()]
    fx = [p[0] for p in force.values()]
    fy = [p[1] for p in force.values()]
    scale = (max(plan_y) - min(plan_y)) / max(max(fy) - min(fy), max(fx) - min(fx), 1e-9)
    x0 = max(plan_x) + FORCE_GAP
    add_edges(session, session.add_group('force_diagram', tna), force, force_edges, TNA_COLOUR['force_diagram'],
              lambda p: (x0 + scale * (p[0] - min(fx)), min(plan_y) + scale * (p[1] - min(fy)), 0.0))
    return len(edges), len(force_edges)


def add_falsework(session, fabrication_obj):
    falsework = session.add_group('falsework')
    groups = {'profile': session.add_group('profiles', falsework), 'stud': session.add_group('studs', falsework)}
    count = 0
    for name, (vertices, faces) in read_obj(fabrication_obj).items():
        kind = name.split('_')[0]
        if kind in groups:
            add_mesh(session, groups[kind], name, vertices, faces, FALSEWORK_COLOUR[kind])
            count += 1
    return count


def add_tiling(session, tiles_obj):
    tiling = session.add_group('tiling')
    groups = {layer: session.add_group(name, tiling) for layer, name in LAYER_GROUP.items()}
    kinds = {}
    counts = dict.fromkeys(LAYER_GROUP, 0)
    for name, (vertices, faces) in read_obj(tiles_obj).items():
        layer = name[:2]
        if layer in groups:
            kind = name[:4]
            if kind not in kinds:                    # a sub-layer per kind: ribs, knots, fills
                kinds[kind] = session.add_group(KIND_GROUP.get(kind[3], kind[3]), groups[layer])
            vertices, faces = welded(vertices, faces)
            add_mesh(session, kinds[kind], name, vertices, faces, TILE_COLOUR.get(kind, TILE_COLOUR[layer]))
            counts[layer] += 1
    return counts


def write_manifest(path, pb_name):
    with open(path, 'w') as f:
        f.write('# The MADA ribbed tile vault, written by template_tiling/tools/tiling/mada/export_viewer.py on every\n'
                '# tiling run. One scene; its groups tna, falsework and tiling (layer_1, layer_2,\n'
                '# layer_3, each split into ribs, knots, fills, top) are the layers to switch in the viewer. Millimetres.\n'
                'name: "MADA ribbed tile vault"\n\n'
                'items:\n'
                f'  - file: "pb/{pb_name}"\n'
                '    name: "mada_vault"\n'
                '    at: [0, 0, 0]\n')


# ---------------------------------------------------------------------------------------------- publish
def publish(pb, manifest):
    """The scene as the viewer's live scene, when this machine can: the [r2] credentials and a laika checkout."""
    if os.environ.get('MADA_VIEWER_PUBLISH', '1') == '0':
        return 'off (MADA_VIEWER_PUBLISH=0)'
    script = os.environ.get('MADA_VIEWER_PUBLISHER')     # a script of its own, called as view_live.sh is (a cloud session)
    if not script:
        credentials = os.path.expanduser('~/.aws/credentials')
        if not os.path.exists(credentials) or '[r2]' not in open(credentials).read():
            return 'skipped: no [r2] profile in ~/.aws/credentials'
        laika = os.environ.get('LAIKA', os.path.join(dg.ROOT, '..', 'laika'))
        script = os.path.join(laika, 'bash', 'view_live.sh')
    if not os.path.exists(script):
        return f'skipped: no {script} (set LAIKA to the laika checkout)'
    run = subprocess.run(['bash', script, manifest, pb], capture_output=True, text=True)
    if run.returncode != 0:
        return 'FAILED: ' + (run.stderr or run.stdout).strip().splitlines()[-1]
    return 'published as the live scene'


def export_viewer(tiling_out, data=dg.DATA, fabrication_out=dg.OUT):
    out = os.path.join(tiling_out, 'viewer')
    os.makedirs(out, exist_ok=True)
    session = Session(SCENE)
    form_edges, force_edges = add_tna(session, data)
    walls = add_falsework(session, os.path.join(fabrication_out, 'mada_fabrication.obj'))
    tiles = add_tiling(session, os.path.join(tiling_out, 'mada_tiles.obj'))
    pb = os.path.join(out, SCENE + '.pb')
    manifest = os.path.join(out, SCENE + '.yaml')
    session.pb_dump(pb)
    write_manifest(manifest, SCENE + '.pb')
    status = publish(pb, manifest)
    print(f'viewer scene {pb}: {form_edges} form / {force_edges} force edges, {walls} falsework parts, '
          f'tiles {tiles}; {status}')
    return pb, manifest


if __name__ == '__main__':
    export_viewer(sys.argv[1] if len(sys.argv) > 1 else os.environ.get('MADA_TILING_OUT', os.path.join(dg.ROOT, 'build', 'mada', 'tiling')))
