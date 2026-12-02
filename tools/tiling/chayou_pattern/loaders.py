"""Loaders for Chaoyu Du's COMPAS 1.x T-meshes and Rhino/Grasshopper materialisation files."""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import re
from typing import Any, Optional
import zlib

import numpy as np
from compas.datastructures import Mesh

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
DATA_DIR = os.path.join(REPO_ROOT, "data", "chayou_tiling_pattern")


@dataclass
class ChayouTMeshData:
    """Parsed Chaoyu Du T-mesh (`tmesh.json` / `tmesh_out.json`) and recovered QuadriFlow quad shell."""

    name: str
    mesh: Mesh
    V: np.ndarray
    F: list[list[int]]
    dimer_faces: list[int]
    monomer_faces: list[int]
    mortar_strip_faces: list[int]
    mortar_corner_faces: list[int]
    duplicates_removed: int
    quad_mesh: Mesh
    quad_V: np.ndarray
    quad_F: list[list[int]]


@dataclass
class MaterialisationData:
    """Parsed geometries and Grasshopper pipeline metadata from `materialisation*.3dm` and `.gh`."""

    funnel_shell: Mesh
    hypar_quad_mesh: Mesh
    hypar_nurbs_grid: list[list[list[float]]]
    hypar_nurbs_info: dict[str, Any]
    dual_voussoirs: list[Mesh]
    gh_pipeline: dict[str, Any]


def _resolve_data_path(name_or_path: str) -> str:
    if os.path.isabs(name_or_path) and os.path.exists(name_or_path):
        return name_or_path
    if os.path.exists(name_or_path):
        return os.path.abspath(name_or_path)
    cand = os.path.join(DATA_DIR, name_or_path)
    if os.path.exists(cand):
        return cand
    raise FileNotFoundError(f"Could not find data file '{name_or_path}' (searched {DATA_DIR})")


def load_chayou_tmesh(
    name_or_path: str = "tmesh.json",
    scale: float = 0.001,
    clean_duplicates: bool = True,
) -> ChayouTMeshData:
    """Load a legacy COMPAS 1.x T-mesh JSON file into COMPAS 2.x `Mesh` + recovered QuadriFlow quad mesh.

    Parameters
    ----------
    name_or_path : str
        Filename inside ``data/chayou_tiling_pattern/`` (e.g. ``"tmesh.json"``, ``"tmesh_out.json"``)
        or an absolute path.
    scale : float
        Coordinate scale factor (default ``0.001`` converts Chaoyu's ``mm`` coordinates to metres).
    clean_duplicates : bool
        If ``True``, strips redundant sub-triangles in ``tmesh.json`` whose 3 vertices are a subset
        of an existing ``deg >= 6`` brick face so the resulting T-mesh is strictly 2-manifold.
    """
    path = _resolve_data_path(name_or_path)
    with open(path, "r", encoding="utf-8") as fp:
        raw = json.load(fp)

    vkeys_sorted = sorted(int(k) for k in raw["vertex"].keys())
    vk_to_idx = {vk: i for i, vk in enumerate(vkeys_sorted)}
    V = np.zeros((len(vkeys_sorted), 3), dtype=np.float64)
    v_fixed = np.zeros(len(vkeys_sorted), dtype=bool)
    for vk in vkeys_sorted:
        vd = raw["vertex"][str(vk)]
        i = vk_to_idx[vk]
        V[i] = [float(vd["x"]) * scale, float(vd["y"]) * scale, float(vd["z"]) * scale]
        v_fixed[i] = bool(vd.get("is_fixed", False))

    raw_faces: list[tuple[int, list[int]]] = []
    for fk_s, fv in sorted(raw["face"].items(), key=lambda kv: int(kv[0])):
        raw_faces.append((int(fk_s), [vk_to_idx[int(u)] for u in fv]))

    big_vsets = [set(fv) for _, fv in raw_faces if len(fv) >= 6]
    F: list[list[int]] = []
    duplicates_removed = 0
    for _, fv in raw_faces:
        if clean_duplicates and len(fv) == 3 and any(set(fv).issubset(bs) for bs in big_vsets):
            duplicates_removed += 1
            continue
        F.append(fv)

    tmesh = Mesh.from_vertices_and_faces(V.tolist(), F)
    for vk in tmesh.vertices():
        tmesh.vertex_attribute(vk, "is_fixed", bool(v_fixed[int(vk)]))

    v_in_dimer = {u for fv in F if len(fv) >= 6 for u in fv}
    dimer_faces: list[int] = []
    monomer_faces: list[int] = []
    mortar_strip_faces: list[int] = []
    mortar_corner_faces: list[int] = []

    for f_idx, fv in enumerate(F):
        if len(fv) >= 6:
            dimer_faces.append(f_idx)
        elif len(fv) == 4:
            if sum(1 for u in fv if u in v_in_dimer) == 0:
                monomer_faces.append(f_idx)
            else:
                mortar_strip_faces.append(f_idx)
        elif len(fv) == 3:
            mortar_corner_faces.append(f_idx)

    # Recover exact underlying manifold QuadriFlow quad mesh via Union-Find mortar contraction
    parent = list(range(len(V)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    brick_f_indices = sorted(dimer_faces + monomer_faces)
    # Estimate characteristic brick-edge length vs short mortar cross-edge length
    sample_brick_lens = []
    for fi in dimer_faces[:30]:
        fv = F[fi]
        if len(fv) == 6:
            for k in range(6):
                sample_brick_lens.append(float(np.linalg.norm(V[fv[(k + 1) % 6]] - V[fv[k]])))
    short_mortar_thresh = 0.64 * float(np.median(sample_brick_lens)) if sample_brick_lens else 0.032

    brick_edges: set[tuple[int, int]] = set()
    for fi in brick_f_indices:
        fv = F[fi]
        for k in range(len(fv)):
            a, b = fv[k], fv[(k + 1) % len(fv)]
            # Deg=9 singular border brick in tmesh.json embeds 3 short mortar edges (< 0.032 m)
            if len(fv) > 6 and float(np.linalg.norm(V[a] - V[b])) < short_mortar_thresh:
                union(a, b)
            else:
                brick_edges.add((min(a, b), max(a, b)))

    for fi in mortar_corner_faces:
        fv = F[fi]
        union(fv[0], fv[1])
        union(fv[1], fv[2])

    for fi in mortar_strip_faces:
        fv = F[fi]
        for k in range(4):
            a, b = fv[k], fv[(k + 1) % 4]
            if (min(a, b), max(a, b)) not in brick_edges:
                union(a, b)

    groups: dict[int, list[int]] = {}
    for fi in brick_f_indices:
        for u in F[fi]:
            groups.setdefault(find(u), []).append(u)
    rep_keys = sorted(groups.keys())
    rep_idx = {r: i for i, r in enumerate(rep_keys)}
    quad_V = np.array([np.mean(V[sorted(set(groups[r]))], axis=0) for r in rep_keys], dtype=np.float64)

    quad_F: list[list[int]] = []
    seen_quads: set[frozenset[int]] = set()

    def _add_unique_quad(q: list[int]) -> None:
        qs = frozenset(q)
        if len(qs) == 4 and qs not in seen_quads:
            seen_quads.add(qs)
            quad_F.append(q)

    for fi in brick_f_indices:
        fv = F[fi]
        rc: list[int] = []
        raw_rep_u: list[int] = []
        for u in fv:
            ri = rep_idx[find(u)]
            if not rc or rc[-1] != ri:
                rc.append(ri)
                raw_rep_u.append(u)
        if len(rc) > 1 and rc[0] == rc[-1]:
            rc.pop()
            raw_rep_u.pop()
        if len(rc) == 4:
            _add_unique_quad(rc)
        elif len(rc) == 6:
            # Split 2:1 brick along its mid-brick cross-chord (collinear side midpoints on uncontracted brick)
            pts6 = V[raw_rep_u]

            def _mid_chord_score(i: int) -> float:
                straight = 0.0
                for k in (i, (i + 3) % 6):
                    d1 = pts6[k] - pts6[(k - 1) % 6]
                    d2 = pts6[(k + 1) % 6] - pts6[k]
                    d1 /= max(float(np.linalg.norm(d1)), 1e-12)
                    d2 /= max(float(np.linalg.norm(d2)), 1e-12)
                    straight += float(np.dot(d1, d2))
                chord_len = float(np.linalg.norm(quad_V[rc[i]] - quad_V[rc[i + 3]]))
                return straight - 4.0 * chord_len

            i0 = max(range(3), key=_mid_chord_score)
            _add_unique_quad([rc[i0], rc[(i0 + 1) % 6], rc[(i0 + 2) % 6], rc[(i0 + 3) % 6]])
            _add_unique_quad([rc[(i0 + 3) % 6], rc[(i0 + 4) % 6], rc[(i0 + 5) % 6], rc[i0]])

    quad_mesh = Mesh.from_vertices_and_faces(quad_V.tolist(), quad_F)
    return ChayouTMeshData(
        name=os.path.basename(path),
        mesh=tmesh,
        V=V,
        F=F,
        dimer_faces=dimer_faces,
        monomer_faces=monomer_faces,
        mortar_strip_faces=mortar_strip_faces,
        mortar_corner_faces=mortar_corner_faces,
        duplicates_removed=duplicates_removed,
        quad_mesh=quad_mesh,
        quad_V=quad_V,
        quad_F=quad_F,
    )


def load_chayou_benchmark_graphs() -> dict[str, Any]:
    """Load Chaoyu Du's 498-quad (`optimal_bricks2.py`) and 830-quad (`optimal_bricks3.py`) dual graphs."""
    path = _resolve_data_path("benchmark_graphs.json")
    with open(path, "r", encoding="utf-8") as fp:
        raw = json.load(fp)
    b2 = {int(k): [int(v) for v in vs] for k, vs in raw["optimal_bricks2_498"]["adj_lists"].items()}
    b3_raw = raw["optimal_bricks3_830"]
    b3 = {int(k): [int(v) for v in vs] for k, vs in b3_raw["adj_lists"].items()}
    return {
        "optimal_bricks2_498": {"adj_lists": b2},
        "optimal_bricks3_830": {
            "adj_lists": b3,
            "border_vertices": [int(v) for v in b3_raw["border_vertices"]],
            "forced_pairs": [(int(a), int(b)) for a, b in b3_raw["forced_pairs"]],
            "gurobi_match_edges": [(int(a), int(b)) for a, b in b3_raw["gurobi_match_edges"]],
        },
    }


def decode_materialisation_gh(path: Optional[str] = None) -> dict[str, Any]:
    """Decompress `materialisation.gh` (raw deflate stream) and extract embedded GhPython scripts."""
    gh_path = _resolve_data_path(path or "materialisation.gh")
    with open(gh_path, "rb") as fp:
        raw = fp.read()
    data = zlib.decompress(raw, -zlib.MAX_WBITS)
    blocks = [b.decode("ascii", errors="ignore").strip() for b in re.findall(rb"[\t\r\n -~]{16,}", data)]
    scripts = []
    seen = set()
    for blk in blocks:
        if any(tok in blk for tok in ("from compas", "mesh_in.dual()", "EPiC Grasshopper")):
            if blk not in seen:
                seen.add(blk)
                scripts.append(blk)
    return {
        "path": gh_path,
        "compressed_bytes": len(raw),
        "decompressed_bytes": len(data),
        "stages": [
            "1. RhinoMesh -> COMPAS Mesh (`Mesh.from_vertices_and_faces`)",
            "2. CGAL Isotropic Remeshing (`compas_cgal.meshing.remesh` via `compas_cloud.Proxy`)",
            "3. Topological Dual Polygonalization (`mesh_in.dual()` -> 5/6/7-gon Voronoi/hex cells)",
            "4. Intrados/Extrados Vertex-Normal Offset (`±0.5 * thickness`)",
            "5. Closed 3D Voussoir Block Lofting (`287` custom polyhedral blocks)",
            "6. EPiC Database Embodied Energy, Water, GHG & Cutting Wastage Assessment",
        ],
        "scripts": scripts,
    }


def _rhino_mesh_to_compas(rmesh: Any, scale: float = 1.0, shift: Optional[np.ndarray] = None, flip: bool = False) -> Mesh:
    vs = np.array(
        [[rmesh.Vertices[i].X, rmesh.Vertices[i].Y, rmesh.Vertices[i].Z] for i in range(len(rmesh.Vertices))],
        dtype=np.float64,
    ) * float(scale)
    if shift is not None:
        vs = vs + np.asarray(shift, dtype=np.float64)
    fs: list[list[int]] = []
    for i in range(len(rmesh.Faces)):
        f = rmesh.Faces[i]
        fv = [int(f[0]), int(f[1]), int(f[2]), int(f[3])] if f[2] != f[3] else [int(f[0]), int(f[1]), int(f[2])]
        if flip:
            fv = fv[::-1]
        fs.append(fv)
    return Mesh.from_vertices_and_faces(vs.tolist(), fs)


def load_materialisation_3dm(
    scale_cm: float = 0.01,
    scale_scene: float = 0.1,
    align_voussoirs: bool = True,
) -> MaterialisationData:
    """Load `materialisation_cm.3dm`, `materialisation.3dm`, and `materialisation.gh` into COMPAS 2.x objects.

    Parameters
    ----------
    scale_cm : float
        Scale applied to `materialisation_cm.3dm` (`Centimeters -> Metres = 0.01`, giving a `3.0 x 3.0 x 1.22 m` shell).
    scale_scene : float
        Scale applied to `materialisation.3dm` (`30 -> 3.0 m` with `0.1`, matching `materialisation_cm.3dm` 1:1).
    align_voussoirs : bool
        If ``True``, shifts the 287 dual voussoirs (`Obj[3..289]`) by `+3.2 m` in X so they align with `funnel_shell`.
    """
    import rhino3dm

    cm_file = rhino3dm.File3dm.Read(_resolve_data_path("materialisation_cm.3dm"))
    # Flip winding of materialisation_cm[0] so outward normals point upward (+Z)
    funnel_shell = _rhino_mesh_to_compas(cm_file.Objects[0].Geometry, scale=scale_cm, flip=True)

    m_file = rhino3dm.File3dm.Read(_resolve_data_path("materialisation.3dm"))
    brep = m_file.Objects[0].Geometry
    nsrf = brep.Surfaces[0].ToNurbsSurface()
    nu, nv = int(nsrf.Points.CountU), int(nsrf.Points.CountV)
    grid: list[list[list[float]]] = []
    for i in range(nu):
        row = []
        for j in range(nv):
            pt = nsrf.Points.GetPoint(i, j)
            row.append([float(pt.X) * scale_scene, float(pt.Y) * scale_scene, float(pt.Z) * scale_scene])
        grid.append(row)
    nurbs_info = {
        "degree_u": int(nsrf.OrderU - 1),
        "degree_v": int(nsrf.OrderV - 1),
        "count_u": nu,
        "count_v": nv,
        "knots_u": [float(nsrf.KnotsU[k]) for k in range(len(nsrf.KnotsU))],
        "knots_v": [float(nsrf.KnotsV[k]) for k in range(len(nsrf.KnotsV))],
    }

    hypar_quad = _rhino_mesh_to_compas(m_file.Objects[1].Geometry, scale=scale_scene, flip=False)
    # Ensure hypar_quad normals point +Z
    if np.mean([hypar_quad.face_normal(f)[2] for f in hypar_quad.faces()]) < 0.0:
        hypar_quad = _rhino_mesh_to_compas(m_file.Objects[1].Geometry, scale=scale_scene, flip=True)

    # Align the 287 dual voussoirs (`x in [-6.17, -3.31]`) to `funnel_shell` (`x in [-3.0, 0.0]`)
    v_shift = np.array([3.2, 0.0, 0.0], dtype=np.float64) if align_voussoirs else None
    voussoirs: list[Mesh] = []
    for idx in range(3, len(m_file.Objects)):
        g = m_file.Objects[idx].Geometry
        if isinstance(g, rhino3dm.Mesh):
            bm = _rhino_mesh_to_compas(g, scale=scale_scene, shift=v_shift, flip=False)
            bm.attributes["block_idx"] = idx - 3
            voussoirs.append(bm)

    return MaterialisationData(
        funnel_shell=funnel_shell,
        hypar_quad_mesh=hypar_quad,
        hypar_nurbs_grid=grid,
        hypar_nurbs_info=nurbs_info,
        dual_voussoirs=voussoirs,
        gh_pipeline=decode_materialisation_gh(),
    )
