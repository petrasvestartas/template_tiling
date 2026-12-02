"""Structural analysis (FEM, DEM, Limit Analysis) and robotic fabrication exporters.

Implements all output formats specified in PoliBrick Table 5 & Fig. 28
(Pourfouladi, Pingaro & Valente, 2025):
  - FEM (.obj)        : Watertight triangulated block meshes (Abaqus, Straus7, Blender)
  - DEM (.txt)        : 3DEC-style polyhedral brick vertex definitions
  - Limit Analysis    : Node coordinates, Hexa8/PolyN element connectivity, and
                        AABB-detected block-to-block contact interface pairs
  - Robotics (.json)  : Course-ordered brick pick-and-place poses & dimensions
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple
import json
import numpy as np

from .polyhedron import AABBTree, ConvexBrick, sat_penetration


def export_fem_obj(bricks: Sequence[ConvexBrick], path: str) -> Dict[str, int]:
    """Export all bricks as grouped watertight meshes in Wavefront .obj format."""
    v_offset = 1
    n_verts = 0
    n_tris = 0
    with open(path, "w", encoding="utf-8") as f:
        f.write("# PoliBrick / Stereotomy FEM mesh export (OBJ)\n")
        for idx, b in enumerate(bricks):
            f.write(f"g brick_{idx:05d}_L{b.layer}_C{b.course_idx}_{b.brick_type}\n")
            for v in b.vertices:
                f.write(f"v {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            tris = b.triangulated_faces()
            for tri in tris:
                f.write(
                    f"f {tri[0] + v_offset} {tri[1] + v_offset} {tri[2] + v_offset}\n"
                )
            v_offset += len(b.vertices)
            n_verts += len(b.vertices)
            n_tris += len(tris)
    return {"bricks": len(bricks), "vertices": n_verts, "triangles": n_tris}


def export_dem_3dec(bricks: Sequence[ConvexBrick], path: str) -> Dict[str, int]:
    """Export bricks as 3DEC-compatible polyhedral block vertex records (.txt)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("# PoliBrick / Stereotomy DEM block export (3DEC polyhedra)\n")
        f.write(f"NUM_BLOCKS {len(bricks)}\n")
        for idx, b in enumerate(bricks):
            f.write(
                f"BLOCK {idx} TYPE {b.brick_type} LAYER {b.layer} "
                f"COURSE {b.course_idx} NV {len(b.vertices)} NF {len(b.faces)}\n"
            )
            for v in b.vertices:
                f.write(f"  V {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
            for face in b.faces:
                f.write("  F " + " ".join(str(k) for k in face) + "\n")
    return {"bricks": len(bricks)}


def export_limit_analysis(
    bricks: Sequence[ConvexBrick], path: str, contact_pad: float = 0.015
) -> Dict[str, int]:
    """Export Limit Analysis (LA) nodes, Hexa8/PolyN elements, and contact interfaces."""
    tree = AABBTree([b.aabb() for b in bricks])
    interfaces: List[Tuple[int, int, np.ndarray]] = []

    for i, bi in enumerate(bricks):
        lo, hi = bi.aabb()
        for j in tree.query(lo, hi, pad=contact_pad):
            if j <= i:
                continue
            bj = bricks[j]
            hit, _, axis = sat_penetration(bi, bj, clearance=contact_pad)
            if hit:
                interfaces.append((i, j, axis))

    node_id = 0
    with open(path, "w", encoding="utf-8") as f:
        f.write("# PoliBrick / Stereotomy Limit Analysis (LA) export\n")
        f.write(f"NUM_ELEMENTS {len(bricks)}\n")
        f.write(f"NUM_INTERFACES {len(interfaces)}\n\n")
        f.write("NODES\n")
        elem_nodes: List[List[int]] = []
        for b in bricks:
            ids = []
            for v in b.vertices:
                f.write(f"{node_id} {v[0]:.6f} {v[1]:.6f} {v[2]:.6f}\n")
                ids.append(node_id)
                node_id += 1
            elem_nodes.append(ids)

        f.write("\nELEMENTS\n")
        for idx, (b, ids) in enumerate(zip(bricks, elem_nodes)):
            etype = "Hexa8" if (len(ids) == 8 and not b.clipped) else f"Poly{len(ids)}"
            f.write(f"{idx} {etype} " + " ".join(str(k) for k in ids) + "\n")

        f.write("\nINTERFACES\n")
        for i, j, ax in interfaces:
            f.write(f"{i} {j} {ax[0]:.5f} {ax[1]:.5f} {ax[2]:.5f}\n")

    return {"elements": len(bricks), "nodes": node_id, "interfaces": len(interfaces)}


def export_robotic_json(bricks: Sequence[ConvexBrick], path: str) -> Dict[str, int]:
    """Export construction-ordered pick-and-place poses for robotic masonry assembly."""
    ordered = sorted(bricks, key=lambda b: (b.layer, b.course_idx, b.brick_idx))
    records = []
    for step, b in enumerate(ordered):
        records.append(
            {
                "step": step,
                "layer": int(b.layer),
                "course": int(b.course_idx),
                "index": int(b.brick_idx),
                "type": b.brick_type,
                "clipped": bool(b.clipped),
                "dims_m": [round(x, 5) for x in b.dims],
                "mortar_m": round(float(b.mortar), 5),
                "origin": [round(float(x), 6) for x in b.frame[:3, 3]],
                "x_axis": [round(float(x), 6) for x in b.frame[:3, 0]],
                "y_axis": [round(float(x), 6) for x in b.frame[:3, 1]],
                "z_axis": [round(float(x), 6) for x in b.frame[:3, 2]],
            }
        )
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"num_bricks": len(records), "sequence": records}, f, indent=2)
    return {"bricks": len(records)}
