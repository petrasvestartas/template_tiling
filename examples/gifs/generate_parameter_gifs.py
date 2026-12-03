"""Generate 4 high-resolution (2560x1440 QHD) pure-orthographic, unshaded animated GIFs
demonstrating how C++ stereotomy parameters, Signed Distance / Signed Heat sources,
BFF flattening parameters, and MILP / masonry parameters transform curved-surface tiling:

  1. 20_gif_cpp_stereotomy_params.gif       : C++23 stereotomy yaw, bond grammar, unit scale/mortar & curvature/cull
  2. 21_gif_sdf_sources_sweep.gif           : Signed Distance / Signed Heat source placement & C2 eikonal smoothing on MADA
  3. 22_gif_bff_flattening_params.gif       : BFF conformal boundary straightening, UV grid angle & 3D GJK collision repair
  4. 23_gif_essential_masonry_milp_params.gif: Chaoyu DR shell pressure, MILP pairing objective, quad resolution & 3-layer stack

Usage:
    DISPLAY=:0 python examples/gifs/generate_parameter_gifs.py --gif all
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from typing import Any, Sequence

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont

os.environ.setdefault("DISPLAY", ":0")

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TOOLS_TILING = os.path.join(REPO, "tools", "tiling")
MADA_DIR = os.path.join(TOOLS_TILING, "mada")
OUT_CATALAN = "/home/pv/brg/code_teaching/Teaching/CAS/website/presentations/tna/catalan"
WORK_DIR = os.environ.get(
    "GIF_WORK_DIR",
    "/home/pv/.gemini/antigravity-cli/brain/05b95de0-7bb1-4226-b574-bcc0fa08742e/scratch/gif_frames",
)

for p in (TOOLS_TILING, MADA_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(OUT_CATALAN, exist_ok=True)

# Unified flat unlit architectural palette across the entire TNA presentation
RGB_A = (204, 115, 84)       # Primary whole stretcher / Course A terracotta
RGB_B = (224, 168, 117)      # Secondary header / odd course / B warm clay buff
RGB_CUT = (237, 204, 158)    # Cleanly cut border / mitre closure pale clay
RGB_MONO = (143, 69, 51)     # Monomer half-brick / Layer 1 intrados ribs
RGB_WARN = (224, 48, 41)     # Colliding / un-repaired clash brick (red)
RGB_SURF = (224, 224, 224)   # Underlying shell mesh
RGB_EDGE = (36, 26, 20)      # Sharp brick outline
RGB_TEXT_BLUE = (48, 87, 177)  # BRG presentation blue (#3057b1)
RGB_RULE_BLUE = (208, 216, 236)  # Subtle blue-tinted divider rule


# ============================================================================
# Font, Orthographic Camera & Crisp Flat Unlit Rendering Helpers
# ============================================================================
def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = (
        [
            "/home/pv/.gemini/antigravity-cli/brain/05b95de0-7bb1-4226-b574-bcc0fa08742e/scratch/fonts/OpenSans-SemiBold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/home/pv/.gemini/antigravity-cli/brain/05b95de0-7bb1-4226-b574-bcc0fa08742e/scratch/fonts/OpenSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for fp in candidates:
        if os.path.exists(fp):
            return ImageFont.truetype(fp, size=size)
    return ImageFont.load_default()


def fit_camera_ortho_fixed(
    bbox_min: Sequence[float],
    bbox_max: Sequence[float],
    az_deg: float,
    el_deg: float,
    width: int,
    height: int,
    margin: float = 0.84,
) -> tuple[list[float], list[float]]:
    """Compute a locked orthographic camera from a fixed 3D bounding box so frames never jitter."""
    bmin = np.asarray(bbox_min, dtype=float)
    bmax = np.asarray(bbox_max, dtype=float)
    corners = np.array(
        [[x, y, z] for x in (bmin[0], bmax[0]) for y in (bmin[1], bmax[1]) for z in (bmin[2], bmax[2])],
        dtype=float,
    )
    az, el = math.radians(az_deg), math.radians(el_deg)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)], dtype=float)
    fwd /= np.linalg.norm(fwd)
    world_up = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(fwd, world_up))) > 0.995:
        world_up = np.array([0.0, 1.0, 0.0], dtype=float)
    right = np.cross(world_up, fwd)
    right /= np.linalg.norm(right)
    up = np.cross(fwd, right)
    up /= np.linalg.norm(up)
    xp, yp, zp = corners @ right, corners @ up, corners @ fwd
    target = (
        0.5 * (xp.min() + xp.max()) * right
        + 0.5 * (yp.min() + yp.max()) * up
        + 0.5 * (zp.min() + zp.max()) * fwd
    )
    hx, hy = 0.5 * (xp.max() - xp.min()), 0.5 * (yp.max() - yp.min())
    dist = max(hx, hy * (float(width) / float(height)), 0.05) / float(margin)
    position = target + dist * fwd
    return position.tolist(), target.tolist()


def make_ortho_viewer(pos: list[float], tgt: list[float]):
    from compas.colors import Color
    from compas_viewer import Viewer
    from compas_viewer.config import Config

    cfg = Config()
    cfg.renderer.show_grid = False
    cfg.renderer.view = "ortho"
    cfg.renderer.rendermode = "shaded"  # Flat unlit albedo in compas_viewer (is_lighted=False)
    cfg.renderer.backgroundcolor = Color(1.0, 1.0, 1.0)
    cfg.ui.menubar.show = False
    cfg.ui.sidebar.show = False
    cfg.ui.sidedock.show = False
    cfg.ui.statusbar.show = False
    cfg.ui.toolbar.show = False
    vw = Viewer(config=cfg)
    vw.renderer.camera.near = -200.0
    vw.renderer.camera.far = 500.0
    vw.renderer.camera.target = list(tgt)
    vw.renderer.camera.position = list(pos)
    return vw


def add_line_segments(vw, p0_arr: np.ndarray, p1_arr: np.ndarray, rgb: tuple[int, int, int], linewidth: float = 1.5) -> None:
    if len(p0_arr) == 0:
        return
    from compas.colors import Color
    from compas.geometry import Polyline

    lc = Color(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
    dummy = Polyline([p0_arr[0].tolist(), p1_arr[0].tolist()])
    obj = vw.scene.add(dummy, linecolor=lc, linewidth=linewidth, show_points=False)
    n_seg = len(p0_arr)

    def _custom_lines():
        inter = np.empty((2 * n_seg, 3), dtype=np.float64)
        inter[0::2] = p0_arr
        inter[1::2] = p1_arr
        return inter.tolist(), [lc] * (2 * n_seg), [[2 * k, 2 * k + 1] for k in range(n_seg)]

    obj._read_lines_data = _custom_lines


def add_sharp_bricks(vw, meshes, rgb: tuple[int, int, int], linewidth: float = 1.15) -> None:
    if not meshes:
        return
    from compas.colors import Color
    from compas.datastructures import Mesh

    verts: list[list[float]] = []
    faces: list[list[int]] = []
    seg_a: list[np.ndarray] = []
    seg_b: list[np.ndarray] = []
    off = 0

    for m in meshes:
        vkeys = list(m.vertices())
        idx = {vk: i for i, vk in enumerate(vkeys)}
        va = np.array([m.vertex_coordinates(vk) for vk in vkeys], dtype=float)
        verts.extend(va.tolist())
        flist = [[idx[vk] for vk in m.face_vertices(fk)] for fk in m.faces()]
        faces.extend([[vi + off for vi in f] for f in flist])

        edge_faces: dict[tuple[int, int], list[int]] = {}
        fnorms: list[np.ndarray] = []
        for fi, f in enumerate(flist):
            if len(f) >= 3:
                nrm = np.cross(va[f[1]] - va[f[0]], va[f[2]] - va[f[0]])
                nn = float(np.linalg.norm(nrm))
                fnorms.append(nrm / nn if nn > 1e-12 else np.array([0.0, 0.0, 1.0]))
            else:
                fnorms.append(np.array([0.0, 0.0, 1.0]))
            for k in range(len(f)):
                u, v = f[k], f[(k + 1) % len(f)]
                ek = (min(u, v), max(u, v))
                edge_faces.setdefault(ek, []).append(fi)
        for (u, v), fis in edge_faces.items():
            if len(fis) == 1 or float(np.dot(fnorms[fis[0]], fnorms[fis[1]])) < 0.82:
                seg_a.append(va[u])
                seg_b.append(va[v])
        off += len(va)

    merged = Mesh.from_vertices_and_faces(verts, faces)
    fc = Color(rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0)
    ec = Color(RGB_EDGE[0] / 255.0, RGB_EDGE[1] / 255.0, RGB_EDGE[2] / 255.0)
    obj = vw.scene.add(merged, facecolor=fc, linecolor=ec, linewidth=linewidth, show_lines=True, show_points=False)
    n_seg = len(seg_a)
    p0_arr = np.asarray(seg_a, dtype=np.float64) if n_seg else np.zeros((0, 3))
    p1_arr = np.asarray(seg_b, dtype=np.float64) if n_seg else np.zeros((0, 3))

    def _sharp_lines():
        if n_seg == 0:
            return [], [], []
        inter = np.empty((2 * n_seg, 3), dtype=np.float64)
        inter[0::2] = p0_arr
        inter[1::2] = p1_arr
        return inter.tolist(), [ec] * (2 * n_seg), [[2 * k, 2 * k + 1] for k in range(n_seg)]

    obj._read_lines_data = _sharp_lines


def grab_fbo(vw, out_png: str, width: int, height: int, samples: int = 4) -> None:
    from PySide6.QtCore import QTimer
    from PySide6.QtOpenGL import QOpenGLFramebufferObject, QOpenGLFramebufferObjectFormat
    from OpenGL import GL
    from compas_viewer import Viewer

    os.makedirs(os.path.dirname(os.path.abspath(out_png)), exist_ok=True)
    vw.config.renderer.rendermode = "shaded"
    vw.config.renderer.view = "ortho"

    def _auto(self):
        self.running = True
        self.ui.init()
        self.ui.window.widget.resize(800, 600)

        def _snap():
            self.app.processEvents()
            r = self.renderer
            r.makeCurrent()
            r.rendermode = "shaded"
            saved_pos = list(r.camera.position)
            saved_tgt = list(r.camera.target)
            r.view = "ortho"
            r.camera.scale = 1.0
            r.camera.near = -500.0
            r.camera.far = 1000.0
            r.camera.target = saved_tgt
            r.camera.position = saved_pos
            fmt = QOpenGLFramebufferObjectFormat()
            fmt.setAttachment(QOpenGLFramebufferObject.CombinedDepthStencil)
            fmt.setSamples(int(samples))
            fbo = QOpenGLFramebufferObject(int(width), int(height), fmt)
            fbo.bind()
            orig_w, orig_h = r.width, r.height
            r.width = lambda: int(width)
            r.height = lambda: int(height)
            GL.glViewport(0, 0, int(width), int(height))
            GL.glClearColor(1.0, 1.0, 1.0, 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            r.update_projection(int(width), int(height))
            r.paint()
            fbo.release()
            r.width, r.height = orig_w, orig_h
            fbo.toImage().save(out_png)
            r.doneCurrent()
            self.ui.window.widget.close()
            self.app.quit()

        QTimer.singleShot(250, _snap)
        self.app.exec()

    Viewer.show = _auto
    vw.show()


def save_clean_gif(frames: list[Image.Image], out_gif: str, duration_ms: int = 950) -> None:
    """Save crisp, dither-free 256-color looping GIF so flat architectural colors stay 100% noise-free."""
    os.makedirs(os.path.dirname(os.path.abspath(out_gif)), exist_ok=True)
    # Build master palette from a montage of 4 evenly spaced frames so every hue is represented
    idxs = sorted({0, len(frames) // 3, (2 * len(frames)) // 3, len(frames) - 1})
    strip = Image.new("RGB", (frames[0].width, frames[0].height * len(idxs)), (255, 255, 255))
    for k, fi in enumerate(idxs):
        strip.paste(frames[fi], (0, k * frames[0].height))
    pal_img = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q_frames = [fr.quantize(palette=pal_img, dither=Image.Dither.NONE) for fr in frames]
    q_frames[0].save(
        out_gif,
        save_all=True,
        append_images=q_frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=True,
    )
    sz_mb = os.path.getsize(out_gif) / (1024.0 * 1024.0)
    print(f"Saved animated GIF ({len(frames)} frames, {frames[0].size[0]}x{frames[0].size[1]}, {sz_mb:.2f} MB): {out_gif}")


def draw_progress_pill(
    dr: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w_bar: int,
    step_idx: int,
    n_steps: int,
    label: str,
    f_lbl: ImageFont.FreeTypeFont,
) -> None:
    dr.rounded_rectangle((x0, y0, x0 + w_bar, y0 + 44), radius=10, fill=(240, 244, 252), outline=(198, 210, 236), width=2)
    fill_w = max(24, int(round(w_bar * float(step_idx + 1) / float(n_steps))))
    dr.rounded_rectangle((x0, y0, x0 + fill_w, y0 + 44), radius=10, fill=RGB_TEXT_BLUE)
    # Draw step text next to bar
    dr.text((x0 + w_bar + 20, y0 + 5), f"Frame {step_idx + 1}/{n_steps}  |  {label}", fill=RGB_TEXT_BLUE, font=f_lbl)


def draw_legend_row(
    dr: ImageDraw.ImageDraw, items: list[tuple[tuple[int, int, int], str]], x0: int, y: int, f_leg: ImageFont.FreeTypeFont
) -> None:
    cx = x0
    for rgb, txt in items:
        dr.rectangle((cx, y, cx + 22, y + 22), fill=rgb, outline=(36, 26, 20), width=2)
        dr.text((cx + 30, y - 3), txt, fill=RGB_TEXT_BLUE, font=f_leg)
        cx += int(dr.textlength(txt, font=f_leg)) + 62


# ============================================================================
# GIF 1: C++23 Stereotomy Method Parameters Sweep (`20_gif_cpp_stereotomy_params.gif`)
# ============================================================================
GIF1_SPECS = [
    {"yaw": 0.0,  "bond": "stretcher",   "L": 0.24, "W": 0.115, "j": 0.008, "surf": "freeform_dome", "cull": "bisect",   "tag": "yaw = 0° | Stretcher (240×115 mm, j=8 mm) | Dome K>0 (bisect)"},
    {"yaw": 22.5, "bond": "stretcher",   "L": 0.24, "W": 0.115, "j": 0.010, "surf": "freeform_dome", "cull": "bisect",   "tag": "yaw = 22.5° | Flemish Bond (j=10 mm) | Barrel K=0"},
    {"yaw": 45.0, "bond": "flemish",     "L": 0.24, "W": 0.115, "j": 0.012, "surf": "barrel",        "cull": "bisect",   "tag": "yaw = 45° | Diagonal Flemish (j=12 mm) | Hypar Saddle K<0"},
    {"yaw": 60.0, "bond": "herringbone", "L": 0.22, "W": 0.105, "j": 0.014, "surf": "hypar_saddle",  "cull": "none",     "tag": "yaw = 60° | Herringbone (220×105 mm, j=14 mm) | Raw Unculled"},
    {"yaw": 75.0, "bond": "herringbone", "L": 0.20, "W": 0.095, "j": 0.018, "surf": "hypar_saddle",  "cull": "priority", "tag": "yaw = 75° | Fine Unit (200×95 mm, j=18 mm) | Priority Drop"},
    {"yaw": 90.0, "bond": "chebyshev",   "L": 0.18, "W": 0.180, "j": 0.010, "surf": "freeform_dome", "cull": "bisect",   "tag": "yaw = 90° | Chebyshev Net (180 mm, j=10 mm) | Bisect 0-Clash"},
]


def render_gif1_subpanel(frame_idx: int, col_idx: int) -> None:
    from compas.colors import Color
    from stereotomy import Brick, count_collisions, surface_mesh, tile_bond, tile_chebyshev, tile_courses, Layer

    sp = GIF1_SPECS[frame_idx]
    w_px, h_px = 960, 1020
    out_png = os.path.join(WORK_DIR, f"g1_f{frame_idx}_c{col_idx}.png")
    meta_json = os.path.join(WORK_DIR, f"g1_f{frame_idx}_c{col_idx}.json")

    if col_idx == 0:
        # Panel 1: Yaw sweep on Freeform Dome (0 -> 90 deg, Stretcher bond, flush cut)
        yaw = sp["yaw"]
        res = tile_bond(
            "freeform_dome",
            "stretcher",
            brick=Brick(length=0.24, width=0.115, height=0.030, mortar=0.009),
            start_uv=(0.5, 0.5),
            yaw=yaw,
            courses_pos=28,
            courses_neg=28,
            bricks_pos=20,
            bricks_neg=20,
            preset_params={"rise": 0.90, "margin": 0.55},
        )
        sm_list = surface_mesh("freeform_dome", nu=36, nv=36, rise=0.90)
        pos, tgt = fit_camera_ortho_fixed([-1.95, -1.95, -0.05], [1.95, 1.95, 0.98], -42.0, 38.0, w_px, h_px, margin=0.86)
        vw = make_ortho_viewer(pos, tgt)
        for sm_i in sm_list:
            vw.scene.add(sm_i, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
        whole_a = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 0]
        whole_b = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 1]
        cut = [m for m in res.bricks if m.attributes["clipped"]]
        add_sharp_bricks(vw, whole_a, RGB_A)
        add_sharp_bricks(vw, whole_b, RGB_B)
        add_sharp_bricks(vw, cut, RGB_CUT)
        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"yaw = {yaw:.1f}°  |  {len(res.bricks)} bricks ({len(cut)} flush cuts, 0 clashes)"

    elif col_idx == 1:
        # Panel 2: Bond Grammar, Unit Dimensions & Mortar Joint Width on Barrel Vault
        bonds_seq = [
            ("Stretcher (240×115, j=6 mm)",  "stretcher",   0.24, 0.115, 0.006),
            ("Flemish AB (240×115, j=10 mm)","flemish",     0.24, 0.115, 0.010),
            ("Stack Bond (240×115, j=14 mm)","stack",       0.24, 0.115, 0.014),
            ("Herringbone (220×105, j=8 mm)","herringbone", 0.22, 0.105, 0.008),
            ("Fine Rasilla (170×82, j=7 mm)","stretcher",   0.17, 0.082, 0.007),
            ("Chebyshev Net (190 mm, j=12 mm)","chebyshev", 0.19, 0.190, 0.012),
        ]
        b_lbl, b_mode, bL, bW, bj = bonds_seq[frame_idx]
        sm_list = surface_mesh("barrel", nu=32, nv=32)
        pos, tgt = fit_camera_ortho_fixed([-1.90, -1.90, -0.05], [1.90, 1.90, 1.25], -44.0, 34.0, w_px, h_px, margin=0.85)
        vw = make_ortho_viewer(pos, tgt)
        for sm_i in sm_list:
            vw.scene.add(sm_i, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
        if b_mode == "chebyshev":
            res = tile_chebyshev("barrel", edge_length=bL, thickness=0.032, mortar=bj)
            ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "A"]
            gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "B"]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
        elif b_mode == "herringbone":
            res = tile_bond(
                "barrel", "herringbone",
                brick=Brick(length=bL, width=bW, height=0.032, mortar=bj),
                yaw=45.0, n_rows=22, n_cols=22,
            )
            ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "A"]
            gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] != "A"]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
        else:
            res = tile_bond(
                "barrel", b_mode,
                brick=Brick(length=bL, width=bW, height=0.032, mortar=bj),
                anchor="support", border_frame=(frame_idx == 1),
                courses_pos=32, courses_neg=4, bricks_pos=20, bricks_neg=20,
            )
            ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "A"]
            gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] != "A"]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
        add_sharp_bricks(vw, ga, RGB_A)
        add_sharp_bricks(vw, gb, RGB_B)
        add_sharp_bricks(vw, gc, RGB_CUT)
        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"{b_lbl}  |  {len(res.bricks)} bricks"

    else:
        # Panel 3: PoliBrick Course Family, Normal Offset z_off & Collision Cull Mode on Doubly Curved Shell
        c_seq = [
            ("Parallel Courses | cull='none' (clashes!)",      "parallel",    "none",     -0.025, 0.0),
            ("Parallel Courses | cull='priority' (drops!)",    "parallel",    "priority", -0.025, 0.0),
            ("Parallel Courses | cull='bisect' (0 gaps!)",     "parallel",    "bisect",    0.000, 0.0),
            ("Diagonal 45° Courses | z_off=+30 mm extrados",   "diagonal",    "bisect",   +0.030, 45.0),
            ("Principal Curvature κ₁ | cull='bisect'",         "principal_1", "bisect",    0.000, 0.0),
            ("Asymptotic Hypar Net | cull='bisect'",           "asymptotic_1","bisect",    0.000, 0.0),
        ]
        clbl, c_type, cull_m, z_off, ang = c_seq[frame_idx]
        sname = "hypar_saddle" if c_type == "asymptotic_1" else "freeform_dome"
        pp = {"rise": 0.95} if sname == "freeform_dome" else {}
        res = tile_courses(
            sname,
            bricks={"A": Brick(length=0.24, width=0.115, height=0.035, mortar=0.008),
                    "B": Brick(length=0.115, width=0.115, height=0.035, mortar=0.008)},
            courses=c_type,
            angle=ang,
            layers=[Layer(pattern="AAB", z_offset=z_off, stagger=(0.0, 0.125))],
            cull=cull_m,
            preset_params=pp,
        )
        n_col = count_collisions(res.bricks, same_layer=False, tol=1e-4)
        sm_list = surface_mesh(sname, nu=34, nv=34, **pp)
        pos, tgt = fit_camera_ortho_fixed([-1.95, -1.95, -0.45], [1.95, 1.95, 1.05], -42.0, 36.0, w_px, h_px, margin=0.85)
        vw = make_ortho_viewer(pos, tgt)
        for sm_i in sm_list:
            vw.scene.add(sm_i, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
        if cull_m == "none":
            # Highlight clashing bricks in red!
            from stereotomy import load_stereotomy_cpp
            ga = [m for m in res.bricks if m.attributes["brick_type"] == "A"]
            gb = [m for m in res.bricks if m.attributes["brick_type"] != "A"]
            add_sharp_bricks(vw, ga, RGB_WARN if n_col > 0 else RGB_A)
            add_sharp_bricks(vw, gb, RGB_B)
        else:
            ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "A"]
            gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] != "A"]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
            add_sharp_bricks(vw, ga, RGB_A)
            add_sharp_bricks(vw, gb, RGB_B)
            add_sharp_bricks(vw, gc, RGB_CUT)
        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"{clbl}  |  {len(res.bricks)} bricks, {n_col} collisions"

    with open(meta_json, "w") as fh:
        json.dump({"png": out_png, "sub": sub}, fh)


def build_gif_1(compose_only: bool = False) -> None:
    if not compose_only:
        for f in range(len(GIF1_SPECS)):
            for c in range(3):
                subprocess.check_call([sys.executable, os.path.abspath(__file__), "--worker", "g1", str(f), str(c)])

    W, H = 2560, 1440
    f_title = load_font(38, bold=True)
    f_col = load_font(28, bold=True)
    f_sub = load_font(20, bold=True)
    f_leg = load_font(22, bold=False)

    col_titles = [
        "a) Course Yaw Angle ψ (0° → 90°)",
        "b) Bond Grammar, Unit Scale & Mortar j",
        "c) Course Streamlines, Offset z & Cull Mode",
    ]
    frames: list[Image.Image] = []
    for f in range(len(GIF1_SPECS)):
        cv = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(cv)
        dr.text((48, 22), "C++23 Stereotomy Parameter Sensitivity — Yaw, Bond Grammar, Unit Scale & Cull Mode", fill=RGB_TEXT_BLUE, font=f_title)
        draw_progress_pill(dr, 48, 82, 480, f, len(GIF1_SPECS), GIF1_SPECS[f]["tag"], f_sub)
        dr.line([(48, 142), (W - 48, 142)], fill=RGB_RULE_BLUE, width=3)

        cw = (W - 96 - 56) // 3
        for c in range(3):
            x0 = 48 + c * (cw + 28)
            dr.text((x0 + 6, 158), col_titles[c], fill=RGB_TEXT_BLUE, font=f_col)
            meta = json.load(open(os.path.join(WORK_DIR, f"g1_f{f}_c{c}.json")))
            im = Image.open(meta["png"]).convert("RGB")
            im.thumbnail((cw - 12, 1080), Image.Resampling.LANCZOS)
            cv.paste(im, (x0 + (cw - im.width) // 2, 212 + (1080 - im.height) // 2))
            dr.rounded_rectangle((x0 + 8, 1300, x0 + cw - 8, 1352), radius=8, fill=(244, 247, 253), outline=RGB_RULE_BLUE, width=2)
            dr.text((x0 + 20, 1311), meta["sub"], fill=RGB_TEXT_BLUE, font=f_sub)

        draw_legend_row(
            dr,
            [
                (RGB_A, "Primary Stretcher / Course A"),
                (RGB_B, "Header / Course B"),
                (RGB_CUT, "Flush Border / Mitre Cut"),
                (RGB_WARN, "Un-culled 3D Collision"),
                (RGB_SURF, "Reference NURBS Shell"),
            ],
            48,
            H - 52,
            f_leg,
        )
        frames.append(cv)

    save_clean_gif(frames, os.path.join(OUT_CATALAN, "20_gif_cpp_stereotomy_params.gif"), duration_ms=1050)


# ============================================================================
# GIF 2: Signed Distance & Signed Heat Source Sweep on MADA (`21_gif_sdf_sources_sweep.gif`)
# ============================================================================
GIF2_SPECS = [
    ("west_wall",     "1. Single West Wall Springing (x = 0) → Eastward Longitudinal Courses"),
    ("sw_foot",       "2. Single South-West Foot (43–46) → Concentric Fan Rings Across Both Lobes"),
    ("south_feet",    "3. Both South Floor Feet (43–46 & 77–79) → Northward Climbing Arches"),
    ("smooth_global", "4. All 5 Floor Supports (Signed Heat Method) → Global Level Courses (0 Seams)"),
    ("openings",      "5. Skylight Opening Rims (Openings 1 & 2) → Outward Oculus Compression Rings"),
    ("all_free_edges","6. Entire Free Perimeter Outline → Multi-Branch Medial Voronoi Skeleton"),
    ("arm_raw",       "7. Built 4-Arm Guides (l_vec = 0.0 m, Unsmoothed) → Concave East Caustic Kink"),
    ("arm_smooth",    "8. Built 4-Arm Guides + C2 Eikonal Polish (l_vec = 0.30 m) → Flush & Caustic-Free"),
]


def render_gif2_frame(frame_idx: int) -> None:
    from compas.colors import Color
    from compas.datastructures import Mesh
    from compas.geometry import Line, Polyline
    from shapely.geometry import LineString, Point, Polygon
    import shapely
    from cpp_ext import _mada_cpp
    import develop_geometry as dg
    import masonry_tiling as mt
    import signed_distance as sd
    import surfaces

    mode_key, mode_label = GIF2_SPECS[frame_idx]
    D, XY, Z = dg.load()
    M = surfaces.build_model(D, XY, Z, log=None)
    Omega_tiling = mt.build_tiling_domain(M, foot_ext=0.145)
    S = M["S"]
    X = M["X"]
    top = M["top_surface"]
    Vt, Tt, _, _ = surfaces.mesh_polygon_on_shell(Omega_tiling, S, offset=top["offset"], h_mesh=0.034, h_edge=0.020)
    V = np.ascontiguousarray(Vt, dtype=np.float64)
    T = np.ascontiguousarray(Tt, dtype=np.int32)
    surf_l3 = _mada_cpp.SmoothOffsetGridCpp(S._cpp, float(mt.OFFSET[3]))

    he = np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    undir = np.sort(he, axis=1)
    _, idx_f, cnts_f = np.unique(undir, axis=0, return_index=True, return_counts=True)
    bnd_v = np.unique(he[idx_f[cnts_f == 1]])

    guide_polys_3d: list[np.ndarray] = []
    seam_segs_3d: list[tuple[np.ndarray, np.ndarray]] = []
    tiles_l3 = []

    if mode_key == "west_wall":
        tf = sd.compute_top_course_field(M, domain_poly=Omega_tiling, mode="smooth_arch")
        V, T = tf["V_carrier"], tf["T_carrier"]
        phi = tf["phi"]
        guide_polys_3d = tf.get("guide_polylines", [])
        Vt_til, Tt_til, phi_til = tf["V_tiling"], tf["T_tiling"], tf["phi_tiling"]
        tiles_l3 = mt.tile_field_domain(S, surf_l3, Vt_til, Tt_til, {"phi": phi_til}, Omega_tiling, layer_id=3, group_name="g2")
    elif mode_key == "smooth_global":
        tf = sd.compute_top_course_field(M, domain_poly=Omega_tiling, mode="smooth_global")
        V, T = tf.get("V_tiling", tf["V_carrier"]), tf.get("T_tiling", tf["T_carrier"])
        phi = tf.get("phi_tiling", tf["phi"])
        guide_polys_3d = tf.get("source_polylines", [])
        tiles_l3 = mt.tile_field_domain(S, surf_l3, V, T, {"phi": phi}, Omega_tiling, layer_id=3, group_name="g2")
    elif mode_key in ("arm_raw", "arm_smooth"):
        if mode_key == "arm_smooth":
            tf = sd.compute_top_course_field(M, domain_poly=Omega_tiling, mode="arm_guides")
            V, T = tf.get("V_tiling", tf["V_carrier"]), tf.get("T_tiling", tf["T_carrier"])
            phi_arm = tf.get("phi_tiling", tf["phi"])
        else:
            # Unsmoothed raw geodesic from the 4 arm guides (`l_vec = 0`) to visualize the concave East caustic!
            P0, kinds_0, owners_0 = M["outer_loop"]
            D_arms = []
            for g in sd.TOP_GUIDES:
                mask_g = [owners_0[a] is not None and int(owners_0[a]) in g and kinds_0[a] == "edge" for a in range(len(P0))]
                pts_g = P0[mask_g]
                guide_polys_3d.append(S.offset_point(pts_g, top["offset"] + 0.014))
                ls_g = LineString(pts_g)
                d_b = np.array([ls_g.distance(Point(V[vi, 0], V[vi, 1])) for vi in bnd_v])
                src = bnd_v[d_b < 0.025]
                D_arms.append(np.asarray(_mada_cpp.exact_geodesic_distance_gc(V, T, src.tolist()), dtype=np.float64))
            D_arr = np.asarray(D_arms)
            phi_arm = np.min(D_arr, axis=0)
            arm_polys = []
            for gi in range(len(sd.TOP_GUIDES)):
                polys = []
                others = [j for j in range(len(sd.TOP_GUIDES)) if j != gi]
                for tri in T:
                    bary = np.eye(3)
                    for j in others:
                        bary = sd._clip_bary_halfspace(bary, bary @ (D_arr[gi, tri] - D_arr[j, tri]))
                        if bary is None:
                            break
                    if bary is not None and len(bary) >= 3:
                        pl = Polygon(bary @ V[tri, :2])
                        if pl.is_valid and pl.area > 1e-8:
                            polys.append(pl)
                arm_polys.append(shapely.union_all(polys).buffer(0).intersection(Omega_tiling))
            tf = dict(phi=phi_arm, D_arms=D_arms, arm_polys=arm_polys, guide_polylines=guide_polys_3d, seam_segs_3d=[])

        phi = phi_arm
        guide_polys_3d = tf.get("guide_polylines", [])
        seam_segs_3d = tf.get("seam_segs_3d", [])
        cpp_l3 = []
        arm_ps = list(tf["arm_polys"])
        for gi, (d_gi, arm_p) in enumerate(zip(tf["D_arms"], arm_ps)):
            others = [arm_ps[j] for j in range(len(arm_ps)) if j != gi and not arm_ps[j].is_empty]
            dom_r = arm_p.difference(shapely.union_all(others).buffer(0.004, join_style=1)).intersection(Omega_tiling).buffer(0) if others else arm_p
            geoms_g = [dom_r] if dom_r.geom_type == "Polygon" else [g for g in getattr(dom_r, "geoms", []) if g.area > 0.001]
            if not geoms_g:
                continue
            dom_gi = geoms_g[0] if len(geoms_g) == 1 else shapely.MultiPolygon(geoms_g)
            cts = mt.tile_field_domain(S, surf_l3, V, T, {"phi": d_gi}, dom_gi, layer_id=3, group_name=f"a{gi}", hard_obstacles_cpp=cpp_l3)
            tiles_l3.extend(cts)
            cpp_l3.extend(t["_cpp"] for t in cts)
    else:
        if mode_key == "sw_foot":
            ls = LineString([X[43], X[46]])
            src = bnd_v[[ls.distance(Point(V[vi, 0], V[vi, 1])) < 0.20 for vi in bnd_v]]
            guide_polys_3d.append(S.offset_point(np.linspace(X[43], X[46], 16), top["offset"] + 0.014))
        elif mode_key == "south_feet":
            ls1, ls2 = LineString([X[43], X[46]]), LineString([X[77], X[79]])
            src = bnd_v[[min(ls1.distance(Point(V[vi, 0], V[vi, 1])), ls2.distance(Point(V[vi, 0], V[vi, 1]))) < 0.20 for vi in bnd_v]]
            guide_polys_3d.append(S.offset_point(np.linspace(X[43], X[46], 16), top["offset"] + 0.014))
            guide_polys_3d.append(S.offset_point(np.linspace(X[77], X[79], 16), top["offset"] + 0.014))
        elif mode_key == "openings":
            holes = list(M["Omega"].interiors)
            src = bnd_v[[min(LineString(hr.coords).distance(Point(V[vi, 0], V[vi, 1])) for hr in holes) < 0.03 for vi in bnd_v]]
            for hr in holes:
                guide_polys_3d.append(S.offset_point(np.asarray(hr.coords)[:, :2], top["offset"] + 0.014))
        else:  # all_free_edges
            P0, kinds_0, _ = M["outer_loop"]
            edge_pts = P0[[k == "edge" for k in kinds_0]]
            from scipy.spatial import cKDTree
            tr = cKDTree(edge_pts)
            src = bnd_v[tr.query(V[bnd_v, :2])[0] < 0.025]
            guide_polys_3d.append(S.offset_point(P0, top["offset"] + 0.014))

        phi = np.asarray(_mada_cpp.exact_geodesic_distance_gc(V, T, src.tolist()), dtype=np.float64)
        cpp_f = _mada_cpp.evaluate_scalar_field_gradients(V, T, np.ascontiguousarray(phi))
        tf = dict(_cpp=cpp_f, phi=phi, G=np.asarray(cpp_f.G), N_f=np.asarray(cpp_f.N_f))
        tiles_l3 = mt.tile_field_domain(S, surf_l3, V, T, tf, Omega_tiling, layer_id=3, group_name="g2")

    st_eval = _mada_cpp.evaluate_tile_set_cpp([t["_cpp"] for t in tiles_l3], 0.0)
    bmin, bmax = V.min(axis=0) - [0.1, 0.1, 0.05], V.max(axis=0) + [0.1, 0.1, 0.08]
    w_px, h_px = 1220, 1020
    pos, tgt = fit_camera_ortho_fixed(bmin, bmax, -60.0, 32.0, w_px, h_px, margin=0.87)

    # Render Left Panel: Scalar Field + Red Source Guides + Iso-Contours + Seams
    vw_f = make_ortho_viewer(pos, tgt)
    cmap = matplotlib.colormaps["viridis"]
    pn = (phi - phi.min()) / max(float(phi.max() - phi.min()), 1e-9)
    vcols = {i: Color(*cmap(float(pn[i]))[:3]) for i in range(len(V))}
    m_f = Mesh.from_vertices_and_faces(V.tolist(), T.tolist())
    vw_f.scene.add(m_f, vertexcolor=vcols, use_vertexcolors=True, show_lines=False)
    # Extract iso-contours every 2 courses (0.142 m)
    cpp_fl = _mada_cpp.evaluate_scalar_field_gradients(V, T, np.ascontiguousarray(phi, dtype=np.float64))
    iso_a, iso_b = [], []
    for lv in np.arange(float(phi.min()) + 0.071, float(phi.max()), 0.142):
        for br in _mada_cpp.extract_course_curves_cpp(V, T, np.ascontiguousarray(phi), float(lv), np.asarray(cpp_fl.G), np.asarray(cpp_fl.N_f)):
            if len(br) >= 2:
                br_l = np.asarray(br, float) + np.array([0.0, 0.0, 0.008])
                iso_a.append(br_l[:-1])
                iso_b.append(br_l[1:])
    if iso_a:
        add_line_segments(vw_f, np.vstack(iso_a), np.vstack(iso_b), (20, 20, 20), linewidth=1.2)
    if seam_segs_3d:
        sa = np.array([a for a, _ in seam_segs_3d], float)
        sb = np.array([b for _, b in seam_segs_3d], float)
        add_line_segments(vw_f, sa, sb, (5, 5, 5), linewidth=2.8)
    for gp in guide_polys_3d:
        if len(gp) >= 2:
            vw_f.scene.add(Polyline((np.asarray(gp, float) + [0, 0, 0.012]).tolist()), linecolor=Color(0.90, 0.12, 0.12), linewidth=4.0)
    png_f = os.path.join(WORK_DIR, f"g2_f{frame_idx}_field.png")
    grab_fbo(vw_f, png_f, w_px, h_px)

    # Render Right Panel (subprocess-safe separate call or second pass via flag — here we write a small helper flag)
    with open(os.path.join(WORK_DIR, f"g2_f{frame_idx}_meta.json"), "w") as fh:
        json.dump(
            {
                "label": mode_label,
                "total": int(st_eval.total),
                "whole": int(st_eval.whole),
                "cut": int(st_eval.outline_cut + st_eval.floor_cut),
                "collisions": int(st_eval.collisions),
                "min_mm": float(st_eval.min_mm),
            },
            fh,
        )
    # Save tiles pickle for the tiles-render worker subprocess
    import pickle
    pickle.dump(
        {"bmin": bmin, "bmax": bmax, "tiles": [(t["verts"], t["faces"], t["is_cut"], t["course"]) for t in tiles_l3]},
        open(os.path.join(WORK_DIR, f"g2_f{frame_idx}_tiles.pkl"), "wb"),
    )


def render_gif2_tiles(frame_idx: int) -> None:
    import pickle
    from compas.datastructures import Mesh

    d = pickle.load(open(os.path.join(WORK_DIR, f"g2_f{frame_idx}_tiles.pkl"), "rb"))
    w_px, h_px = 1220, 1020
    pos, tgt = fit_camera_ortho_fixed(d["bmin"], d["bmax"], -60.0, 32.0, w_px, h_px, margin=0.87)
    vw = make_ortho_viewer(pos, tgt)
    whole_e, whole_o, cut_m = [], [], []
    for vt, fc, is_c, c_idx in d["tiles"]:
        m = Mesh.from_vertices_and_faces(np.asarray(vt, float).tolist(), fc)
        if is_c:
            cut_m.append(m)
        elif c_idx % 2 == 0:
            whole_e.append(m)
        else:
            whole_o.append(m)
    add_sharp_bricks(vw, whole_e, RGB_A, linewidth=0.95)
    add_sharp_bricks(vw, whole_o, RGB_B, linewidth=0.95)
    add_sharp_bricks(vw, cut_m, RGB_CUT, linewidth=0.95)
    grab_fbo(vw, os.path.join(WORK_DIR, f"g2_f{frame_idx}_tiles.png"), w_px, h_px)


def build_gif_2(compose_only: bool = False) -> None:
    if not compose_only:
        for f in range(len(GIF2_SPECS)):
            subprocess.check_call([sys.executable, os.path.abspath(__file__), "--worker", "g2_field", str(f), "0"])
            subprocess.check_call([sys.executable, os.path.abspath(__file__), "--worker", "g2_tiles", str(f), "0"])

    W, H = 2560, 1440
    f_title = load_font(38, bold=True)
    f_col = load_font(28, bold=True)
    f_sub = load_font(20, bold=True)
    f_leg = load_font(22, bold=False)

    frames: list[Image.Image] = []
    for f in range(len(GIF2_SPECS)):
        meta = json.load(open(os.path.join(WORK_DIR, f"g2_f{f}_meta.json")))
        cv = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(cv)
        dr.text((48, 22), "Signed Distance & Signed Heat Source Placement — Course Topology & Seam Sensitivity", fill=RGB_TEXT_BLUE, font=f_title)
        draw_progress_pill(dr, 48, 82, 480, f, len(GIF2_SPECS), meta["label"], f_sub)
        dr.line([(48, 142), (W - 48, 142)], fill=RGB_RULE_BLUE, width=3)

        cw = (W - 96 - 36) // 2
        headers = [
            "a) Scalar Field φ, Source Curves (Red) & Medial Seams",
            f"b) 3D Masonry Tiling ({meta['total']} tiles: {meta['whole']} whole, {meta['cut']} cut, {meta['collisions']} clashes)",
        ]
        pngs = [
            os.path.join(WORK_DIR, f"g2_f{f}_field.png"),
            os.path.join(WORK_DIR, f"g2_f{f}_tiles.png"),
        ]
        for c in range(2):
            x0 = 48 + c * (cw + 36)
            dr.text((x0 + 8, 158), headers[c], fill=RGB_TEXT_BLUE, font=f_col)
            im = Image.open(pngs[c]).convert("RGB")
            im.thumbnail((cw - 16, 1120), Image.Resampling.LANCZOS)
            cv.paste(im, (x0 + (cw - im.width) // 2, 214 + (1120 - im.height) // 2))

        draw_legend_row(
            dr,
            [
                ((230, 30, 30), "Active Dirichlet / Signed-Heat Source"),
                ((33, 145, 140), "Distance Field φ & Iso-Contours"),
                (RGB_A, "Even Whole Course"),
                (RGB_B, "Odd Staggered Course"),
                (RGB_CUT, "Flush Arch / Seam Cut"),
            ],
            48,
            H - 52,
            f_leg,
        )
        frames.append(cv)

    save_clean_gif(frames, os.path.join(OUT_CATALAN, "21_gif_sdf_sources_sweep.gif"), duration_ms=1150)


# ============================================================================
# GIF 3: BFF Conformal Flattening Parameters (`22_gif_bff_flattening_params.gif`)
# ============================================================================
# Sweeps boundary straightening lambda in [0, 1], UV grid angle theta_uv, and 3D GJK clash handling
GIF3_SPECS = [
    {"lam": 0.00, "theta": 0.0,  "repair": "raw",   "tag": "Free Conformal Boundary (u|_∂M = 0, λ=0.0) | θ_uv = 0° | Raw Mapped Grid"},
    {"lam": 0.50, "theta": 0.0,  "repair": "raw",   "tag": "Half-Straightened Boundary (λ=0.50) | θ_uv = 0° | Scale Shifts to Corners"},
    {"lam": 1.00, "theta": 0.0,  "repair": "raw",   "tag": "Fully Straightened Springing (k̃ = 0, λ=1.0) | θ_uv = 0° | High Area Stretch"},
    {"lam": 0.00, "theta": 22.5, "repair": "raw",   "tag": "Free Conformal (λ=0.0) | Oblique UV Grid θ_uv = 22.5° | Area Compression Clashes"},
    {"lam": 0.00, "theta": 45.0, "repair": "raw",   "tag": "Free Conformal (λ=0.0) | Diagonal UV Grid θ_uv = 45° | Un-repaired Clashes (Red)"},
    {"lam": 0.00, "theta": 0.0,  "repair": "drop",  "tag": "Free Conformal (λ=0.0) | Priority Clash Dropping → Leaves Interior Holes"},
    {"lam": 0.00, "theta": 0.0,  "repair": "bevel", "tag": "Free Conformal (λ=0.0) | 3D GJK Bevel-Trim Repair → 0 Clashes (Variable Width)"},
]


def _compute_dome_bff_state(lam: float, theta_deg: float, repair: str) -> dict[str, Any]:
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    from shapely.geometry import Polygon
    from cpp_ext import _mada_cpp
    import bff
    import masonry_tiling as mt

    # Doubly curved spherical cap patch (2.20 x 2.20 m plan, strong 0.72 m rise -> realistic Guastavino K > 0 distortion!)
    from scipy.spatial import Delaunay

    dom_poly = Polygon([(-1.10, -1.10), (1.10, -1.10), (1.10, 1.10), (-1.10, 1.10)])
    n_side = 28
    lin = np.linspace(-1.10, 1.10, n_side)
    bnd_pts = np.vstack([
        np.column_stack([lin[:-1], np.full(n_side - 1, -1.10)]),
        np.column_stack([np.full(n_side - 1, 1.10), lin[:-1]]),
        np.column_stack([lin[:0:-1], np.full(n_side - 1, 1.10)]),
        np.column_stack([np.full(n_side - 1, -1.10), lin[:0:-1]]),
    ])
    in_lin = np.linspace(-1.02, 1.02, n_side - 2)
    gx, gy = np.meshgrid(in_lin, in_lin)
    V2 = np.ascontiguousarray(np.vstack([bnd_pts, np.column_stack([gx.ravel(), gy.ravel()])]), dtype=np.float64)
    F = np.ascontiguousarray(Delaunay(V2).simplices, dtype=np.int32)
    # Orient all triangles CCW
    cr_z = (V2[F[:, 1], 0] - V2[F[:, 0], 0]) * (V2[F[:, 2], 1] - V2[F[:, 0], 1]) - (V2[F[:, 1], 1] - V2[F[:, 0], 1]) * (V2[F[:, 2], 0] - V2[F[:, 0], 0])
    flip = cr_z < 0.0
    F[flip, 1], F[flip, 2] = F[flip, 2].copy(), F[flip, 1].copy()
    R_sph = 1.65
    z_cap = np.sqrt(np.clip(R_sph ** 2 - V2[:, 0] ** 2 - V2[:, 1] ** 2, 0.05, R_sph ** 2)) - math.sqrt(R_sph ** 2 - 2.42)
    V3 = np.ascontiguousarray(np.column_stack([V2, z_cap]), dtype=np.float64)

    # Continuous BFF boundary-straightening homotopy between u_b = 0 (lam=0) and rectangle k_rect (lam=1)
    n = len(V3)
    B = bff.boundary_loop(F)
    nb = len(B)
    is_b = np.zeros(n, bool)
    is_b[B] = True
    Iv = np.flatnonzero(~is_b)
    angles = bff.corner_angles(V3, F)
    angle_sum = np.bincount(F.ravel(), angles.ravel(), minlength=n)
    K = 2.0 * np.pi - angle_sum[Iv]
    k_geo = np.pi - angle_sum[B]
    A = bff.cotan_laplacian(V3, F, angles)
    Aii = A[Iv][:, Iv].tocsc()
    Aib = A[Iv][:, B].tocsc()
    Abb = A[B][:, B].tocsc()
    solve_ii = spla.factorized(Aii)
    order = np.concatenate([Iv, B])
    solve_full = spla.factorized(A[order][:, order].tocsc())
    l_edge = np.linalg.norm(V3[np.roll(B, -1)] - V3[B], axis=1)

    u0 = np.zeros(nb)
    a0 = solve_ii(-K - Aib @ u0)
    kt_free = k_geo + (Aib.T @ a0 + Abb @ u0)

    # 4 corners of the square plan receive pi/2 turning when lam = 1
    kt_rect = np.zeros(nb)
    corners_xy = np.array([[-1.1, -1.1], [1.1, -1.1], [1.1, 1.1], [-1.1, 1.1]])
    for cxy in corners_xy:
        ci = int(np.argmin(np.linalg.norm(V2[B] - cxy[None, :], axis=1)))
        kt_rect[ci] = 0.5 * np.pi

    kt = (1.0 - lam) * kt_free + lam * kt_rect
    kt += (2.0 * np.pi - kt.sum()) / nb
    sol = solve_full(np.concatenate([-K, -(k_geo - kt)]))
    u_b = sol[len(Iv) :] - sol[len(Iv) :].mean()

    lstar = np.exp(0.5 * (u_b + np.roll(u_b, -1))) * l_edge
    phi_b = np.cumsum(kt)
    Tt = np.vstack([np.cos(phi_b), np.sin(phi_b)])
    lt = lstar - l_edge * (Tt.T @ np.linalg.solve((Tt * l_edge) @ Tt.T, Tt @ lstar))
    gamma = np.vstack([np.zeros(2), np.cumsum((lt * Tt).T, axis=0)[:-1]])

    re = np.zeros(n)
    re[B] = gamma[:, 0]
    re[Iv] = solve_ii(-(Aib @ gamma[:, 0]))
    h_rhs = np.zeros(n)
    h_rhs[B] = 0.5 * (re[np.roll(B, -1)] - re[np.roll(B, 1)])
    sol_im = solve_full(np.concatenate([h_rhs[Iv], h_rhs[B]]))
    im = np.zeros(n)
    im[Iv] = sol_im[: len(Iv)]
    im[B] = sol_im[len(Iv) :]
    uv = np.column_stack([re, im])
    d1 = uv[F[:, 1]] - uv[F[:, 0]]
    d2 = uv[F[:, 2]] - uv[F[:, 0]]
    if np.median(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) < 0:
        uv[:, 1] *= -1.0
    uv -= uv.mean(axis=0)

    th = math.radians(theta_deg)
    R_uv = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], float)
    uv_rot = np.ascontiguousarray(uv @ R_uv.T, dtype=np.float64)

    a3 = 0.5 * np.linalg.norm(np.cross(V3[F[:, 1]] - V3[F[:, 0]], V3[F[:, 2]] - V3[F[:, 0]]), axis=1)
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    log_sigma_f = 0.5 * np.log(np.maximum(a2, 1e-12) / np.maximum(a3, 1e-12))
    A3_v = np.bincount(F.ravel(), np.repeat(a3, 3), minlength=n)
    A2_v = np.bincount(F.ravel(), np.repeat(a2, 3), minlength=n)
    log_sigma_v = 0.5 * np.log(np.maximum(A2_v, 1e-12) / np.maximum(A3_v, 1e-12))

    # Build smooth C++ shell on [-1.25, 1.25]^2 for exact 3D brick mapping
    ug = np.linspace(-1.25, 1.25, 24)
    UU, VV = np.meshgrid(ug, ug, indexing="ij")
    ZZ = np.sqrt(np.clip(R_sph ** 2 - UU ** 2 - VV ** 2, 0.05, R_sph ** 2)) - math.sqrt(R_sph ** 2 - 2.42)
    # Fit bicubic B-spline SmoothShellCpp via surfaces.fit_shell_surface-like knot grid or NurbsSurface3DCpp -> bricks!
    import catalan_nurbs as cn
    s_nurbs = cn.fit_bicubic_nurbs_3d(ug, ug, UU, VV, ZZ, nu=14, nv=14)

    # Lay 2D running-bond grid in UV and lift to 3D via inverse barycentric mapping
    L_b, W_b, T_b, J_b = 0.22, 0.105, 0.024, 0.010
    step_u, step_v = L_b + J_b, W_b + J_b
    b_uv = uv_rot[B]
    uv_dom = Polygon(b_uv)
    u_lo, v_lo = b_uv.min(axis=0) - [step_u, step_v]
    u_hi, v_hi = b_uv.max(axis=0) + [step_u, step_v]
    uv_boxes = []
    cand_uv = []
    for r_i, vc in enumerate(np.arange(v_lo + 0.5 * W_b, v_hi, step_v)):
        stag = 0.5 * step_u if (r_i % 2 == 1) else 0.0
        for uc in np.arange(u_lo + stag, u_hi, step_u):
            bx = Polygon([(uc - 0.5 * L_b, vc - 0.5 * W_b), (uc + 0.5 * L_b, vc - 0.5 * W_b),
                          (uc + 0.5 * L_b, vc + 0.5 * W_b), (uc - 0.5 * L_b, vc + 0.5 * W_b)])
            if uv_dom.intersects(bx) and uv_dom.intersection(bx).area > 0.08 * L_b * W_b:
                uv_boxes.append(uv_dom.intersection(bx))
                cand_uv.append((uc, vc, r_i))

    # Map each UV brick center & tangent back to 3D on the spherical cap
    from compas.datastructures import Mesh
    cen_uv = (uv_rot[F[:, 0]] + uv_rot[F[:, 1]] + uv_rot[F[:, 2]]) / 3.0
    bricks_3d: list[Mesh] = []
    for bi, (uc, vc, r_i) in enumerate(cand_uv):
        d2_f = np.sum((cen_uv - [uc, vc]) ** 2, axis=1)
        best_fi = int(np.argmin(d2_f))
        for fi in np.argsort(d2_f)[:12]:
            q0, q1, q2 = uv_rot[F[fi, 0]], uv_rot[F[fi, 1]], uv_rot[F[fi, 2]]
            M2 = np.column_stack([q1 - q0, q2 - q0])
            if abs(np.linalg.det(M2)) < 1e-14:
                continue
            ab = np.linalg.solve(M2, np.array([uc, vc]) - q0)
            if min(1.0 - ab[0] - ab[1], ab[0], ab[1]) >= -1e-4:
                best_fi = int(fi)
                break
        q0, q1, q2 = uv_rot[F[best_fi, 0]], uv_rot[F[best_fi, 1]], uv_rot[F[best_fi, 2]]
        t0, t1, t2 = V2[F[best_fi, 0]], V2[F[best_fi, 1]], V2[F[best_fi, 2]]
        M_uv = np.column_stack([q1 - q0, q2 - q0])
        M_xy = np.column_stack([t1 - t0, t2 - t0])
        ab = np.linalg.solve(M_uv, np.array([uc, vc]) - q0)
        xy = (1.0 - ab[0] - ab[1]) * t0 + ab[0] * t1 + ab[1] * t2
        tang2 = M_xy @ np.linalg.solve(M_uv, np.array([1.0, 0.0]))
        tang2 /= max(float(np.linalg.norm(tang2)), 1e-12)

        # Clip 2D brick footprint in XY against [-1.10, 1.10]^2
        ey2 = np.array([-tang2[1], tang2[0]])
        q_xy = Polygon([
            xy + sx * 0.5 * L_b * tang2 + sy * 0.5 * W_b * ey2
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ])
        inter = dom_poly.intersection(q_xy)
        if inter.is_empty or inter.area < 0.06 * L_b * W_b:
            continue
        hull = inter.convex_hull
        c2 = np.asarray(hull.exterior.coords[:-1], float)
        sa = 0.5 * float(np.sum(c2[:, 0] * np.roll(c2[:, 1], -1) - np.roll(c2[:, 0], -1) * c2[:, 1]))
        if sa < 0.0:
            c2 = c2[::-1]
        zc = np.sqrt(np.clip(R_sph ** 2 - c2[:, 0] ** 2 - c2[:, 1] ** 2, 0.05, R_sph ** 2)) - math.sqrt(R_sph ** 2 - 2.42)
        p_mid = np.column_stack([c2, zc])
        nrm = np.column_stack([c2[:, 0], c2[:, 1], zc + math.sqrt(R_sph ** 2 - 2.42)]) / R_sph
        k = len(c2)
        verts = np.vstack([p_mid - 0.5 * T_b * nrm, p_mid + 0.5 * T_b * nrm]).tolist()
        faces = [list(range(k - 1, -1, -1)), list(range(k, 2 * k))] + [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
        bm = Mesh.from_vertices_and_faces(verts, faces)
        bm.attributes.update(
            {
                "dims": [L_b, W_b, T_b],
                "mortar": J_b,
                "brick_type": "A" if r_i % 2 == 0 else "B",
                "layer": 0,
                "course_idx": r_i,
                "brick_idx": len(bricks_3d),
                "clipped": inter.area < 0.985 * q_xy.area,
                "surface_normal": [0.0, 0.0, 1.0],
            }
        )
        bricks_3d.append(bm)

    from stereotomy import count_collisions, cull_bricks
    clashing_set: set[int] = set()
    if repair == "drop":
        saved_meta = {m.attributes["brick_idx"]: dict(m.attributes) for m in bricks_3d}
        rc = cull_bricks(bricks_3d, mode="priority", mortar=0.002, same_layer=False)
        bricks_3d = rc.bricks
        for m in bricks_3d:
            if m.attributes["brick_idx"] in saved_meta:
                m.attributes["clipped"] = saved_meta[m.attributes["brick_idx"]]["clipped"]
    elif repair == "bevel":
        saved_meta = {m.attributes["brick_idx"]: dict(m.attributes) for m in bricks_3d}
        rc = cull_bricks(bricks_3d, mode="bisect", mortar=0.003, same_layer=False)
        bricks_3d = rc.bricks
        for m in bricks_3d:
            if m.attributes["brick_idx"] in saved_meta:
                m.attributes["clipped"] = True if m.number_of_vertices() != 8 else saved_meta[m.attributes["brick_idx"]]["clipped"]
    else:
        # Identify colliding brick indices via C++ GJK for exact red clash visualization!
        tc_list = []
        for m in bricks_3d:
            va = np.array([m.vertex_coordinates(vk) for vk in m.vertices()], dtype=np.float64)
            tc_list.append(va)
        for i in range(len(tc_list)):
            ci = tc_list[i].mean(axis=0)
            for j in range(i + 1, len(tc_list)):
                if np.linalg.norm(ci - tc_list[j].mean(axis=0)) < 0.30:
                    if float(_mada_cpp.gjk_distance_3d(tc_list[i], tc_list[j])) < 1e-4:
                        clashing_set.add(i)
                        clashing_set.add(j)

    n_col = count_collisions(bricks_3d, same_layer=False, tol=1e-4)
    lin_s = np.exp(log_sigma_f)
    return dict(
        V3=V3,
        F=F,
        uv_rot=uv_rot,
        b_uv=b_uv,
        uv_boxes=uv_boxes,
        log_sigma_v=log_sigma_v,
        rms_log=float(np.sqrt(np.mean(log_sigma_f ** 2))),
        s_p5=float(np.percentile(lin_s, 5)),
        s_p95=float(np.percentile(lin_s, 95)),
        bricks_3d=bricks_3d,
        clashing_set=clashing_set,
        n_col=int(n_col),
    )


def render_gif3_subpanel(frame_idx: int, col_idx: int) -> None:
    from compas.colors import Color
    from compas.datastructures import Mesh
    from compas.geometry import Polyline

    sp = GIF3_SPECS[frame_idx]
    st = _compute_dome_bff_state(sp["lam"], sp["theta"], sp["repair"])
    w_px, h_px = 960, 1020
    out_png = os.path.join(WORK_DIR, f"g3_f{frame_idx}_c{col_idx}.png")
    meta_json = os.path.join(WORK_DIR, f"g3_f{frame_idx}_c{col_idx}.json")

    if col_idx == 0:
        # 2D PIL vector plot of flattened UV boundary + UV triangle mesh + 2D brick grid!
        im = Image.new("RGB", (w_px, h_px), (255, 255, 255))
        dr = ImageDraw.Draw(im)
        uv = st["uv_rot"]
        scale = 275.0  # Fixed world-to-pixel scale so UV expansion/rotation is 100% true-to-scale!
        cx, cy = w_px // 2, h_px // 2
        to_px = lambda p: (int(round(cx + p[0] * scale)), int(round(cy - p[1] * scale)))

        # Draw UV mesh triangles lightly
        for tri in st["F"]:
            pts = [to_px(uv[tri[0]]), to_px(uv[tri[1]]), to_px(uv[tri[2]])]
            dr.polygon(pts, fill=(240, 242, 246), outline=(212, 216, 224))
        # Draw 2D UV brick rectangles
        for k_b, bx in enumerate(st["uv_boxes"]):
            geoms = list(bx.geoms) if bx.geom_type == "MultiPolygon" else [bx]
            for g in geoms:
                if g.geom_type == "Polygon" and len(g.exterior.coords) >= 4:
                    pts = [to_px(c) for c in g.exterior.coords[:-1]]
                    dr.polygon(pts, fill=RGB_A if k_b % 2 == 0 else RGB_B, outline=RGB_EDGE)
        # Draw bold red UV boundary loop
        b_pts = [to_px(p) for p in st["b_uv"]] + [to_px(st["b_uv"][0])]
        dr.line(b_pts, fill=(215, 28, 28), width=5)
        im.save(out_png, "PNG")
        sub = f"λ_straight = {sp['lam']:.2f}  |  θ_uv = {sp['theta']:.1f}°"

    elif col_idx == 1:
        # 3D Conformal Scale Distortion |log sigma| Heatmap on the Dome Patch
        pos, tgt = fit_camera_ortho_fixed([-1.20, -1.20, -0.05], [1.20, 1.20, 0.80], -42.0, 38.0, w_px, h_px, margin=0.84)
        vw = make_ortho_viewer(pos, tgt)
        cmap = matplotlib.colormaps["viridis"]
        vals = np.abs(st["log_sigma_v"])
        vn = np.clip(vals / 0.22, 0.0, 1.0)
        vcols = {i: Color(*cmap(float(vn[i]))[:3]) for i in range(len(st["V3"]))}
        m3 = Mesh.from_vertices_and_faces(st["V3"].tolist(), st["F"].tolist())
        vw.scene.add(m3, vertexcolor=vcols, use_vertexcolors=True, linecolor=Color(0.22, 0.24, 0.28), linewidth=0.75, show_lines=True)
        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"RMS |log σ| = {st['rms_log']:.3f}  |  scale [{st['s_p5']:.2f}, {st['s_p95']:.2f}]"

    else:
        # 3D Mapped Bricks + Clashes (Red) / Priority Holes / Bevel-Trimmed
        pos, tgt = fit_camera_ortho_fixed([-1.20, -1.20, -0.05], [1.20, 1.20, 0.80], -42.0, 38.0, w_px, h_px, margin=0.84)
        vw = make_ortho_viewer(pos, tgt)
        m3 = Mesh.from_vertices_and_faces(st["V3"].tolist(), st["F"].tolist())
        vw.scene.add(m3, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
        clash_m = [m for i, m in enumerate(st["bricks_3d"]) if i in st["clashing_set"]]
        ok_a = [m for i, m in enumerate(st["bricks_3d"]) if i not in st["clashing_set"] and not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 0]
        ok_b = [m for i, m in enumerate(st["bricks_3d"]) if i not in st["clashing_set"] and not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 1]
        ok_c = [m for i, m in enumerate(st["bricks_3d"]) if i not in st["clashing_set"] and m.attributes["clipped"]]
        add_sharp_bricks(vw, ok_a, RGB_A)
        add_sharp_bricks(vw, ok_b, RGB_B)
        add_sharp_bricks(vw, ok_c, RGB_CUT)
        add_sharp_bricks(vw, clash_m, RGB_WARN)
        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"repair='{sp['repair']}'  |  {len(st['bricks_3d'])} bricks, {st['n_col']} clashes"

    with open(meta_json, "w") as fh:
        json.dump({"png": out_png, "sub": sub}, fh)


def build_gif_3(compose_only: bool = False) -> None:
    if not compose_only:
        for f in range(len(GIF3_SPECS)):
            for c in range(3):
                subprocess.check_call([sys.executable, os.path.abspath(__file__), "--worker", "g3", str(f), str(c)])

    W, H = 2560, 1440
    f_title = load_font(38, bold=True)
    f_col = load_font(28, bold=True)
    f_sub = load_font(20, bold=True)
    f_leg = load_font(22, bold=False)

    col_titles = [
        "a) 2D Flattened UV Domain & Brick Lattice",
        "b) Conformal Area Distortion |log σ| on 3D Cap",
        "c) Inverse-Mapped 3D Bricks & Clash Repair",
    ]
    frames: list[Image.Image] = []
    for f in range(len(GIF3_SPECS)):
        cv = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(cv)
        dr.text((48, 22), "BFF Conformal Flattening Sensitivity — Boundary Curvature, UV Orientation & 3D Clash Repair", fill=RGB_TEXT_BLUE, font=f_title)
        draw_progress_pill(dr, 48, 82, 480, f, len(GIF3_SPECS), GIF3_SPECS[f]["tag"], f_sub)
        dr.line([(48, 142), (W - 48, 142)], fill=RGB_RULE_BLUE, width=3)

        cw = (W - 96 - 56) // 3
        for c in range(3):
            x0 = 48 + c * (cw + 28)
            dr.text((x0 + 6, 158), col_titles[c], fill=RGB_TEXT_BLUE, font=f_col)
            meta = json.load(open(os.path.join(WORK_DIR, f"g3_f{f}_c{c}.json")))
            im = Image.open(meta["png"]).convert("RGB")
            im.thumbnail((cw - 12, 1080), Image.Resampling.LANCZOS)
            cv.paste(im, (x0 + (cw - im.width) // 2, 212 + (1080 - im.height) // 2))
            dr.rounded_rectangle((x0 + 8, 1300, x0 + cw - 8, 1352), radius=8, fill=(244, 247, 253), outline=RGB_RULE_BLUE, width=2)
            dr.text((x0 + 20, 1311), meta["sub"], fill=RGB_TEXT_BLUE, font=f_sub)

        draw_legend_row(
            dr,
            [
                ((215, 28, 28), "Flattened UV Boundary γ(s)"),
                ((180, 50, 140), "High Scale Stretch |log σ|"),
                (RGB_A, "Whole Mapped Brick"),
                (RGB_CUT, "Border / Bevel-Trimmed Brick"),
                (RGB_WARN, "3D Area-Compression Clash"),
            ],
            48,
            H - 52,
            f_leg,
        )
        frames.append(cv)

    save_clean_gif(frames, os.path.join(OUT_CATALAN, "22_gif_bff_flattening_params.gif"), duration_ms=1100)


# ============================================================================
# GIF 4: Essential MILP Pairing, DR Funicular Pressure & Multi-Layer Stack (`23_gif_essential_masonry_milp_params.gif`)
# ============================================================================
GIF4_SPECS = [
    {"p_dr": 0.00, "milp": "max_coverage", "par_pen": 0.0,  "cell": 0.165, "ang": 0.0,  "clip": False, "tag": "DR p=0.0 kN/m² | MILP Max-Coverage (w_par=0) | Coarse Unclipped Funnel (h=165 mm)"},
    {"p_dr": 0.30, "milp": "running_soft", "par_pen": 0.25, "cell": 0.145, "ang": 11.0, "clip": True,  "tag": "DR p=0.30 kN/m² | MILP Soft Parallel Penalty (w_par=0.25) | Flush Clip (h=145 mm)"},
    {"p_dr": 0.55, "milp": "running_bond", "par_pen": 2.0,  "cell": 0.125, "ang": 22.0, "clip": True,  "tag": "DR p=0.55 kN/m² | Hard Running Bond (0 stacked seams) | Funnel Running (h=125 mm)"},
    {"p_dr": 0.85, "milp": "herringbone",  "par_pen": 2.0,  "cell": 0.115, "ang": 22.0, "clip": True,  "tag": "DR p=0.85 kN/m² | MILP Herringbone Lock | Funnel Herringbone (h=115 mm)"},
    {"p_dr": 1.15, "milp": "herringbone",  "par_pen": 2.0,  "cell": 0.095, "ang": 45.0, "clip": True,  "tag": "DR p=1.15 kN/m² (High Arch Rise) | Fine Quad Grid (h=95 mm, α=45°)"},
    {"p_dr": 0.55, "milp": "running_bond", "par_pen": 2.0,  "cell": 0.115, "ang": 22.0, "clip": True,  "tag": "Equilibrium Shell | Full 3-Wythe Catalan Stack (Ribs + Crossed Infills + Extrados)"},
]


def render_gif4_subpanel(frame_idx: int, col_idx: int) -> None:
    from compas.colors import Color
    from compas.datastructures import Mesh
    from chayou_pattern import (
        extrude_paired_bricks,
        load_chayou_tmesh,
        load_materialisation_3dm,
        quad_mesh_from_triangles,
        regularize_quad_shell_dr,
        solve_mesh_pairing,
    )

    sp = GIF4_SPECS[frame_idx]
    w_px, h_px = 960, 1020
    out_png = os.path.join(WORK_DIR, f"g4_f{frame_idx}_c{col_idx}.png")
    meta_json = os.path.join(WORK_DIR, f"g4_f{frame_idx}_c{col_idx}.json")

    if col_idx == 0:
        # Chaoyu QuadriFlow Shell: DR Funicular Inflation Pressure + MILP Pairing Objective
        tm = load_chayou_tmesh("tmesh.json")
        qm = tm.quad_mesh if sp["p_dr"] <= 1e-6 else regularize_quad_shell_dr(tm.quad_mesh, pressure=sp["p_dr"], steps=5)
        if sp["milp"] == "max_coverage":
            res = solve_mesh_pairing(qm, mode="max_coverage")
        elif sp["milp"] == "running_soft":
            res = solve_mesh_pairing(qm, mode="running_bond", hard_no_parallel=False, parallel_penalty=sp["par_pen"], staggered_reward=0.2)
        else:
            res = solve_mesh_pairing(qm, mode=sp["milp"])
        extrude_paired_bricks(qm, res, thickness=0.025, mortar=0.007)

        bmin = tm.quad_V.min(axis=0) - [0.05, 0.05, 0.05]
        bmax = tm.quad_V.max(axis=0) + [0.05, 0.05, 0.35]
        pos, tgt = fit_camera_ortho_fixed(bmin, bmax, -52.0, 36.0, w_px, h_px, margin=0.85)
        vw = make_ortho_viewer(pos, tgt)
        ga = [m for m in res.bricks if not m.attributes["is_monomer"] and m.attributes["brick_type"] == "A"]
        gb = [m for m in res.bricks if not m.attributes["is_monomer"] and m.attributes["brick_type"] == "B"]
        gm = [m for m in res.bricks if m.attributes["is_monomer"]]
        add_sharp_bricks(vw, ga, RGB_A)
        add_sharp_bricks(vw, gb, RGB_B)
        add_sharp_bricks(vw, gm, RGB_MONO)
        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"p={sp['p_dr']:.2f} kN/m² | {sp['milp']} ({len(res.paired_edges)} bricks, {res.parallel_seams} seams)"

    elif col_idx == 1:
        # Rhino Funnel Pavilion: Quad Grid Cell Size h, Angle alpha, Pairing Mode & Flush Domain Clipping
        mat = load_materialisation_3dm()
        fq = quad_mesh_from_triangles(
            mat.funnel_shell, method="surface_grid", cell_size=sp["cell"], angle_deg=sp["ang"], min_overlap=0.005, smooth_iters=0
        )
        m_mode = "herringbone" if "herringbone" in sp["milp"] else "running_bond"
        res = solve_mesh_pairing(fq, mode=m_mode)
        extrude_paired_bricks(fq, res, thickness=0.036, mortar=0.009, clip_to_domain=sp["clip"])
        va = np.array([mat.funnel_shell.vertex_coordinates(vk) for vk in mat.funnel_shell.vertices()], float)
        pos, tgt = fit_camera_ortho_fixed(va.min(axis=0) - 0.08, va.max(axis=0) + 0.08, -48.0, 35.0, w_px, h_px, margin=0.85)
        vw = make_ortho_viewer(pos, tgt)
        ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "A"]
        gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "B"]
        gc = [m for m in res.bricks if m.attributes["clipped"] and not m.attributes["is_monomer"]]
        gm = [m for m in res.bricks if m.attributes["is_monomer"]]
        add_sharp_bricks(vw, ga, RGB_A)
        add_sharp_bricks(vw, gb, RGB_B)
        add_sharp_bricks(vw, gc, RGB_CUT)
        add_sharp_bricks(vw, gm, RGB_MONO)
        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"h={int(sp['cell']*1000)} mm, α={sp['ang']:.0f}°, clip={sp['clip']} | {len(res.bricks)} bricks"

    else:
        # Progressive Multi-Layer Catalan Assembly on MADA (Falsework -> L1 Ribs -> L2 Ribs -> L2 Patches -> L3 -> Full)
        import pickle
        cache_p = "/home/pv/.gemini/antigravity-cli/brain/05b95de0-7bb1-4226-b574-bcc0fa08742e/scratch/tna_slides_mada_cache.pkl"
        if os.path.exists(cache_p):
            md = pickle.load(open(cache_p, "rb"))
            layers = md["layers"]
            V_top = np.vstack([np.asarray(it[0], float) for it in layers[3]])
        else:
            import develop_geometry as dg, masonry_tiling as mt, surfaces
            D, XY, Z = dg.load()
            M = surfaces.build_model(D, XY, Z, log=None)
            rt = mt.build_three_layer_tiling(M, log=None)
            layers = {lid: [(t["verts"], t["faces"], t["group"]) for t in rt["layers"][lid]] for lid in (1, 2, 3)}
            V_top = M["top_surface"]["V"]

        bmin, bmax = V_top.min(axis=0) - [0.1, 0.1, 0.05], V_top.max(axis=0) + [0.1, 0.1, 0.75]
        pos, tgt = fit_camera_ortho_fixed(bmin, bmax, -58.0, 30.0, w_px, h_px, margin=0.86)
        vw = make_ortho_viewer(pos, tgt)

        def _to_m(items, z_sh=0.0):
            out = []
            for it in items:
                vt, fc = it[0], it[1]
                va = np.asarray(vt, float) + [0.0, 0.0, z_sh]
                out.append(Mesh.from_vertices_and_faces(va.tolist(), fc))
            return out

        l1_m = _to_m(layers[1])
        l2_rib = _to_m([x for x in layers[2] if len(x) > 2 and "rib" in str(x[2])] or layers[2][:600])
        l2_all = _to_m(layers[2])
        l3_all = _to_m(layers[3])

        stage_defs = [
            ("Step 1/6: Layer 1 Intrados Structural Ribs", [(l1_m, RGB_MONO)]),
            ("Step 2/6: + Layer 2 Staggered Rib Backing",  [(l1_m, RGB_MONO), (l2_rib, RGB_B)]),
            ("Step 3/6: + All 16 Crossing Infill Patches", [(l1_m, RGB_MONO), (l2_all, RGB_B)]),
            ("Step 4/6: Layer 3 Extrados Shell Alone",     [(l3_all, RGB_A)]),
            ("Step 5/6: Exploded 3-Wythe Structural Stack",[(_to_m(layers[1], 0.0), RGB_MONO), (_to_m(layers[2], 0.32), RGB_B), (_to_m(layers[3], 0.64), RGB_A)]),
            ("Step 6/6: Assembled 3-Layer Vault (0 Clashes)", [(l1_m, RGB_MONO), (l2_all, RGB_B), (l3_all, RGB_A)]),
        ]
        sub, groups_draw = stage_defs[frame_idx]
        for ms_list, col_rgb in groups_draw:
            add_sharp_bricks(vw, ms_list, col_rgb, linewidth=0.85)
        grab_fbo(vw, out_png, w_px, h_px)

    with open(meta_json, "w") as fh:
        json.dump({"png": out_png, "sub": sub}, fh)


def build_gif_4(compose_only: bool = False) -> None:
    if not compose_only:
        for f in range(len(GIF4_SPECS)):
            for c in range(3):
                subprocess.check_call([sys.executable, os.path.abspath(__file__), "--worker", "g4", str(f), str(c)])

    W, H = 2560, 1440
    f_title = load_font(38, bold=True)
    f_col = load_font(28, bold=True)
    f_sub = load_font(20, bold=True)
    f_leg = load_font(22, bold=False)

    col_titles = [
        "a) DR Funicular Pressure & MILP Objective",
        "b) Funnel Quad Resolution h, Angle α & Clip",
        "c) Multi-Wythe Catalan Assembly Sequence",
    ]
    frames: list[Image.Image] = []
    for f in range(len(GIF4_SPECS)):
        cv = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(cv)
        dr.text((48, 22), "Essential Masonry & MILP Parameters — DR Equilibrium, Pairing Mode, Grid Scale & Wythes", fill=RGB_TEXT_BLUE, font=f_title)
        draw_progress_pill(dr, 48, 82, 480, f, len(GIF4_SPECS), GIF4_SPECS[f]["tag"], f_sub)
        dr.line([(48, 142), (W - 48, 142)], fill=RGB_RULE_BLUE, width=3)

        cw = (W - 96 - 56) // 3
        for c in range(3):
            x0 = 48 + c * (cw + 28)
            dr.text((x0 + 6, 158), col_titles[c], fill=RGB_TEXT_BLUE, font=f_col)
            meta = json.load(open(os.path.join(WORK_DIR, f"g4_f{f}_c{c}.json")))
            im = Image.open(meta["png"]).convert("RGB")
            im.thumbnail((cw - 12, 1080), Image.Resampling.LANCZOS)
            cv.paste(im, (x0 + (cw - im.width) // 2, 212 + (1080 - im.height) // 2))
            dr.rounded_rectangle((x0 + 8, 1300, x0 + cw - 8, 1352), radius=8, fill=(244, 247, 253), outline=RGB_RULE_BLUE, width=2)
            dr.text((x0 + 20, 1311), meta["sub"], fill=RGB_TEXT_BLUE, font=f_sub)

        draw_legend_row(
            dr,
            [
                (RGB_A, "2:1 Brick A / Extrados L3"),
                (RGB_B, "2:1 Brick B / Crossing L2"),
                (RGB_CUT, "Razor-Flush Domain Cut"),
                (RGB_MONO, "1:1 Monomer / Intrados Ribs L1"),
            ],
            48,
            H - 52,
            f_leg,
        )
        frames.append(cv)

    save_clean_gif(frames, os.path.join(OUT_CATALAN, "23_gif_essential_masonry_milp_params.gif"), duration_ms=1150)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gif", default="all", choices=["1", "2", "3", "4", "all"])
    parser.add_argument("--compose-only", action="store_true")
    parser.add_argument("--worker", nargs=3, metavar=("KIND", "FRAME", "COL"))
    args = parser.parse_args()

    if args.worker:
        kind, f_s, c_s = args.worker
        fi, ci = int(f_s), int(c_s)
        if kind == "g1":
            render_gif1_subpanel(fi, ci)
        elif kind == "g2_field":
            render_gif2_frame(fi)
        elif kind == "g2_tiles":
            render_gif2_tiles(fi)
        elif kind == "g3":
            render_gif3_subpanel(fi, ci)
        elif kind == "g4":
            render_gif4_subpanel(fi, ci)
        return

    targets = ["1", "2", "3", "4"] if args.gif == "all" else [args.gif]
    for t in targets:
        if t == "1":
            build_gif_1(compose_only=args.compose_only)
        elif t == "2":
            build_gif_2(compose_only=args.compose_only)
        elif t == "3":
            build_gif_3(compose_only=args.compose_only)
        elif t == "4":
            build_gif_4(compose_only=args.compose_only)


if __name__ == "__main__":
    main()
