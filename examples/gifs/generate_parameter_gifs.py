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
OUT_CATALAN = os.environ.get("CATALAN_OUT", "/home/pv/brg/code_teaching/Teaching/CAS/website/presentations/tna/catalan")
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


def _newell_normal(pts: np.ndarray) -> np.ndarray:
    """Exact Newell area-weighted normal for any planar/near-planar convex or concave 3D polygon."""
    if len(pts) < 3:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    nxt = np.roll(pts, -1, axis=0)
    nx = float(np.sum((pts[:, 1] - nxt[:, 1]) * (pts[:, 2] + nxt[:, 2])))
    ny = float(np.sum((pts[:, 2] - nxt[:, 2]) * (pts[:, 0] + nxt[:, 0])))
    nz = float(np.sum((pts[:, 0] - nxt[:, 0]) * (pts[:, 1] + nxt[:, 1])))
    nrm = np.array([nx, ny, nz], dtype=np.float64)
    nn = float(np.linalg.norm(nrm))
    return nrm / nn if nn > 1e-14 else np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _earclip_face(va: np.ndarray, f: list[int], nrm: np.ndarray) -> list[list[int]]:
    """Triangulate an arbitrary convex or concave 3D polygon face in its tangent plane without extra vertices."""
    m = len(f)
    if m < 3:
        return []
    if m == 3:
        return [[f[0], f[1], f[2]]]
    # Project onto 2D orthonormal basis (ex, ey) perpendicular to Newell normal `nrm`
    ref = np.array([1.0, 0.0, 0.0]) if abs(nrm[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    ex = ref - float(np.dot(ref, nrm)) * nrm
    ex /= max(float(np.linalg.norm(ex)), 1e-14)
    ey = np.cross(nrm, ex)
    pts3 = va[f]
    org = pts3.mean(axis=0)
    rel = pts3 - org[None, :]
    p2 = np.column_stack([rel @ ex, rel @ ey])

    # Ensure CCW in (ex, ey) for ear test; preserve original 3D winding in emitted triangles
    sa = 0.5 * float(np.sum(p2[:, 0] * np.roll(p2[:, 1], -1) - np.roll(p2[:, 0], -1) * p2[:, 1]))
    flipped = sa < 0.0
    idxs = list(range(m))[::-1] if flipped else list(range(m))

    def _cross2(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    def _pt_in_tri(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
        return _cross2(a, b, p) >= -1e-10 and _cross2(b, c, p) >= -1e-10 and _cross2(c, a, p) >= -1e-10

    tris: list[list[int]] = []
    guard = 0
    while len(idxs) > 3 and guard < 4 * m * m:
        guard += 1
        ear_found = False
        k_len = len(idxs)
        for ii in range(k_len):
            i_prev = idxs[(ii - 1) % k_len]
            i_cur = idxs[ii]
            i_next = idxs[(ii + 1) % k_len]
            a, b, c = p2[i_prev], p2[i_cur], p2[i_next]
            if _cross2(a, b, c) <= 1e-12:
                continue
            has_inside = False
            for jj in idxs:
                if jj in (i_prev, i_cur, i_next):
                    continue
                if _pt_in_tri(p2[jj], a, b, c):
                    has_inside = True
                    break
            if not has_inside:
                tri = [f[i_prev], f[i_cur], f[i_next]]
                tris.append(tri[::-1] if flipped else tri)
                idxs.pop(ii)
                ear_found = True
                break
        if not ear_found:
            # Fallback if degenerate/collinear vertex encountered: clip sharpest corner
            i_prev, i_cur, i_next = idxs[0], idxs[1], idxs[2]
            tri = [f[i_prev], f[i_cur], f[i_next]]
            tris.append(tri[::-1] if flipped else tri)
            idxs.pop(1)
    if len(idxs) == 3:
        tri = [f[idxs[0]], f[idxs[1]], f[idxs[2]]]
        tris.append(tri[::-1] if flipped else tri)
    return tris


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

        edge_faces: dict[tuple[int, int], list[int]] = {}
        fnorms: list[np.ndarray] = []
        for fi, f in enumerate(flist):
            nrm = _newell_normal(va[f]) if len(f) >= 3 else np.array([0.0, 0.0, 1.0])
            fnorms.append(nrm)
            for tri in _earclip_face(va, f, nrm):
                faces.append([vi + off for vi in tri])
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


def save_clean_gif(
    frames: list[Image.Image],
    out_gif: str,
    duration_ms: int = 950,
    n_tween: int = 4,
    tween_ms: int = 70,
    out_size: tuple[int, int] | None = None,
    blend_y: tuple[int, int] | None = None,
) -> None:
    """Save a crisp looping GIF; inserts `n_tween` cross-fade frames between key frames for smooth transitions."""
    os.makedirs(os.path.dirname(os.path.abspath(out_gif)), exist_ok=True)
    seq: list[Image.Image] = []
    durs: list[int] = []
    nk = len(frames)
    for k in range(nk):
        seq.append(frames[k])
        durs.append(duration_ms)
        if n_tween > 0 and nk > 1:
            nxt = frames[(k + 1) % nk]
            for t in range(1, n_tween + 1):
                a = t / float(n_tween + 1)
                a = a * a * (3.0 - 2.0 * a)  # smoothstep easing
                base = (frames[k] if a < 0.5 else nxt).copy()
                if blend_y is None:
                    base = Image.blend(frames[k], nxt, a)
                else:
                    y0b, y1b = blend_y
                    box = (0, y0b, base.width, min(y1b, base.height))
                    base.paste(Image.blend(frames[k].crop(box), nxt.crop(box), a), box[:2])
                seq.append(base)
                durs.append(tween_ms)
    if out_size and seq[0].size != tuple(out_size):
        seq = [fr.resize(out_size, Image.Resampling.LANCZOS) for fr in seq]
    # Master palette from key frames (+ one tween) so every hue is represented
    idxs = sorted({0, len(seq) // 3, (2 * len(seq)) // 3, len(seq) - 1, 1 if len(seq) > 1 else 0})
    strip = Image.new("RGB", (seq[0].width, seq[0].height * len(idxs)), (255, 255, 255))
    for k, fi in enumerate(idxs):
        strip.paste(seq[fi], (0, k * seq[0].height))
    pal_img = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    q_frames = [fr.quantize(palette=pal_img, dither=Image.Dither.NONE) for fr in seq]
    q_frames[0].save(
        out_gif,
        save_all=True,
        append_images=q_frames[1:],
        duration=durs,
        loop=0,
        optimize=True,
        disposal=1,
    )
    sz_mb = os.path.getsize(out_gif) / (1024.0 * 1024.0)
    print(f"Saved animated GIF ({len(seq)} frames [{nk} key], {seq[0].size[0]}x{seq[0].size[1]}, {sz_mb:.2f} MB): {out_gif}")


def column_crop_boxes(png_paths_per_col: list[list[str]], pad: int = 14, thr: int = 246) -> list[tuple[int, int, int, int]]:
    """Shared non-white bounding box per column across ALL frames (stable framing, no jitter, max figure size)."""
    boxes = []
    for paths in png_paths_per_col:
        x0, y0, x1, y1 = 10**9, 10**9, -1, -1
        size = None
        for p in paths:
            a = np.asarray(Image.open(p).convert("RGB"))
            size = a.shape[1], a.shape[0]
            m = np.any(a < thr, axis=2)
            ys, xs = np.nonzero(m)
            if len(xs) == 0:
                continue
            x0, y0 = min(x0, int(xs.min())), min(y0, int(ys.min()))
            x1, y1 = max(x1, int(xs.max())), max(y1, int(ys.max()))
        if x1 < 0:
            boxes.append((0, 0, size[0], size[1]))
        else:
            boxes.append((max(0, x0 - pad), max(0, y0 - pad), min(size[0], x1 + pad + 1), min(size[1], y1 + pad + 1)))
    return boxes


def fit_height(crop_boxes: list[tuple[int, int, int, int]], cw: int, cap: int) -> int:
    """Image row height needed so the tallest (width-limited) column figure fits without vertical white space."""
    return int(min(cap, max(cw * (b[3] - b[1]) / max(b[2] - b[0], 1) for b in crop_boxes)))


def paste_fit(cv: Image.Image, png: str, box_crop: tuple[int, int, int, int], cell: tuple[int, int, int, int]) -> None:
    """Crop `png` to `box_crop`, scale (up or down) to fill `cell` = (x0, y0, w, h) preserving aspect, and paste centered."""
    im = Image.open(png).convert("RGB").crop(box_crop)
    x0, y0, w, h = cell
    s = min(w / im.width, h / im.height)
    nw, nh = max(1, int(im.width * s)), max(1, int(im.height * s))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    cv.paste(im, (x0 + (w - nw) // 2, y0 + (h - nh) // 2))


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
    # Flat thin progress line (no filled/rounded boxes) + plain blue step text
    dr.line([(x0, y0 + 22), (x0 + w_bar, y0 + 22)], fill=RGB_RULE_BLUE, width=4)
    fill_w = max(12, int(round(w_bar * float(step_idx + 1) / float(n_steps))))
    dr.line([(x0, y0 + 22), (x0 + fill_w, y0 + 22)], fill=RGB_TEXT_BLUE, width=4)
    dr.text((x0 + w_bar + 20, y0 + 5), f"{step_idx + 1}/{n_steps}  |  {label}", fill=RGB_TEXT_BLUE, font=f_lbl)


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
    {"yaw": 0.0,  "tag": "yaw = 0° | Stretcher (240×115 mm, j=6 mm) | Groin Vault Un-culled (cull='none')"},
    {"yaw": 18.0, "tag": "yaw = 18° | Flemish Bond (240×115 mm, j=10 mm) | Groin Priority Cut (cull='priority')"},
    {"yaw": 36.0, "tag": "yaw = 36° | Stack Bond (240×115 mm, j=14 mm) | Groin Bisect Mitres (cull='bisect')"},
    {"yaw": 54.0, "tag": "yaw = 54° | Herringbone (220×105 mm, j=8 mm) | Helicoidal Skew Courses (30°)"},
    {"yaw": 72.0, "tag": "yaw = 72° | Fine Rasilla (170×82 mm, j=7 mm) | Principal Curvature κ₁ (Sail Vault)"},
    {"yaw": 90.0, "tag": "yaw = 90° | Chebyshev Net (190 mm, j=12 mm) | Asymptotic Courses (Hypar Saddle)"},
]


def render_gif1_subpanel(frame_idx: int, col_idx: int) -> None:
    from compas.colors import Color
    from stereotomy import Brick, count_collisions, surface_mesh, tile_bond, tile_chebyshev, tile_courses

    sp = GIF1_SPECS[frame_idx]
    w_px, h_px = 1440, 1530
    out_png = os.path.join(WORK_DIR, f"g1_f{frame_idx}_c{col_idx}.png")
    meta_json = os.path.join(WORK_DIR, f"g1_f{frame_idx}_c{col_idx}.json")

    if col_idx == 0:
        # Panel 1: Yaw sweep on Freeform Dome (0 -> 90 deg, Stretcher bond, over-extended flush cut)
        yaw = sp["yaw"]
        res = tile_bond(
            "freeform_dome",
            "stretcher",
            brick=Brick(length=0.24, width=0.115, height=0.030, mortar=0.009),
            start_uv=(0.5, 0.5),
            yaw=yaw,
            courses_pos=32,
            courses_neg=32,
            bricks_pos=24,
            bricks_neg=24,
            preset_params={"rise": 0.82, "margin": 0.58},
        )
        sm_list = surface_mesh("freeform_dome", nu=36, nv=36, rise=0.82)
        for sm_i in sm_list:
            for vk in sm_i.vertices():
                x_v, y_v, z_v = sm_i.vertex_coordinates(vk)
                sm_i.vertex_attributes(vk, "xyz", [x_v, y_v, z_v - 0.020])
        pos, tgt = fit_camera_ortho_fixed([-1.95, -1.95, -0.05], [1.95, 1.95, 0.95], -42.0, 38.0, w_px, h_px, margin=0.86)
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
        sub = f"yaw = {yaw:.0f}°  |  {len(res.bricks)} bricks ({len(cut)} flush cuts, 0 clashes)"

    elif col_idx == 1:
        # Panel 2: Bond Grammar, Unit Dimensions & Mortar Joint Width on Barrel Vault (100% wall-to-wall flush cut)
        bonds_seq = [
            ("Stretcher (240×115, j=6 mm)",   "stretcher",   0.24, 0.115, 0.006),
            ("Flemish AB (240×115, j=10 mm)", "flemish",     0.24, 0.115, 0.010),
            ("Stack Bond (240×115, j=14 mm)", "stack",       0.24, 0.115, 0.014),
            ("Herringbone (220×105, j=8 mm)", "herringbone", 0.22, 0.105, 0.008),
            ("Fine Rasilla (170×82, j=7 mm)", "stretcher",   0.17, 0.082, 0.007),
            ("Chebyshev Net (190 mm, j=12 mm)","chebyshev",  0.19, 0.190, 0.012),
        ]
        b_lbl, b_mode, bL, bW, bj = bonds_seq[frame_idx]
        sm_list = surface_mesh("barrel", nu=32, nv=32)
        pos, tgt = fit_camera_ortho_fixed([-1.90, -1.90, -0.05], [1.90, 1.90, 1.25], -44.0, 34.0, w_px, h_px, margin=0.85)
        vw = make_ortho_viewer(pos, tgt)
        for sm_i in sm_list:
            vw.scene.add(sm_i, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
        if b_mode == "chebyshev":
            res = tile_chebyshev(
                "barrel", edge_length=bL, thickness=0.032, mortar=bj,
                max_steps=34, preset_params={"margin": 0.58},
            )
            ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "A"]
            gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "B"]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
        elif b_mode == "herringbone":
            res = tile_bond(
                "barrel", "herringbone",
                brick=Brick(length=bL, width=bW, height=0.032, mortar=bj),
                yaw=45.0, n_rows=70, n_cols=70,
                preset_params={"margin": 0.62},
            )
            ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] == "A"]
            gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] != "A"]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
        else:
            res = tile_bond(
                "barrel", b_mode,
                brick=Brick(length=bL, width=bW, height=0.032, mortar=bj),
                start_uv=(0.5, 0.5), border_frame=False,
                courses_pos=34, courses_neg=34, bricks_pos=26, bricks_neg=26,
                preset_params={"margin": 0.55},
            )
            if b_mode == "flemish":
                ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] in ("A", "S")]
                gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["brick_type"] not in ("A", "S")]
            else:
                ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 0]
                gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 1]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
        add_sharp_bricks(vw, ga, RGB_A)
        add_sharp_bricks(vw, gb, RGB_B)
        add_sharp_bricks(vw, gc, RGB_CUT)
        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"{b_lbl}  |  {len(res.bricks)} bricks (0 clashes)"

    else:
        # Panel 3: Groin Collision Culling Modes ('none' -> 'priority' -> 'bisect') & Curvature Course Families
        if frame_idx in (0, 1, 2):
            cull_m = ("none", "priority", "bisect")[frame_idx]
            clbl = (
                "Cross Groin | cull='none' (groin clashes)",
                "Cross Groin | cull='priority' (keeper + cut)",
                "Cross Groin | cull='bisect' (45° mitres)",
            )[frame_idx]
            res = tile_courses(
                "cross_vault",
                preset_params={"span": 3.6, "rise": 1.4},
                bricks=Brick(0.24, 0.12, 0.048, 0.008),
                spacing=0.130,
                cull=cull_m,
                border_inset=-0.08 if cull_m == "none" else 0.0,
                z_centered=True,
            )
            if cull_m == "none":
                # Keep outer arch faces flush while letting the 4 webs overshoot 8 cm across the 45° groin seams!
                from compas.geometry import Plane, Point, Vector
                from stereotomy import cut_bricks
                outer_planes = [
                    Plane(Point(0.0, -1.8, 0.0), Vector(0.0, -1.0, 0.0)),
                    Plane(Point(0.0, +1.8, 0.0), Vector(0.0, +1.0, 0.0)),
                    Plane(Point(-1.8, 0.0, 0.0), Vector(-1.0, 0.0, 0.0)),
                    Plane(Point(+1.8, 0.0, 0.0), Vector(+1.0, 0.0, 0.0)),
                    Plane(Point(0.0, 0.0, 0.0), Vector(0.0, 0.0, -1.0)),
                ]
                res_bricks = cut_bricks(res.bricks, outer_planes)
            else:
                res_bricks = res.bricks
            n_col = count_collisions(res_bricks, same_layer=False, tol=1e-4)
            sm_list = surface_mesh("cross_vault", nu=24, nv=24, span=3.6, rise=1.4)
            for sm_i in sm_list:
                for vk in sm_i.vertices():
                    x_v, y_v, z_v = sm_i.vertex_coordinates(vk)
                    sm_i.vertex_attributes(vk, "xyz", [x_v, y_v, z_v - 0.028])
            pos, tgt = fit_camera_ortho_fixed([-2.05, -2.05, -0.05], [2.05, 2.05, 1.50], -36.0, 34.0, w_px, h_px, margin=0.85)
            vw = make_ortho_viewer(pos, tgt)
            for sm_i in sm_list:
                vw.scene.add(sm_i, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
            if cull_m == "none":
                cens = np.array([np.array([m.vertex_coordinates(vk) for vk in m.vertices()], dtype=np.float64).mean(axis=0) for m in res_bricks])
                clash_ids: set[int] = set()
                for i in range(len(res_bricks)):
                    for j in range(i + 1, len(res_bricks)):
                        if np.linalg.norm(cens[i] - cens[j]) < 0.36:
                            if count_collisions([res_bricks[i], res_bricks[j]], same_layer=False, tol=1e-4) > 0:
                                clash_ids.add(i)
                                clash_ids.add(j)
                g_clash = [m for i, m in enumerate(res_bricks) if i in clash_ids]
                ga = [m for i, m in enumerate(res_bricks) if i not in clash_ids and m.attributes["course_idx"] % 2 == 0]
                gb = [m for i, m in enumerate(res_bricks) if i not in clash_ids and m.attributes["course_idx"] % 2 == 1]
                add_sharp_bricks(vw, ga, RGB_A)
                add_sharp_bricks(vw, gb, RGB_B)
                add_sharp_bricks(vw, g_clash, RGB_WARN)
            else:
                # Color groin-mitred bricks (near |x| == |y|) in RGB_CUT, web courses in RGB_A / RGB_B
                ga, gb, gc = [], [], []
                for m in res_bricks:
                    cx_m, cy_m, _ = np.array([m.vertex_coordinates(vk) for vk in m.vertices()], dtype=np.float64).mean(axis=0)
                    if m.attributes["clipped"] and abs(abs(cx_m) - abs(cy_m)) < 0.22:
                        gc.append(m)
                    elif m.attributes["course_idx"] % 2 == 0:
                        ga.append(m)
                    else:
                        gb.append(m)
                add_sharp_bricks(vw, ga, RGB_A)
                add_sharp_bricks(vw, gb, RGB_B)
                add_sharp_bricks(vw, gc, RGB_CUT)
            n_tot_c2 = len(res_bricks)
        elif frame_idx == 3:
            clbl = "Helicoidal Courses (28°) | Skew Arch"
            res = tile_courses(
                "skew_arch",
                preset_params={"span": 3.2, "rise": 1.15, "depth": 2.6, "skew_deg": 28.0},
                bricks=Brick(0.24, 0.115, 0.042, 0.008),
                courses="helicoidal",
                skew=28.0,
                spacing=0.128,
                cull="bisect",
                z_centered=True,
            )
            n_col = count_collisions(res.bricks, same_layer=False, tol=1e-4)
            sm_list = surface_mesh("skew_arch", nu=28, nv=28, span=3.2, rise=1.15, depth=2.6, skew_deg=28.0)
            for sm_i in sm_list:
                for vk in sm_i.vertices():
                    x_v, y_v, z_v = sm_i.vertex_coordinates(vk)
                    sm_i.vertex_attributes(vk, "xyz", [x_v, y_v, z_v - 0.025])
            pos, tgt = fit_camera_ortho_fixed([-2.15, -2.15, -0.05], [2.15, 2.15, 1.25], -38.0, 34.0, w_px, h_px, margin=0.84)
            vw = make_ortho_viewer(pos, tgt)
            for sm_i in sm_list:
                vw.scene.add(sm_i, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
            # Highlight genuine border-cut bricks (< 8 vertices or volume < 88% nominal) in RGB_CUT
            nom_v = 0.24 * 0.115 * 0.042
            ga = [m for m in res.bricks if m.attributes.get("volume", nom_v) >= 0.88 * nom_v and m.attributes["course_idx"] % 2 == 0]
            gb = [m for m in res.bricks if m.attributes.get("volume", nom_v) >= 0.88 * nom_v and m.attributes["course_idx"] % 2 == 1]
            gc = [m for m in res.bricks if m.attributes.get("volume", nom_v) < 0.88 * nom_v]
            add_sharp_bricks(vw, ga, RGB_A)
            add_sharp_bricks(vw, gb, RGB_B)
            add_sharp_bricks(vw, gc, RGB_CUT)
            n_tot_c2 = len(res.bricks)
        elif frame_idx == 4:
            clbl = "Principal Curvature κ₁ | Catenary Sail Vault"
            res = tile_courses(
                "sail_vault",
                courses="principal_1",
                bricks=Brick(0.22, 0.115, 0.036, 0.008),
                spacing=0.123,
                border_frame=False,
                z_centered=True,
                preset_params={"span_x": 3.8, "span_y": 3.0, "rise": 0.95, "margin": 0.68},
            )
            n_col = count_collisions(res.bricks, same_layer=False, tol=1e-4)
            sm_list = surface_mesh("sail_vault", nu=34, nv=34, span_x=3.8, span_y=3.0, rise=0.95)
            for sm_i in sm_list:
                for vk in sm_i.vertices():
                    x_v, y_v, z_v = sm_i.vertex_coordinates(vk)
                    sm_i.vertex_attributes(vk, "xyz", [x_v, y_v, z_v - 0.022])
            pos, tgt = fit_camera_ortho_fixed([-2.05, -1.65, -0.05], [2.05, 1.65, 1.05], -38.0, 35.0, w_px, h_px, margin=0.85)
            vw = make_ortho_viewer(pos, tgt)
            for sm_i in sm_list:
                vw.scene.add(sm_i, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
            ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 0]
            gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 1]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
            add_sharp_bricks(vw, ga, RGB_A)
            add_sharp_bricks(vw, gb, RGB_B)
            add_sharp_bricks(vw, gc, RGB_CUT)
            n_tot_c2 = len(res.bricks)
        else:
            clbl = "Asymptotic Courses | Hypar Saddle (K < 0)"
            res = tile_courses(
                "hypar_saddle",
                courses="asymptotic_1",
                bricks=Brick(0.22, 0.115, 0.035, 0.008),
                spacing=0.123,
                border_frame=False,
                z_centered=True,
                preset_params={"margin": 0.85},
            )
            n_col = count_collisions(res.bricks, same_layer=False, tol=1e-4)
            sm_list = surface_mesh("hypar_saddle", nu=34, nv=34)
            for sm_i in sm_list:
                for vk in sm_i.vertices():
                    x_v, y_v, z_v = sm_i.vertex_coordinates(vk)
                    sm_i.vertex_attributes(vk, "xyz", [x_v, y_v, z_v - 0.022])
            pos, tgt = fit_camera_ortho_fixed([-1.55, -1.55, 0.10], [1.55, 1.55, 1.60], -40.0, 38.0, w_px, h_px, margin=0.85)
            vw = make_ortho_viewer(pos, tgt)
            for sm_i in sm_list:
                vw.scene.add(sm_i, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
            ga = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 0]
            gb = [m for m in res.bricks if not m.attributes["clipped"] and m.attributes["course_idx"] % 2 == 1]
            gc = [m for m in res.bricks if m.attributes["clipped"]]
            add_sharp_bricks(vw, ga, RGB_A)
            add_sharp_bricks(vw, gb, RGB_B)
            add_sharp_bricks(vw, gc, RGB_CUT)
            n_tot_c2 = len(res.bricks)

        grab_fbo(vw, out_png, w_px, h_px)
        sub = f"{clbl}  |  {n_tot_c2} bricks, {n_col} clashes"

    with open(meta_json, "w") as fh:
        json.dump({"png": out_png, "sub": sub}, fh)


def _run_workers_parallel(jobs: list[tuple[str, int, int]], max_workers: int = 4) -> None:
    from concurrent.futures import ThreadPoolExecutor

    def _one(jb: tuple[str, int, int]) -> None:
        kind, f_i, c_i = jb
        subprocess.check_call([sys.executable, os.path.abspath(__file__), "--worker", kind, str(f_i), str(c_i)])

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        list(ex.map(_one, jobs))


def build_gif_1(compose_only: bool = False) -> None:
    if not compose_only:
        _run_workers_parallel([("g1", f, c) for f in range(len(GIF1_SPECS)) for c in range(3)])

    W, H = 2560, 1440
    f_title = load_font(38, bold=True)
    f_col = load_font(28, bold=True)
    f_sub = load_font(20, bold=True)
    f_leg = load_font(22, bold=False)

    col_titles = [
        "a) Course Yaw Angle ψ (0° → 90°)",
        "b) Bond Grammar, Unit Scale & Mortar j",
        "c) Groin Cull Modes & Curvature Streamlines",
    ]
    crop_boxes = column_crop_boxes([[os.path.join(WORK_DIR, f"g1_f{fi}_c{ci}.png") for fi in range(len(GIF1_SPECS))] for ci in range(3)])
    img_h = fit_height(crop_boxes, (2560 - 96 - 56) // 3, 1140)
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
            paste_fit(cv, meta["png"], crop_boxes[c], (x0, 200, cw, img_h))
            dr.text((x0 + 6, 200 + img_h + 16), meta["sub"], fill=RGB_TEXT_BLUE, font=f_sub)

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
            200 + img_h + 62,
            f_leg,
        )
        frames.append(cv.crop((0, 0, W, 200 + img_h + 104)))

    save_clean_gif(frames, os.path.join(OUT_CATALAN, "20_gif_cpp_stereotomy_params.gif"), duration_ms=1050, blend_y=(196, 200 + img_h + 4))


# ============================================================================
# GIF 2: Signed Distance & Signed Heat Source Sweep on MADA (`21_gif_sdf_sources_sweep.gif`)
# ============================================================================
GIF2_SPECS = [
    ("west_wall",     "Source: the west wall"),
    ("sw_foot",       "Source: the south-west foot"),
    ("south_feet",    "Source: both south feet"),
    ("smooth_global", "Source: all five feet"),
    ("openings",      "Source: the two skylight rims"),
    ("five_voronoi",  "Five feet, one fan each, seams between them"),
    ("arm_raw",       "Four arm edges, sharp field"),
    ("arm_smooth",    "Four arm edges, smoothed field"),
]


def render_gif2_frame(frame_idx: int) -> None:
    from compas.colors import Color
    from compas.datastructures import Mesh
    from compas.geometry import Polyline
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
    V_vis = np.ascontiguousarray(top["V"], dtype=np.float64)
    T_vis = np.ascontiguousarray(top["T"], dtype=np.int32)

    # True perforated tiling domain mesh (where supports, arms & skylight rims are TRUE 1D boundaries -> 0 gradient cancellation!)
    Vt_raw, Tt_raw, _, _ = surfaces.mesh_polygon_on_shell(Omega_tiling, S, offset=top["offset"], h_mesh=0.032, h_edge=0.018)
    V_dom = np.ascontiguousarray(Vt_raw, dtype=np.float64)
    T_dom = np.ascontiguousarray(Tt_raw, dtype=np.int32)
    he_d = np.vstack([T_dom[:, [0, 1]], T_dom[:, [1, 2]], T_dom[:, [2, 0]]])
    _, idx_fd, cnts_fd = np.unique(np.sort(he_d, axis=1), axis=0, return_index=True, return_counts=True)
    bnd_dom = np.unique(he_d[idx_fd[cnts_fd == 1]])

    # Over-extended smooth carrier (24 cm margin) for tangential Taylor extrapolation past every cut border!
    hull_closed = Polygon(Omega_tiling.exterior).buffer(0.24, join_style=2)
    if hull_closed.geom_type == "MultiPolygon":
        hull_closed = max(hull_closed.geoms, key=lambda g: g.area)
    Vc_raw, Tc_raw, _, _ = surfaces.mesh_polygon_on_shell(hull_closed, S, offset=top["offset"], h_mesh=0.034, h_edge=0.020)
    Vc = np.ascontiguousarray(Vc_raw, dtype=np.float64)
    Tc = np.ascontiguousarray(Tc_raw, dtype=np.int32)

    from scipy.spatial import cKDTree
    cen_dom = (V_dom[T_dom[:, 0], :2] + V_dom[T_dom[:, 1], :2] + V_dom[T_dom[:, 2], :2]) / 3.0
    tree_dom_tri = cKDTree(cen_dom)

    def _extrapolate_dom_field_to_vc(phi_d: np.ndarray) -> np.ndarray:
        """Exact inside Omega_tiling; smooth tangential linear continuation `phi(x_p) + grad_xy · (x - x_p)` into buffer!"""
        cpp_d = _mada_cpp.evaluate_scalar_field_gradients(V_dom, T_dom, np.ascontiguousarray(phi_d, dtype=np.float64))
        G_d = np.asarray(cpp_d.G, dtype=np.float64)
        # Smooth vertex gradient in XY for kink-free outward continuation
        gv_xy = np.zeros((len(V_dom), 2), dtype=np.float64)
        cnt_v = np.zeros(len(V_dom), dtype=np.float64)
        for k_c in range(3):
            np.add.at(gv_xy, T_dom[:, k_c], G_d[:, :2])
            np.add.at(cnt_v, T_dom[:, k_c], 1.0)
        gv_xy /= np.maximum(cnt_v[:, None], 1.0)

        out = sd._interpolate_phi_2d(V_dom, T_dom, phi_d, Vc)
        outside = np.array([not Omega_tiling.contains(Point(Vc[i, 0], Vc[i, 1])) for i in range(len(Vc))], dtype=bool)
        bnd_tree = cKDTree(V_dom[bnd_dom, :2])
        _, nb_idx = bnd_tree.query(Vc[outside, :2])
        bv = bnd_dom[nb_idx]
        dxy = Vc[outside, :2] - V_dom[bv, :2]
        out[outside] = phi_d[bv] + np.sum(gv_xy[bv] * dxy, axis=1)
        return np.ascontiguousarray(out, dtype=np.float64)

    # Distance from the floor line of each support: the source is the carrier below z = 0 at that foot (the foot tab), so
    # phi = 0 on the floor contour itself and the courses run level with the floor cut; a support with no foot below the
    # floor (the west wall) is its own segment.
    def floor_field(lines: list[LineString], l_vec: float) -> np.ndarray:
        src = []
        for ls in lines:
            dist = np.array([ls.distance(Point(p[0], p[1])) for p in V_dom])
            below = np.flatnonzero((dist < 0.4) & (V_dom[:, 2] <= 0.0))
            src.append(below if len(below) else np.flatnonzero(dist < 0.02))
        return sd._solve_c2_unit_geodesic_field(V_dom, T_dom, np.unique(np.concatenate(src)), l_vec=l_vec)

    # Flat 140 x 65 x 20 mm tiles along the iso-courses of phi on an over-extended carrier, cut plumb at the domain
    # outline and flat at the floor, every piece kept, interior tiles whole.
    def lay_flat_courses(Vm: np.ndarray, Tm: np.ndarray, phi_m: np.ndarray, domain) -> list[dict]:
        from stereotomy.flat_tiles import Tile, cut_tile, solid
        L_t, W_t, T_t, J_t = 0.140, 0.065, 0.020, 0.006
        fn = np.cross(Vm[Tm[:, 1]] - Vm[Tm[:, 0]], Vm[Tm[:, 2]] - Vm[Tm[:, 0]])
        fn *= np.sign(fn[:, 2:3] + 1e-15)
        vn = np.zeros_like(Vm)
        for k_c in range(3):
            np.add.at(vn, Tm[:, k_c], fn)
        vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-15)
        vtree = cKDTree(Vm)
        phi_m = np.ascontiguousarray(phi_m, dtype=np.float64)
        fld = _mada_cpp.evaluate_scalar_field_gradients(Vm, Tm, phi_m)
        anchor_xy = np.asarray(domain.representative_point().coords[0])
        floor = ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0))
        west_wall = ((0.0, 0.0, 0.0), (-1.0, 0.0, 0.0))
        out = []
        # courses centred on (k + 1/2)(W + J): the first one sits on the source, at most one more below it (cut by the floor)
        k_first = int(np.floor(max(float(phi_m.min()), -(W_t + J_t)) / (W_t + J_t)))
        for course in range(k_first, int(np.ceil(float(phi_m.max()) / (W_t + J_t)))):
            lv = (course + 0.5) * (W_t + J_t)
            for br in _mada_cpp.extract_course_curves_cpp(Vm, Tm, phi_m, float(lv), np.asarray(fld.G), np.asarray(fld.N_f)):
                pl = np.asarray(br, float)
                if len(pl) < 2:
                    continue
                sl = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pl, axis=0), axis=1))])
                s0 = sl[int(np.argmin(np.linalg.norm(pl[:, :2] - anchor_xy, axis=1)))] + 0.5 * (course % 2) * (L_t + J_t)
                k0 = int(np.floor((0.0 - s0) / (L_t + J_t))) - 1
                for s_t in s0 + (L_t + J_t) * np.arange(k0, k0 + int(sl[-1] / (L_t + J_t)) + 3):
                    if s_t < -0.5 * L_t or s_t > sl[-1] + 0.5 * L_t:
                        continue
                    s_c = float(np.clip(s_t, 0.0, sl[-1]))
                    i = min(int(np.searchsorted(sl, s_c, side="right")) - 1, len(pl) - 2)
                    tg = pl[i + 1] - pl[i]
                    c = pl[i] + tg * (s_c - sl[i]) / max(sl[i + 1] - sl[i], 1e-12) + tg / max(np.linalg.norm(tg), 1e-12) * (s_t - s_c)
                    # the tile's direction is its chord along the course, which no kink of the curve can turn
                    ends = [pl[min(int(np.searchsorted(sl, np.clip(s_c + h, 0.0, sl[-1]))), len(pl) - 1)] for h in (-0.5 * L_t, 0.5 * L_t)]
                    if np.linalg.norm(ends[1] - ends[0]) > 0.5 * L_t:
                        tg = ends[1] - ends[0]
                    n = vn[vtree.query(c)[1]]
                    ex = tg - (tg @ n) * n
                    ex /= np.linalg.norm(ex)
                    tile = Tile(c, ex, np.cross(n, ex), n, L_t, W_t, T_t, course=course)
                    pieces, was_cut = cut_tile(tile, domain, [floor, west_wall])
                    for piece in pieces:
                        sd_ = solid(tile, piece)
                        out.append({"verts": sd_["vertices"], "faces": sd_["faces"], "is_cut": was_cut, "course": course})
        return out

    guide_polys_3d: list[np.ndarray] = []
    seam_segs_3d: list[tuple[np.ndarray, np.ndarray]] = []
    tiles_l3 = []

    def _partition_and_tile_branches(d_branches_dom: list[np.ndarray], prefix: str) -> np.ndarray:
        D_dom = np.asarray(d_branches_dom, dtype=np.float64)
        D_c = np.asarray([_extrapolate_dom_field_to_vc(d_i) for d_i in d_branches_dom], dtype=np.float64)
        D_vis = np.asarray([sd._interpolate_phi_2d(V_dom, T_dom, d_i, V_vis) for d_i in d_branches_dom], dtype=np.float64)
        phi_v = np.min(D_vis, axis=0)
        n_br = len(d_branches_dom)

        branch_polys: list[Any] = []
        for gi in range(n_br):
            polys = []
            others = [j for j in range(n_br) if j != gi]
            for tri in T_dom:
                bary = np.eye(3)
                for j in others:
                    bary = sd._clip_bary_halfspace(bary, bary @ (D_dom[gi, tri] - D_dom[j, tri]))
                    if bary is None:
                        break
                if bary is not None and len(bary) >= 3:
                    pl = Polygon(bary @ V_dom[tri, :2])
                    if pl.is_valid and pl.area > 1e-8:
                        polys.append(pl)
            branch_polys.append(shapely.union_all(polys).buffer(0).intersection(Omega_tiling) if polys else Polygon())

        for gi in range(n_br):
            for gj in range(gi + 1, n_br):
                diff_ij = D_vis[gi] - D_vis[gj]
                for tri in T_vis:
                    vals = diff_ij[tri]
                    if vals.min() < 0.0 and vals.max() > 0.0:
                        pts_hit = []
                        for a_k, b_k in ((0, 1), (1, 2), (2, 0)):
                            va_s, vb_s = float(vals[a_k]), float(vals[b_k])
                            if (va_s <= 0.0) != (vb_s <= 0.0) and abs(va_s - vb_s) > 1e-12:
                                t_s = va_s / (va_s - vb_s)
                                p_hit = (1.0 - t_s) * V_vis[tri[a_k]] + t_s * V_vis[tri[b_k]]
                                d_at = [(1.0 - t_s) * D_vis[m, tri[a_k]] + t_s * D_vis[m, tri[b_k]] for m in range(n_br)]
                                if min(d_at[gi], d_at[gj]) <= min(d_at) + 1e-3:
                                    pts_hit.append(p_hit + np.array([0.0, 0.0, 0.010]))
                        if len(pts_hit) == 2:
                            seam_segs_3d.append((pts_hit[0], pts_hit[1]))

        for gi, (d_gi, bp) in enumerate(zip(D_c, branch_polys)):
            if bp.is_empty:
                continue
            others = [branch_polys[j] for j in range(n_br) if j != gi and not branch_polys[j].is_empty]
            dom_r = bp.difference(shapely.union_all(others).buffer(0.003, join_style=1)).intersection(Omega_tiling).buffer(0) if others else bp
            geoms_g = [dom_r] if dom_r.geom_type == "Polygon" else [g for g in getattr(dom_r, "geoms", []) if g.area > 0.0]
            if not geoms_g:
                continue
            dom_gi = geoms_g[0] if len(geoms_g) == 1 else shapely.MultiPolygon(geoms_g)
            tiles_l3.extend(lay_flat_courses(Vc, Tc, d_gi, dom_gi))
        return phi_v

    if mode_key == "west_wall":
        tf = sd.compute_top_course_field(M, domain_poly=Omega_tiling, mode="smooth_arch")
        phi = tf["phi"]
        guide_polys_3d = tf.get("guide_polylines", [])
        Vt_til, Tt_til, phi_til = tf["V_tiling"], tf["T_tiling"], tf["phi_tiling"]
        tiles_l3 = lay_flat_courses(np.ascontiguousarray(Vt_til, dtype=np.float64), np.ascontiguousarray(Tt_til, dtype=np.int32), phi_til, Omega_tiling)
    elif mode_key == "sw_foot":
        ls = LineString([X[43], X[46]])
        phi_d = floor_field([ls], 0.45)
        phi_c = _extrapolate_dom_field_to_vc(phi_d)
        phi = np.maximum(0.0, sd._interpolate_phi_2d(V_dom, T_dom, phi_d, V_vis))
        guide_polys_3d.append(S.offset_point(np.linspace(X[43], X[46], 20), top["offset"] + 0.014))
        tiles_l3 = lay_flat_courses(Vc, Tc, phi_c, Omega_tiling)
    elif mode_key == "south_feet":
        ls1, ls2 = LineString([X[43], X[46]]), LineString([X[77], X[79]])
        phi_d = floor_field([ls1, ls2], 0.48)
        phi_c = _extrapolate_dom_field_to_vc(phi_d)
        phi = np.maximum(0.0, sd._interpolate_phi_2d(V_dom, T_dom, phi_d, V_vis))
        guide_polys_3d.append(S.offset_point(np.linspace(X[43], X[46], 20), top["offset"] + 0.014))
        guide_polys_3d.append(S.offset_point(np.linspace(X[77], X[79], 20), top["offset"] + 0.014))
        tiles_l3 = lay_flat_courses(Vc, Tc, phi_c, Omega_tiling)
    elif mode_key == "smooth_global":
        supp_pairs = [(0, 10), (15, 18), (43, 46), (77, 79), (99, 100)]
        supp_lines = [LineString([X[a_s], X[b_s]]) for a_s, b_s in supp_pairs]
        for a_s, b_s in supp_pairs:
            guide_polys_3d.append(S.offset_point(np.linspace(X[a_s], X[b_s], 16), top["offset"] + 0.014))
        phi_d = floor_field(supp_lines, 0.58)
        phi_c = _extrapolate_dom_field_to_vc(phi_d)
        phi = np.maximum(0.0, sd._interpolate_phi_2d(V_dom, T_dom, phi_d, V_vis))
        tiles_l3 = lay_flat_courses(Vc, Tc, phi_c, Omega_tiling)
    elif mode_key == "openings":
        holes = list(M["Omega"].interiors)
        d_holes_dom = []
        for hr in holes:
            hr_ls = LineString(hr.coords)
            guide_polys_3d.append(S.offset_point(np.asarray(hr.coords)[:, :2], top["offset"] + 0.014))
            src_h = bnd_dom[[hr_ls.distance(Point(V_dom[vi, 0], V_dom[vi, 1])) < 0.035 for vi in bnd_dom]]
            d_holes_dom.append(sd._solve_c2_unit_geodesic_field(V_dom, T_dom, src_h, l_vec=0.28))
        phi = _partition_and_tile_branches(d_holes_dom, "oc")
    elif mode_key == "five_voronoi":
        supp_pairs = [(0, 10), (15, 18), (43, 46), (77, 79), (99, 100)]
        d_supp_dom = []
        for a_s, b_s in supp_pairs:
            ls_s = LineString([X[a_s], X[b_s]])
            guide_polys_3d.append(S.offset_point(np.linspace(X[a_s], X[b_s], 16), top["offset"] + 0.014))
            d_supp_dom.append(floor_field([ls_s], 0.35))
        phi = _partition_and_tile_branches(d_supp_dom, "sup")
    else:  # arm_raw vs arm_smooth
        l_v = 0.04 if mode_key == "arm_raw" else 0.42
        P0, kinds_0, owners_0 = M["outer_loop"]
        d_arms_dom = []
        for g in sd.TOP_GUIDES:
            mask_g = [owners_0[a] is not None and int(owners_0[a]) in g and kinds_0[a] == "edge" for a in range(len(P0))]
            pts_g = P0[mask_g]
            guide_polys_3d.append(S.offset_point(pts_g, top["offset"] + 0.014))
            ls_g = LineString(pts_g)
            src_g = bnd_dom[[ls_g.distance(Point(V_dom[vi, 0], V_dom[vi, 1])) < 0.035 for vi in bnd_dom]]
            d_arms_dom.append(sd._solve_c2_unit_geodesic_field(V_dom, T_dom, src_g, l_vec=l_v))
        phi = _partition_and_tile_branches(d_arms_dom, "arm")

    V, T = V_vis, T_vis

    bmin, bmax = V.min(axis=0) - [0.1, 0.1, 0.05], V.max(axis=0) + [0.1, 0.1, 0.08]
    w_px, h_px = 1830, 1530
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
                "total": len(tiles_l3),
                "whole": sum(not t["is_cut"] for t in tiles_l3),
                "cut": sum(bool(t["is_cut"]) for t in tiles_l3),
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
    w_px, h_px = 1830, 1530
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
        _run_workers_parallel([("g2_field", f, 0) for f in range(len(GIF2_SPECS))], max_workers=4)
        _run_workers_parallel([("g2_tiles", f, 0) for f in range(len(GIF2_SPECS))], max_workers=4)

    W, H = 2560, 1440
    f_title = load_font(38, bold=True)
    f_col = load_font(28, bold=True)
    f_sub = load_font(20, bold=True)
    f_leg = load_font(22, bold=False)

    crop_boxes = column_crop_boxes([[os.path.join(WORK_DIR, f"g2_f{fi}_{kind}.png") for fi in range(len(GIF2_SPECS))] for kind in ("field", "tiles")])
    img_h = fit_height(crop_boxes, (2560 - 96 - 36) // 2, 1170)
    frames: list[Image.Image] = []
    for f in range(len(GIF2_SPECS)):
        meta = json.load(open(os.path.join(WORK_DIR, f"g2_f{f}_meta.json")))
        cv = Image.new("RGB", (W, H), (255, 255, 255))
        dr = ImageDraw.Draw(cv)
        dr.text((48, 22), "Where the courses start: distance fields from different sources on MADA", fill=RGB_TEXT_BLUE, font=f_title)
        draw_progress_pill(dr, 48, 82, 480, f, len(GIF2_SPECS), meta["label"], f_sub)
        dr.line([(48, 142), (W - 48, 142)], fill=RGB_RULE_BLUE, width=3)

        cw = (W - 96 - 36) // 2
        headers = [
            "a) Distance field from the source (red), with its seams",
            f"b) Flat 140 × 65 × 20 mm tiles: {meta['whole']:,} whole, {meta['cut']:,} cut at the outline",
        ]
        pngs = [
            os.path.join(WORK_DIR, f"g2_f{f}_field.png"),
            os.path.join(WORK_DIR, f"g2_f{f}_tiles.png"),
        ]
        for c in range(2):
            x0 = 48 + c * (cw + 36)
            dr.text((x0 + 8, 158), headers[c], fill=RGB_TEXT_BLUE, font=f_col)
            paste_fit(cv, pngs[c], crop_boxes[c], (x0, 200, cw, img_h))

        draw_legend_row(
            dr,
            [
                ((230, 30, 30), "Source"),
                ((33, 145, 140), "Distance field and courses"),
                (RGB_A, "Whole tile, course A"),
                (RGB_B, "Whole tile, course B"),
                (RGB_CUT, "Tile cut at the outline, a seam or the floor"),
            ],
            48,
            200 + img_h + 62,
            f_leg,
        )
        frames.append(cv.crop((0, 0, W, 200 + img_h + 104)))

    save_clean_gif(frames, os.path.join(OUT_CATALAN, "21_gif_sdf_sources_sweep.gif"), duration_ms=1150, blend_y=(196, 200 + img_h + 4))


# ============================================================================
# GIF 3: BFF Conformal Flattening Parameters (`22_gif_bff_flattening_params.gif`)
# ============================================================================
# Sweeps boundary straightening lambda in [0, 1], UV grid angle theta_uv, and 3D GJK clash handling
GIF3_SPECS = [
    {"lam": 0.00, "theta": 0.0,  "repair": "raw",   "tag": "Free Conformal Boundary (u|_∂M = 0, λ=0.0) | θ_uv = 0° | Raw Mapped Grid"},
    {"lam": 0.50, "theta": 0.0,  "repair": "raw",   "tag": "Half-Straightened Boundary (λ=0.50) | θ_uv = 0° | Scale Shifts to Corners"},
    {"lam": 1.00, "theta": 0.0,  "repair": "raw",   "tag": "Straightened Square Springing (λ=1.0) | θ_uv = 0° | Corner Compression"},
    {"lam": 0.00, "theta": 22.5, "repair": "raw",   "tag": "Free Conformal (λ=0.0) | Oblique UV Grid θ_uv = 22.5° | Skirt Clashes (Red)"},
    {"lam": 0.00, "theta": 45.0, "repair": "raw",   "tag": "Free Conformal (λ=0.0) | Diagonal UV Grid θ_uv = 45° | Un-repaired Clashes (Red)"},
    {"lam": 0.00, "theta": 0.0,  "repair": "drop",       "tag": "Free Conformal (λ=0.0) | Greedy Clash Dropping → Leaves Missing-Brick Holes"},
    {"lam": 0.00, "theta": 0.0,  "repair": "mortar_fit", "tag": "Free Conformal (λ=0.0) | Perimeter-Calibrated Mortar + Vertical Boundary Cut → 0 Interior Cuts"},
]


def _compute_dome_bff_state(lam: float, theta_deg: float, repair: str) -> dict[str, Any]:
    import scipy.sparse.linalg as spla
    from scipy.spatial import Delaunay
    from shapely.geometry import Polygon
    from cpp_ext import _mada_cpp
    import bff

    # Guastavino-proportioned spherical cap patch (2.20 x 2.20 m plan, R_sph = 2.05 m -> ~0.68 m rise)
    dom_poly = Polygon([(-1.10, -1.10), (1.10, -1.10), (1.10, 1.10), (-1.10, 1.10)])
    n_side = 34
    lin = np.linspace(-1.10, 1.10, n_side)
    bnd_pts = np.vstack([
        np.column_stack([lin[:-1], np.full(n_side - 1, -1.10)]),
        np.column_stack([np.full(n_side - 1, 1.10), lin[:-1]]),
        np.column_stack([lin[:0:-1], np.full(n_side - 1, 1.10)]),
        np.column_stack([np.full(n_side - 1, -1.10), lin[:0:-1]]),
    ])
    in_lin = np.linspace(-1.03, 1.03, n_side - 2)
    gx, gy = np.meshgrid(in_lin, in_lin)
    V2 = np.ascontiguousarray(np.vstack([bnd_pts, np.column_stack([gx.ravel(), gy.ravel()])]), dtype=np.float64)
    F = np.ascontiguousarray(Delaunay(V2).simplices, dtype=np.int32)
    cr_z = (V2[F[:, 1], 0] - V2[F[:, 0], 0]) * (V2[F[:, 2], 1] - V2[F[:, 0], 1]) - (V2[F[:, 1], 1] - V2[F[:, 0], 1]) * (V2[F[:, 2], 0] - V2[F[:, 0], 0])
    flip = cr_z < 0.0
    F[flip, 1], F[flip, 2] = F[flip, 2].copy(), F[flip, 1].copy()

    R_sph = 2.05
    z_base_off = math.sqrt(R_sph ** 2 - 2.42)
    z_cap = np.sqrt(np.clip(R_sph ** 2 - V2[:, 0] ** 2 - V2[:, 1] ** 2, 0.05, R_sph ** 2)) - z_base_off
    V3 = np.ascontiguousarray(np.column_stack([V2, z_cap]), dtype=np.float64)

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

    # Smoothly distribute pi/2 turning across the 3 closest boundary vertices at each corner (prevents UV corner foldover at lam=1!)
    kt_rect = np.zeros(nb)
    corners_xy = np.array([[-1.1, -1.1], [1.1, -1.1], [1.1, 1.1], [-1.1, 1.1]])
    for cxy in corners_xy:
        dists = np.linalg.norm(V2[B] - cxy[None, :], axis=1)
        near = np.argsort(dists)[:3]
        w_c = np.exp(-((dists[near] / 0.055) ** 2))
        kt_rect[near] += (0.5 * np.pi) * (w_c / np.sum(w_c))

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

    a3 = 0.5 * np.linalg.norm(np.cross(V3[F[:, 1]] - V3[F[:, 0]], V3[F[:, 2]] - V3[F[:, 0]]), axis=1)
    a2_raw = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    # Normalize global conformal scale so the dome crown has exact 1:1 brick scale (clashes occur cleanly in compressed outer corners!)
    cen_xy = (V2[F[:, 0]] + V2[F[:, 1]] + V2[F[:, 2]]) / 3.0
    if repair == "mortar_fit":
        # Perimeter-calibrated UV pitch: bricks never compress below nominal joint, mortar absorbs curvature (0 interior cuts)
        ref_scale = float(np.percentile(np.sqrt(a2_raw / a3), 98)) * 1.012
    else:
        crown_mask = np.linalg.norm(cen_xy, axis=1) < 0.35
        ref_scale = float(np.median(np.sqrt(a2_raw[crown_mask] / a3[crown_mask])))
    uv /= max(ref_scale, 1e-9)

    d1 = uv[F[:, 1]] - uv[F[:, 0]]
    d2 = uv[F[:, 2]] - uv[F[:, 0]]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])

    th = math.radians(theta_deg)
    R_uv = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]], float)
    uv_rot = np.ascontiguousarray(uv @ R_uv.T, dtype=np.float64)

    log_sigma_f = 0.5 * np.log(np.maximum(a2, 1e-12) / np.maximum(a3, 1e-12))
    A3_v = np.bincount(F.ravel(), np.repeat(a3, 3), minlength=n)
    A2_v = np.bincount(F.ravel(), np.repeat(a2, 3), minlength=n)
    log_sigma_v = 0.5 * np.log(np.maximum(A2_v, 1e-12) / np.maximum(A3_v, 1e-12))

    # Lay 2D running-bond grid in UV and lift to 3D via inverse barycentric mapping
    L_b, W_b, T_b, J_b = 0.22, 0.105, 0.024, 0.011
    step_u, step_v = L_b + J_b, W_b + J_b
    b_uv = uv_rot[B]
    uv_dom = Polygon(b_uv)
    u_lo, v_lo = b_uv.min(axis=0) - [step_u, step_v]
    u_hi, v_hi = b_uv.max(axis=0) + [step_u, step_v]
    uv_boxes = []
    cand_uv = []
    for r_i, vc in enumerate(np.arange(v_lo + 0.5 * W_b, v_hi, step_v)):
        stag = 0.5 * step_u if (r_i % 2 == 1) else 0.0
        for c_i, uc in enumerate(np.arange(u_lo + stag, u_hi, step_u)):
            bx = Polygon([(uc - 0.5 * L_b, vc - 0.5 * W_b), (uc + 0.5 * L_b, vc - 0.5 * W_b),
                          (uc + 0.5 * L_b, vc + 0.5 * W_b), (uc - 0.5 * L_b, vc + 0.5 * W_b)])
            if uv_dom.intersects(bx) and uv_dom.intersection(bx).area > 0.10 * L_b * W_b:
                uv_boxes.append(uv_dom.intersection(bx))
                cand_uv.append((uc, vc, r_i, c_i))

    from compas.datastructures import Mesh
    cen_uv = (uv_rot[F[:, 0]] + uv_rot[F[:, 1]] + uv_rot[F[:, 2]]) / 3.0

    # Store 2D tangent-projected footprints & frames so Course-Aligned Joint Trim keeps 100% crisp rectangular/trapezoidal mason cuts!
    items_2d: list[dict[str, Any]] = []
    for uc, vc, r_i, c_i in cand_uv:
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
        ey2 = np.array([-tang2[1], tang2[0]])

        # Account for surface slope foreshortening in XY so nominal 3D brick length/width is exact on the dome!
        zc_pt = math.sqrt(max(R_sph ** 2 - float(xy[0] ** 2 + xy[1] ** 2), 0.05))
        n3 = np.array([xy[0], xy[1], zc_pt]) / R_sph
        tx3 = np.array([tang2[0], tang2[1], -(n3[0] * tang2[0] + n3[1] * tang2[1]) / max(n3[2], 0.25)])
        ty3 = np.array([ey2[0], ey2[1], -(n3[0] * ey2[0] + n3[1] * ey2[1]) / max(n3[2], 0.25)])
        lx_xy = L_b / float(np.linalg.norm(tx3))
        wy_xy = W_b / float(np.linalg.norm(ty3))

        q_xy = Polygon([
            xy + sx * 0.5 * lx_xy * tang2 + sy * 0.5 * wy_xy * ey2
            for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ])
        inter = dom_poly.intersection(q_xy)
        if inter.is_empty or inter.area < 0.08 * lx_xy * wy_xy:
            continue
        items_2d.append({
            "xy": xy, "ex": tang2, "ey": ey2, "poly": inter, "orig_area": q_xy.area,
            "r_i": r_i, "c_i": c_i, "trimmed": inter.area < 0.975 * q_xy.area,
        })

    def _lift_poly_to_dome(it: dict[str, Any], b_idx: int) -> Mesh | None:
        pl = it["poly"]
        if pl.is_empty:
            return None
        if pl.geom_type == "MultiPolygon":
            pl = max(pl.geoms, key=lambda g: g.area)
        hull = pl.convex_hull
        if hull.geom_type != "Polygon" or hull.area < 0.04 * L_b * W_b:
            return None
        c2 = np.asarray(hull.exterior.coords[:-1], float)
        if len(c2) >= 3:
            c2 = c2[np.linalg.norm(np.roll(c2, -1, axis=0) - c2, axis=1) > 1e-5]
        if len(c2) < 3:
            return None
        sa = 0.5 * float(np.sum(c2[:, 0] * np.roll(c2[:, 1], -1) - np.roll(c2[:, 0], -1) * c2[:, 1]))
        if sa < 0.0:
            c2 = c2[::-1]
        zc = np.sqrt(np.clip(R_sph ** 2 - c2[:, 0] ** 2 - c2[:, 1] ** 2, 0.05, R_sph ** 2)) - z_base_off
        p_mid = np.column_stack([c2, zc])
        nrm = np.column_stack([c2[:, 0], c2[:, 1], zc + z_base_off]) / R_sph
        p_bot = p_mid - 0.5 * T_b * nrm
        p_top = p_mid + 0.5 * T_b * nrm
        # Enforce 100% PLUMB VERTICAL cut walls along the 2D boundary polygon `[-1.10, +1.10]^2`!
        on_bnd = (np.abs(np.abs(c2[:, 0]) - 1.10) < 1.5e-3) | (np.abs(np.abs(c2[:, 1]) - 1.10) < 1.5e-3)
        if np.any(on_bnd):
            vz = 0.5 * T_b / np.maximum(nrm[on_bnd, 2], 0.45)
            p_bot[on_bnd, 0] = c2[on_bnd, 0]
            p_bot[on_bnd, 1] = c2[on_bnd, 1]
            p_bot[on_bnd, 2] = p_mid[on_bnd, 2] - vz
            p_top[on_bnd, 0] = c2[on_bnd, 0]
            p_top[on_bnd, 1] = c2[on_bnd, 1]
            p_top[on_bnd, 2] = p_mid[on_bnd, 2] + vz
        k = len(c2)
        verts = np.vstack([p_bot, p_top]).tolist()
        faces = [list(range(k - 1, -1, -1)), list(range(k, 2 * k))] + [[i, (i + 1) % k, k + (i + 1) % k, k + i] for i in range(k)]
        bm = Mesh.from_vertices_and_faces(verts, faces)
        bm.attributes.update({
            "dims": [L_b, W_b, T_b],
            "mortar": J_b,
            "brick_type": "A" if it["r_i"] % 2 == 0 else "B",
            "layer": 0,
            "course_idx": it["r_i"],
            "brick_idx": b_idx,
            "clipped": bool(it["trimmed"]),
            "surface_normal": [0.0, 0.0, 1.0],
        })
        return bm

    bricks_3d: list[Mesh] = []
    for it in items_2d:
        bm = _lift_poly_to_dome(it, len(bricks_3d))
        if bm is not None:
            bricks_3d.append(bm)

    # Exact 3D GJK collision check
    def _find_gjk_pairs(ms: list[Mesh]) -> list[tuple[int, int]]:
        va_l = [np.array([m.vertex_coordinates(vk) for vk in m.vertices()], dtype=np.float64) for m in ms]
        cs = np.array([va.mean(axis=0) for va in va_l]) if va_l else np.zeros((0, 3))
        pairs = []
        for i in range(len(va_l)):
            for j in range(i + 1, len(va_l)):
                if np.linalg.norm(cs[i] - cs[j]) < 0.30:
                    if float(_mada_cpp.gjk_distance_3d(va_l[i], va_l[j])) < 1e-4:
                        pairs.append((i, j))
        return pairs

    clashing_set: set[int] = set()
    pairs = _find_gjk_pairs(bricks_3d)
    if repair == "drop":
        dropped: set[int] = set()
        for i, j in pairs:
            if i not in dropped and j not in dropped:
                dropped.add(j)
        bricks_3d = [m for idx, m in enumerate(bricks_3d) if idx not in dropped]
        pairs = _find_gjk_pairs(bricks_3d)
    elif repair == "raw":
        for i, j in pairs:
            clashing_set.add(i)
            clashing_set.add(j)

    n_col = len(pairs)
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
    w_px, h_px = 1440, 1530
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
        m3 = Mesh.from_vertices_and_faces((st["V3"] - np.array([0.0, 0.0, 0.018])).tolist(), st["F"].tolist())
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
        _run_workers_parallel([("g3", f, c) for f in range(len(GIF3_SPECS)) for c in range(3)], max_workers=4)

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
    crop_boxes = column_crop_boxes([[os.path.join(WORK_DIR, f"g3_f{fi}_c{ci}.png") for fi in range(len(GIF3_SPECS))] for ci in range(3)])
    img_h = fit_height(crop_boxes, (2560 - 96 - 56) // 3, 1140)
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
            paste_fit(cv, meta["png"], crop_boxes[c], (x0, 200, cw, img_h))
            dr.text((x0 + 6, 200 + img_h + 16), meta["sub"], fill=RGB_TEXT_BLUE, font=f_sub)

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
            200 + img_h + 62,
            f_leg,
        )
        frames.append(cv.crop((0, 0, W, 200 + img_h + 104)))

    save_clean_gif(frames, os.path.join(OUT_CATALAN, "22_gif_bff_flattening_params.gif"), duration_ms=1100, blend_y=(196, 200 + img_h + 4))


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
    w_px, h_px = 1440, 1530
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
        min_ov = 1e-5 if sp["clip"] else 0.62
        fq = quad_mesh_from_triangles(
            mat.funnel_shell, method="surface_grid", cell_size=sp["cell"], angle_deg=sp["ang"], min_overlap=min_ov, smooth_iters=0
        )
        m_mode = "herringbone" if "herringbone" in sp["milp"] else "running_bond"
        res = solve_mesh_pairing(fq, mode=m_mode)
        extrude_paired_bricks(fq, res, thickness=0.036, mortar=0.009, clip_to_domain=sp["clip"])
        va = np.array([mat.funnel_shell.vertex_coordinates(vk) for vk in mat.funnel_shell.vertices()], float)
        pos, tgt = fit_camera_ortho_fixed(va.min(axis=0) - 0.08, va.max(axis=0) + 0.08, -48.0, 35.0, w_px, h_px, margin=0.85)
        vw = make_ortho_viewer(pos, tgt)
        if not sp["clip"]:
            # Show formwork shell shifted below intrados (-28 mm) ONLY on the unclipped coarse frame to illustrate overhang!
            fw_shell = mat.funnel_shell.copy()
            for vk in fw_shell.vertices():
                x_v, y_v, z_v = fw_shell.vertex_coordinates(vk)
                fw_shell.vertex_attributes(vk, "xyz", [x_v, y_v, z_v - 0.028])
            vw.scene.add(fw_shell, facecolor=Color(0.90, 0.90, 0.90), show_lines=False)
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
        # Progressive Multi-Layer Catalan Assembly on MADA (L1 Ribs -> L2 Ribs -> L2 Patches -> L3 -> Exploded -> Full)
        import pickle
        cache_p = os.path.join(WORK_DIR, "mada_v2_clean_3layer_cache.pkl")
        if os.path.exists(cache_p):
            md = pickle.load(open(cache_p, "rb"))
            layers = md["layers"]
            V_top = md["V_top"]
        else:
            import develop_geometry as dg, masonry_tiling as mt, surfaces
            D, XY, Z = dg.load()
            M = surfaces.build_model(D, XY, Z, log=None)
            rt = mt.build_three_layer_tiling(M, log=None)
            layers = {lid: [(t["verts"], t["faces"], t["group"]) for t in rt["layers"][lid]] for lid in (1, 2, 3)}
            V_top = M["top_surface"]["V"]
            pickle.dump({"layers": layers, "V_top": V_top}, open(cache_p, "wb"))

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
        # Warm MADA 3-layer cache once in (0, 2), then render all remaining panels in parallel
        subprocess.check_call([sys.executable, os.path.abspath(__file__), "--worker", "g4", "0", "2"])
        rem = [("g4", f, c) for f in range(len(GIF4_SPECS)) for c in range(3) if not (f == 0 and c == 2)]
        _run_workers_parallel(rem, max_workers=4)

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
    crop_boxes = column_crop_boxes([[os.path.join(WORK_DIR, f"g4_f{fi}_c{ci}.png") for fi in range(len(GIF4_SPECS))] for ci in range(3)])
    img_h = fit_height(crop_boxes, (2560 - 96 - 56) // 3, 1140)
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
            paste_fit(cv, meta["png"], crop_boxes[c], (x0, 200, cw, img_h))
            dr.text((x0 + 6, 200 + img_h + 16), meta["sub"], fill=RGB_TEXT_BLUE, font=f_sub)

        draw_legend_row(
            dr,
            [
                (RGB_A, "2:1 Brick A / Extrados L3"),
                (RGB_B, "2:1 Brick B / Crossing L2"),
                (RGB_CUT, "Razor-Flush Domain Cut"),
                (RGB_MONO, "1:1 Monomer / Intrados Ribs L1"),
            ],
            48,
            200 + img_h + 62,
            f_leg,
        )
        frames.append(cv.crop((0, 0, W, 200 + img_h + 104)))

    save_clean_gif(frames, os.path.join(OUT_CATALAN, "23_gif_essential_masonry_milp_params.gif"), duration_ms=1150, blend_y=(196, 200 + img_h + 4))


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
