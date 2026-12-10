"""
Strict 10-View Multi-Angle Visual Inspection & Side-by-Side Real Comparison Renderer.

Renders every inspected 3D mesh from 10 distinct camera viewpoints (azimuths & elevations:
front, front-left, left, back-left, back, back-right, right, front-right, high top-3/4,
and low underside-3/4) so NO hidden backrest holes, underside melting, detached legs, or
floating debris can ever escape visual inspection.
"""
import os
import numpy as np
from PIL import Image, ImageDraw
from cfsd.render import render_shaded_mesh_pil

# 10 strict inspection angles covering full 360 deg + high top + low underside
TEN_VIEW_ANGLES = [
    ("01 Front", 0.0, 14.0),
    ("02 Front-L", -40.0, 20.0),
    ("03 Left", -90.0, 14.0),
    ("04 Back-L", -135.0, 20.0),
    ("05 Back", 180.0, 14.0),
    ("06 Back-R", 135.0, 20.0),
    ("07 Right", 90.0, 14.0),
    ("08 Front-R", 40.0, 20.0),
    ("09 High-Top", -35.0, 52.0),
    ("10 Underside", 35.0, -28.0),
]


def render_mesh_10views(mesh, img_size: int = 224) -> list:
    """Return 10 PIL images of `mesh` across TEN_VIEW_ANGLES."""
    imgs = []
    for _, az, el in TEN_VIEW_ANGLES:
        imgs.append(render_shaded_mesh_pil(mesh, img_size=img_size, azim_deg=az, elev_deg=el))
    return imgs


def save_10view_audit_sheet(meshes: list, row_labels: list, out_path: str, suptitle: str = "", img_size: int = 200):
    """
    Save an N-row x 10-col multi-angle strict visual audit sheet.
    Each row shows one shape across all 10 viewpoints (Front -> Back -> High-Top -> Underside).
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    n_rows = len(meshes)
    n_cols = len(TEN_VIEW_ANGLES)
    pad = 4
    header_h = 34 if suptitle else 18
    col_hdr_h = 20
    lbl_w = 136

    W = lbl_w + n_cols * (img_size + pad) + pad
    H = header_h + col_hdr_h + n_rows * (img_size + pad) + pad
    canvas = Image.new("RGB", (W, H), (250, 250, 252))
    draw = ImageDraw.Draw(canvas)

    if suptitle:
        draw.text((12, 8), suptitle, fill=(18, 22, 30))

    # Column viewpoint headers
    for c, (vname, az, el) in enumerate(TEN_VIEW_ANGLES):
        x0 = lbl_w + pad + c * (img_size + pad)
        draw.text((x0 + 6, header_h + 2), f"{vname} ({int(az)}/{int(el)})", fill=(45, 55, 72))

    for r, (mesh, rlbl) in enumerate(zip(meshes, row_labels)):
        y0 = header_h + col_hdr_h + pad + r * (img_size + pad)
        # Multi-line row label on left margin
        for li, line in enumerate(str(rlbl).split("\n")):
            draw.text((8, y0 + 18 + li * 16), line, fill=(20, 26, 36))
        views = render_mesh_10views(mesh, img_size=img_size)
        for c, im in enumerate(views):
            x0 = lbl_w + pad + c * (img_size + pad)
            canvas.paste(im, (x0, y0))

    canvas.save(out_path)
    return out_path


def save_method_comparison_grid(method_names: list, meshes_by_shape: list, titles_by_shape: list, out_path: str, suptitle: str = "", img_size: int = 240, azim_deg: float = -35.0, elev_deg: float = 22.0):
    """
    Save a side-by-side real comparison matrix:
      Rows = unseen test shapes (or generated samples)
      Cols = methods (e.g., GT / CFSD v4 / Spatial Functa / mLoRA-Asym / HyperDiffusion / Explicit Triplane)
    """
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    n_rows = len(meshes_by_shape)
    n_cols = len(method_names)
    pad = 6
    header_h = 34 if suptitle else 16
    col_hdr_h = 24
    sub_h = 18

    W = n_cols * (img_size + pad) + pad
    H = header_h + col_hdr_h + n_rows * (img_size + sub_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (252, 252, 253))
    draw = ImageDraw.Draw(canvas)

    if suptitle:
        draw.text((10, 8), suptitle, fill=(15, 20, 30))

    for c, mname in enumerate(method_names):
        x0 = pad + c * (img_size + pad)
        draw.text((x0 + 8, header_h + 4), mname, fill=(24, 90, 166))

    for r in range(n_rows):
        y0 = header_h + col_hdr_h + pad + r * (img_size + sub_h + pad)
        for c in range(n_cols):
            x0 = pad + c * (img_size + pad)
            mesh = meshes_by_shape[r][c]
            im = render_shaded_mesh_pil(mesh, img_size=img_size, azim_deg=azim_deg, elev_deg=elev_deg)
            canvas.paste(im, (x0, y0))
            lbl = titles_by_shape[r][c] if (titles_by_shape and r < len(titles_by_shape) and c < len(titles_by_shape[r])) else ""
            draw.text((x0 + 4, y0 + img_size + 2), lbl, fill=(35, 42, 54))

    canvas.save(out_path)
    return out_path
