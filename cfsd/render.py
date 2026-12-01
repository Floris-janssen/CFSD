"""Gate 0: True solid-triangle shaded mesh software renderer (zero OpenGL / zero point-splat speckling)."""
import math
import os
import numpy as np
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def render_shaded_mesh_pil(
    mesh,
    img_size: int = 256,
    azim_deg: float = 35.0,
    elev_deg: float = 20.0,
    coord_bound: float = 1.02,
    ssaa: int = 2,
    base_rgb=(176, 192, 214),
    bg_rgb=(246, 247, 249),
) -> Image.Image:
    """
    Pure-NumPy + Pillow anti-aliased solid triangle-mesh renderer using back-to-front
    painter's sorting and 3-point studio Lambertian + specular lighting.
    Eliminates speckled point-cloud previews while requiring zero headless OpenGL/EGL setup.
    """
    if mesh is None or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
        return Image.new("RGB", (img_size, img_size), bg_rgb)

    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    fnorms = np.asarray(mesh.face_normals, dtype=np.float32)

    az, el = math.radians(azim_deg), math.radians(elev_deg)
    ca, sa, ce, se = math.cos(az), math.sin(az), math.cos(el), math.sin(el)
    R = (
        np.array([[1.0, 0.0, 0.0], [0.0, ce, -se], [0.0, se, ce]], dtype=np.float32)
        @ np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)
    )

    v_rot = verts @ R.T
    n_rot = fnorms @ R.T

    # Cull strict back-facing triangles (camera looks along -Z from +Z)
    keep = n_rot[:, 2] > -0.05
    if not np.any(keep):
        keep = np.ones(len(faces), dtype=bool)
    f_vis = faces[keep]
    n_vis = n_rot[keep]
    tri_v = v_rot[f_vis]  # (Nf, 3, 3)

    # Sort back-to-front by triangle mean depth
    order = np.argsort(tri_v[:, :, 2].mean(axis=1))
    tri_v = tri_v[order]
    n_vis = n_vis[order]

    # 3-point studio lighting: key + fill + subtle rim/specular
    l_key = np.array([0.42, 0.68, 0.60], dtype=np.float32)
    l_fill = np.array([-0.62, 0.28, 0.73], dtype=np.float32)
    l_key /= np.linalg.norm(l_key)
    l_fill /= np.linalg.norm(l_fill)
    view_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    half_v = l_key + view_dir
    half_v /= np.linalg.norm(half_v)

    diff = 0.24 + 0.56 * np.clip(n_vis @ l_key, 0.0, 1.0) + 0.22 * np.clip(n_vis @ l_fill, 0.0, 1.0)
    spec = 0.14 * np.power(np.clip(n_vis @ half_v, 0.0, 1.0), 18.0)
    shade = np.clip(diff + spec, 0.14, 1.05)

    W = img_size * ssaa
    scale = (W * 0.44) / coord_bound
    u = tri_v[:, :, 0] * scale + W * 0.5
    v = -tri_v[:, :, 1] * scale + W * 0.5

    img = Image.new("RGB", (W, W), bg_rgb)
    draw = ImageDraw.Draw(img)
    br, bg, bb = base_rgb

    r_col = np.clip(shade * br, 0, 255).astype(np.uint8)
    g_col = np.clip(shade * bg, 0, 255).astype(np.uint8)
    b_col = np.clip(shade * bb, 0, 255).astype(np.uint8)

    for k in range(len(tri_v)):
        poly = [(float(u[k, 0]), float(v[k, 0])), (float(u[k, 1]), float(v[k, 1])), (float(u[k, 2]), float(v[k, 2]))]
        draw.polygon(poly, fill=(int(r_col[k]), int(g_col[k]), int(b_col[k])))

    if ssaa > 1:
        img = img.resize((img_size, img_size), Image.Resampling.LANCZOS)
    return img


def save_shaded_gallery(
    meshes,
    titles,
    save_path: str,
    ncols: int = 4,
    suptitle: str = "CFSD v4 Shaded Mesh Gallery",
    azim_deg: float = 35.0,
    elev_deg: float = 20.0,
    img_size: int = 256,
    dpi: int = 200,
):
    if not meshes:
        return
    nrows = math.ceil(len(meshes) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.0, nrows * 3.15))
    axes = np.atleast_2d(axes)
    for i in range(nrows * ncols):
        ax = axes[i // ncols, i % ncols]
        ax.axis("off")
        if i < len(meshes):
            ax.imshow(render_shaded_mesh_pil(meshes[i], img_size=img_size, azim_deg=azim_deg, elev_deg=elev_deg))
            ax.set_title(titles[i], fontsize=7.5, wrap=True)
    plt.suptitle(suptitle, fontsize=11.0, y=0.995)
    plt.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
    plt.savefig(save_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
