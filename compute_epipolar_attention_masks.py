import os
import numpy as np
import imageio
from PIL import Image, ImageDraw

# =========================================================
# IO / Basics
# =========================================================

def read_video_and_meta(path):
    reader = imageio.get_reader(path)
    meta = reader.get_meta_data()
    fps = meta.get("fps", 24)
    frames = [f for f in reader]
    reader.close()
    return np.array(frames), fps

def resize_frame(fr_np, ds_factor):
    H, W = fr_np.shape[:2]
    new_size = (W // ds_factor, H // ds_factor)
    return np.array(Image.fromarray(fr_np).resize(new_size, Image.BILINEAR))

def K_from_intrinsics_row(row, W, H):
    fx, fy, cx, cy = [float(x) for x in row]
    # Normalize (cx, cy) if given in [0,1]
    if cx <= 1.0 and cy <= 1.0:
        cx *= W; cy *= H
    # Heuristic: scale normalized focal to pixels
    if fx <= 2.5: fx *= W
    if fy <= 2.5: fy *= H
    return np.array([[fx, 0., cx],
                     [0., fy, cy],
                     [0., 0., 1.]], dtype=float)

# =========================================================
# Epipolar Geometry
# =========================================================

def skew(v):
    x, y, z = v
    return np.array([[0, -z,  y],
                     [z,  0, -x],
                     [-y,  x,  0]], dtype=float)

def decompose_c2w(T):
    return T[:3,:3].astype(float), T[:3,3].astype(float)

def fundamental_from_c2w(K_src, K_tgt, c2w_src, c2w_tgt):
    """F_{t<-s} from intrinsics/extrinsics (c2w=[R|t])."""
    R0, t0 = decompose_c2w(c2w_src)
    Ri, ti = decompose_c2w(c2w_tgt)
    R_rel = Ri.T @ R0
    t_rel = Ri.T @ (t0 - ti)
    E = skew(t_rel) @ R_rel
    return np.linalg.inv(K_tgt).T @ E @ np.linalg.inv(K_src)

def line_from_point(F, x_h):
    l = F @ x_h
    n = np.linalg.norm(l[:2])
    return l if n < 1e-12 else l / n  # (a,b,c) normalized

def clip_line_to_image(l, W, H):
    """Return two endpoints (u,v) where line intersects the image border, or None."""
    a, b, c = l
    pts = []
    # Intersections with left/right borders
    if abs(b) > 1e-12:
        for u in (0, W-1):
            v = -(a*u + c)/b
            if 0 <= v <= H-1: pts.append((float(u), float(v)))
    # Intersections with top/bottom borders
    if abs(a) > 1e-12:
        for v in (0, H-1):
            u = -(b*v + c)/a
            if 0 <= u <= W-1: pts.append((float(u), float(v)))
    # Deduplicate & pick first two
    uniq = []
    for p in pts:
        if not any(abs(p[0]-q[0])<1e-5 and abs(p[1]-q[1])<1e-5 for q in uniq):
            uniq.append(p)
    if len(uniq) < 2:
        return None
    return uniq[0], uniq[1]

def bresenham_line(u0, v0, u1, v1):
    """Integer Bresenham line from (u0,v0) to (u1,v1)."""
    u0, v0, u1, v1 = map(int, map(round, (u0, v0, u1, v1)))
    pts = []
    du, dv = abs(u1-u0), abs(v1-v0)
    su, sv = (1 if u0 < u1 else -1), (1 if v0 < v1 else -1)
    err, u, v = du - dv, u0, v0
    while True:
        pts.append((u, v))
        if u == u1 and v == v1: break
        e2 = 2*err
        if e2 > -dv: err -= dv; u += su
        if e2 <  du: err += du; v += sv
    return pts

def dilate_points(points, W, H, thickness):
    """Optional 4-neighborhood dilation (radius=thickness)."""
    if thickness <= 0:
        return points
    out = set(points)
    for (u, v) in points:
        for r in range(1, thickness + 1):
            for du, dv in (( r, 0), (-r, 0), (0,  r), (0, -r)):
                uu, vv = u + du, v + dv
                if 0 <= uu < W and 0 <= vv < H:
                    out.add((uu, vv))
    return list(out)

# =========================================================
# Global Geometry-Aware Permutations (single F*H*W row/col perms)
# =========================================================

def _invert_perm(p):
    """Given perm p: new -> old, return inv: old -> new."""
    inv = np.empty_like(p)
    inv[p] = np.arange(p.size, dtype=p.dtype)
    return inv

def _epipole_in_t(Kt, Rt, Ct, Cs):
    v = Kt @ (Rt.T @ (Cs - Ct))
    if not np.isfinite(v).all() or abs(v[2]) < 1e-12:
        return None
    return v[:2] / v[2]

def _build_cols_perm_for_target_t(H, W, K_anchor, K_t, c2w_anchor, c2w_t,
                                  n_angle_bins=512, n_rad_bins=256,
                                  epipole_far_factor=10.0):
    """
    Per-target-frame (columns) permutation w.r.t. a single anchor source frame.
    Produces: col_old2local of size H*W.
    """
    F = fundamental_from_c2w(K_anchor, K_t, c2w_anchor, c2w_t)  # F_{t<-anchor}
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    tgt_lin = (vv.ravel() * W + uu.ravel()).astype(np.int64)

    Kt = K_t; Rt = c2w_t[:3,:3]; Ct = c2w_t[:3,3]; Cs = c2w_anchor[:3,3]
    e  = _epipole_in_t(Kt, Rt, Ct, Cs)
    # Treat extremely far epipoles as "at infinity" (parallel-line regime)
    if e is not None:
        far = np.linalg.norm(e - np.array([W/2, H/2])) > epipole_far_factor * max(W, H)
        if (not np.all(np.isfinite(e))) or far:
            e = None

    if e is not None:
        du = (uu.ravel() + 0.5) - e[0]
        dv = (vv.ravel() + 0.5) - e[1]
        ang = np.arctan2(dv, du)
        rad = np.hypot(du, dv)
        ang_bin = np.clip(((ang + np.pi) * (n_angle_bins/(2*np.pi))).astype(np.int32), 0, n_angle_bins - 1)
        rad_norm = rad / (np.hypot(W, H) + 1e-12)
        rad_bin  = np.clip((rad_norm * n_rad_bins).astype(np.int32), 0, n_rad_bins - 1)
        order_cols = np.lexsort((tgt_lin, rad_bin, (ang_bin // 2)))  # mild smoothing of angles
    else:
        # Parallel-lines: sort by tau (along) then sigma (perp)
        # Use a representative line to get direction
        xh_mid = np.array([ (W-1)/2 + 0.5, (H-1)/2 + 0.5, 1.0 ])
        a0, b0, _ = line_from_point(F, xh_mid)
        d = np.array([-b0, a0], dtype=float)
        if np.linalg.norm(d) < 1e-9: d = np.array([1.0, 0.0])
        d = d / np.linalg.norm(d)
        d_perp = np.array([-d[1], d[0]])
        pts = np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5], axis=1)
        tau = pts @ d
        sig = pts @ d_perp
        # Image-aware bin counts
        nb0 = max(64, min(4096, 1 << int(np.ceil(np.log2(max(8, W // 4))))))
        nb1 = max(32, min(2048, 1 << int(np.ceil(np.log2(max(8, H // 4))))))
        tau_bin = np.clip(((tau - tau.min()) / (np.ptp(tau) + 1e-12) * (nb0 - 1)).astype(np.int32), 0, nb0 - 1)
        sig_bin = np.clip(((sig - sig.min()) / (np.ptp(sig) + 1e-12) * (nb1 - 1)).astype(np.int32), 0, nb1 - 1)
        order_cols = np.lexsort((tgt_lin, tau_bin, sig_bin))

    col_old2local = np.empty(H*W, dtype=np.int64)
    col_old2local[tgt_lin[order_cols]] = np.arange(H*W, dtype=np.int64)
    return col_old2local

def _build_rows_perm_for_source_s(H, W, K_s, K_anchor, c2w_s, c2w_anchor,
                                  n_angle_bins=512, n_rad_bins=256,
                                  small_baseline_thresh=1e-3):
    """
    Per-source-frame (rows) permutation w.r.t. a single anchor target frame.
    Produces: row_local2old of size H*W.
    """
    F = fundamental_from_c2w(K_s, K_anchor, c2w_s, c2w_anchor)  # F_{anchor<-s}
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    src_lin = (vv.ravel() * W + uu.ravel()).astype(np.int64)

    xs = np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(H*W)], axis=0)
    L  = (F @ xs).T
    a, b, c = L[:,0], L[:,1], L[:,2]
    theta = np.arctan2(a, -b)
    rho   = c / (np.sqrt(a*a + b*b) + 1e-12)

    th_bin   = np.clip(((theta + np.pi) * (n_angle_bins/(2*np.pi))).astype(np.int32), 0, n_angle_bins - 1)
    rmin, rmax = np.percentile(rho, 1.0), np.percentile(rho, 99.0)
    rho_norm = np.clip((rho - rmin) / (rmax - rmin + 1e-12), 0.0, 1.0)
    rho_bin  = np.clip((rho_norm * n_rad_bins).astype(np.int32), 0, n_rad_bins - 1)

    Rt, tt = c2w_anchor[:3,:3].astype(float), c2w_anchor[:3,3].astype(float)
    Rs, ts = c2w_s[:3,:3].astype(float), c2w_s[:3,3].astype(float)
    t_rel  = Rt.T @ (ts - tt)
    baseline = float(np.linalg.norm(t_rel))

    if baseline < small_baseline_thresh:
        order_rows = np.lexsort((src_lin, rho_bin))
    else:
        order_rows = np.lexsort((src_lin, rho_bin, th_bin))

    row_local2old = src_lin[order_rows]
    return row_local2old

def build_global_epipolar_permutations(K_ds, c2w, H, W, anchor=0):
    """
    Global permutations over T=F*H*W tokens (single row_perm_T, col_perm_T).
    Frames are concatenated in subsampled order; intra-frame permutations are
    computed w.r.t. a single anchor frame.
    Returns:
      row_perm_T : (T,) new_row -> old_row
      col_perm_T : (T,) old_col -> new_col
    """
    F = len(K_ds)
    HW = H * W

    row_perm_T = np.empty(F * HW, dtype=np.int64)   # local row -> old global row
    col_perm_T = np.empty(F * HW, dtype=np.int64)   # old  global col -> local global col

    # Rows: per-source-frame (against anchor as target)
    for s in range(F):
        row_l2o = _build_rows_perm_for_source_s(H, W, K_ds[s], K_ds[anchor], c2w[s], c2w[anchor])
        row_perm_T[s * HW:(s + 1) * HW] = s * HW + row_l2o

    # Cols: per-target-frame (against anchor as source)
    local_col_cursor = 0
    for t in range(F):
        col_o2l = _build_cols_perm_for_target_t(H, W, K_ds[anchor], K_ds[t], c2w[anchor], c2w[t])
        old_global_cols = t * HW + np.arange(HW, dtype=np.int64)
        col_perm_T[old_global_cols] = local_col_cursor + col_o2l
        local_col_cursor += HW

    return row_perm_T, col_perm_T

# =========================================================
# Block-Swap Permutation for Stripe-to-Band (no epipolar needed)
# =========================================================

def build_block_swap_permutation(T: int, W_ds: int):
    """
    Turn diagonal stripes spaced every W_ds into one band by swapping
    (block, in_block) -> (in_block, block).
    Returns:
      perm : (T,)  new_order -> old_index  (use as M[perm, :][:, perm])
      inv  : (T,)  old_index -> new_order
    """
    idx = np.arange(T, dtype=np.int64)
    a = idx // W_ds            # block index
    b = idx %  W_ds            # in-block index
    order = np.lexsort((a, b)) # primary=b, secondary=a
    inv = np.empty_like(order)
    inv[order] = np.arange(T, dtype=np.int64)
    return order, inv

def build_block_diagonal_permutation(T, s):
    buckets = [np.arange(r, T, s, dtype=np.int64) for r in range(s)]
    perm = np.concatenate(buckets, axis=0)
    return perm  # length T

# =========================================================
# Bitmap Writer (Original + Optional Permuted)
# =========================================================

def save_full_epipolar_attention_bitmap(
    H, W, K_ds, c2w,
    out_png_path,
    include_self_frame=False,
    thickness=0,
    row_perm_T=None,
    col_perm_T=None,
    permuted_out_png_path=None
):
    """
    Build and save a dense single-channel bitmap of size (T x T), T=F*H*W.
    Also saves a permuted version if global perms are provided.
    """
    os.makedirs(os.path.dirname(out_png_path) or ".", exist_ok=True)

    F = len(K_ds)
    HW = H * W
    T = F * HW

    # Precompute F_{t<-s}
    F_all = [[None for _ in range(F)] for __ in range(F)]
    for s in range(F):
        for t in range(F):
            if s == t:
                continue
            F_all[s][t] = fundamental_from_c2w(K_ds[s], K_ds[t], c2w[s], c2w[t])

    bitmap = np.zeros((T, T), dtype=np.uint8)
    row_idx = 0
    for fs in range(F):
        for vs in range(H):
            for us in range(W):
                x_src = np.array([us + 0.5, vs + 0.5, 1.0], dtype=float)
                for ft in range(F):
                    if not include_self_frame and ft == fs:
                        continue
                    Ftf = F_all[fs][ft]
                    if Ftf is None:
                        continue
                    l = line_from_point(Ftf, x_src)
                    a, b, c = l
                    if abs(a) + abs(b) < 1e-14:
                        continue
                    seg = clip_line_to_image(l, W, H)
                    if seg is None: 
                        continue
                    (u1, v1), (u2, v2) = seg
                    pix = bresenham_line(u1, v1, u2, v2)
                    if thickness > 0:
                        pix = dilate_points(pix, W, H, thickness)
                    col_base_ft = ft * HW
                    for (ut, vt) in pix:
                        if 0 <= ut < W and 0 <= vt < H:
                            col_idx = col_base_ft + vt * W + ut
                            bitmap[row_idx, col_idx] = 255
                row_idx += 1

    Image.fromarray(bitmap, mode="L").save(out_png_path)
    print(f"Saved original dense bitmap: {out_png_path}")

    if (row_perm_T is not None) and (col_perm_T is not None) and (permuted_out_png_path is not None):
        bitmap_perm = bitmap[row_perm_T, :][:, col_perm_T]
        Image.fromarray(bitmap_perm, mode="L").save(permuted_out_png_path)
        print(f"Saved epipolar-permuted bitmap: {permuted_out_png_path}")

    return bitmap

# =========================================================
# Main
# =========================================================

if __name__ == "__main__":
    # ---- Config ----
    exp_name = "flex_attention_arc_r1.0_up_shift0.8"
    extrinsics_path = f"results/camera_extrinsics_{exp_name}.npy"
    intrinsics_path = f"results/camera_intrinsics_{exp_name}.npy"
    video_path      = f"/home/brianchc/sparse3d/results/video_control_{exp_name}.mp4"

    frame_stride = 8
    max_frames   = 21
    ds_factor    = 32
    include_self = False
    thickness_px = 1

    # ---- Load ----
    c2w_full = np.load(extrinsics_path)           # (N,4,4)
    intr_full = np.load(intrinsics_path)          # (N,4)
    frames_full, _ = read_video_and_meta(video_path)
    N_full, H_full, W_full, _ = frames_full.shape

    # ---- Subsample ----
    idx_all = list(range(0, N_full, frame_stride))
    idx_sel = idx_all[:max_frames]
    frames = frames_full[idx_sel]
    c2w    = c2w_full[idx_sel]
    intr   = intr_full[idx_sel]

    # ---- Downsample frames ----
    s = 1.0 / ds_factor
    frames_ds = np.stack([resize_frame(fr, ds_factor) for fr in frames], axis=0)
    H_ds, W_ds = frames_ds.shape[1], frames_ds.shape[2]

    # ---- Intrinsics at downsampled resolution ----
    K_pix = np.stack([K_from_intrinsics_row(intr[i], W_full, H_full) for i in range(len(idx_sel))], axis=0)
    S = np.diag([s, s, 1.0])
    K_ds = np.einsum('ij,njk->nik', S, K_pix)  # K' = S @ K

    # ---- Build & save original + epipolar-permuted bitmaps ----
    os.makedirs("results", exist_ok=True)
    bitmap_path       = f"results/epi_full_attn_bitmap_ORIG_{exp_name}.png"
    bitmap_perm_path  = f"results/epi_full_attn_bitmap_PERM_{exp_name}.png"

    # Global FHW permutations (epipolar-aware)
    anchor_subsample_idx = 0  # use first selected frame as anchor
    row_perm_T, col_perm_T = build_global_epipolar_permutations(
        K_ds, c2w, H_ds, W_ds, anchor=anchor_subsample_idx
    )
    perm_npz = f"results/epi_FULL_FHW_perms_{exp_name}_anchor{idx_sel[anchor_subsample_idx]}.npz"
    np.savez(perm_npz, row_perm=row_perm_T, col_perm=col_perm_T)
    print("Saved epipolar global FHW perms:", perm_npz)

    # Build + save bitmaps
    bitmap = save_full_epipolar_attention_bitmap(
        H=H_ds, W=W_ds, K_ds=K_ds, c2w=c2w,
        out_png_path=bitmap_path,
        include_self_frame=include_self,
        thickness=thickness_px,
        row_perm_T=row_perm_T,
        col_perm_T=col_perm_T,
        permuted_out_png_path=bitmap_perm_path
    )


    # ---- Optional: Block-swap permutation for stripe-to-band (assumes stripes spaced W_ds) ----
    # This is a purely index-space reordering that turns diagonal stripes spaced every W_ds
    # into one global band. It does not depend on epipolar geometry.
    T = bitmap.shape[0]  # == F*H*W
    blk_perm, blk_inv = build_block_swap_permutation(T=T, W_ds=W_ds)
    blk_perm = build_block_diagonal_permutation(T=T, s=W_ds)
    bitmap_block_banded = bitmap[blk_perm, :][:, blk_perm]
    block_perm_path = f"results/epi_full_attn_bitmap_BLOCKBAND_W_{exp_name}.png"
    Image.fromarray(bitmap_block_banded, mode="L").save(block_perm_path)
    print(f"Saved block-swap banded bitmap: {block_perm_path}")

    blk_perm, blk_inv = build_block_swap_permutation(T=T, W_ds=len(K_ds))
    blk_perm = build_block_diagonal_permutation(T=T, s=len(K_ds))
    bitmap_block_banded = bitmap_block_banded[blk_perm, :][:, blk_perm]
    block_perm_path = f"results/epi_full_attn_bitmap_BLOCKBAND_WF_{exp_name}.png"
    Image.fromarray(bitmap_block_banded, mode="L").save(block_perm_path)
    print(f"Saved block-swap banded bitmap: {block_perm_path}")



    # Save block-swap perms too (useful if your mask indeed has W_ds-spaced stripes)
    blk_npz = f"results/epi_FULL_FHW_blockswap_perms_{exp_name}_W{W_ds}.npz"
    np.savez(blk_npz, perm=blk_perm, inv=blk_inv, W_ds=W_ds)
    print("Saved block-swap FHW perms:", blk_npz)

    print("Done.")
