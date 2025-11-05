import numpy as np
import imageio
from PIL import Image
import os

# ========== IO / basics ==========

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
    if cx <= 1.0 and cy <= 1.0:
        cx *= W; cy *= H
    if fx <= 2.5: fx *= W
    if fy <= 2.5: fy *= H
    return np.array([[fx, 0., cx],
                     [0., fy, cy],
                     [0., 0., 1.]], dtype=float)

# ========== Epipolar geometry ==========

def _skew(v):
    x, y, z = v
    return np.array([[0, -z,  y],
                     [z,  0, -x],
                     [-y,  x,  0]], dtype=float)

def fundamental_from_c2w_pair(K_s, K_t, c2w_s, c2w_t):
    Rs, ts = c2w_s[:3,:3].astype(float), c2w_s[:3,3].astype(float)
    Rt, tt = c2w_t[:3,:3].astype(float), c2w_t[:3,3].astype(float)
    R_rel = Rt.T @ Rs
    t_rel = Rt.T @ (ts - tt)
    E = _skew(t_rel) @ R_rel
    return np.linalg.inv(K_t).T @ E @ np.linalg.inv(K_s)

def line_from_point(F, u, v):
    l = F @ np.array([u + 0.5, v + 0.5, 1.0], dtype=float)
    n = np.linalg.norm(l[:2])
    return l if n < 1e-12 else l / n  # (a,b,c)

def clip_line_to_image(l, W, H):
    a, b, c = l
    pts = []
    if abs(b) > 1e-12:
        for u in (0, W-1):
            v = -(a*u + c)/b
            if 0 <= v <= H-1: pts.append((u, v))
    if abs(a) > 1e-12:
        for v in (0, H-1):
            u = -(b*v + c)/a
            if 0 <= u <= W-1: pts.append((u, v))
    uniq = []
    for p in pts:
        if not any(abs(p[0]-q[0])<1e-5 and abs(p[1]-q[1])<1e-5 for q in uniq):
            uniq.append(p)
    if len(uniq) < 2: return None
    return uniq[0], uniq[1]

def bresenham_line(u0, v0, u1, v1):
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
        if e2 < du:  err += du; v += sv
    return pts

# ========== Build original mask (HW × HW) ==========

def build_original_mask(H, W, K_s, K_t, c2w_s, c2w_t):
    F = fundamental_from_c2w_pair(K_s, K_t, c2w_s, c2w_t)
    mask = np.zeros((H * W, H * W), dtype=np.uint8)
    for vs in range(H):
        for us in range(W):
            l = line_from_point(F, us, vs)
            if abs(l[0]) + abs(l[1]) < 1e-14: continue
            seg = clip_line_to_image(l, W, H)
            if seg is None: continue
            (u1, v1), (u2, v2) = seg
            for (ut, vt) in bresenham_line(u1, v1, u2, v2):
                if 0 <= ut < W and 0 <= vt < H:
                    mask[vs * W + us, vt * W + ut] = 255
    return mask

# ========== Global geometry-aware permutations (πq, πk) ==========

def _invert_perm(p):
    inv = np.empty_like(p)
    inv[p] = np.arange(p.size, dtype=p.dtype)
    return inv

def _epipole_in_t(Kt, Rt, Ct, Cs):
    v = Kt @ (Rt.T @ (Cs - Ct))
    if not np.isfinite(v).all() or abs(v[2]) < 1e-12:
        return None
    return v[:2] / v[2]

def _baseline_norm(c2w_s, c2w_t):
    Rs, ts = c2w_s[:3,:3].astype(float), c2w_s[:3,3].astype(float)
    Rt, tt = c2w_t[:3,:3].astype(float), c2w_t[:3,3].astype(float)
    t_rel = Rt.T @ (ts - tt)
    return float(np.linalg.norm(t_rel))

def build_epipolar_permutations(
    H, W, K_s, K_t, c2w_s, c2w_t,
    n_angle_bins=512, n_rad_bins=256,
    parallel_nb0=None, parallel_nb1=None,
    epipole_far_factor=10.0,    # epipole distance > factor*max(W,H) => treat as infinity
    small_baseline_thresh=1e-3  # tune w.r.t. your scene units
):
    """
    Returns row/col permutations (and their inverses) that produce a tighter banded mask.
    - Columns: (finite epipole) angle/radius bins; (infinite epipole) σ-primary then τ.
    - Rows:     sort by signed offset ρ (primary) and angle θ (secondary) unless baseline is tiny.
    """
    HW = H * W
    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    src_lin = (vv.ravel() * W + uu.ravel()).astype(np.int64)
    tgt_lin = src_lin.copy()

    F = fundamental_from_c2w_pair(K_s, K_t, c2w_s, c2w_t)

    # --- Adaptive nb0/nb1 for parallel case (default to power-of-two near W,H, but coarser)
    if parallel_nb0 is None:
        parallel_nb0 = max(64, min(4096, 1 << int(np.ceil(np.log2(max(8, W // 4))))))
    if parallel_nb1 is None:
        parallel_nb1 = max(32, min(2048, 1 << int(np.ceil(np.log2(max(8, H // 4))))))

    # ---- Columns (πk): epipole gating + σ-primary in parallel case
    Kt = K_t; Rt = c2w_t[:3,:3]; Ct = c2w_t[:3,3]; Cs = c2w_s[:3,3]
    e  = _epipole_in_t(Kt, Rt, Ct, Cs)

    # Gate: treat "very far" finite epipole as infinity
    if e is not None:
        if not np.all(np.isfinite(e)) or np.linalg.norm(e - np.array([W/2, H/2])) > epipole_far_factor * max(W, H):
            e = None

    if e is not None:
        # finite epipole → (angle, radius) bins
        du = (uu.ravel() + 0.5) - e[0]
        dv = (vv.ravel() + 0.5) - e[1]
        ang = np.arctan2(dv, du)
        rad = np.hypot(du, dv)
        ang_bin = np.clip(((ang + np.pi) * (n_angle_bins/(2*np.pi))).astype(np.int32), 0, n_angle_bins - 1)
        rad_norm = rad / (np.hypot(W, H) + 1e-12)
        rad_bin  = np.clip((rad_norm * n_rad_bins).astype(np.int32), 0, n_rad_bins - 1)
        # prioritize radius, then angle (coarser angle → fewer fragments)
        order_cols = np.lexsort((tgt_lin, rad_bin, (ang_bin // 2)))
    else:
        # parallel epipolar lines → σ-primary, then τ (σ last => primary in lexsort)
        a0, b0, _ = line_from_point(F, (W - 1)/2, (H - 1)/2)
        d = np.array([-b0, a0], dtype=float)
        if np.linalg.norm(d) < 1e-9: d = np.array([1.0, 0.0])
        d = d / np.linalg.norm(d)
        d_perp = np.array([-d[1], d[0]])
        pts = np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5], axis=1)
        tau = pts @ d
        sig = pts @ d_perp
        tau_bin = np.clip(((tau - tau.min()) / (np.ptp(tau) + 1e-12) * (parallel_nb0 - 1)).astype(np.int32), 0, parallel_nb0 - 1)
        sig_bin = np.clip(((sig - sig.min()) / (np.ptp(sig) + 1e-12) * (parallel_nb1 - 1)).astype(np.int32), 0, parallel_nb1 - 1)
        # σ-primary ordering (put sig_bin last)
        order_cols = np.lexsort((tgt_lin, tau_bin, sig_bin))

    col_perm = tgt_lin[order_cols].astype(np.int64)
    col_perm_inv = _invert_perm(col_perm)

    # ---- Rows (πq): use ρ as primary; drop θ if baseline is tiny
    xs = np.stack([uu.ravel() + 0.5, vv.ravel() + 0.5, np.ones(HW)], axis=0)
    L  = (F @ xs).T
    a, b, c = L[:,0], L[:,1], L[:,2]
    theta = np.arctan2(a, -b)
    rho   = c / (np.sqrt(a*a + b*b) + 1e-12)

    # robust normalize rho → bins
    rmin, rmax = np.percentile(rho, 1.0), np.percentile(rho, 99.0)
    rho_norm = np.clip((rho - rmin) / (rmax - rmin + 1e-12), 0.0, 1.0)
    rho_bin  = np.clip((rho_norm * n_rad_bins).astype(np.int32), 0, n_rad_bins - 1)
    th_bin   = np.clip(((theta + np.pi) * (n_angle_bins/(2*np.pi))).astype(np.int32), 0, n_angle_bins - 1)

    baseline = _baseline_norm(c2w_s, c2w_t)
    if baseline < small_baseline_thresh:
        # tiny baseline: prioritize offset only (more stable, tighter bands)
        order_rows = np.lexsort((src_lin, rho_bin))
    else:
        order_rows = np.lexsort((src_lin, rho_bin, th_bin))

    row_perm   = src_lin[order_rows].astype(np.int64)
    row_perm_inv = _invert_perm(row_perm)

    return row_perm, col_perm, row_perm_inv, col_perm_inv, F

# ========== Main ==========

if __name__ == "__main__":
    exp_name = "flex_attention_arc_r1.0_up_shift0.8"
    extrinsics_path = f"results/camera_extrinsics_{exp_name}.npy"
    intrinsics_path = f"results/camera_intrinsics_{exp_name}.npy"
    video_path      = f"/home/brianchc/sparse3d/results/video_control_{exp_name}.mp4"

    frame_stride = 8
    max_frames   = 21
    ds_factor    = 32

    # Load + downsample
    c2w_full = np.load(extrinsics_path)
    intr_full = np.load(intrinsics_path)
    frames_full, _ = read_video_and_meta(video_path)

    idx_sel = list(range(0, len(frames_full), frame_stride))[:max_frames]
    frames = np.stack([resize_frame(frames_full[i], ds_factor) for i in idx_sel])
    c2w, intr = c2w_full[idx_sel], intr_full[idx_sel]

    H_ds, W_ds = frames.shape[1], frames.shape[2]
    s = 1.0 / ds_factor
    K_pix = np.stack([K_from_intrinsics_row(intr[i], frames_full.shape[2], frames_full.shape[1]) for i in range(len(idx_sel))])
    S = np.diag([s, s, 1.0])
    K_ds = np.einsum('ij,njk->nik', S, K_pix)

    # Pick pair
    frame_1_idx, frame_2_idx = idx_sel[0], idx_sel[10]
    s_pos, t_pos = list(idx_sel).index(frame_1_idx), list(idx_sel).index(frame_2_idx)

    K_s, K_t = K_ds[s_pos], K_ds[t_pos]
    c2w_s, c2w_t = c2w[s_pos], c2w[t_pos]

    # Original mask
    mask = build_original_mask(H_ds, W_ds, K_s, K_t, c2w_s, c2w_t)
    orig_out = f"results/epi_mask_{exp_name}_frames{frame_1_idx}_{frame_2_idx}_ORIG.png"
    os.makedirs(os.path.dirname(orig_out), exist_ok=True)
    Image.fromarray(mask, mode="L").save(orig_out)
    print("Saved:", orig_out)

    # Global epipolar permutations (with σ-primary parallel case + adaptive bins + gating)
    row_perm, col_perm, row_perm_inv, col_perm_inv, F_st = build_epipolar_permutations(
        H_ds, W_ds, K_s, K_t, c2w_s, c2w_t,
        n_angle_bins=512, n_rad_bins=256,
        parallel_nb0=None, parallel_nb1=None,
        epipole_far_factor=10.0, small_baseline_thresh=1e-3
    )

    # Permuted / banded view
    mask_perm = mask[row_perm, :][:, col_perm]
    perm_out = f"results/epi_mask_{exp_name}_frames{frame_1_idx}_{frame_2_idx}_PERM.png"
    Image.fromarray(mask_perm, mode="L").save(perm_out)
    print("Saved:", perm_out)

    # Save perms
    np.savez(
        f"results/epi_mask_{exp_name}_frames{frame_1_idx}_{frame_2_idx}_perms.npz",
        row_perm=row_perm, col_perm=col_perm,
        row_perm_inv=row_perm_inv, col_perm_inv=col_perm_inv
    )
    print("Saved perms npz.")
