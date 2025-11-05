import torch
import os
import numpy as np
import math
import imageio
from matplotlib import cm

# --- CONFIG ---
cmap = cm.get_cmap("inferno")
results_dir = "results/attention_maps_left_arc_r1.0_up_shift0.8"
os.makedirs(results_dir, exist_ok=True)

additional_outputs = torch.load(
    "results/additional_outputs_control_arc_r1.0_up_shift0.8.pth", map_location="cpu"
)
timesteps = [0, 10, 20, 30, 40, 49]
fps = 20 // 4

# --- MAIN LOOP ---
for timestep in timesteps:
    # [num_layers, F, H, W]
    intermediate_attention_maps = additional_outputs["intermediate_attention_maps"][
        timestep
    ].squeeze()

    num_maps, F, H, W = map(int, intermediate_attention_maps.shape)

    # -------------------------------------------------------------------------
    # Normalize each layer map to be a true probability distribution (sum=1)
    # -------------------------------------------------------------------------
    stacked_maps = intermediate_attention_maps.float()
    stacked_maps = stacked_maps / stacked_maps.sum(dim=(1, 2, 3), keepdim=True).clamp(
        min=1e-8
    )

    # -------------------------------------------------------------------------
    # Per-layer normalization for display videos (each frame normalized to max=1)
    # -------------------------------------------------------------------------
    norm_maps = []
    for i in range(num_maps):
        attn = stacked_maps[i]  # [F,H,W]
        max_per_frame = attn.amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
        attn_norm = (attn / max_per_frame).cpu().numpy()
        norm_maps.append(attn_norm)

    # -------------------------------------------------------------------------
    # Write individual layer videos
    # -------------------------------------------------------------------------
    for i, attn in enumerate(norm_maps):
        out_path = os.path.join(results_dir, f"attention_map_{i:02d}_timestep_{timestep}.mp4")
        with imageio.get_writer(out_path, fps=fps, macro_block_size=None) as writer:
            for t in range(F):
                rgb = (cmap(attn[t])[:, :, :3] * 255).astype(np.uint8)
                writer.append_data(rgb)

    # -------------------------------------------------------------------------
    # Create tiled composite video
    # -------------------------------------------------------------------------
    cols = math.ceil(math.sqrt(num_maps))
    rows = math.ceil(num_maps / cols) if cols > 0 else 0
    border_width = 1
    tile_out_path = os.path.join(results_dir, f"attention_maps_tiled_timestep_{timestep}.mp4")

    with imageio.get_writer(tile_out_path, fps=fps, macro_block_size=None) as writer:
        for t in range(F):
            canvas = np.zeros((rows * H, cols * W, 3), dtype=np.uint8)
            for idx, attn in enumerate(norm_maps):
                r, c = divmod(idx, cols)
                y0, y1 = r * H, (r + 1) * H
                x0, x1 = c * W, (c + 1) * W

                tile_rgb = (cmap(attn[t])[:, :, :3] * 255).astype(np.uint8)
                canvas[y0:y1, x0:x1, :] = tile_rgb

                bw = min(border_width, H // 4, W // 4)
                if bw > 0:
                    canvas[y0:y0 + bw, x0:x1, :] = 255
                    canvas[y1 - bw:y1, x0:x1, :] = 255
                    canvas[y0:y1, x0:x0 + bw, :] = 255
                    canvas[y0:y1, x1 - bw:x1, :] = 255
            writer.append_data(canvas)

    # -------------------------------------------------------------------------
    # Compute correctly averaged attention (probability-preserving)
    # -------------------------------------------------------------------------
    averaged = stacked_maps.mean(dim=0)  # [F,H,W]
    # optional: depth weighting
    # L = stacked_maps.shape[0]
    # weights = torch.arange(1, L + 1, dtype=torch.float32)
    # weights /= weights.sum()
    # averaged = (weights[:, None, None, None] * stacked_maps).sum(dim=0)

    # normalize for visualization (per-frame max=1)
    averaged = averaged / averaged.amax(dim=(1, 2), keepdim=True).clamp(min=1e-8)
    averaged = averaged.cpu().numpy()

    # -------------------------------------------------------------------------
    # Save averaged video
    # -------------------------------------------------------------------------
    avg_out_path = os.path.join(results_dir, f"attention_map_averaged_timestep_{timestep}.mp4")
    with imageio.get_writer(avg_out_path, fps=fps, macro_block_size=None) as writer:
        for t in range(F):
            rgb = (cmap(averaged[t])[:, :, :3] * 255).astype(np.uint8)
            writer.append_data(rgb)

print("✅ All videos saved to:", results_dir)
