import torch
from PIL import Image
from diffsynth import save_video, VideoData
from diffsynth.pipelines.wan_video_new import WanVideoPipeline, ModelConfig
from modelscope import dataset_snapshot_download
import os
import numpy as np

import camera_utils
from visualization import visualize_camera_trajectory
import time

# something wrong with camera extrinsics orientation. the extrinsics are not correct, but the generated videos (wan) match the visualization from visualization.py.

for radius in [1.0]:
    exp_name = "flex_attention"
    num_frames = 81
    camera_control_direction = "Left"
    camera_control_speed = 0.01 
    arc_length = 0.8
    lateral_shift = 0.8

    theta = arc_length / radius
    # 0.8 arc length

    # generate camera control matrices for visualization
    #camera_extrinsics = camera_utils.generate_extrinsics_from_direction(num_frames, camera_control_direction, camera_control_speed, renormalize_rotation=True)
    camera_extrinsics = camera_utils.generate_extrinsics_from_orbit(81, radius=radius, start_angle=0.0, end_angle=theta, lateral_shift=lateral_shift)
    camera_intrinsics = camera_utils.generate_intrinsics(num_frames)
    print(f"Camera extrinsics: {camera_extrinsics.shape}, camera intrinsics: {camera_intrinsics.shape}")
    np.save(f"results/camera_extrinsics_{exp_name}_arc_r{radius}_up_shift{lateral_shift}.npy", camera_extrinsics)
    np.save(f"results/camera_intrinsics_{exp_name}_arc_r{radius}_up_shift{lateral_shift}.npy", camera_intrinsics)


    # Visualize camera trajectory
    print("Generating camera trajectory visualization...")
    visualize_camera_trajectory(
        camera_extrinsics,
        output_path=f"results/camera_trajectory_{exp_name}_arc_r{radius}_up_shift{lateral_shift}.html",
        cam_scale=0.05,
        connect_poses=True,
        open_browser=False,  # Set to False for server environments
        serve_port=8888,  # Start server on port 8888 - access at http://localhost:8888
    )
    print(camera_extrinsics)
    exit()

    # load model from local pathls
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device="cuda",
        model_configs=[
            ModelConfig(path="models/Wan-AI/Wan2.1-Fun-V1.1-1.3B-Control-Camera/diffusion_pytorch_model.safetensors", offload_device="cpu"),
            ModelConfig(path="models/Wan-AI/Wan2.1-Fun-V1.1-1.3B-Control-Camera/models_t5_umt5-xxl-enc-bf16.pth", offload_device="cpu"),
            ModelConfig(path="models/Wan-AI/Wan2.1-Fun-V1.1-1.3B-Control-Camera/Wan2.1_VAE.pth", offload_device="cpu"),
            ModelConfig(path="models/Wan-AI/Wan2.1-Fun-V1.1-1.3B-Control-Camera/models_clip_open-clip-xlm-roberta-large-vit-huge-14.pth", offload_device="cpu"),
        ],
    )
    pipe.enable_vram_management()


    #dataset_snapshot_download(
    #    dataset_id="DiffSynth-Studio/examples_in_diffsynth",
    #    local_dir="./",
    #    allow_file_pattern=f"data/examples/wan/input_image.jpg"
    #)
    input_image = Image.open("data/examples/wan/castle.jpg")

    prompt = "一座古老的城堡矗立在山林之间，沐浴在晴朗无云的蓝天下。阳光明亮而清晰地照在浅褐色的石墙上，勾勒出建筑的轮廓与阴影。城堡的屋顶由深绿色的瓦片覆盖，塔楼与尖顶高低错落，红白相间的木结构在墙面上点缀出鲜明的层次。周围的森林郁郁葱葱，层层叠叠的树冠延伸至远方的山脊。画面静止而安宁，空气透明清澈，没有风、没有云，也没有任何移动的痕迹，仿佛时间在这一刻被凝固。"
    negative_prompt = "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"

    use_direction_control = False
    if use_direction_control:
        print(f"Using direction control: {camera_control_direction}, speed: {camera_control_speed}")
        video, additional_outputs = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=0, tiled=True,
            input_image=input_image,
            camera_control_direction=camera_control_direction, camera_control_speed=camera_control_speed,
        )
    else:
        print(f"Using extrinsics control: {camera_extrinsics.shape}, intrinsics: {camera_intrinsics.shape}")
        video, additional_outputs = pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            seed=0, tiled=True,
            input_image=input_image,
            camera_control_extrinsics=camera_extrinsics,
            camera_control_intrinsics=camera_intrinsics,
        )

    save_video(video, f"results/video_control_{exp_name}_arc_r{radius}_up_shift{lateral_shift}.mp4", fps=20, quality=5)
    torch.save(additional_outputs, f"results/additional_outputs_control_{exp_name}_arc_r{radius}_up_shift{lateral_shift}.pth")
