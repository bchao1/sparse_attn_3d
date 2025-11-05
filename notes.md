# notes for setting up diffsynth

- `pip install modelscope[framework]` for modelscope utility functions


## codebase structure

- full model pipeline: `diffsynth/pipelines/wan_video_new.py`
- Camera Control:
    - class definition: `class WanVideoUnit_FunCameraControl(PipelineUnit)`
    - underlying function: `pipe.dit.control_adapter.process_camera_coordinates`
    - `camera_control_direction`: text string representing camera movement
    - `camera_control_speed`
- Video model
    - model definition: `diffsynth/models/wan_video_dit.py`
    - camera control adapter: `SimpleAdapter` from `wan_video_camera_controller.py` in `models`
    - function: `process_camera_coordinates` calls `generate_camera_coordinates`


## camera pos issues 
- unnormalized camera poses for camera control: added a camera control function for renormalization

## attention probing
File structure to check when probing attention maps.
- WanModel.forward is not called in `wan_model_dit.py`, instead `model_fn_wan_video` is called in `wan_video_new.py`. All block foward and patchify functions are in `model_fn_wan_video`.

