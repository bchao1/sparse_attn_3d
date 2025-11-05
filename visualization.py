from collections import defaultdict
from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import plotly.graph_objects as go
import torch


AXIS_STR = ["x", "y", "z"]


class Camera:
    def __init__(self, r, t):
        self.rotation = r
        self.translation = t

def c2w_matrices_to_plotter_format(c2w_matrices: np.ndarray) -> List[Camera]:
    """
    Convert c2w matrices (num_frames, 4, 4) to list of Camera objects for the Plotter.
    
    Args:
        c2w_matrices: Camera-to-world matrices, shape (num_frames, 4, 4)
        
    Returns:
        List of Camera objects with rotation and translation attributes
    """
    camera_poses = []
    for c2w in c2w_matrices:
        # Extract rotation (3x3) and translation (3,)
        rotation = torch.from_numpy(c2w[:3, :3])
        translation = torch.from_numpy(c2w[:3, 3])
        camera_poses.append(Camera(rotation, translation))
    return camera_poses


def visualize_camera_trajectory(
    c2w_matrices: np.ndarray,
    output_path: str = "camera_trajectory.html",
    cam_scale: float = 0.05,
    connect_poses: bool = True,
    open_browser: bool = True,
    serve_port: int = 8888,
):
    """
    Visualize camera trajectory from c2w matrices and save to HTML.
    
    Args:
        c2w_matrices: Camera-to-world matrices, shape (num_frames, 4, 4)
        output_path: Path to save HTML file
        cam_scale: Scale of camera frustum visualization
        connect_poses: Whether to draw lines connecting camera positions
        open_browser: Whether to open HTML in browser (only works locally)
    
    Returns:
        Absolute path to the saved HTML file
    """
    import os
    import http.server
    import socketserver
    import threading
    
    # Convert to plotter format
    camera_poses = c2w_matrices_to_plotter_format(c2w_matrices)
    
    # Create config
    config = PlotConfig(
        cam_scale=cam_scale,
        connect_poses=connect_poses,
        line_width=3,
    )
    
    # Create plotter and plot
    plotter = Plotter(config, point_cloud=np.array([]), camera_poses=camera_poses)
    plotter.plot_camera_poses(idx=slice(None))
    
    # Save to HTML
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else ".", exist_ok=True)
    plotter.fig.write_html(output_path)
    
    abs_path = os.path.abspath(output_path)
    print(f"Camera trajectory visualization saved to: {abs_path}")
    return

    """
    # Optional: serve over a chosen port
    def serve():
        handler = http.server.SimpleHTTPRequestHandler
        with socketserver.TCPServer(("", serve_port), handler) as httpd:
            print(f"Serving visualization at http://0.0.0.0:{serve_port}/{output_path}")
            httpd.serve_forever()

    # Serve in a background thread so your script doesn't block
    threading.Thread(target=serve, daemon=True).start()
    return f"http://<server-ip>:{serve_port}/{output_path}"
    """

@dataclass
class PlotConfig:
    # TODO (duncanzauss): Make cam_scale choise automatic such that it also looks
    # visually pleasing or add slider to interact with plot:
    # https://plotly.com/python/sliders/
    cam_scale: float = 0.1
    points: Optional[np.ndarray] = None
    connect_poses: bool = False
    line_width: int = 2
    filter_points: bool = True  # Filter by sphere that is centered at camera pos mean


class Plotter:
    def __init__(self, config: PlotConfig, point_cloud: np.ndarray, camera_poses: List[Camera]):
        self.config = config
        self.fig = go.Figure()
        self.point_cloud = point_cloud
        # TODO Simplify list comprehension for better readability
        self.camera_poses = np.array(
            [
                np.linalg.inv(
                    np.vstack(
                        (
                            np.hstack(
                                (
                                    cam.rotation.numpy(),
                                    cam.translation.unsqueeze(1).numpy(),
                                )
                            ),
                            np.array([0, 0, 0, 1]),
                        )
                    )
                )[:3, :]
                for cam in camera_poses
            ]
        )
        axis_settings = {"nticks": 10}
        self.fig.update_layout(
            height=1000,
            width=1000,
            scene={
                "xaxis": axis_settings,
                "yaxis": axis_settings,
                "zaxis": axis_settings,
            },
            showlegend=False,
        )

    def plot_point_cloud(self) -> None:
        xyz = self.point_cloud[:, :3]
        rgb = self.point_cloud[:, 3:6]
        self.fig.add_trace(
            go.Scatter3d(
                x=xyz[:, 0],
                y=xyz[:, 1],
                z=xyz[:, 2],
                mode="markers",
                marker={"size": 1, "color": rgb, "colorscale": None},
            )
        )
        self.make_axis_equal()

    def plot_camera_poses(self, idx) -> None:
        cam_scale = self.config.cam_scale
        cam_translation_last = None
        for pose_num, pose in enumerate(self.camera_poses[idx]):

            cam_translation = pose[:3, 3]
            # Plot the cam_translation with additional information as a green point
            self.fig.add_trace(
                go.Scatter3d(
                    x=[cam_translation[0]],
                    y=[cam_translation[1]],
                    z=[cam_translation[2]],
                    hovertext=f"Pose {pose_num}",
                    hoverinfo="text+x+y+z",  # text = hovertext
                    mode="markers",
                    marker={"size": 5, "color": "green"},
                )
            )

            standard_args = {"mode": "lines", "hoverinfo": "skip"}
            Z_SCALE = 1.75
            # https://ghe.oculus-rep.com/mb-research/rflib/wiki/Cameras,-coordinates-and-scene-normalization
            # Create the four points for the camera viz
            # Always add z vector of orientation
            # add positive/negative x/y vectors to create the corners
            bottom_right = (
                cam_translation
                + cam_scale * pose[:3, 2] * Z_SCALE
                + cam_scale * pose[:3, 0]
                + cam_scale * pose[:3, 1]
            )
            bottom_left = (
                cam_translation
                + cam_scale * pose[:3, 2] * Z_SCALE
                - cam_scale * pose[:3, 0]
                + cam_scale * pose[:3, 1]
            )
            top_left = (
                cam_translation
                + cam_scale * pose[:3, 2] * Z_SCALE
                - cam_scale * pose[:3, 0]
                - cam_scale * pose[:3, 1]
            )
            top_right = (
                cam_translation
                + cam_scale * pose[:3, 2] * Z_SCALE
                + cam_scale * pose[:3, 0]
                - cam_scale * pose[:3, 1]
            )
            pairs = [
                [bottom_right, bottom_left, "red"],
                [bottom_left, top_left, "red"],
                [top_left, top_right, "red"],
                [top_right, bottom_right, "red"],
                [cam_translation, bottom_right, "black"],
                [cam_translation, bottom_left, "black"],
                [cam_translation, top_left, "black"],
                [cam_translation, top_right, "black"],
            ]

            # Finally draw the camera with the predefined points and line pairs
            for first_p, second_p, color in pairs:
                self.fig.add_trace(
                    go.Scatter3d(
                        x=[first_p[0], second_p[0]],
                        y=[first_p[1], second_p[1]],
                        z=[first_p[2], second_p[2]],
                        line={"width": self.config.line_width, "color": color},
                        **standard_args,
                    )
                )

            if cam_translation_last is not None:
                self.fig.add_trace(
                    go.Scatter3d(
                        x=[cam_translation_last[0], cam_translation[0]],
                        y=[cam_translation_last[1], cam_translation[1]],
                        z=[cam_translation_last[2], cam_translation[2]],
                        line={
                            "width": int(self.config.line_width * 0.5),
                            "color": "black",
                        },
                        **standard_args,
                    )
                )

            if self.config.connect_poses:
                cam_translation_last = cam_translation
        self.make_axis_equal()

    def add_3D_points(self) -> None:
        points = self.config.points
        assert points is not None
        if self.config.filter_points:
            # Filter points to a sphere
            camera_positions = self.camera_poses[:, :3, 3]
            cam_center = np.mean(camera_positions, axis=0)
            max_camera_dist = np.max(
                np.linalg.norm(camera_positions - cam_center, axis=1)
            )
            dists_points = np.linalg.norm(points - cam_center, axis=1)
            mask = dists_points <= max_camera_dist * 1.5
            points = points[mask]

        # TODO constant size points (=size in data scale) would be better
        # Fix this when added to plotly https://github.com/plotly/plotly.js/issues/4838
        self.fig.add_trace(
            go.Scatter3d(
                x=points[:, 0],
                y=points[:, 1],
                z=points[:, 2],
                mode="markers",
                marker={"size": 1, "color": "blue"},
            )
        )
        self.make_axis_equal()

    def make_axis_equal(self) -> None:
        """
        Make all axis ranges equal so that the plot is not distorted.
        """

        # get list of all x,y,z from all traces
        positions = defaultdict(list)
        for trace in self.fig.data:
            for ax in AXIS_STR:
                positions[ax].extend(trace[ax])
        ranges = {ax: [min(positions[ax]), max(positions[ax])] for ax in AXIS_STR}
        max_range = max((ranges[ax][1] - ranges[ax][0] for ax in AXIS_STR))

        # scale all ranges to be the same
        for ax_str in AXIS_STR:
            mid = (ranges[ax_str][0] + ranges[ax_str][1]) / 2
            self.fig.update_layout(
                scene={
                    f"{ax_str}axis": {
                        "range": [mid - max_range / 2, mid + max_range / 2],
                        "autorange": False,
                    }
                }
            )
            # Set aspect ratio to be equal
        self.fig.update_layout(
            scene=dict(
                aspectratio=dict(x=1, y=1, z=1),
                aspectmode='manual'
            ),
        )
