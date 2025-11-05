import numpy as np

def generate_intrinsics(
    num_frames: int, 
    fx: float = 0.532139961,
    fy: float = 0.946026558,
    cx: float = 0.5,
    cy: float = 0.5,
):
    """
    Generate camera intrinsics (fx, fy, cx, cy) for each frame. Return shape (num_frames, 4).
    """
    intrinsics = []
    for i in range(num_frames):
        intrinsics.append([fx, fy, cx, cy])
    return np.array(intrinsics, dtype=np.float32)


def generate_extrinsics_from_direction(
    num_frames: int,
    direction: str,
    speed: float = 1/54,
    origin=(0, 0.532139961, 0.946026558, 0.5, 0.5, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0),
    renormalize_rotation: bool = True,
):
    """
    Returns:
        c2w_matrices: Array of camera-to-world matrices, shape (num_frames, 4, 4)
    """
    # Start with the origin coordinate
    coordinates = [list(origin)]
    
    # Generate sequence following the same logic as generate_camera_coordinates
    while len(coordinates) < num_frames:
        coor = coordinates[-1].copy()
        
        # Modify translation components based on direction
        # These indices correspond to the w2c matrix translation components
        if "Left" in direction:
            coor[10] += speed   # r02 (index 9)
        if "Right" in direction:
            coor[9] -= speed   # r02
        if "Up" in direction:
            coor[13] += speed  # r12 (index 13)
        if "Down" in direction:
            coor[13] -= speed  # r12
        if "In" in direction:
            coor[18] -= speed  # tz (index 18)
        if "Out" in direction:
            coor[18] += speed  # tz
            
        coordinates.append(coor)
    
    # Convert coordinates to c2w matrices
    c2w_matrices = []
    
    for coord in coordinates:
        # Extract w2c matrix (indices 7–18 form a 3×4 matrix)
        w2c_3x4 = np.array(coord[7:19], dtype=np.float32).reshape(3, 4)
        
        if renormalize_rotation:
            # Separate rotation and translation
            R = w2c_3x4[:, :3]
            t = w2c_3x4[:, 3]
            
            # --- Fix rotation matrix (orthogonalize + normalize) ---
            # Using SVD ensures a valid rotation with det(R)=1
            U, _, Vt = np.linalg.svd(R)
            R_ortho = U @ Vt
            if np.linalg.det(R_ortho) < 0:
                R_ortho *= -1  # Fix reflection if needed
            
            # Construct corrected 3×4 and 4×4 matrices
            w2c_3x4_fixed = np.hstack([R_ortho, t[:, None]])
        else:
            w2c_3x4_fixed = w2c_3x4 # use original rotation matrix

        w2c_4x4 = np.eye(4, dtype=np.float32)
        w2c_4x4[:3, :] = w2c_3x4_fixed
        
        # Invert to get c2w
        c2w = np.linalg.inv(w2c_4x4)
        c2w_matrices.append(c2w)
    
    return np.array(c2w_matrices, dtype=np.float32)

def generate_extrinsics_from_orbit(
    num_frames: int = 81,
    radius: float = 1.0,
    start_angle: float = 0.0,
    end_angle: float = 2 * np.pi,
    lateral_shift: float = 0.0,
):
    """
    Returns c2w (N,4,4) with +Y up, +Z camera-forward.
    Orbit: camera moves on a circle around `center_point`, optionally shifted along +Y.
    """
    c2w_list = []
    center_point = np.array([0.0, 0.0, radius], dtype=np.float32)  # look-at target
    up_world = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    thetas = np.linspace(start_angle, end_angle, num_frames)
    lateral_shifts = np.linspace(0.0, lateral_shift, num_frames)

    for i in range(num_frames):
        theta = thetas[i] - np.pi / 2.0
        cam_pos = center_point + radius * np.array([np.cos(theta), 0.0, np.sin(theta)], dtype=np.float32)
        cam_pos = cam_pos + lateral_shifts[i] * up_world

        # Forward (+Z in camera) points from camera to target
        lookAt = center_point - cam_pos
        lookAt /= (np.linalg.norm(lookAt) + 1e-9)

        # Right (+X) = forward × world_up  (RH system)
        right = np.cross(lookAt, up_world)
        n = np.linalg.norm(right)
        if n < 1e-9:
            # Degenerate (forward ~ up). Pick a fallback up to build a basis.
            fallback_up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            right = np.cross(lookAt, fallback_up)
            n = np.linalg.norm(right)
        right = right / (n + 1e-9)

        # True camera-up, orthogonal to both
        up_cam = np.cross(right, lookAt)
        up_cam = up_cam / (np.linalg.norm(up_cam) + 1e-9)

        # Ensure right-handed (det > 0)
        R = np.stack([right, up_cam, lookAt], axis=1)  # columns are basis vectors in world coords
        if np.linalg.det(R) < 0:
            right = -right
            R = np.stack([right, up_cam, lookAt], axis=1)

        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, :3] = R
        c2w[:3, 3] = cam_pos
        c2w_list.append(c2w)

    return np.stack(c2w_list, axis=0)
