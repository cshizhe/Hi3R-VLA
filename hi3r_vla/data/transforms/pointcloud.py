import math
import random

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Slices of the end-effector pose shared by every dataset (position, then quaternion xyzw).
EEF_POSITION_SLICE = (0, 3)
EEF_QUAT_SLICE = (3, 7)


def reconstruct_point_cloud(
    rgb_images: torch.Tensor,
    depth_images: torch.Tensor,
    depth_is_valid: torch.Tensor,
    intrinsics: torch.Tensor,
    camera_from_world: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct synchronized RGB-D views as camera-major xyzrgb points.

    ``camera_from_world`` maps world coordinates to the stored OpenCV camera
    frame.  Returned XYZ coordinates remain in the world frame, while RGB is
    copied from the corresponding augmented image pixel.  Points are ordered
    by camera and then by raster order among valid pixels; this ordering is
    useful when downstream code needs deterministic source alignment.

    Args:
        rgb_images: RGB tensors with shape ``[C, 3, H, W]`` and values in
            ``[0, 1]``.
        depth_images: Metric depth tensors with shape ``[C, H, W]``.
        depth_is_valid: Boolean validity mask with shape ``[C, H, W]``.
        intrinsics: Augmented OpenCV camera matrices with shape ``[C, 3, 3]``.
        camera_from_world: World-to-camera transforms with shape ``[C, 4, 4]``.

    Returns:
        A tensor with shape ``[N, 6]`` containing world-frame XYZ followed by
        RGB values in ``[0, 1]``.
    """

    camera_count, _, height, width = rgb_images.shape
    points_by_camera = []
    rows, columns = torch.meshgrid(
        torch.arange(height, dtype=rgb_images.dtype, device=rgb_images.device),
        torch.arange(width, dtype=rgb_images.dtype, device=rgb_images.device),
        indexing="ij",
    )
    pixels = torch.stack([columns, rows, torch.ones_like(columns)], dim=-1).reshape(-1, 3)

    for camera_index in range(camera_count):
        valid = depth_is_valid[camera_index].reshape(-1).to(torch.bool)
        if not torch.any(valid):
            continue
        depth = depth_images[camera_index].reshape(-1)[valid]
        rays = pixels[valid] @ torch.linalg.inv(intrinsics[camera_index]).T
        camera_xyz = rays * depth[:, None]
        camera_xyz_h = torch.cat(
            [camera_xyz, torch.ones_like(camera_xyz[:, :1])], dim=-1
        )
        world_from_camera = torch.linalg.inv(camera_from_world[camera_index])
        world_xyz = (camera_xyz_h @ world_from_camera.T)[:, :3]
        rgb = rgb_images[camera_index].permute(1, 2, 0).reshape(-1, 3)[valid]
        points_by_camera.append(torch.cat([world_xyz, rgb], dim=-1))

    if not points_by_camera:
        raise ValueError("RGB-D observation contains no valid points.")
    return torch.cat(points_by_camera, dim=0)


def sample_color_operations(
    brightness: float, contrast: float, saturation: float
) -> list[tuple[str, float]]:
    """Sample torchvision-style color-jitter factors in a random order.

    Returns ``[(name, factor), ...]`` with names in ``brightness``, ``contrast``,
    ``saturation``; disabled operations are omitted. The same list can be applied
    to several observations to share one color transform.
    """

    operations = []
    for name, strength in (
        ("brightness", brightness),
        ("contrast", contrast),
        ("saturation", saturation),
    ):
        if strength > 0:
            operations.append((name, 1 + random.uniform(-strength, strength)))
    random.shuffle(operations)
    return operations


def apply_point_color_operations(
    c: np.ndarray,
    operations: list[tuple[str, float]],
    contrast_mean: float | None = None,
) -> tuple[np.ndarray, float | None]:
    """Apply sampled color operations to ``[N,3]`` RGB in ``[0, 1]``.

    Each operation is clipped to ``[0, 1]``, as in the RGB-D image augmentation.
    Contrast blends toward the grayscale mean of ``c`` at that step unless
    ``contrast_mean`` is given; passing the mean returned for another cloud
    reproduces that cloud's transform exactly. Returns the colors and the
    contrast mean used (``None`` without a contrast operation).
    """

    c = np.asarray(c, dtype=np.float32)
    grayscale_weights = np.array([0.2989, 0.587, 0.114], dtype=c.dtype)
    used_mean = None
    for operation, factor in operations:
        if operation == "brightness":
            c = c * factor
        elif operation == "contrast":
            used_mean = (
                float(np.dot(c, grayscale_weights).mean())
                if contrast_mean is None
                else contrast_mean
            )
            c = c * factor + used_mean * (1 - factor)
        else:
            gray = np.dot(c, grayscale_weights)[:, None]
            c = c * factor + gray * (1 - factor)
        c = np.clip(c, 0, 1)
    return c, used_mean


def random_rotate_point_around_z(pc, angle=None):
    """
    Args:
        pc: np.array or torch.Tensor with shape (..., 3)
        angle: float in radians
    """
    if angle is None:
        angle = np.random.uniform() * 2 * np.pi
    cosval, sinval = np.cos(angle), np.sin(angle)
    rot = np.array([[cosval, -sinval, 0], [sinval, cosval, 0], [0, 0, 1]]).astype(np.float32)

    if isinstance(pc, torch.Tensor):
        rotated = np.dot(pc.numpy(), np.transpose(rot))
        return torch.from_numpy(rotated)
    return np.dot(pc, np.transpose(rot))


def random_rotate_quat_around_z(quat, angle):
    is_tensor = isinstance(quat, torch.Tensor)
    if is_tensor:
        quat = quat.numpy()
    quat = Rotation.from_quat(quat, scalar_first=False) # xyzw
    aug = Rotation.from_euler("z", angle, degrees=False)
    new_quat = (aug * quat).as_quat(scalar_first=False)
    if is_tensor:
        return torch.from_numpy(new_quat).float()
    return new_quat

def random_rotate_delta_quat_around_z(delta_quat, angle):
    is_tensor = isinstance(delta_quat, torch.Tensor)
    if is_tensor:
        delta_quat = delta_quat.numpy()
    delta_quat = Rotation.from_quat(delta_quat, scalar_first=False) # xyzw
    aug = Rotation.from_euler("z", angle, degrees=False)
    new_quat = (aug * delta_quat * aug.inv()).as_quat(scalar_first=False)
    if is_tensor:
        return torch.from_numpy(new_quat).float()
    return new_quat


def rotate_state_action_around_z(
    state: torch.Tensor | None,
    action: torch.Tensor | None,
    angle: float,
    *,
    is_delta_action: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Transform robot state/action vectors for a scene rotation of ``angle`` about z.

    The point cloud is rotated by ``Rz(angle)`` in the robot frame (``random_rotate_point_around_z``).
    Every robot quantity expressed in that frame follows, so that the sample stays physically
    consistent (the end effector and the world do not move; only the frame turns):

    - end-effector position ``[0:3]`` and quaternion ``[3:7]`` of the state: rotated by ``Rz(angle)``;
    - end-effector action ``[0:3]``: rotated; ``[3:7]``: conjugated when it is a delta rotation,
      rotated when it is an absolute orientation.

    Robot-specific dims (e.g. a mobile-base velocity) are handled by the dataset subclass.

    Returns new tensors; the inputs are not modified. Centering is NOT applied here.
    """
    pos_start, pos_end = EEF_POSITION_SLICE
    quat_start, quat_end = EEF_QUAT_SLICE

    if state is not None:
        state = state.clone()
        state[..., pos_start:pos_end] = random_rotate_point_around_z(
            state[..., pos_start:pos_end], angle=angle
        ).to(state)
        state[..., quat_start:quat_end] = random_rotate_quat_around_z(
            state[..., quat_start:quat_end], angle
        ).to(state)

    if action is not None:
        action = action.clone()
        action[..., pos_start:pos_end] = random_rotate_point_around_z(
            action[..., pos_start:pos_end], angle=angle
        ).to(action)
        if is_delta_action:
            action[..., quat_start:quat_end] = random_rotate_delta_quat_around_z(
                action[..., quat_start:quat_end], angle
            ).to(action)
        else:
            action[..., quat_start:quat_end] = random_rotate_quat_around_z(
                action[..., quat_start:quat_end], angle
            ).to(action)

    return state, action


def _point_voxel_keys(points: torch.Tensor, voxel_size: float) -> torch.Tensor:
    """Return one packed integer voxel key per input point."""

    voxel_coords = torch.floor(points[:, :3] / voxel_size).to(torch.int64)
    coord_min = voxel_coords.amin(dim=0)
    grid_shape = voxel_coords.amax(dim=0) - coord_min + 1
    shifted = voxel_coords - coord_min
    key = (
        (shifted[:, 0] * grid_shape[1] + shifted[:, 1]) * grid_shape[2]
        + shifted[:, 2]
    )
    return key


def voxelize_point_cloud(points: torch.Tensor, voxel_size: float) -> torch.Tensor:
    """Aggregate xyzrgb points into a deterministic voxel grid.

    The voxel grid uses ``floor(xyz / voxel_size)`` in the current point frame.
    Coordinates and RGB values are averaged within each occupied voxel. The
    returned rows are sorted lexicographically by integer voxel coordinate, so
    point ordering is stable for a fixed input. Integer coordinates are packed
    row-major over the occupied coordinate extent before grouping. This
    implementation uses only PyTorch and preserves the input device and
    floating-point dtype.
    """

    unique_key, inverse, counts = torch.unique(
        _point_voxel_keys(points, voxel_size),
        sorted=True,
        return_inverse=True,
        return_counts=True,
    )
    voxel_points = torch.zeros(
        (unique_key.shape[0], points.shape[1]),
        dtype=points.dtype,
        device=points.device,
    )
    voxel_points.index_add_(0, inverse, points)
    return voxel_points / counts.to(points.dtype)[:, None]


def voxelize_point_cloud_representatives(
    points: torch.Tensor, voxel_size: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select the first input point in each occupied voxel.

    The returned indices align any separate per-point attributes with the
    representative XYZRGB rows. Voxel order follows the sorted integer voxel
    keys, while ties within a voxel prefer the smallest input row index.
    """

    unique_key, inverse = torch.unique(
        _point_voxel_keys(points, voxel_size),
        sorted=True,
        return_inverse=True,
    )
    input_indices = torch.arange(points.shape[0], device=points.device)
    representative_indices = torch.full(
        (unique_key.shape[0],),
        points.shape[0],
        dtype=torch.long,
        device=points.device,
    )
    representative_indices.scatter_reduce_(
        0,
        inverse,
        input_indices,
        reduce="amin",
        include_self=True,
    )
    return points[representative_indices], representative_indices


def remove_radius_outliers(
    points: torch.Tensor,
    *,
    radius_m: float,
    min_neighbors: int,
    min_remaining_points: int,
    return_indices: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Remove isolated points using a Euclidean radius-neighborhood test.

    The input is normally a voxelized Hi3R-VLA xyzrgb cloud with shape
    ``[N, 6]``. ``min_neighbors`` excludes the query point itself. The spatial
    query runs through SciPy's CPU KD-tree, while the returned tensor preserves
    the input dtype, device, point attributes, and relative row order. If the
    removal would leave fewer than ``min_remaining_points`` points, the finite
    input cloud is returned unchanged instead.
    """

    if points.ndim != 2 or points.shape[1] < 3:
        raise ValueError(
            "points must have shape [N, D] with XYZ in the first three columns."
        )
    if points.shape[0] == 0:
        raise ValueError("Cannot remove outliers from an empty point cloud.")
    if not math.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("radius_m must be positive and finite.")
    if min_neighbors < 0:
        raise ValueError("min_neighbors must be non-negative.")
    if min_remaining_points < 0:
        raise ValueError("min_remaining_points must be non-negative.")

    finite_mask = torch.isfinite(points).all(dim=1)
    finite_indices = torch.nonzero(finite_mask, as_tuple=False).flatten()
    finite_points = points[finite_indices]
    if finite_points.shape[0] == 0:
        raise ValueError("Point cloud contains no finite xyzrgb points.")
    if min_neighbors == 0 or finite_points.shape[0] <= min_remaining_points:
        return (finite_points, finite_indices) if return_indices else finite_points

    xyz = (
        finite_points[:, :3]
        .detach()
        .to(device="cpu", dtype=torch.float64)
        .contiguous()
        .numpy()
    )
    tree = cKDTree(xyz)
    # Keep SciPy single-threaded because this call already runs inside a
    # DataLoader worker in training and the processor's request thread online.
    counts = np.asarray(
        tree.query_ball_point(xyz, radius_m, return_length=True, workers=1)
    )
    keep_mask = torch.as_tensor(
        counts - 1 >= min_neighbors,
        dtype=torch.bool,
        device=finite_points.device,
    )
    filtered_points = finite_points[keep_mask]
    minimum = max(min_remaining_points, 1)
    if filtered_points.shape[0] < minimum:
        return (finite_points, finite_indices) if return_indices else finite_points
    selected_indices = finite_indices[keep_mask]
    return (filtered_points, selected_indices) if return_indices else filtered_points


def camera_from_point_frame(
    camera_from_world: torch.Tensor,
    point_from_world: torch.Tensor,
) -> torch.Tensor:
    """Map final point-frame coordinates into each OpenCV camera frame."""

    return camera_from_world @ torch.linalg.inv(point_from_world)


__all__ = [
    "EEF_POSITION_SLICE",
    "EEF_QUAT_SLICE",
    "apply_point_color_operations",
    "camera_from_point_frame",
    "random_rotate_delta_quat_around_z",
    "random_rotate_point_around_z",
    "random_rotate_quat_around_z",
    "reconstruct_point_cloud",
    "remove_radius_outliers",
    "rotate_state_action_around_z",
    "sample_color_operations",
    "voxelize_point_cloud",
    "voxelize_point_cloud_representatives",
]

