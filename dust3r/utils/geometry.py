# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# geometry utilitary functions
# --------------------------------------------------------
import torch
import numpy as np
from scipy.spatial import cKDTree as KDTree

from dust3r.utils.misc import invalid_to_zeros, invalid_to_nans
from dust3r.utils.device import to_numpy


# Function to handle inverse, assuming input is PyTorch tensor
def inv_pose_torch(pose):
    """Calculates the inverse of a 4x4 pose matrix (PyTorch Tensor)."""
    inv_pose = torch.zeros_like(pose)
    inv_pose[:, :3, :3] = pose[:, :3, :3].transpose(-1, -2)
    inv_pose[:, :3, 3] = -torch.bmm(inv_pose[:, :3, :3], pose[:, :3, 3].unsqueeze(-1)).squeeze(-1)
    inv_pose[:, 3, 3] = 1.0
    return inv_pose

def xy_grid_torch(W, H, device=None, dtype=torch.float32):
    """
    Creates a (H, W, 2) grid of coordinates (x, y).
    output[y, x, 0] = x coordinate
    output[y, x, 1] = y coordinate
    """
    # Create ranges for x and y coordinates
    x_coords = torch.arange(W, device=device, dtype=dtype) # Shape (W,)
    y_coords = torch.arange(H, device=device, dtype=dtype) # Shape (H,)

    # Use meshgrid with 'ij' indexing to get grids with shape (H, W)
    # grid_y will have y coordinates varying along the first dim (rows)
    # grid_x will have x coordinates varying along the second dim (cols)
    grid_y, grid_x = torch.meshgrid(y_coords, x_coords, indexing='ij')

    # Stack them along the last dimension to get (H, W, 2)
    # The order is (x, y) to match typical image coordinate conventions (u, v)
    grid_xy = torch.stack((grid_x, grid_y), dim=-1)
    return grid_xy

def depthmap_to_camera_coordinates_torch(depthmap, camera_intrinsics):
    """
    PyTorch version of depthmap_to_camera_coordinates. Handles batch dimension.

    Args:
        depthmap (torch.Tensor): Batch of depth maps. Shape (B, H, W).
        camera_intrinsics (torch.Tensor): Batch of camera intrinsics matrices.
                                          Shape (B, 3, 3).

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
        - X_cam (torch.Tensor): 3D points in camera coordinates. Shape (B, H, W, 3).
        - valid_mask (torch.Tensor): Boolean mask for valid points (where depth > 0).
                                     Shape (B, H, W).
    """
    # Input validation (optional but recommended)
    assert depthmap.ndim == 3, f"Expected depthmap to have 3 dimensions (B, H, W), got {depthmap.ndim}"
    assert camera_intrinsics.ndim == 3 and camera_intrinsics.shape[1:] == (3, 3), \
           f"Expected camera_intrinsics to have shape (B, 3, 3), got {camera_intrinsics.shape}"
    assert depthmap.shape[0] == camera_intrinsics.shape[0], \
           f"Batch size mismatch: depthmap ({depthmap.shape[0]}) vs intrinsics ({camera_intrinsics.shape[0]})"

    B, H, W = depthmap.shape
    device = depthmap.device
    dtype = depthmap.dtype # Use the same dtype as depthmap

    # Ensure intrinsics are on the correct device and float type
    K = camera_intrinsics.to(device=device, dtype=dtype)

    # Extract intrinsics parameters using slicing for batch compatibility
    # Use view(-1, 1, 1) to make them broadcastable to (B, H, W)
    fx = K[:, 0, 0].view(B, 1, 1)  # Shape (B, 1, 1)
    fy = K[:, 1, 1].view(B, 1, 1)  # Shape (B, 1, 1)
    cx = K[:, 0, 2].view(B, 1, 1)  # Shape (B, 1, 1)
    cy = K[:, 1, 2].view(B, 1, 1)  # Shape (B, 1, 1)

    # Create pixel grid (H, W, 2) -> Add batch dim -> (B, H, W, 2)
    # Ensure grid uses the same dtype and device
    grid_xy = xy_grid_torch(W, H, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1, -1)
    u = grid_xy[..., 0] # Shape (B, H, W) - these are the x coordinates
    v = grid_xy[..., 1] # Shape (B, H, W) - these are the y coordinates

    # Depth is the Z coordinate in the camera frame
    Z_cam = depthmap  # Shape (B, H, W)

    # Apply the inverse projection formula (using broadcasting)
    # X = (u - cx) * Z / fx
    # Y = (v - cy) * Z / fy
    # Ensure division by zero is handled if fx or fy could be zero (unlikely for valid intrinsics)
    X_cam = (u - cx) * Z_cam / fx.clamp(min=1e-6) # Clamp focal length to avoid division by zero
    Y_cam = (v - cy) * Z_cam / fy.clamp(min=1e-6)

    # Stack coordinates to get (B, H, W, 3)
    pts3d_cam = torch.stack((X_cam, Y_cam, Z_cam), dim=-1)

    # Create the valid mask based on positive depth
    valid_mask = (depthmap > 1e-6) # Use a small epsilon

    return pts3d_cam, valid_mask

import torch

def sample_anchors_grid_torch(pts3d_cam, descriptors, valid_mask, stride=8):
    """
    PyTorch version for sampling points and descriptors on a regular grid.

    Args:
        pts3d_cam (torch.Tensor): 3D points in camera coordinates.
                                  Shape (B, H, W, 3).
        descriptors (torch.Tensor): Dense descriptors. Shape (B, D, H, W).
        valid_mask (torch.Tensor): Mask of valid points. Shape (B, H, W).
        stride (int or tuple[int, int]): Sampling stride for (height, width).
                                           If int, used for both dims.

    Returns:
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        - pts3d_anchor (torch.Tensor): Sampled 3D points. Shape (B, N, 3).
        - desc_anchor (torch.Tensor): Sampled descriptors. Shape (B, N, D).
        - valid_anchor_mask (torch.Tensor): Mask indicating if the sampled anchor
                                            was originally valid. Shape (B, N).
                                            N is the number of sampled points per item in batch.
    """
    # Input validation (optional)
    assert pts3d_cam.ndim == 4 and pts3d_cam.shape[-1] == 3, f"pts3d_cam shape error: {pts3d_cam.shape}"
    assert descriptors.ndim == 4, f"descriptors shape error: {descriptors.shape}"
    assert valid_mask.ndim == 3, f"valid_mask shape error: {valid_mask.shape}"
    B, H, W, _ = pts3d_cam.shape
    B_d, D, H_d, W_d = descriptors.shape
    B_m, H_m, W_m = valid_mask.shape
    assert B == B_d == B_m and H == H_d == H_m and W == W_d == W_m, "Input shape mismatch"  # need to double check here!
    device = pts3d_cam.device

    # Handle stride
    if isinstance(stride, int):
        stride_h, stride_w = stride, stride
    elif isinstance(stride, (tuple, list)) and len(stride) == 2:
        stride_h, stride_w = stride
    else:
        raise ValueError("stride must be an int or a tuple/list of two ints")

    # Ensure strides are positive
    stride_h = max(1, stride_h)
    stride_w = max(1, stride_w)

    # Generate sampling indices for height and width
    # Add device and ensure long type for indexing
    sampled_y = torch.arange(0, H, stride_h, device=device, dtype=torch.long)
    sampled_x = torch.arange(0, W, stride_w, device=device, dtype=torch.long)

    # Handle cases where image dimensions are smaller than stride
    if len(sampled_y) == 0: sampled_y = torch.tensor([0], device=device, dtype=torch.long)
    if len(sampled_x) == 0: sampled_x = torch.tensor([0], device=device, dtype=torch.long)

    # Create sampling grid using meshgrid (ij indexing for H, W shape)
    grid_y, grid_x = torch.meshgrid(sampled_y, sampled_x, indexing='ij') # Shape (H_s, W_s)

    # Flatten the grid indices to get sampling coordinates (shape N)
    grid_y_flat = grid_y.reshape(-1) # N = H_s * W_s
    grid_x_flat = grid_x.reshape(-1) # N

    # --- Sample using advanced indexing ---
    # Note: Advanced indexing gathers data, it doesn't slice.

    # Sample valid_mask (B, H, W) -> (B, N)
    # We select elements for each item in the batch at the specified y and x indices
    valid_anchor_mask = valid_mask[:, grid_y_flat, grid_x_flat]

    # Sample pts3d_cam (B, H, W, 3) -> (B, N, 3)
    # Select elements [batch_index, y_index, x_index, channel_index]
    pts3d_anchor = pts3d_cam[:, grid_y_flat, grid_x_flat, :]

    # Sample descriptors (B, D, H, W) -> (B, D, N) -> (B, N, D)
    # Select elements [batch_index, channel_index, y_index, x_index]
    desc_anchor_sampled = descriptors[:, :, grid_y_flat, grid_x_flat] # Shape (B, D, N)
    # Permute to get (B, N, D)
    desc_anchor = desc_anchor_sampled.permute(0, 2, 1)

    return pts3d_anchor, desc_anchor, valid_anchor_mask


def xy_grid(W, H, device=None, origin=(0, 0), unsqueeze=None, cat_dim=-1, homogeneous=False, **arange_kw):
    """ Output a (H,W,2) array of int32 
        with output[j,i,0] = i + origin[0]
             output[j,i,1] = j + origin[1]
    """
    if device is None:
        # numpy
        arange, meshgrid, stack, ones = np.arange, np.meshgrid, np.stack, np.ones
    else:
        # torch
        arange = lambda *a, **kw: torch.arange(*a, device=device, **kw)
        meshgrid, stack = torch.meshgrid, torch.stack
        ones = lambda *a: torch.ones(*a, device=device)

    tw, th = [arange(o, o + s, **arange_kw) for s, o in zip((W, H), origin)]
    grid = meshgrid(tw, th, indexing='xy')
    if homogeneous:
        grid = grid + (ones((H, W)),)
    if unsqueeze is not None:
        grid = (grid[0].unsqueeze(unsqueeze), grid[1].unsqueeze(unsqueeze))
    if cat_dim is not None:
        grid = stack(grid, cat_dim)
    return grid



import torch.nn.functional as F # 确保 F 被导入

# def project_points_torch(pts3d_in_cam, camera_intrinsics, image_shape_hw):
#     """
#     Projects 3D points from camera coordinates to 2D pixel coordinates using PyTorch.

#     Args:
#         pts3d_in_cam (torch.Tensor): Batch of 3D points in camera coordinates.
#                                      Shape (B, N, 3).
#         camera_intrinsics (torch.Tensor): Batch of camera intrinsic matrices.
#                                           Shape (B, 3, 3).
#         image_shape_hw (tuple[int, int]): Target image height and width (H, W).

#     Returns:
#         Tuple[torch.Tensor, torch.Tensor]:
#         - coords_uv (torch.Tensor): Projected 2D pixel coordinates (u, v) or (x, y).
#                                     Shape (B, N, 2).
#         - valid_projection_mask (torch.Tensor): Boolean mask indicating valid projections
#                                                 (positive depth and within image bounds).
#                                                 Shape (B, N).
#     """
#     # Input validation
#     assert pts3d_in_cam.ndim == 3 and pts3d_in_cam.shape[-1] == 3, f"pts3d_in_cam shape error: {pts3d_in_cam.shape}"
#     assert camera_intrinsics.ndim == 3 and camera_intrinsics.shape[1:] == (3, 3), \
#            f"camera_intrinsics shape error: {camera_intrinsics.shape}"
#     B, N, _ = pts3d_in_cam.shape
#     B_K = camera_intrinsics.shape[0]
#     assert B == B_K, f"Batch size mismatch: pts3d ({B}) vs intrinsics ({B_K})"
#     device = pts3d_in_cam.device
#     dtype = pts3d_in_cam.dtype
#     H, W = image_shape_hw

#     # Ensure intrinsics are on the correct device and type
#     K = camera_intrinsics.to(device=device, dtype=dtype)

#     # Extract X, Y, Z coordinates
#     X = pts3d_in_cam[..., 0] # Shape (B, N)
#     Y = pts3d_in_cam[..., 1] # Shape (B, N)
#     Z = pts3d_in_cam[..., 2] # Shape (B, N)

#     # --- Create mask for points in front of the camera ---
#     valid_depth_mask = (Z > 1e-6) # Points must have positive depth

#     # Avoid division by zero for points at or behind the camera center
#     Z_safe = torch.clamp(Z, min=1e-6)

#     # --- Apply intrinsic projection formula ---
#     # u = fx * (X / Z) + cx
#     # v = fy * (Y / Z) + cy
#     fx = K[:, 0, 0].unsqueeze(1) # Shape (B, 1) -> broadcasts to (B, N)
#     fy = K[:, 1, 1].unsqueeze(1) # Shape (B, 1)
#     cx = K[:, 0, 2].unsqueeze(1) # Shape (B, 1)
#     cy = K[:, 1, 2].unsqueeze(1) # Shape (B, 1)

#     u = fx * (X / Z_safe) + cx # Shape (B, N)
#     v = fy * (Y / Z_safe) + cy # Shape (B, N)

#     # Stack to get (u, v) coordinates
#     coords_uv = torch.stack((u, v), dim=-1) # Shape (B, N, 2)

#     # --- Create mask for points within image boundaries ---
#     # Check if u is within [0, W-1] and v is within [0, H-1]
#     # Use a small tolerance epsilon if needed, or strict boundaries
#     u_valid = (u >= 0) & (u < W)
#     v_valid = (v >= 0) & (v < H)
#     valid_bounds_mask = u_valid & v_valid # Shape (B, N)

#     # --- Combine masks ---
#     valid_projection_mask = valid_depth_mask & valid_bounds_mask # Shape (B, N)

#     return coords_uv, valid_projection_mask

# def project_points_torch(pts3d_in_cam, camera_intrinsics, image_shape_hw):
#     """
#     安全版本的投影函数，更好地处理无效深度
#     """
#     assert pts3d_in_cam.ndim == 3 and pts3d_in_cam.shape[-1] == 3
#     assert camera_intrinsics.ndim == 3 and camera_intrinsics.shape[1:] == (3, 3)
    
#     B, N, _ = pts3d_in_cam.shape
#     device = pts3d_in_cam.device
#     dtype = pts3d_in_cam.dtype
#     H, W = image_shape_hw
    
#     K = camera_intrinsics.to(device=device, dtype=dtype)
    
#     # Extract coordinates
#     X = pts3d_in_cam[..., 0]
#     Y = pts3d_in_cam[..., 1]
#     Z = pts3d_in_cam[..., 2]
    
#     # 更严格的深度阈值
#     min_depth = 0.1  # 10cm instead of 1e-6
#     valid_depth_mask = (Z > min_depth)
    
#     # 对于无效深度，设置为一个合理的默认值而不是clamp到极小值
#     Z_safe = torch.where(valid_depth_mask, Z, torch.ones_like(Z) * 1000.0)
    
#     # Extract intrinsics
#     fx = K[:, 0, 0].unsqueeze(1)
#     fy = K[:, 1, 1].unsqueeze(1)
#     cx = K[:, 0, 2].unsqueeze(1)
#     cy = K[:, 1, 2].unsqueeze(1)
    
#     # Project
#     u = fx * (X / Z_safe) + cx
#     v = fy * (Y / Z_safe) + cy
    
#     # Stack coordinates
#     coords_uv = torch.stack((u, v), dim=-1)
    
#     # Boundary check with larger margin
#     margin = 100  # 大一些的边界容差
#     u_valid = (u >= -margin) & (u < W + margin)
#     v_valid = (v >= -margin) & (v < H + margin)
#     valid_bounds_mask = u_valid & v_valid
    
#     # Combine masks
#     valid_projection_mask = valid_depth_mask & valid_bounds_mask
    
#     # 对于无效的投影，将坐标设置为图像中心
#     center_u = W / 2.0
#     center_v = H / 2.0
#     coords_uv = torch.where(
#         valid_projection_mask.unsqueeze(-1),
#         coords_uv,
#         torch.tensor([center_u, center_v], device=device, dtype=dtype)
#     )
    
#     return coords_uv, valid_projection_mask

def project_points_torch(pts3d_in_cam, camera_intrinsics, image_shape_hw, debug=False):
    """
    安全版本的投影函数，带详细调试信息
    """
    assert pts3d_in_cam.ndim == 3 and pts3d_in_cam.shape[-1] == 3
    assert camera_intrinsics.ndim == 3 and camera_intrinsics.shape[1:] == (3, 3)
    
    B, N, _ = pts3d_in_cam.shape
    device = pts3d_in_cam.device
    dtype = pts3d_in_cam.dtype
    H, W = image_shape_hw
    
    if debug:
        print(f"\n=== PROJECT_POINTS_TORCH DEBUG ===")
        print(f"  Input shape: {pts3d_in_cam.shape}")
        print(f"  Image size: {W}x{H}")
        print(f"  Device: {device}")
    
    K = camera_intrinsics.to(device=device, dtype=dtype)
    
    # Extract coordinates
    X = pts3d_in_cam[..., 0]
    Y = pts3d_in_cam[..., 1]
    Z = pts3d_in_cam[..., 2]
    
    if debug:
        print(f"  3D points range:")
        print(f"    X: [{X.min():.3f}, {X.max():.3f}]")
        print(f"    Y: [{Y.min():.3f}, {Y.max():.3f}]")
        print(f"    Z: [{Z.min():.3f}, {Z.max():.3f}]")
        
        # Check for negative Z values (points behind camera)
        neg_z_mask = Z < 0
        neg_z_ratio = neg_z_mask.float().mean()
        if neg_z_ratio > 0:
            print(f"  WARNING: {neg_z_ratio:.1%} points have negative Z (behind camera)!")
            print(f"    Negative Z range: [{Z[neg_z_mask].min():.3f}, {Z[neg_z_mask].max():.3f}]")
    
    # 深度有效性检查
    min_depth = 0.1  # 10cm
    valid_depth_mask = (Z > min_depth)
    
    if debug:
        invalid_ratio = (~valid_depth_mask).float().mean()
        print(f"  Invalid depth ratio: {invalid_ratio:.1%}")
        if invalid_ratio > 0.5:
            print(f"  WARNING: More than 50% points have invalid depth!")
    
    # 使用极大值标记无效深度
    Z_safe = torch.where(valid_depth_mask, Z, torch.ones_like(Z) * 1e10)
    
    # Extract intrinsics
    fx = K[:, 0, 0].unsqueeze(1)
    fy = K[:, 1, 1].unsqueeze(1)
    cx = K[:, 0, 2].unsqueeze(1)
    cy = K[:, 1, 2].unsqueeze(1)
    
    if debug and B > 0:
        print(f"  Camera intrinsics (first camera):")
        print(f"    fx={fx[0,0]:.2f}, fy={fy[0,0]:.2f}")
        print(f"    cx={cx[0,0]:.2f}, cy={cy[0,0]:.2f}")
    
    # Project
    u = fx * (X / Z_safe) + cx
    v = fy * (Y / Z_safe) + cy
    
    # Stack coordinates
    coords_uv = torch.stack((u, v), dim=-1)
    
    # 对无效深度的投影点，使用NaN标记
    coords_uv = torch.where(
        valid_depth_mask.unsqueeze(-1),
        coords_uv,
        torch.full_like(coords_uv, float('nan'))
    )
    
    if debug:
        # Check for NaN coordinates
        nan_mask = torch.isnan(coords_uv[..., 0]) | torch.isnan(coords_uv[..., 1])
        valid_coords_mask = ~nan_mask
        
        # Combine with depth mask for valid projections
        final_valid_mask = valid_coords_mask & valid_depth_mask
        
        if final_valid_mask.any():
            # Extract valid u and v coordinates directly from u and v tensors
            valid_u = u[final_valid_mask]
            valid_v = v[final_valid_mask]
            
            if valid_u.numel() > 0:
                print(f"  Projected UV range (valid points only):")
                print(f"    U: [{valid_u.min():.1f}, {valid_u.max():.1f}]")
                print(f"    V: [{valid_v.min():.1f}, {valid_v.max():.1f}]")
                
                # Check for extreme values
                extreme_u = (valid_u < -1000) | (valid_u > W + 1000)
                extreme_v = (valid_v < -1000) | (valid_v > H + 1000)
                if extreme_u.any() or extreme_v.any():
                    print(f"  WARNING: {extreme_u.sum().item()} extreme U values, {extreme_v.sum().item()} extreme V values")
            else:
                print(f"  WARNING: No valid projections after filtering!")
        else:
            print(f"  WARNING: All projections are invalid (NaN or negative depth)")
    
    # 自适应边界检查
    margin = max(10, min(W, H) * 0.05)  # 5%的图像尺寸，最小10像素
    u_valid = (u >= -margin) & (u < W + margin)
    v_valid = (v >= -margin) & (v < H + margin)
    valid_bounds_mask = u_valid & v_valid
    
    if debug:
        out_of_bounds = valid_depth_mask & ~valid_bounds_mask
        oob_ratio = out_of_bounds.float().sum() / valid_depth_mask.float().sum().clamp(min=1)
        print(f"  Out of bounds ratio: {oob_ratio:.1%} (margin={margin:.0f}px)")
    
    # Combine masks
    valid_projection_mask = valid_depth_mask & valid_bounds_mask
    
    if debug:
        print(f"  Final valid projection: {valid_projection_mask.sum()}/{N} points per batch")
        print("=== END PROJECT_POINTS DEBUG ===\n")
    
    return coords_uv, valid_projection_mask

def normalize_grid_coords_torch(coords_uv, image_shape_hw):
    """
    Normalizes pixel coordinates (u, v) to the range [-1, 1] for F.grid_sample.

    Args:
        coords_uv (torch.Tensor): Pixel coordinates. Shape (B, N, 2) or (B, H, W, 2).
                                   Order is (u/x, v/y).
        image_shape_hw (tuple[int, int]): Image height and width (H, W).

    Returns:
        torch.Tensor: Normalized coordinates. Shape matches input coords_uv shape.
    """
    H, W = image_shape_hw
    # grid_sample expects coordinates in (x, y) order where x corresponds to width and y to height.
    # Input coords_uv is assumed to be (u, v) == (x, y)

    # Normalize u (x coordinate) to [-1, 1]
    # Formula: norm_x = 2 * (x / (W - 1)) - 1
    # Normalize v (y coordinate) to [-1, 1]
    # Formula: norm_y = 2 * (y / (H - 1)) - 1
    # Handle potential W=1 or H=1 cases by avoiding division by zero
    W_eff = max(1, W - 1)
    H_eff = max(1, H - 1)

    norm_coords = torch.zeros_like(coords_uv)
    norm_coords[..., 0] = 2.0 * (coords_uv[..., 0] / W_eff) - 1.0 # Normalize u/x
    norm_coords[..., 1] = 2.0 * (coords_uv[..., 1] / H_eff) - 1.0 # Normalize v/y

    return norm_coords


def geotrf_torch(Trf, pts):
    """
    Apply a geometric transformation (4x4 matrix) to 3D points using PyTorch.

    Args:
        Trf (torch.Tensor): Batch of 4x4 transformation matrices. Shape (B, 4, 4).
        pts (torch.Tensor): Batch of 3D points. Shape (B, N, 3).

    Returns:
        torch.Tensor: Transformed 3D points. Shape (B, N, 3).
    """
    # Input validation
    assert Trf.ndim == 3 and Trf.shape[1:] == (4, 4), f"Trf shape error: {Trf.shape}"
    assert pts.ndim == 3 and pts.shape[-1] == 3, f"pts shape error: {pts.shape}"
    B_trf, _, _ = Trf.shape
    B_pts, N, _ = pts.shape
    assert B_trf == B_pts, f"Batch size mismatch: Trf ({B_trf}) vs pts ({B_pts})"
    device = Trf.device
    dtype = Trf.dtype

    # Convert points to homogeneous coordinates by adding a 1
    ones = torch.ones((B_pts, N, 1), device=device, dtype=dtype)
    pts_h = torch.cat([pts, ones], dim=-1) # Shape (B, N, 4)

    # Apply the transformation using batch matrix multiplication (einsum is good too)
    # einsum: 'bij,bnj->bni'
    pts_transformed_h = torch.einsum('bij,bnj->bni', Trf, pts_h)
    # Shape (B, N, 4)

    # Dehomogenize: Divide by the last coordinate (w)
    w = pts_transformed_h[..., 3:4].clamp(min=1e-6) # Clamp w to avoid division by zero
    pts_transformed = pts_transformed_h[..., :3] / w # Shape (B, N, 3)

    return pts_transformed

def geotrf(Trf, pts, ncol=None, norm=False):
    """ Apply a geometric transformation to a list of 3-D points.

    H: 3x3 or 4x4 projection matrix (typically a Homography)
    p: numpy/torch/tuple of coordinates. Shape must be (...,2) or (...,3)

    ncol: int. number of columns of the result (2 or 3)
    norm: float. if != 0, the resut is projected on the z=norm plane.

    Returns an array of projected 2d points.
    """
    assert Trf.ndim >= 2
    if isinstance(Trf, np.ndarray):
        pts = np.asarray(pts)
    elif isinstance(Trf, torch.Tensor):
        pts = torch.as_tensor(pts, dtype=Trf.dtype)

    # adapt shape if necessary
    output_reshape = pts.shape[:-1]
    ncol = ncol or pts.shape[-1]

    # optimized code
    if (isinstance(Trf, torch.Tensor) and isinstance(pts, torch.Tensor) and
            Trf.ndim == 3 and pts.ndim == 4):
        d = pts.shape[3]
        if Trf.shape[-1] == d:
            pts = torch.einsum("bij, bhwj -> bhwi", Trf, pts)
        elif Trf.shape[-1] == d + 1:
            pts = torch.einsum("bij, bhwj -> bhwi", Trf[:, :d, :d], pts) + Trf[:, None, None, :d, d]
        else:
            raise ValueError(f'bad shape, not ending with 3 or 4, for {pts.shape=}')
    else:
        if Trf.ndim >= 3:
            n = Trf.ndim - 2
            assert Trf.shape[:n] == pts.shape[:n], 'batch size does not match'
            Trf = Trf.reshape(-1, Trf.shape[-2], Trf.shape[-1])

            if pts.ndim > Trf.ndim:
                # Trf == (B,d,d) & pts == (B,H,W,d) --> (B, H*W, d)
                pts = pts.reshape(Trf.shape[0], -1, pts.shape[-1])
            elif pts.ndim == 2:
                # Trf == (B,d,d) & pts == (B,d) --> (B, 1, d)
                pts = pts[:, None, :]

        if pts.shape[-1] + 1 == Trf.shape[-1]:
            Trf = Trf.swapaxes(-1, -2)  # transpose Trf
            pts = pts @ Trf[..., :-1, :] + Trf[..., -1:, :]
        elif pts.shape[-1] == Trf.shape[-1]:
            Trf = Trf.swapaxes(-1, -2)  # transpose Trf
            pts = pts @ Trf
        else:
            pts = Trf @ pts.T
            if pts.ndim >= 2:
                pts = pts.swapaxes(-1, -2)

    if norm:
        pts = pts / pts[..., -1:]  # DONT DO /= BECAUSE OF WEIRD PYTORCH BUG
        if norm != 1:
            pts *= norm

    res = pts[..., :ncol].reshape(*output_reshape, ncol)
    return res


def inv(mat):
    """ Invert a torch or numpy matrix
    """
    if isinstance(mat, torch.Tensor):
        return torch.linalg.inv(mat)
    if isinstance(mat, np.ndarray):
        return np.linalg.inv(mat)
    raise ValueError(f'bad matrix type = {type(mat)}')


def depthmap_to_pts3d(depth, pseudo_focal, pp=None, **_):
    """
    Args:
        - depthmap (BxHxW array):
        - pseudo_focal: [B,H,W] ; [B,2,H,W] or [B,1,H,W]
    Returns:
        pointmap of absolute coordinates (BxHxWx3 array)
    """

    if len(depth.shape) == 4:
        B, H, W, n = depth.shape
    else:
        B, H, W = depth.shape
        n = None

    if len(pseudo_focal.shape) == 3:  # [B,H,W]
        pseudo_focalx = pseudo_focaly = pseudo_focal
    elif len(pseudo_focal.shape) == 4:  # [B,2,H,W] or [B,1,H,W]
        pseudo_focalx = pseudo_focal[:, 0]
        if pseudo_focal.shape[1] == 2:
            pseudo_focaly = pseudo_focal[:, 1]
        else:
            pseudo_focaly = pseudo_focalx
    else:
        raise NotImplementedError("Error, unknown input focal shape format.")

    assert pseudo_focalx.shape == depth.shape[:3]
    assert pseudo_focaly.shape == depth.shape[:3]
    grid_x, grid_y = xy_grid(W, H, cat_dim=0, device=depth.device)[:, None]

    # set principal point
    if pp is None:
        grid_x = grid_x - (W - 1) / 2
        grid_y = grid_y - (H - 1) / 2
    else:
        grid_x = grid_x.expand(B, -1, -1) - pp[:, 0, None, None]
        grid_y = grid_y.expand(B, -1, -1) - pp[:, 1, None, None]

    if n is None:
        pts3d = torch.empty((B, H, W, 3), device=depth.device)
        pts3d[..., 0] = depth * grid_x / pseudo_focalx
        pts3d[..., 1] = depth * grid_y / pseudo_focaly
        pts3d[..., 2] = depth
    else:
        pts3d = torch.empty((B, H, W, 3, n), device=depth.device)
        pts3d[..., 0, :] = depth * (grid_x / pseudo_focalx)[..., None]
        pts3d[..., 1, :] = depth * (grid_y / pseudo_focaly)[..., None]
        pts3d[..., 2, :] = depth
    return pts3d


def depthmap_to_camera_coordinates(depthmap, camera_intrinsics, pseudo_focal=None):
    """
    Args:
        - depthmap (HxW array):
        - camera_intrinsics: a 3x3 matrix
    Returns:
        pointmap of absolute coordinates (HxWx3 array), and a mask specifying valid pixels.
    """
    camera_intrinsics = np.float32(camera_intrinsics)
    H, W = depthmap.shape

    # Compute 3D ray associated with each pixel
    # Strong assumption: there are no skew terms
    assert camera_intrinsics[0, 1] == 0.0
    assert camera_intrinsics[1, 0] == 0.0
    if pseudo_focal is None:
        fu = camera_intrinsics[0, 0]
        fv = camera_intrinsics[1, 1]
    else:
        assert pseudo_focal.shape == (H, W)
        fu = fv = pseudo_focal
    cu = camera_intrinsics[0, 2]
    cv = camera_intrinsics[1, 2]

    u, v = np.meshgrid(np.arange(W), np.arange(H))
    z_cam = depthmap
    x_cam = (u - cu) * z_cam / fu
    y_cam = (v - cv) * z_cam / fv
    X_cam = np.stack((x_cam, y_cam, z_cam), axis=-1).astype(np.float32)

    # Mask for valid coordinates
    valid_mask = (depthmap > 0.0)
    return X_cam, valid_mask


def depthmap_to_absolute_camera_coordinates(depthmap, camera_intrinsics, camera_pose, **kw):
    """
    Args:
        - depthmap (HxW array):
        - camera_intrinsics: a 3x3 matrix
        - camera_pose: a 4x3 or 4x4 cam2world matrix
    Returns:
        pointmap of absolute coordinates (HxWx3 array), and a mask specifying valid pixels."""
    X_cam, valid_mask = depthmap_to_camera_coordinates(depthmap, camera_intrinsics)

    X_world = X_cam # default
    if camera_pose is not None:
        # R_cam2world = np.float32(camera_params["R_cam2world"])
        # t_cam2world = np.float32(camera_params["t_cam2world"]).squeeze()
        R_cam2world = camera_pose[:3, :3]
        t_cam2world = camera_pose[:3, 3]

        # Express in absolute coordinates (invalid depth values)
        X_world = np.einsum("ik, vuk -> vui", R_cam2world, X_cam) + t_cam2world[None, None, :]

    return X_world, valid_mask


def colmap_to_opencv_intrinsics(K):
    """
    Modify camera intrinsics to follow a different convention.
    Coordinates of the center of the top-left pixels are by default:
    - (0.5, 0.5) in Colmap
    - (0,0) in OpenCV
    """
    K = K.copy()
    K[0, 2] -= 0.5
    K[1, 2] -= 0.5
    return K


def opencv_to_colmap_intrinsics(K):
    """
    Modify camera intrinsics to follow a different convention.
    Coordinates of the center of the top-left pixels are by default:
    - (0.5, 0.5) in Colmap
    - (0,0) in OpenCV
    """
    K = K.copy()
    K[0, 2] += 0.5
    K[1, 2] += 0.5
    return K


def normalize_pointcloud(pts1, pts2, norm_mode='avg_dis', valid1=None, valid2=None, ret_factor=False):
    """ renorm pointmaps pts1, pts2 with norm_mode
    """
    assert pts1.ndim >= 3 and pts1.shape[-1] == 3
    assert pts2 is None or (pts2.ndim >= 3 and pts2.shape[-1] == 3)
    norm_mode, dis_mode = norm_mode.split('_')

    if norm_mode == 'avg':
        # gather all points together (joint normalization)
        nan_pts1, nnz1 = invalid_to_zeros(pts1, valid1, ndim=3)
        nan_pts2, nnz2 = invalid_to_zeros(pts2, valid2, ndim=3) if pts2 is not None else (None, 0)
        all_pts = torch.cat((nan_pts1, nan_pts2), dim=1) if pts2 is not None else nan_pts1

        # compute distance to origin
        all_dis = all_pts.norm(dim=-1)
        if dis_mode == 'dis':
            pass  # do nothing
        elif dis_mode == 'log1p':
            all_dis = torch.log1p(all_dis)
        elif dis_mode == 'warp-log1p':
            # actually warp input points before normalizing them
            log_dis = torch.log1p(all_dis)
            warp_factor = log_dis / all_dis.clip(min=1e-8)
            H1, W1 = pts1.shape[1:-1]
            pts1 = pts1 * warp_factor[:, :W1 * H1].view(-1, H1, W1, 1)
            if pts2 is not None:
                H2, W2 = pts2.shape[1:-1]
                pts2 = pts2 * warp_factor[:, W1 * H1:].view(-1, H2, W2, 1)
            all_dis = log_dis  # this is their true distance afterwards
        else:
            raise ValueError(f'bad {dis_mode=}')

        norm_factor = all_dis.sum(dim=1) / (nnz1 + nnz2 + 1e-8)
    else:
        # gather all points together (joint normalization)
        nan_pts1 = invalid_to_nans(pts1, valid1, ndim=3)
        nan_pts2 = invalid_to_nans(pts2, valid2, ndim=3) if pts2 is not None else None
        all_pts = torch.cat((nan_pts1, nan_pts2), dim=1) if pts2 is not None else nan_pts1

        # compute distance to origin
        all_dis = all_pts.norm(dim=-1)

        if norm_mode == 'avg':
            norm_factor = all_dis.nanmean(dim=1)
        elif norm_mode == 'median':
            norm_factor = all_dis.nanmedian(dim=1).values.detach()
        elif norm_mode == 'sqrt':
            norm_factor = all_dis.sqrt().nanmean(dim=1)**2
        else:
            raise ValueError(f'bad {norm_mode=}')

    norm_factor = norm_factor.clip(min=1e-8)
    while norm_factor.ndim < pts1.ndim:
        norm_factor.unsqueeze_(-1)

    res = pts1 / norm_factor
    if pts2 is not None:
        res = (res, pts2 / norm_factor)
    if ret_factor:
        res = res + (norm_factor,)
    return res


@torch.no_grad()
def get_joint_pointcloud_depth(z1, z2, valid_mask1, valid_mask2=None, quantile=0.5):
    # set invalid points to NaN
    _z1 = invalid_to_nans(z1, valid_mask1).reshape(len(z1), -1)
    _z2 = invalid_to_nans(z2, valid_mask2).reshape(len(z2), -1) if z2 is not None else None
    _z = torch.cat((_z1, _z2), dim=-1) if z2 is not None else _z1

    # compute median depth overall (ignoring nans)
    if quantile == 0.5:
        shift_z = torch.nanmedian(_z, dim=-1).values
    else:
        shift_z = torch.nanquantile(_z, quantile, dim=-1)
    return shift_z  # (B,)


@torch.no_grad()
def get_joint_pointcloud_center_scale(pts1, pts2, valid_mask1=None, valid_mask2=None, z_only=False, center=True):
    # set invalid points to NaN
    _pts1 = invalid_to_nans(pts1, valid_mask1).reshape(len(pts1), -1, 3)
    _pts2 = invalid_to_nans(pts2, valid_mask2).reshape(len(pts2), -1, 3) if pts2 is not None else None
    _pts = torch.cat((_pts1, _pts2), dim=1) if pts2 is not None else _pts1

    # compute median center
    _center = torch.nanmedian(_pts, dim=1, keepdim=True).values  # (B,1,3)
    if z_only:
        _center[..., :2] = 0  # do not center X and Y

    # compute median norm
    _norm = ((_pts - _center) if center else _pts).norm(dim=-1)
    scale = torch.nanmedian(_norm, dim=1).values
    return _center[:, None, :, :], scale[:, None, None, None]


def find_reciprocal_matches(P1, P2):
    """
    returns 3 values:
    1 - reciprocal_in_P2: a boolean array of size P2.shape[0], a "True" value indicates a match
    2 - nn2_in_P1: a int array of size P2.shape[0], it contains the indexes of the closest points in P1
    3 - reciprocal_in_P2.sum(): the number of matches
    """
    tree1 = KDTree(P1)
    tree2 = KDTree(P2)

    _, nn1_in_P2 = tree2.query(P1, workers=8)
    _, nn2_in_P1 = tree1.query(P2, workers=8)

    reciprocal_in_P1 = (nn2_in_P1[nn1_in_P2] == np.arange(len(nn1_in_P2)))
    reciprocal_in_P2 = (nn1_in_P2[nn2_in_P1] == np.arange(len(nn2_in_P1)))
    assert reciprocal_in_P1.sum() == reciprocal_in_P2.sum()
    return reciprocal_in_P2, nn2_in_P1, reciprocal_in_P2.sum()


def get_med_dist_between_poses(poses):
    from scipy.spatial.distance import pdist
    return np.median(pdist([to_numpy(p[:3, 3]) for p in poses]))
